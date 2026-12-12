"""Parallel extraction, skill canonicalization, and deterministic aggregation nodes.

Purpose: Dispatches relevant postings in batches via `Send`, extracts per-posting
facts with ID validation and re-queuing, performs one skill-clustering LLM call, and
aggregates all deterministic market metrics into `Stats`.
Inputs: `ScoutState` / `BatchTaskState` and injected LLM runnables.
Outputs: `posting_facts`, `canonical_skills_map`, `stats`, `assumptions`, `errors`, `trace`.
Why it exists: Keeps LLM work strictly to extraction and synonym clustering while
computing every number in pure Python via `scout.analytics`.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from datetime import UTC, datetime
from typing import Any

from scout.analytics.confidence import (
    score_demand_confidence,
    score_salary_confidence,
    score_skills_confidence,
)
from scout.analytics.salary import compute_salary_stats
from scout.analytics.skills import aggregate_skills, normalize_skill, top_normalized_skills
from scout.config import DEFAULT_ADZUNA_COUNTRY
from scout.llm import invoke_structured
from scout.prompts.cluster_skills import build_cluster_skills_messages
from scout.prompts.extract_batch import build_extract_batch_messages
from scout.routing import EXTRACT_BATCH_SIZE
from scout.schemas import (
    COUNTRY_TO_CURRENCY,
    BatchExtractionOutput,
    EmployerCount,
    Posting,
    PostingFacts,
    ResolvedRequest,
    SkillClusterMap,
    Stats,
)
from scout.state import BatchTaskState, ScoutState

SKILL_CLUSTER_CANDIDATE_LIMIT = 80


def _ensure_resolved(state: ScoutState) -> ResolvedRequest:
    """Return resolved_request or construct a fallback from HiringRequest."""
    resolved = state.get("resolved_request")
    if resolved is not None:
        return resolved
    req = state["request"]
    country = DEFAULT_ADZUNA_COUNTRY
    return ResolvedRequest(
        role_family=req.role,
        title_variants=[req.role],
        country=country,
        where=req.location,
        currency=COUNTRY_TO_CURRENCY.get(country, "USD"),
        requested_currency=req.currency,
        seniority=req.seniority,
        remote_preference=req.remote_preference,
    )


def dispatch_node(
    state: ScoutState,
    *,
    batch_size: int = EXTRACT_BATCH_SIZE,
) -> dict[str, Any]:
    """Record batch fan-out metadata prior to `fan_out_batches` conditional `Send`."""
    relevant_ids = state.get("relevant_ids", [])
    raw_postings = state.get("raw_postings", {})
    count = sum(1 for pid in relevant_ids if pid in raw_postings)
    batches = math.ceil(count / max(1, batch_size)) if count else 0
    return {
        "trace": [f"node:dispatch:relevant={count}:batches={batches}"],
    }


def _extract_valid_subset(
    postings: list[Posting],
    *,
    role_family: str,
    llm: Any,
    fallback_llm: Any | None,
) -> dict[str, PostingFacts]:
    """Call `extract_batch` LLM and keep only valid, non-duplicate IDs in the batch."""
    allowed_ids = {p.id for p in postings}
    output = invoke_structured(
        llm,
        BatchExtractionOutput,
        build_extract_batch_messages(role_family, postings),
        fallback_model=fallback_llm,
    )
    valid: dict[str, PostingFacts] = {}
    for item in output.items:
        if item.id in allowed_ids and item.id not in valid:
            valid[item.id] = item
    return valid


def extract_batch_node(
    state: BatchTaskState,
    *,
    llm: Any,
    fallback_llm: Any | None = None,
) -> dict[str, Any]:
    """Extract per-posting facts for one batch, validating IDs and re-queuing missing ones."""
    postings = state["postings"]
    role_family = state["role_family"]
    batch_index = state["batch_index"]

    if not postings:
        return {"posting_facts": [], "trace": [f"node:extract_batch:{batch_index}:size=0"]}

    errors: list[str] = []
    try:
        valid_by_id = _extract_valid_subset(
            postings,
            role_family=role_family,
            llm=llm,
            fallback_llm=fallback_llm,
        )
    except Exception as exc:
        valid_by_id = {}
        errors.append(f"Batch {batch_index} extraction failed ({exc}); retrying missing IDs.")

    missing = [p for p in postings if p.id not in valid_by_id]
    requeued_count = len(missing)

    if missing:
        try:
            retry_valid = _extract_valid_subset(
                missing,
                role_family=role_family,
                llm=llm,
                fallback_llm=fallback_llm,
            )
            valid_by_id.update(retry_valid)
        except Exception as exc:
            errors.append(f"Batch {batch_index} re-queue failed ({exc}).")

    still_missing = [p.id for p in postings if p.id not in valid_by_id]
    if still_missing:
        errors.append(
            f"Batch {batch_index}: {len(still_missing)} posting(s) remained unextracted "
            "after re-queue and received default fallback facts."
        )
        for pid in still_missing:
            valid_by_id[pid] = PostingFacts(
                id=pid,
                relevant=True,
                raw_skills=[],
                seniority="unspecified",
                remote_flag="unspecified",
            )

    ordered_facts = [valid_by_id[p.id] for p in postings]
    return {
        "posting_facts": ordered_facts,
        "errors": errors,
        "trace": [
            f"node:extract_batch:{batch_index}:size={len(postings)}:requeued={requeued_count}"
        ],
    }


def _dedupe_facts(
    facts_list: list[PostingFacts],
    allowed_ids: set[str],
) -> list[PostingFacts]:
    """Keep one `PostingFacts` record per posting ID restricted to the current relevant set."""
    by_id: dict[str, PostingFacts] = {}
    for facts in facts_list:
        if allowed_ids and facts.id not in allowed_ids:
            continue
        by_id[facts.id] = facts
    return list(by_id.values())


def _compute_employer_metrics(
    postings: list[Posting],
) -> tuple[int, list[EmployerCount], float]:
    """Compute distinct employer count, top-5 employers, and top-5 share."""
    counts: Counter[str] = Counter()
    display_names: dict[str, str] = {}
    for posting in postings:
        if not posting.company:
            continue
        cleaned = posting.company.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        display_names.setdefault(key, cleaned)
        counts[key] += 1

    if not postings:
        return 0, [], 0.0

    ranked = sorted(counts.items(), key=lambda item: (-item[1], display_names[item[0]]))
    top_5 = [
        EmployerCount(name=display_names[key], count=count)
        for key, count in ranked[:5]
    ]
    top_5_total = sum(item.count for item in top_5)
    top_5_share = round(top_5_total / len(postings), 4)
    return len(counts), top_5, top_5_share


def _compute_recency_metrics(
    postings: list[Posting],
    reference_time: datetime,
) -> tuple[float | None, dict[str, int], list[str]]:
    """Compute median posting age (days) and cumulative recency buckets."""
    ages: list[float] = []
    evidence_ids: list[str] = []
    last_7 = 0
    last_14 = 0
    last_30 = 0

    for posting in postings:
        if posting.created is None:
            continue
        created = (
            posting.created.replace(tzinfo=UTC)
            if posting.created.tzinfo is None
            else posting.created.astimezone(UTC)
        )
        age_days = max(0.0, (reference_time - created).total_seconds() / 86400.0)
        ages.append(age_days)
        evidence_ids.append(posting.id)
        if age_days <= 7.0:
            last_7 += 1
        if age_days <= 14.0:
            last_14 += 1
        if age_days <= 30.0:
            last_30 += 1

    median_age = round(statistics.median(ages), 1) if ages else None
    buckets = {
        "last_7_days": last_7,
        "last_14_days": last_14,
        "last_30_days": last_30,
    }
    return median_age, buckets, evidence_ids


def aggregate_node(
    state: ScoutState,
    *,
    llm: Any,
    fallback_llm: Any | None = None,
    reference_time: datetime | None = None,
) -> dict[str, Any]:
    """Cluster top skills via one LLM call and compute deterministic `Stats`."""
    resolved = _ensure_resolved(state)
    raw_postings = state.get("raw_postings", {})
    relevant_id_list = state.get("relevant_ids", [])
    relevant_id_set = set(relevant_id_list)
    facts_list = _dedupe_facts(state.get("posting_facts", []), relevant_id_set)

    # Description-level relevance in `extract_batch` refines title-level `filter_relevance`.
    if facts_list:
        confirmed_ids = {f.id for f in facts_list if f.relevant}
    else:
        confirmed_ids = relevant_id_set

    confirmed_postings = [
        raw_postings[pid]
        for pid in relevant_id_list
        if pid in raw_postings and pid in confirmed_ids
    ]
    confirmed_facts = [f for f in facts_list if f.id in confirmed_ids]

    candidate_skills = top_normalized_skills(
        confirmed_facts,
        limit=SKILL_CLUSTER_CANDIDATE_LIMIT,
    )
    canonical_map: dict[str, str] = {}
    if candidate_skills:
        cluster_out = invoke_structured(
            llm,
            SkillClusterMap,
            build_cluster_skills_messages(candidate_skills),
            fallback_model=fallback_llm,
        )
        candidate_set = set(candidate_skills)
        for entry in cluster_out.clusters:
            raw_norm = normalize_skill(entry.raw)
            canon_norm = normalize_skill(entry.canonical)
            if raw_norm in candidate_set and canon_norm:
                canonical_map[raw_norm] = canon_norm

    skill_summary = aggregate_skills(confirmed_facts, llm_clusters=canonical_map, top_n=20)
    salary_summary = compute_salary_stats(
        confirmed_postings,
        country=resolved.country,
        currency=resolved.currency,
    )

    relevant_count = len(confirmed_postings)
    distinct_employers, top_employers, top_5_share = _compute_employer_metrics(
        confirmed_postings
    )
    ref_time = reference_time or datetime.now(UTC)
    median_age, recency_counts, recency_evidence = _compute_recency_metrics(
        confirmed_postings,
        ref_time,
    )

    demand_conf = score_demand_confidence(relevant_count)
    salary_conf = score_salary_confidence(
        salary_summary.disclosed_count,
        salary_summary.predicted_only_count,
        salary_summary.iqr_over_median,
    )
    skills_conf = score_skills_confidence(skill_summary.relevant_analysed_count)

    analysed_relevant = len(confirmed_facts)
    senior_count = sum(1 for f in confirmed_facts if f.seniority in {"senior", "lead"})
    remote_count = sum(1 for f in confirmed_facts if f.remote_flag == "remote")
    senior_share = round(senior_count / analysed_relevant, 4) if analysed_relevant else 0.0
    remote_share = round(remote_count / analysed_relevant, 4) if analysed_relevant else 0.0

    top_skill_evidence: list[str] = []
    seen_skill_ev: set[str] = set()
    for skill_item in skill_summary.top_skills[:5]:
        for pid in skill_summary.skill_evidence.get(skill_item.name, []):
            if pid not in seen_skill_ev:
                seen_skill_ev.add(pid)
                top_skill_evidence.append(pid)

    metric_n = {
        "demand_volume": relevant_count,
        "employer_concentration": relevant_count,
        "recency": len(recency_evidence),
        "compensation": salary_summary.disclosed_count,
        "top_skills": skill_summary.relevant_analysed_count,
        "seniority_mix": analysed_relevant,
        "remote_mix": analysed_relevant,
    }
    metric_confidence = {
        "demand_volume": demand_conf,
        "employer_concentration": demand_conf,
        "recency": score_demand_confidence(len(recency_evidence)),
        "compensation": salary_conf,
        "top_skills": skills_conf,
        "seniority_mix": skills_conf,
        "remote_mix": skills_conf,
    }
    metric_evidence = {
        "demand_volume": [p.id for p in confirmed_postings[:15]],
        "employer_concentration": [p.id for p in confirmed_postings if p.company][:15],
        "recency": recency_evidence[:15],
        "compensation": salary_summary.evidence_ids[:15],
        "top_skills": top_skill_evidence[:15],
        "seniority_mix": [f.id for f in confirmed_facts][:15],
        "remote_mix": [f.id for f in confirmed_facts][:15],
    }

    stats = Stats(
        total_fetched=len(raw_postings),
        relevant_count=relevant_count,
        analysed_count=len(facts_list),
        distinct_employers=distinct_employers,
        top_employers=top_employers,
        top_5_employer_share=top_5_share,
        median_posting_age_days=median_age,
        recency_counts=recency_counts,
        demand_confidence=demand_conf,
        currency=salary_summary.currency,
        disclosed_count=salary_summary.disclosed_count,
        predicted_only_count=salary_summary.predicted_only_count,
        excluded_non_annual_count=salary_summary.excluded_non_annual_count,
        disclosure_share=salary_summary.disclosure_share,
        salary_p25=salary_summary.p25,
        salary_median=salary_summary.median,
        salary_p75=salary_summary.p75,
        salary_iqr_over_median=salary_summary.iqr_over_median,
        salary_confidence=salary_conf,
        top_skills=skill_summary.top_skills,
        skills_confidence=skills_conf,
        senior_share=senior_share,
        remote_share=remote_share,
        metric_n=metric_n,
        metric_confidence=metric_confidence,
        metric_evidence=metric_evidence,
    )

    new_assumptions: list[str] = []
    if salary_summary.excluded_non_annual_count > 0:
        new_assumptions.append(
            f"Excluded {salary_summary.excluded_non_annual_count} non-annual or extreme "
            "outlier salary posting(s) from compensation percentiles."
        )

    return {
        "canonical_skills_map": canonical_map,
        "stats": stats,
        "assumptions": new_assumptions,
        "trace": [
            f"node:aggregate:relevant={relevant_count}:disclosed={salary_summary.disclosed_count}"
        ],
    }
