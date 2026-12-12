"""Domain schemas for the Talent Market Scout Agent.

Purpose: Defines Pydantic v2 models for intake, planning, job postings, per-posting
extractions, deterministic analytics stats, and the final market brief.
Inputs: Raw user inputs, structured LLM outputs, and deterministic analytics outputs.
Outputs: Validated, JSON-serializable domain objects shared across graph nodes.
Why it exists: Enforces strict typing and schema validation between LLM steps and
pure-Python analytics.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from pydantic import BaseModel, Field, field_validator, model_validator

ConfidenceTag = Literal["High", "Medium", "Low"]
RemoteOption = Literal["remote", "hybrid", "onsite", "any"]

# Adzuna responses omit a currency field; currency is implied by the country endpoint.
COUNTRY_TO_CURRENCY: dict[str, str] = {
    "at": "EUR",
    "au": "AUD",
    "be": "EUR",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "gb": "GBP",
    "in": "INR",
    "it": "EUR",
    "mx": "MXN",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "us": "USD",
    "za": "ZAR",
}


class HiringRequest(BaseModel):
    """Initial hiring request captured from the CLI user."""

    role: str = Field(..., min_length=1, description="Target job role or title.")
    location: str = Field(..., min_length=1, description="Target city, region, or country.")
    seniority: str | None = Field(
        default=None, description="Optional seniority level (e.g., junior, mid, senior)."
    )
    remote_preference: RemoteOption | None = Field(
        default=None, description="Optional work-arrangement preference."
    )
    currency: str | None = Field(
        default=None, description="Optional requested output currency code."
    )


class ClarificationQA(BaseModel):
    """Single clarifying question asked to the user and its recorded answer."""

    question: str = Field(..., min_length=1)
    answer: str


class ResolvedRequest(BaseModel):
    """Disambiguated request normalized for search planning."""

    role_family: str = Field(..., min_length=1)
    title_variants: list[str] = Field(default_factory=list)
    country: str = Field(..., min_length=2, max_length=2, description="Adzuna country code.")
    where: str = Field(..., min_length=1, description="Location query passed to Adzuna.")
    currency: str = Field(..., min_length=3, max_length=3, description="Local currency code.")
    requested_currency: str | None = None
    seniority: str | None = None
    remote_preference: RemoteOption | None = None


class IntakeAssessment(BaseModel):
    """Structured LLM assessment determining whether a request needs clarification."""

    is_clear: bool
    ambiguities: list[str] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list, max_length=3)
    resolved: ResolvedRequest | None = None


class MergedRequestUpdate(BaseModel):
    """Structured LLM output folding user clarification answers into HiringRequest."""

    updated_request: HiringRequest
    assumptions: list[str] = Field(default_factory=list)


class SearchPlan(BaseModel):
    """Search parameters generated before invoking the job-fetching loop."""

    title_variants: list[str] = Field(..., min_length=1)
    country: str = Field(..., min_length=2, max_length=2)
    where: str = Field(..., min_length=1)
    max_days_old: int = Field(default=30, ge=1)
    target_postings: int = Field(default=60, ge=1)
    seniority: str | None = None


class SearchPlanDraft(BaseModel):
    """Structured LLM proposal for search title variants and recency window."""

    title_variants: list[str] = Field(..., min_length=1, max_length=5)
    max_days_old: int = Field(default=30, ge=1, le=90)
    target_postings: int = Field(default=60, ge=30, le=300)


class RelevanceBatchOutput(BaseModel):
    """Structured fast-LLM output listing posting IDs that match the target role."""

    relevant_ids: list[str] = Field(default_factory=list)


class BroadenTitlesProposal(BaseModel):
    """Structured LLM proposal adding broader title synonyms on broaden retry 1."""

    extra_title_variants: list[str] = Field(..., min_length=1, max_length=5)


class BroadenLocationProposal(BaseModel):
    """Structured LLM proposal widening `where` (city -> region -> country) on retry 2."""

    wider_where: str = Field(..., min_length=1)
    rationale: str = Field(default="")


def _strip_utm_source(url: str | None) -> str | None:
    """Remove Adzuna's utm_source query param (which echoes app_id) before storing URLs."""
    if not url:
        return None
    parsed = urlparse(url)
    filtered_query = [
        (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if k != "utm_source"
    ]
    return urlunparse(parsed._replace(query=urlencode(filtered_query)))


class AdzunaCompanyRaw(BaseModel):
    """Nested company object returned inside an Adzuna job result."""

    display_name: str | None = None


class AdzunaLocationRaw(BaseModel):
    """Nested location object returned inside an Adzuna job result."""

    display_name: str | None = None
    area: list[str] = Field(default_factory=list)


class AdzunaCategoryRaw(BaseModel):
    """Nested category object returned inside an Adzuna job result."""

    tag: str | None = None
    label: str | None = None


class AdzunaJobRaw(BaseModel):
    """Raw Adzuna job item derived from the live API fixture (`adzuna_real_sample.json`)."""

    # Observed live response mixes string IDs ("5955041425") and integer IDs (1712428599).
    id: str | int
    title: str
    description: str = ""
    created: datetime | None = None
    company: AdzunaCompanyRaw | None = None
    location: AdzunaLocationRaw | None = None
    category: AdzunaCategoryRaw | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    # Observed live response encodes salary_is_predicted as "0" or "1" strings.
    salary_is_predicted: bool | str | int = False
    redirect_url: str | None = None
    contract_type: str | None = None
    contract_time: str | None = None
    latitude: float | None = None
    longitude: float | None = None


class AdzunaSearchResponseRaw(BaseModel):
    """Raw Adzuna `/v1/api/jobs/{country}/search/{page}` payload."""

    count: int = 0
    results: list[AdzunaJobRaw] = Field(default_factory=list)


class Posting(BaseModel):
    """Normalized job posting model derived from the Adzuna search response schema."""

    id: str = Field(..., min_length=1)
    title: str
    company: str | None = None
    location: str | None = None
    location_area: list[str] = Field(default_factory=list)
    category_tag: str | None = None
    category_label: str | None = None
    description: str = ""
    created: datetime | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    currency: str | None = None
    redirect_url: str | None = None
    contract_type: str | None = None
    contract_time: str | None = None
    latitude: float | None = None
    longitude: float | None = None

    @field_validator("id", mode="before")
    @classmethod
    def _coerce_id(cls, value: Any) -> str:
        return str(value).strip()

    @field_validator("salary_is_predicted", mode="before")
    @classmethod
    def _coerce_predicted_flag(cls, value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"1", "true", "yes"}:
                return True
            if normalized in {"0", "false", "no", ""}:
                return False
        raise ValueError(f"Invalid salary_is_predicted value: {value!r}")

    @classmethod
    def from_adzuna(
        cls,
        raw: AdzunaJobRaw | dict[str, Any],
        *,
        country: str | None = None,
        currency: str | None = None,
    ) -> Posting:
        """Convert a raw Adzuna job result into a normalized `Posting`."""
        item = raw if isinstance(raw, AdzunaJobRaw) else AdzunaJobRaw.model_validate(raw)
        resolved_currency = currency or (
            COUNTRY_TO_CURRENCY.get(country.lower()) if country else None
        )
        return cls(
            id=str(item.id),
            title=item.title,
            company=item.company.display_name if item.company else None,
            location=item.location.display_name if item.location else None,
            location_area=list(item.location.area) if item.location else [],
            category_tag=item.category.tag if item.category else None,
            category_label=item.category.label if item.category else None,
            description=item.description,
            created=item.created,
            salary_min=item.salary_min,
            salary_max=item.salary_max,
            salary_is_predicted=item.salary_is_predicted,
            currency=resolved_currency,
            redirect_url=_strip_utm_source(item.redirect_url),
            contract_type=item.contract_type,
            contract_time=item.contract_time,
            latitude=item.latitude,
            longitude=item.longitude,
        )


class PostingFacts(BaseModel):
    """Per-posting structured facts extracted by the fast LLM batch worker."""

    id: str = Field(..., min_length=1)
    relevant: bool
    raw_skills: list[str] = Field(default_factory=list)
    seniority: Literal["junior", "mid", "senior", "lead", "unspecified"] = "unspecified"
    remote_flag: Literal["remote", "hybrid", "onsite", "unspecified"] = "unspecified"


class BatchExtractionOutput(BaseModel):
    """Structured output returned by `extract_batch` for one batch of postings."""

    items: list[PostingFacts] = Field(default_factory=list)


class SkillClusterEntry(BaseModel):
    """Mapping from one normalized skill term to its canonical cluster label."""

    raw: str = Field(..., min_length=1)
    canonical: str = Field(..., min_length=1)


class SkillClusterMap(BaseModel):
    """Structured LLM output unifying spelling and phrasing variants across raw skills."""

    clusters: list[SkillClusterEntry] = Field(default_factory=list)


class EmployerCount(BaseModel):
    """Posting volume attributed to a single employer."""

    name: str
    count: int = Field(..., ge=1)


class SkillCount(BaseModel):
    """Normalized skill frequency across relevant analysed postings."""

    name: str
    count: int = Field(..., ge=1)
    share: float = Field(..., ge=0.0, le=1.0)


class Stats(BaseModel):
    """Deterministic facts sheet computed by Python analytics before brief writing."""

    total_fetched: int = Field(default=0, ge=0)
    relevant_count: int = Field(default=0, ge=0)
    analysed_count: int = Field(default=0, ge=0)
    distinct_employers: int = Field(default=0, ge=0)
    top_employers: list[EmployerCount] = Field(default_factory=list)
    top_5_employer_share: float = Field(default=0.0, ge=0.0, le=1.0)
    median_posting_age_days: float | None = None
    recency_counts: dict[str, int] = Field(default_factory=dict)
    demand_confidence: ConfidenceTag = "Low"

    currency: str
    period: Literal["annual"] = "annual"
    disclosed_count: int = Field(default=0, ge=0)
    predicted_only_count: int = Field(default=0, ge=0)
    excluded_non_annual_count: int = Field(default=0, ge=0)
    disclosure_share: float = Field(default=0.0, ge=0.0, le=1.0)
    salary_p25: float | None = None
    salary_median: float | None = None
    salary_p75: float | None = None
    salary_iqr_over_median: float | None = None
    salary_confidence: ConfidenceTag = "Low"

    top_skills: list[SkillCount] = Field(default_factory=list)
    skills_confidence: ConfidenceTag = "Low"

    senior_share: float = Field(default=0.0, ge=0.0, le=1.0)
    remote_share: float = Field(default=0.0, ge=0.0, le=1.0)

    metric_n: dict[str, int] = Field(default_factory=dict)
    metric_confidence: dict[str, ConfidenceTag] = Field(default_factory=dict)
    metric_evidence: dict[str, list[str]] = Field(default_factory=dict)


class Insight(BaseModel):
    """Single evidence-backed market insight grounded in computed metrics and posting IDs."""

    metric_key: str = Field(..., min_length=1)
    claim: str = Field(..., min_length=1)
    confidence: ConfidenceTag
    n_postings: int = Field(..., ge=0)
    evidence_ids: list[str] = Field(default_factory=list)


class Recommendation(BaseModel):
    """Actionable hiring recommendations derived from posting evidence."""

    suggested_job_title: str = Field(..., min_length=1)
    salary_band: str = Field(..., min_length=1)
    top_skills: list[str] = Field(default_factory=list)


class HiringOutlook(BaseModel):
    """Demand-side hiring outlook classification with a multi-signal rationale."""

    label: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str = Field(..., min_length=1)


class RunNotes(BaseModel):
    """Audit trail of clarifications, counts, broadenings, assumptions, and errors."""

    clarifications: list[ClarificationQA] = Field(default_factory=list)
    postings_fetched: int = Field(default=0, ge=0)
    postings_relevant: int = Field(default=0, ge=0)
    postings_analysed: int = Field(default=0, ge=0)
    broaden_retries: int = Field(default=0, ge=0)
    assumptions: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class BriefDraft(BaseModel):
    """Structured LLM output for brief narrative fields before deterministic RunNotes."""

    summary: str = Field(..., min_length=1)
    insights: list[Insight] = Field(default_factory=list)
    recommendations: Recommendation
    hiring_outlook: HiringOutlook


class Brief(BaseModel):
    """Final talent market brief rendered to JSON and Markdown."""

    status: Literal["ok", "insufficient_data"]
    role: str = Field(..., min_length=1)
    location: str = Field(..., min_length=1)
    summary: str = Field(..., min_length=1)
    insights: list[Insight] = Field(default_factory=list)
    recommendations: Recommendation | None = None
    hiring_outlook: HiringOutlook | None = None
    run_notes: RunNotes

    @model_validator(mode="after")
    def _validate_status_fields(self) -> Brief:
        # Enforce the contract that zero-posting runs omit outlook labels rather than inventing one.
        if self.status == "insufficient_data" and self.hiring_outlook is not None:
            raise ValueError("hiring_outlook must be None when status is 'insufficient_data'")
        if self.status == "ok":
            if self.hiring_outlook is None:
                raise ValueError("hiring_outlook is required when status is 'ok'")
            if self.recommendations is None:
                raise ValueError("recommendations is required when status is 'ok'")
        return self
