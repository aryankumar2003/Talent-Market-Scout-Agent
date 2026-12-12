# Talent Market Scout Graph Topology

Generated directly from `build_graph().get_graph().draw_mermaid()`:

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	intake(intake)
	assess_request(assess_request)
	ask_user(ask_user)
	merge_answers(merge_answers)
	plan_search(plan_search)
	fetch(fetch)
	collect_dedupe(collect_dedupe)
	filter_relevance(filter_relevance)
	broaden(broaden)
	dispatch(dispatch)
	extract_batch(extract_batch)
	aggregate(aggregate)
	write_brief(write_brief)
	verify_brief(verify_brief)
	render(render)
	__end__([<p>__end__</p>]):::last
	__start__ --> intake;
	aggregate --> write_brief;
	ask_user --> merge_answers;
	assess_request -.-> ask_user;
	assess_request -. &nbsp;clear&nbsp; .-> plan_search;
	broaden --> fetch;
	collect_dedupe --> filter_relevance;
	dispatch -.-> aggregate;
	dispatch -.-> extract_batch;
	extract_batch --> aggregate;
	fetch --> collect_dedupe;
	filter_relevance -.-> broaden;
	filter_relevance -. &nbsp;enough&nbsp; .-> dispatch;
	intake --> assess_request;
	merge_answers --> assess_request;
	plan_search --> fetch;
	verify_brief -.-> render;
	verify_brief -. &nbsp;rewrite&nbsp; .-> write_brief;
	write_brief --> verify_brief;
	render --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## Key Nodes & Routers
- **Clarification Loop (`assess_request -> route_clarity -> ask_user -> merge_answers -> assess_request`)**: `ask_user` contains only LangGraph's `interrupt()` call; capped at 2 clarification rounds.
- **Bounded Search & Broaden Loop (`plan_search -> fetch -> collect_dedupe -> filter_relevance -> route_enough -> broaden -> fetch`)**: `fetch` binds `search_jobs` (`content_and_artifact`, max 8 calls/round, 6 pages/variant, 50/page); `broaden` retries up to 2 times (`retry 1`: title synonyms + drop seniority + wider date window; `retry 2`: wider location).
- **Parallel Analysis (`dispatch -> fan_out_batches [Send] -> extract_batch -> aggregate`)**: Uniform 40-posting `Send` batches with ID validation + missing-ID re-queue, followed by one skill-clustering call and deterministic Python `Stats`.
- **Brief Grounding Loop (`write_brief -> verify_brief -> route_brief_valid -> render`)**: Checks every brief number and insight attribution against computed `Stats`, retrying once before selective deterministic template repair.
