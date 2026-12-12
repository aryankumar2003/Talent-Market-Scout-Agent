# Run Trace: Data Analyst — Bangalore

- **Thread ID:** `773b47a5-1078-4418-ad5e-aec6d05e5511`
- **Final Status:** `ok`

## Nodes Visited & Routes Taken
1. `node:intake`
2. `node:assess_request:clear=True:round=0`
3. `route:route_clarity -> clear`
4. `node:plan_search:variants=4:days=30`
5. `node:fetch:retry=0:tool_calls=4`
6. `node:collect_dedupe:incoming=166:errors=0`
7. `node:filter_relevance:total=154:relevant=79`
8. `route:route_enough -> enough (relevant=79, retries=0)`
9. `node:dispatch:relevant=79:batches=2`
10. `route:fan_out_batches -> extract_batch (79 postings)`
11. `node:extract_batch:0:size=40:requeued=0`
12. `node:extract_batch:1:size=39:requeued=0`
13. `node:aggregate:relevant=79:disclosed=8`
14. `node:write_brief:status=ok:insights=7`
15. `node:verify_brief:retry_requested:issues=1`
16. `route:route_brief_valid -> rewrite`
17. `node:write_brief:status=ok:insights=7`
18. `node:verify_brief:passed`
19. `route:route_brief_valid -> render`
20. `node:render`

## Retries
- **Clarification rounds:** 0
- **Search broaden retries:** 0
- **Brief verification retries:** 1

## Assumptions
- Adzuna captures job-posting demand only; candidate supply was not measured.

## Errors
- None
