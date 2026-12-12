"""External job-board tool integrations for the Talent Market Scout Agent.

Purpose: Exposes the Adzuna job search client and LangChain tool wrappers.
Inputs: Structured search parameters (title query, location, page, recency).
Outputs: Normalized job posting artifacts and concise tool summaries.
Why it exists: Isolates external API transport, caching, and retry behavior.
"""
