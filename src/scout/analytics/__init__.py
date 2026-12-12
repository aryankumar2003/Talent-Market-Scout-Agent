"""Deterministic analytics modules for job posting datasets.

Purpose: Computes deduplication, salary statistics, skill counts, and confidence tags.
Inputs: Lists/maps of Posting and PostingFacts domain models.
Outputs: Deterministic numeric metrics without LLM involvement.
Why it exists: Ensures every number in the brief is computed reproducibly in Python.
"""
