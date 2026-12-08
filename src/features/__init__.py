"""Feature-centric pipeline for triton-report.

Replaces the per-commit pipeline in ``src/data`` with a feature-first view of an
upstream repository: ingest its commits, write one card per pull request, propose
a feature list from the cards, classify every PR against it, review the result,
write it to disk, and (for triton) say for each feature what it did and what it
means for Ascend.  See ``docs/design/02c-cards-and-features.md``.
"""
