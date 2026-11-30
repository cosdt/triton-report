"""Feature-centric pipeline for triton-report.

Replaces the per-commit pipeline in ``src/data`` with a feature-first view:
ingest upstream commits, annotate them (Phase-1), cluster them into
theme-level features, and (for triton) analyse Ascend impact and write an
adaptation plan.  See ``docs/design/`` for the design.
"""
