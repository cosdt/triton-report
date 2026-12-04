"""Command-line entry point: ``python -m src.features.cli <command>``."""
from __future__ import annotations

import argparse
import json
import sys

from . import ingest
from .config import get_project


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=1))


def cmd_releases(args) -> None:
    cfg = get_project(args.project)
    rels = ingest.sync_releases(cfg, fetch=not args.offline)
    for r in rels[: args.limit]:
        print(f"{r['tag']:<14} {r['published_at']:<10} anchor={str(r['anchor_sha'])[:10]:<10} "
              f"{r['anchor_date'] or '-':<10} {r['anchor_method']:<18} patch={r['is_patch']}")


def cmd_ingest(args) -> None:
    cfg = get_project(args.project)
    from_sha, to_sha, label = ingest.resolve_range(cfg, args.range)
    print(f"[ingest] {cfg.name} {label}: {from_sha[:10]}..{to_sha[:10]}", flush=True)
    stats = ingest.ingest_range(cfg, from_sha, to_sha, label,
                                fetch_pr_meta=not args.no_pr_meta, force=args.force)
    _print(stats)


def cmd_index(args) -> None:
    cfg = get_project(args.project)
    ingest.refresh_date_index(cfg)
    print("date index refreshed")


def cmd_phase1(args) -> None:
    from . import analysis
    from . import llm
    cfg = get_project(args.project)
    stats = analysis.run_phase1(cfg, force=args.force, limit=args.limit)
    _print(stats)
    print(f"[llm usage] {llm.TOTAL.summary()}")


def _range_records(cfg, label_range: str):
    """Commit records (oldest first) that belong to a range, by git position."""
    from . import gitutil
    from .store import read_commit_records
    from_sha, to_sha, label = ingest.resolve_range(cfg, label_range)
    shas = gitutil.run_git(cfg.clone, "rev-list", "--first-parent", "--reverse",
                           f"{from_sha}..{to_sha}").split()
    records = read_commit_records(cfg.commits_dir)
    missing = [s for s in shas if s not in records]
    if missing:
        raise SystemExit(f"{len(missing)} commits of {label} not ingested yet; run `ingest` first")
    return label, from_sha, to_sha, [records[s] for s in shas]


def cmd_cluster(args) -> None:
    from . import clustering, gitutil, llm, semantic
    cfg = get_project(args.project)
    label, from_sha, to_sha, records = _range_records(cfg, args.range)
    params = clustering.Params(**_parse_params(args.param))
    print(f"[cluster] {cfg.name} {label}: {len(records)} commits", flush=True)
    try:
        result = semantic.cluster_records(cfg, label, records, params,
                                          selfcheck_rounds=0 if args.no_selfcheck else 2,
                                          groupings=args.groupings)
        stats = {k: v for k, v in result.stats.items()}
        _print(stats)
        out = semantic.materialize(cfg, label, from_sha, to_sha, result, records, frozen=args.frozen)
    except Exception:
        _dump_raw(cfg, label)     # keep every raw model answer for debugging / the review
        raise
    _dump_raw(cfg, label)
    _print(out)
    for f in result.features:
        print(f"  {f.kind:<16} {len(f.shas):>3} commits  conf={f.confidence:.2f}  {f.name}")
    print(f"[llm usage] {llm.TOTAL.summary()}")


def cmd_reparse_titles(args) -> None:
    """Re-derive title fields of existing commit records (no network)."""
    from .store import read_commit_records, write_json
    from .titles import infer_area_from_paths, parse_title
    cfg = get_project(args.project)
    n = 0
    for rec in read_commit_records(cfg.commits_dir).values():
        p = parse_title(cfg.name, rec["title"])
        paths = [f["path"] for f in rec.get("files", [])]
        rec.update({"desc": p["desc"], "area": p["area"] or infer_area_from_paths(paths),
                    "areas": p["areas"], "type": p["type"], "pr": p["pr"], "backport_pr": p["backport_pr"]})
        write_json(cfg.commits_dir / f"{rec['sha']}.json", rec)
        n += 1
    print(f"reparsed {n} commit titles")


def cmd_ascend_context(args) -> None:
    from . import ascend_context
    m = ascend_context.ensure_map()
    cat = ascend_context.build_patch_catalog()
    print(f"map.json version {m.get('version')} at {ascend_context.ASCEND_DATA_DIR / 'map.json'}")
    print(f"patch_catalog.json: {len(cat.get('patch_files', []))} patch files")


def cmd_analyze(args) -> None:
    from . import feature_analysis, llm
    cfg = get_project(args.project)
    stats = feature_analysis.run_feature_analysis(cfg, args.range, force=args.force)
    _print(stats)
    print(f"[llm usage] {llm.TOTAL.summary()}")


def cmd_publish(args) -> None:
    from . import publish
    cfg = get_project(args.project)
    out = publish.publish_range(cfg, args.range)
    _print(out)


def cmd_replay(args) -> None:
    """Replay an open range day by day (incremental mode validation)."""
    from . import incremental, llm
    cfg = get_project(args.project)
    label, from_sha, to_sha, records = _range_records(cfg, args.range)
    print(f"[replay] {cfg.name} {label}: {len(records)} commits, "
          f"{len({r['date'] for r in records})} days", flush=True)
    stats = incremental.replay(cfg, label, from_sha, to_sha, records,
                               consolidate=not args.no_consolidate)
    _print({k: v for k, v in stats.items() if k != "per_day"})
    print(f"[llm usage] {llm.TOTAL.summary()}")


def cmd_summarize(args) -> None:
    from . import llm, summary
    cfg = get_project(args.project)
    stats = summary.run_summaries(cfg, args.range, force=args.force)
    _print(stats)
    print(f"[llm usage] {llm.TOTAL.summary()}")


def cmd_report(args) -> None:
    from . import report
    cfg = get_project(args.project)
    print(report.build_report(cfg, args.range, full=args.full))


def _dump_raw(cfg, label: str) -> None:
    """Write the raw model answers of the last clustering call to features/_debug/
    (answers that could not be parsed are kept as *_failed_NN.txt)."""
    from . import llm, semantic
    dbg = cfg.features_dir / "_debug"
    dbg.mkdir(parents=True, exist_ok=True)
    for pattern in (f"{label}_group_attempt*.txt", f"{label}_failed_*.txt"):
        for old in dbg.glob(pattern):
            old.unlink()
    for i, raw in enumerate(semantic.LAST_RAW, 1):
        (dbg / f"{label}_group_attempt{i:02d}.txt").write_text(raw, encoding="utf-8")
    for i, raw in enumerate(llm.LAST_FAILED, 1):
        (dbg / f"{label}_failed_{i:02d}.txt").write_text(raw, encoding="utf-8")


def cmd_rematerialize(args) -> None:
    """Rebuild a range's metadata (index, ledger, catalog) from the files on disk.  No LLM."""
    from . import semantic
    cfg = get_project(args.project)
    _print(semantic.rematerialize(cfg, args.range))


def cmd_metrics(args) -> None:
    """E4/E5/E6 metrics of reviews/PROTOCOL.md §6, computed from committed data."""
    import json
    from pathlib import Path
    from . import metrics
    from .store import read_commit_records, read_json, write_json
    cfg = get_project(args.project)
    out = metrics.range_metrics(cfg, args.range)
    assign = metrics.range_assignments(cfg, args.range)
    if args.compare:
        snap = read_json(Path(args.compare), {}) or {}
        out["compare_with"] = str(args.compare)
        recs = {sha: rec for sha, rec in read_commit_records(cfg.commits_dir).items()
                if rec.get("first_seen_range") == args.range}
        out["stability"] = metrics.compare_assignments(snap.get("assignments", {}), assign,
                                                       metrics.strong_pairs(recs))
    if args.snapshot:
        write_json(Path(args.snapshot), {"range": args.range, "project": cfg.name,
                                         "features": out["features"], "assignments": assign})
    print(json.dumps(out, ensure_ascii=False, indent=2))


def _parse_params(items: list[str]) -> dict:
    out: dict = {}
    for it in items or []:
        k, _, v = it.partition("=")
        try:
            out[k] = float(v) if "." in v else int(v)
        except ValueError:
            out[k] = v
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="src.features", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("releases", help="refresh releases.json with main-line anchors")
    p.add_argument("--project", default="triton")
    p.add_argument("--limit", type=int, default=15)
    p.add_argument("--offline", action="store_true", help="do not call GitHub")
    p.set_defaults(func=cmd_releases)

    p = sub.add_parser("ingest", help="ingest commits in a range (A..B, A..HEAD, open)")
    p.add_argument("--project", default="triton")
    p.add_argument("--range", required=True)
    p.add_argument("--force", action="store_true", help="rebuild existing commit records")
    p.add_argument("--no-pr-meta", action="store_true", help="skip GitHub PR metadata")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("index", help="rebuild commits-by-date index")
    p.add_argument("--project", default="triton")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("phase1", help="annotate commits (intent, category, interfaces)")
    p.add_argument("--project", default="triton")
    p.add_argument("--force", action="store_true", help="re-analyse commits that already have phase1")
    p.add_argument("--limit", type=int, default=None, help="analyse at most N commits (smoke test)")
    p.set_defaults(func=cmd_phase1)

    p = sub.add_parser("cluster", help="pre-cluster + LLM semantic clustering for a range")
    p.add_argument("--project", default="triton")
    p.add_argument("--range", required=True)
    p.add_argument("--frozen", action="store_true", help="mark the range as frozen (closed)")
    p.add_argument("--no-selfcheck", action="store_true")
    p.add_argument("--param", action="append", default=[], help="k_files=2 threshold=0.6 ...")
    p.add_argument("--groupings", type=int, default=3,
                   help="independent grouping runs behind the consensus (3 = Step B majority; 1 = single grouping)")
    p.set_defaults(func=cmd_cluster)

    p = sub.add_parser("ascend-context", help="write ascend map.json and patch_catalog.json")
    p.set_defaults(func=cmd_ascend_context)

    p = sub.add_parser("analyze", help="impact + adaptation plan per feature (triton)")
    p.add_argument("--project", default="triton")
    p.add_argument("--range", required=True, help="range label, e.g. v3.8.0..v3.9.0")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("reparse-titles", help="re-derive title fields of existing records")
    p.add_argument("--project", default="triton")
    p.set_defaults(func=cmd_reparse_titles)

    p = sub.add_parser("publish", help="build dashboard view for a range")
    p.add_argument("--project", default="triton")
    p.add_argument("--range", required=True, help="range label, e.g. v3.8.0..v3.9.0")
    p.set_defaults(func=cmd_publish)

    p = sub.add_parser("replay", help="replay an open range day by day (incremental mode)")
    p.add_argument("--project", default="triton")
    p.add_argument("--range", required=True, help="e.g. v3.9.0..HEAD")
    p.add_argument("--no-consolidate", action="store_true")
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("summarize", help="write a paragraph summary per feature (triton-ascend)")
    p.add_argument("--project", default="triton-ascend")
    p.add_argument("--range", required=True)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_summarize)

    p = sub.add_parser("report", help="markdown evaluation report for a range")
    p.add_argument("--project", default="triton")
    p.add_argument("--range", required=True)
    p.add_argument("--full", action="store_true", help="list all commits per feature")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("rematerialize", help="rebuild a range's index / ledger / catalog from disk (no LLM)")
    p.add_argument("--project", default="triton")
    p.add_argument("--range", required=True)
    p.set_defaults(func=cmd_rematerialize)

    p = sub.add_parser("metrics", help="ledger / automatic / stability metrics (PROTOCOL §6)")
    p.add_argument("--project", default="triton")
    p.add_argument("--range", required=True)
    p.add_argument("--snapshot", default=None, help="save sha -> feature_id of this run to a file")
    p.add_argument("--compare", default=None, help="compare with a saved snapshot (E6 stability)")
    p.set_defaults(func=cmd_metrics)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
