"""Command-line entry point: ``python -m src.features.cli <command>``.

The feature pipeline, in order (docs/design/02c-cards-and-features.md):

    ingest → phase1 → cards → catalog → assign → review → materialize → analyze

``catalog``, ``assign`` and ``review`` ask the model and write their result to ``--out``
for inspection; ``materialize`` writes the reviewed result into the range directory;
``analyze`` adds what each feature did and what it means for Ascend.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import ingest
from .config import get_project
from .ingest import resolve_range
from .store import now_iso, read_commit_records, write_json


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=1))


def _write_result(out: str, name: str, result: dict, text: str) -> None:
    """Write a stage's result (JSON and the markdown rendering) to ``--out``, or print it."""
    if not out:
        print(text)
        return
    path = Path(out)
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    (path / f"{name}.md").write_text(text, encoding="utf-8")
    print(f"written to {path}")


def _dump_raw(cfg, label: str, raw: list[str]) -> None:
    """Keep the raw model answers of the last calls in ``features/_debug/`` (answers that
    could not be parsed are kept as ``<label>_failed_NN.txt``)."""
    from . import llm
    dbg = cfg.features_dir / "_debug"
    dbg.mkdir(parents=True, exist_ok=True)
    for old in list(dbg.glob(f"{label}_attempt*.txt")) + list(dbg.glob(f"{label}_failed_*.txt")):
        old.unlink()
    for i, text in enumerate(raw, 1):
        (dbg / f"{label}_attempt{i:02d}.txt").write_text(text, encoding="utf-8")
    for i, text in enumerate(llm.LAST_FAILED, 1):
        (dbg / f"{label}_failed_{i:02d}.txt").write_text(text, encoding="utf-8")


def _usage() -> str:
    from . import llm
    return f"[llm usage] {llm.TOTAL.summary()}"


# --------------------------------------------------------------------------- taking the commits in

def cmd_releases(args) -> None:
    cfg = get_project(args.project)
    rels = ingest.sync_releases(cfg, fetch=not args.offline)
    for r in rels[: args.limit]:
        print(f"{r['tag']:<14} {r['published_at']:<10} anchor={str(r['anchor_sha'])[:10]:<10} "
              f"{r['anchor_date'] or '-':<10} {r['anchor_method']:<18} patch={r['is_patch']}")


def cmd_ingest(args) -> None:
    cfg = get_project(args.project)
    from_sha, to_sha, label = resolve_range(cfg, args.range)
    print(f"[ingest] {cfg.name} {label}: {from_sha[:10]}..{to_sha[:10]}", flush=True)
    _print(ingest.ingest_range(cfg, from_sha, to_sha, label,
                               fetch_pr_meta=not args.no_pr_meta, force=args.force))


def cmd_index(args) -> None:
    ingest.refresh_date_index(get_project(args.project))
    print("date index refreshed")


def cmd_refetch_pr_meta(args) -> None:
    """Re-fetch PR metadata (full description, closing issues) of stored records from GitHub."""
    _print(ingest.refresh_pr_meta(get_project(args.project), force=args.force))


def cmd_reparse_titles(args) -> None:
    """Re-derive title fields of existing commit records (no network)."""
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


# --------------------------------------------------------------------------- labels and context

def cmd_phase1(args) -> None:
    from . import analysis
    cfg = get_project(args.project)
    _print(analysis.run_phase1(cfg, force=args.force, limit=args.limit))
    print(_usage())


def cmd_ascend_context(args) -> None:
    """Follow the latest triton-ascend main: snapshot it, rebuild the patch catalog, verify the
    hand-written facts against it and write context.json."""
    from . import ascend_context
    if args.offline:
        os.environ["FR_ASCEND_OFFLINE"] = "1"
    meta = ascend_context.snapshot()
    map_ = ascend_context.ensure_map()
    cat = ascend_context.build_patch_catalog()
    failures = ascend_context.check_facts(map_)
    write_json(ascend_context.ASCEND_DATA_DIR / "context.json",
               meta | {"map_version": map_.get("version"), "checks": len(map_.get("checks", [])), "failures": failures,
                       "patch_files": {pf["name"]: len(pf["target_files"]) for pf in cat["patch_files"]},
                       "checked_at": now_iso()})
    print(f"triton-ascend main {meta['commit'][:12]} ({meta['commit_date']}), based on upstream {meta['baseline']}, "
          f"snapshot at {ascend_context.root()}")
    print(f"map.json version {map_.get('version')}; patch files: " + ", ".join(f"{pf['name']} ({len(pf['target_files'])} files)" for pf in cat["patch_files"]))
    print(f"facts checked: {len(map_.get('checks', []))}, failing: {len(failures)}")
    for f in failures:
        print("  " + f)
    if failures:
        sys.exit(1)


# --------------------------------------------------------------------------- the feature pipeline

def cmd_cards(args) -> None:
    """Stage 1: one structured card per pull request (LLM)."""
    from . import cards
    cfg = get_project(args.project)
    _print(cards.run_cards(cfg, force=args.force, limit=args.limit, workers=args.workers))
    print(_usage())
    _dump_raw(cfg, "cards", cards.LAST_RAW)


def cmd_catalog(args) -> None:
    """Stage 2: the feature list of a range, proposed from the cards and merged."""
    from . import catalog
    cfg = get_project(args.project)
    label = resolve_range(cfg, args.range)[2]
    result = catalog.run_catalog(cfg, label, proposals=args.proposals, workers=args.workers)
    print(_usage())
    _dump_raw(cfg, f"{label}_catalog", catalog.LAST_RAW)
    if result["error"]:
        print(f"merge failed, the proposals are kept: {result['error']}")
    _write_result(args.out, "feature_list", result, catalog.to_markdown(result, catalog.range_cards(cfg, label)))
    if result["error"]:
        sys.exit(1)


def cmd_assign(args) -> None:
    """Stage 3: every PR of a range classified against a stored feature list."""
    from . import assignment as asg, catalog
    cfg = get_project(args.project)
    label = resolve_range(cfg, args.range)[2]
    result = asg.run_assignment(cfg, label, asg.load_catalog(args.catalog), votes=args.votes, workers=args.workers)
    print(_usage())
    _dump_raw(cfg, f"{label}_assign", asg.LAST_RAW)
    _print({k: v for k, v in result["stats"].items() if k != "feature_prs"})
    _write_result(args.out, "assignment", result, asg.to_markdown(result, catalog.range_cards(cfg, label)))


def cmd_review(args) -> None:
    """Stage 4: review every feature and the unassigned PRs of a range."""
    from . import assignment as asg, catalog, review
    cfg = get_project(args.project)
    label = resolve_range(cfg, args.range)[2]
    result = review.run_review(cfg, label, asg.load_catalog(args.catalog), json.loads(Path(args.assignment).read_text(encoding="utf-8")),
                               catalog.range_cards(cfg, label), workers=args.workers, miss_votes=args.miss_votes)
    print(_usage())
    _dump_raw(cfg, f"{label}_review", review.LAST_RAW)
    _print(result["stats"])
    _write_result(args.out, "review", result, review.to_markdown(result, catalog.range_cards(cfg, label)))


def cmd_union(args) -> None:
    """Combine already-materialised ranges by union + one cross-boundary merge pass."""
    from . import union
    cfg = get_project(args.project)
    label = resolve_range(cfg, args.range)[2]
    from_ranges = [resolve_range(cfg, r)[2] for r in args.from_ranges]
    result = union.run_union(cfg, label, from_ranges, votes=args.votes, workers=args.workers)
    print(_usage())
    _dump_raw(cfg, f"{label}_union", union.LAST_RAW)
    _print(result["stats"])
    _write_result(args.out, "review", result, union.to_markdown(result))


def cmd_materialize(args) -> None:
    """Stage 5a: write the reviewed features of a range to disk (no LLM)."""
    from . import materialize
    cfg = get_project(args.project)
    _print(materialize.materialize(cfg, resolve_range(cfg, args.range)[2], materialize.load_reviewed(args.review)))


def cmd_analyze(args) -> None:
    """Stage 5b: what each feature did, in which steps, and what it means for Ascend (LLM)."""
    from . import insight
    cfg = get_project(args.project)
    try:
        _print(insight.run_analysis(cfg, resolve_range(cfg, args.range)[2], workers=args.workers, force=args.force))
    finally:
        print(_usage())


def cmd_export(args) -> None:
    """Export one analysed range to an Excel workbook (``export.xlsx``; no LLM)."""
    from . import export_xlsx
    cfg = get_project(args.project)
    _print(export_xlsx.export_range(cfg, resolve_range(cfg, args.range)[2], out_path=args.out))


def cmd_mark_stale(args) -> None:
    """Mark (or clear) a range as stale in index.json and _ranges.json (no LLM)."""
    from . import materialize
    cfg = get_project(args.project)
    note = None if args.clear else args.note
    _print(materialize.mark_stale(cfg, resolve_range(cfg, args.range)[2], note))


# --------------------------------------------------------------------------- the parser

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="src.features", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, func, help: str, *, project: str | None = "triton", range_: bool = False, extra=()):
        p = sub.add_parser(name, help=help)
        if project is not None:
            p.add_argument("--project", default=project)
        if range_:
            p.add_argument("--range", required=True, help="range label, e.g. v3.8.0..v3.9.0")
        for flags, kw in extra:
            p.add_argument(*flags, **kw)
        p.set_defaults(func=func)

    add("releases", cmd_releases, "refresh releases.json with main-line anchors",
        extra=[(["--limit"], {"type": int, "default": 15}), (["--offline"], {"action": "store_true", "help": "do not call GitHub"})])
    add("ingest", cmd_ingest, "ingest commits in a range (A..B, A..HEAD, open)", range_=True,
        extra=[(["--force"], {"action": "store_true", "help": "rebuild existing commit records"}),
               (["--no-pr-meta"], {"action": "store_true", "help": "skip GitHub PR metadata"})])
    add("index", cmd_index, "rebuild commits-by-date index")
    add("refetch-pr-meta", cmd_refetch_pr_meta, "re-fetch PR metadata (description, closing issues) from GitHub",
        extra=[(["--force"], {"action": "store_true", "help": "refetch records that already carry the GitHub link data"})])
    add("reparse-titles", cmd_reparse_titles, "re-derive title fields of existing records")
    add("phase1", cmd_phase1, "annotate commits (breaking flag; product code where the file paths do not settle it)",
        extra=[(["--force"], {"action": "store_true", "help": "re-analyse commits that already have phase1"}),
               (["--limit"], {"type": int, "default": None, "help": "analyse at most N commits (smoke test)"})])
    add("ascend-context", cmd_ascend_context,
        "follow the latest triton-ascend main: snapshot it, rebuild the patch catalog, verify the facts of map.json", project=None,
        extra=[(["--offline"], {"action": "store_true", "help": "do not fetch; use the last fetched triton-ascend main"})])
    add("cards", cmd_cards, "stage 1: one structured card per pull request",
        extra=[(["--force"], {"action": "store_true", "help": "rewrite cards that already exist"}),
               (["--limit"], {"type": int, "default": None, "help": "write at most N cards (smoke test)"}),
               (["--workers"], {"type": int, "default": 1, "help": "batches requested at the same time (3 is safe)"})])
    add("catalog", cmd_catalog, "stage 2: the feature list of a range, proposed from the cards", range_=True,
        extra=[(["--proposals"], {"type": int, "default": 3, "help": "independent passes over the cards, merged into one list"}),
               (["--workers"], {"type": int, "default": 3, "help": "passes requested at the same time (3 is safe)"}),
               (["--out"], {"default": None, "help": "directory for feature_list.json / .md (default: print the list)"})])
    add("assign", cmd_assign, "stage 3: classify every PR of a range against a stored feature list", range_=True,
        extra=[(["--catalog"], {"required": True, "help": "feature_list.json written by the catalog command"}),
               (["--votes"], {"type": int, "default": 3, "help": "judgments per unit in differently composed batches"}),
               (["--workers"], {"type": int, "default": 3, "help": "calls requested at the same time (3 is safe)"}),
               (["--out"], {"default": None, "help": "directory for assignment.json / .md (default: print)"})])
    add("review", cmd_review, "stage 4: review every feature and the unassigned PRs of a range", range_=True,
        extra=[(["--catalog"], {"required": True, "help": "feature_list.json written by the catalog command"}),
               (["--assignment"], {"required": True, "help": "assignment.json written by the assign command"}),
               (["--miss-votes"], {"type": int, "default": 3, "help": "extra judgments of the unassigned PRs"}),
               (["--workers"], {"type": int, "default": 3, "help": "calls requested at the same time (3 is safe)"}),
               (["--out"], {"default": None, "help": "directory for review.json / .md (default: print)"})])
    add("union", cmd_union, "build a composite range by union of materialised ranges + one cross-boundary merge pass", range_=True,
        extra=[(["--from"], {"dest": "from_ranges", "nargs": "+", "required": True, "help": "source ranges already materialised, e.g. v3.6.0..v3.7.0 v3.7.0..v3.8.0"}),
               (["--votes"], {"type": int, "default": 3, "help": "independent cross-boundary merge passes (default 3)"}),
               (["--workers"], {"type": int, "default": 3, "help": "calls requested at the same time (3 is safe)"}),
               (["--out"], {"default": None, "help": "directory for review.json / .md (default: print)"})])
    add("materialize", cmd_materialize, "stage 5a: write the reviewed features of a range to disk (no LLM)", range_=True,
        extra=[(["--review"], {"required": True, "help": "review.json written by the review command"})])
    add("analyze", cmd_analyze, "stage 5b: what each feature did, in which steps, and what it means for Ascend", range_=True,
        extra=[(["--workers"], {"type": int, "default": 3, "help": "features analysed at the same time (3 is safe)"}),
               (["--force"], {"action": "store_true", "help": "answer every feature again"})])
    add("export", cmd_export, "export one range to Excel (.xlsx) next to index.json (no LLM)", range_=True,
        extra=[(["--out"], {"default": None, "help": "destination .xlsx path (default: <range dir>/export.xlsx)"})])
    add("mark-stale", cmd_mark_stale, "set or clear stale_note on a range's index.json and _ranges.json (no LLM)", range_=True,
        extra=[(["--note"], {"default": "旧数据未刷新", "help": "label shown in the range selector and page header"}),
               (["--clear"], {"action": "store_true", "help": "remove stale_note from the range"})])

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
