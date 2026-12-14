"""Stage 5a of the feature pipeline: write the reviewed features of a range to disk.

What is on disk afterwards (docs/design/01-data-model.md sections 2, 5, 6):

* ``features/ranges/<label>/f-<project>-<label>-NNNN.json``  one record per feature
* ``features/ranges/<label>/index.json``                     the list, the "other" bucket, statistics
* ``features/_ranges.json``                                the ranges the dashboard can show
* ``features/_assignments.json``                            every commit of the range exactly once:
                                                             in a feature or in ``other``
* the commit records                                        ``feature_id``

The reviewed result of stage 4 is written as it is.  The per-feature text -- what was done
in which steps, what it means for Ascend -- is added into the same files by the analysis
stage (``insight.py``); when a range is materialised again, that text is carried over for
a feature whose name, members and Ascend context did not change.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

from . import analysis, ascend_context, cards, catalog, reverts
from .config import MODEL_PRO, ProjectConfig
from .vocab import vocabulary
from .ingest import resolve_range
from .store import now_iso, read_commit_records, read_json, write_json
from .store import range_member_shas as _store_range_member_shas, range_records as _store_range_records

OTHER = "other"                      # feature_id of every commit that belongs to no feature
ANALYSIS_FIELDS = ("what", "steps", "one_thing", "category", "reverted", "revert_note", "verdict", "verdict_reason", "impact", "adaptation")
ANALYSIS_VERSION = 4        # bump when the analysis prompt or its post-processing changes: older answers are made again
OTHER_ANALYSIS_VERSION = 2  # bump when the batch analysis of unassigned product-code PRs changes
INDEX_FIELDS = ("id", "name", "what", "category", "verdict", "verdict_reason", "reverted", "revert_note", "layers", "areas",
                "first_seen", "last_seen", "confidence", "one_thing")
# how much a member's votes are worth for the feature's confidence
_TRUST = {"3/3": 1.0, "复核补入": 0.8, "2/3": 0.67, "裁定": 0.5}


def load_reviewed(path) -> dict:
    """The result of the review stage, as written by ``review --out`` (unit keys may be
    strings, as read back from JSON)."""
    data = read_json(Path(path), {}) or {}
    for key in ("features", "units", "final"):
        if not data.get(key):
            raise SystemExit(f"{path}: not a review result (no {key})")
    data["final"] = {int(k): v for k, v in data["final"].items()}
    return data


def range_member_shas(cfg: ProjectConfig, label: str) -> list[str]:
    """The commits of a materialised range; empty when the range has no index yet."""
    return _store_range_member_shas(cfg.features_dir, label)


def range_records(cfg: ProjectConfig, label: str) -> list[dict]:
    """Every commit record of the range -- with or without a card, oldest first (see ``store.range_records``)."""
    return _store_range_records(cfg.commits_dir, cfg.features_dir, label)


def members_hash(shas) -> str:
    return hashlib.sha1(",".join(sorted(shas)).encode()).hexdigest()[:12]


def _dir_key(path: str) -> str:
    """A file's directory, at most four levels deep: ``third_party/nvidia/lib/TritonNVIDIAGPUToLLVM``."""
    return "/".join(path.split("/")[:-1][:4])


def _range(label: str, from_sha: str, to_sha: str) -> dict:
    src, _, dst = label.partition("..")
    return {"from": src, "to": dst, "from_sha": from_sha, "to_sha": to_sha}


def build_feature(n: int, cfg: ProjectConfig, label: str, feat: dict, members: list[tuple[dict, str]],
                  carried: dict | None, built_at: str, from_sha: str = "", to_sha: str = "") -> dict:
    """One feature record from the reviewed list and its member records (with each one's
    vote status).  ``carried`` is the analysis text of a feature of the same name with the
    same members, written by an earlier run (``load_carried``)."""
    fid = f"f-{cfg.name}-{label}-{n:04d}"
    members = sorted(members, key=lambda m: (m[0].get("date", ""), m[0]["sha"]))
    table = cards.layers_for(cfg.name)
    layers = Counter(name for r, _ in members for name in cards.layer_names(r, table).split(", ") if name)
    tags = Counter(t for r, _ in members for t in catalog.title_tags(r))
    paths = Counter(_dir_key(f["path"]) for r, _ in members for f in r.get("files", []))
    trust = [_TRUST.get(status, 0.5) for _, status in members]
    dates = [r.get("date") for r, _ in members if r.get("date")]
    digest = members_hash(r["sha"] for r, _ in members)
    prov = {"built_at": built_at, "model": MODEL_PRO,
            "pipeline": "union > cross-boundary merge" if feat.get("sources") else "cards > feature list > assignment > review",
            "members_hash": digest}
    prov.update({k: carried[k] for k in ("analyzed_at", "analysis_model", "context", "analysis_version", "carried_from")
                 if carried and carried.get(k)})
    rec = {
        "id": fid, "project": cfg.name, "name": feat["name"], "definition": feat["definition"],
        **{k: (carried or {}).get(k) for k in ANALYSIS_FIELDS},
        "range": _range(label, from_sha, to_sha),
        "first_seen": min(dates) if dates else None, "last_seen": max(dates) if dates else None,
        "commits": [{"sha": r["sha"], "date": r.get("date"), "title": r.get("title"), "pr": r.get("pr"), "votes": status,
                     "breaking": analysis.labels(r)["breaking"]}
                    for r, status in members],
        "layers": [k for k, _ in layers.most_common(4)],
        "areas": [k for k, _ in tags.most_common(6)],
        "paths": [k for k, _ in paths.most_common(8)],
        "confidence": round(sum(trust) / len(trust), 2) if trust else None,
        "provenance": prov,
    }
    if feat.get("sources"):
        rec["sources"] = [{"range": s["range"], "id": s["id"], "name": s["name"]} for s in feat["sources"]]
    return rec


def _extract_carried(rec: dict, cfg: ProjectConfig, carried_from: str | None = None) -> dict | None:
    prov = rec.get("provenance") or {}
    answered = (rec.get("what") and rec.get("steps") and rec.get("category")
                and (not cfg.has_ascend_analysis or rec.get("verdict") or rec.get("reverted") is True))
    if not (answered and prov.get("members_hash") and prov.get("analysis_version") == ANALYSIS_VERSION):
        return None
    out = {**{k: rec.get(k) for k in ANALYSIS_FIELDS},
           **{k: prov.get(k) for k in ("members_hash", "context", "analyzed_at", "analysis_model", "analysis_version")}}
    if carried_from:
        out["carried_from"] = carried_from
    return out


def load_carried(rdir: Path, cfg: ProjectConfig) -> dict[str, dict]:
    """The analysis text of the features already in the range directory, by name, with the
    members hash and the Ascend context it was made for (``carried_for`` decides whether
    it can be used again)."""
    out = {}
    for old in rdir.glob("f-*.json"):
        rec = read_json(old) or {}
        entry = _extract_carried(rec, cfg)
        if rec.get("name") and entry:
            out[rec["name"]] = entry
    return out


def load_source_carried(cfg: ProjectConfig, from_ranges: list[str],
                        records: list[dict]) -> tuple[dict[tuple[str, str], dict], dict[str, dict]]:
    """For a composite range built by ``union``, carry over verified analyses of untouched
    single-range features and unassigned product PRs from the source ranges -- skipping any
    source feature whose members were touched by a revert or reland event outside its own
    source range."""
    ev = reverts.events(records)
    feats: dict[tuple[str, str], dict] = {}
    others: dict[str, dict] = {}
    for src in from_ranges:
        sdir = cfg.features_dir / "ranges" / src
        sidx = read_json(sdir / "index.json") or {}
        src_shas = set(sidx.get("commit_shas") or [])
        ext_targets = {t for e in ev if e["sha"] not in src_shas for t in e["targets"]}
        for old in sdir.glob("f-*.json"):
            rec = read_json(old) or {}
            if not rec.get("id"):
                continue
            member_prs = {c.get("pr") for c in rec.get("commits") or [] if c.get("pr") is not None}
            if member_prs & ext_targets:
                continue                          # touched by a cross-boundary revert/reland: re-analyse in the full window
            entry = _extract_carried(rec, cfg, carried_from=f"{src}/{rec['id']}")
            if entry:
                feats[(src, rec["id"])] = entry
        for p in (sidx.get("other_bucket") or {}).get("prs") or []:
            if isinstance(p, dict) and p.get("sha") and p.get("product"):
                others[p["sha"]] = p
    return feats, others


def carried_for(carried: dict | None, digest: str, context: str) -> dict | None:
    """The earlier analysis of a feature, if it was made for this feature as it is now:
    same name, same members, same Ascend context.  Otherwise ``None``."""
    if not carried or carried.get("members_hash") != digest or carried.get("context") != context:
        return None
    return carried


def index_entry(rec: dict) -> dict:
    """A feature as listed in ``index.json``: what the list page shows, nothing more."""
    return {k: rec.get(k) for k in INDEX_FIELDS} | {
        "commit_count": len(rec["commits"]),
        "adapt_level": (rec.get("impact") or {}).get("level"),
        "adapt_reasons": list((rec.get("impact") or {}).get("reasons") or []),     # the upstream modules Ascend has to follow
        "effort": (rec.get("adaptation") or {}).get("effort"),
        "reverted": rec.get("reverted") is True}


def split_reverted(entries: list[dict]) -> tuple[list[dict], list[dict]]:
    """``(the features the release keeps, the attempts it reverted)``, order preserved.  A
    feature whose changes were all reverted before the range ended is listed apart: it is
    not a capability of the release and Ascend has nothing to adapt to."""
    kept = [e for e in entries if not e.get("reverted")]
    return kept, [e for e in entries if e.get("reverted")]


def other_bucket(others: list[dict], table: dict[str, str],
                 carried: dict[str, dict] | None = None, context: str = "") -> dict:
    """The commits of the range that belong to no feature: product-code PRs (with a card,
    shown under "小特性与单点变更" and analysed in batches by stage 5b) and non-product
    commits (tests / docs / CI, left unanalysed).  Existing per-PR answers from the same
    Ascend context and version are carried over when the range is rebuilt."""
    by_layer: Counter = Counter()
    by_area: Counter = Counter()
    prs = []
    for r in sorted(others, key=lambda r: (r.get("date", ""), r["sha"])):
        card = r.get("card")
        product = cards.valid_card(card)
        layers = [table[k].split("：")[0] for k in card["layers"] if k in table] if product else []
        layer = layers[0] if layers else "非产品代码"
        by_layer[layer] += 1
        tags = catalog.title_tags(r)
        by_area[tags[0] if tags else "无标签"] += 1
        prev = (carried or {}).get(r["sha"]) or {}
        keep = (product and prev.get("verdict_version") == OTHER_ANALYSIS_VERSION
                and prev.get("context") == context and bool(prev.get("category"))
                and (not context or bool(prev.get("verdict"))))
        entry = {
            "sha": r["sha"], "pr": r.get("pr"), "title": r.get("title"), "date": r.get("date"),
            "layer": layer, "layers": layers, "summary": card["summary"] if product else "",
            "product": product, "breaking": analysis.labels(r)["breaking"],
            "category": prev.get("category") if keep else None,
            "verdict": prev.get("verdict") if keep else None,
            "reasons": list(prev.get("reasons") or []) if keep else [],
            "verdict_reason": prev.get("verdict_reason") if keep else None,
            "patch_hits": prev.get("patch_hits") or [] if keep else [],
        }
        if keep:
            entry["verdict_version"] = prev["verdict_version"]
            entry["context"] = prev["context"]
        prs.append(entry)
    product_count = sum(1 for p in prs if p["product"])
    return {"count": len(others), "product_count": product_count, "non_product_count": len(others) - product_count,
            "by_layer": dict(by_layer.most_common()), "by_area": dict(by_area.most_common()),
            "flagged": sum(p["breaking"] for p in prs), "prs": prs}


def materialize(cfg: ProjectConfig, label: str, reviewed: dict) -> dict:
    """Write the feature records, index and ledger of one range from the reviewed result."""
    if reviewed.get("range") not in (None, label):
        raise SystemExit(f"the review result is of range {reviewed['range']!r}, not {label!r}")
    records = range_records(cfg, label)
    if reviewed.get("commit_shas"):
        want = list(reviewed["commit_shas"])
        if not records:
            all_recs = read_commit_records(cfg.commits_dir)
            missing = [s for s in want if s not in all_recs]
            if missing:
                raise SystemExit(f"{label}: {len(missing)} commits from union missing in {cfg.commits_dir}")
            records = sorted((all_recs[s] for s in want), key=lambda r: (r.get("committed_at", ""), r["sha"]))
        elif {r["sha"] for r in records} != set(want):
            raise SystemExit(f"{label}: review commit_shas ({len(want)}) do not match range records ({len(records)})")
    if not records:
        raise SystemExit(f"{label}: no commit records in this range")
    by_pr: dict[int, dict] = {}
    for r in sorted(records, key=lambda r: not cards.valid_card(r.get("card"))):   # a card holder owns its PR number
        pr = r.get("pr")
        if pr is not None:
            if cards.valid_card(r.get("card")) and cards.valid_card((by_pr.get(pr) or {}).get("card")):
                raise SystemExit(f"{label}: two records with a card for PR #{pr}")
            by_pr.setdefault(pr, r)
    from_sha, to_sha, _ = resolve_range(cfg, label)
    rdir = cfg.features_dir / "ranges" / label
    rdir.mkdir(parents=True, exist_ok=True)
    built_at = now_iso()
    context = ascend_context.context_version() if cfg.has_ascend_analysis else ""
    carried = load_carried(rdir, cfg)
    old_index = read_json(rdir / "index.json") or {}
    # A commit belongs to the range that first ingested it as far as its own record is
    # concerned; a range that shares commits with another one (v3.6.0..v3.8.0 with the two
    # single-version ranges) leaves their ``feature_id`` alone and holds the membership itself.
    owns = {r["sha"] for r in records if r.get("first_seen_range") == label}
    carried_other = {p["sha"]: p for p in ((old_index.get("other_bucket") or {}).get("prs") or []) if isinstance(p, dict) and p.get("sha")}
    from_ranges = list(reviewed.get("from_ranges") or [])
    src_carried: dict[tuple[str, str], dict] = {}
    if from_ranges:
        src_carried, src_other = load_source_carried(cfg, from_ranges, records)
        carried_other.update(src_other)                   # keep composite-range unassigned PRs consistent with their source range

    # members per feature from the reviewed result
    members: dict[int, list[tuple[dict, str]]] = {}
    used: set[str] = set()
    for uid, f in reviewed["final"].items():
        if f["feature"] is None:
            continue
        for pr in reviewed["units"][int(uid) - 1]:
            rec = by_pr.get(pr)
            if rec is None:
                raise SystemExit(f"the review names PR #{pr}, which is not a record of {label}")
            if rec["sha"] in used:
                raise SystemExit(f"PR #{pr} is in two features")
            used.add(rec["sha"])
            members.setdefault(f["feature"], []).append((rec, f.get("status", "")))
    features_out = []
    for n, feat in enumerate(reviewed["features"], 1):
        group = members.get(n, [])
        if not group:
            continue                                  # a feature left without members is not written
        digest = members_hash(rec["sha"] for rec, _ in group)
        sources = feat.get("sources") or []
        prev = None
        if len(sources) == 1:
            prev = carried_for(src_carried.get((sources[0]["range"], sources[0]["id"])), digest, context)
        if prev is None:
            prev = carried_for(carried.get(feat["name"]), digest, context)
        features_out.append(build_feature(n, cfg, label, feat, group, prev, built_at, from_sha, to_sha))
    others = [r for r in records if r["sha"] not in used]

    for old in rdir.glob("f-*.json"):                   # written anew below
        old.unlink()
    for stale in ("_clusters.json", "_report.md"):      # files of the retired clustering pipeline
        (rdir / stale).unlink(missing_ok=True)
    assignments = {c["sha"]: rec["id"] for rec in features_out for c in rec["commits"]}
    assignments.update({r["sha"]: OTHER for r in others})
    assert len(assignments) == len(records), f"ledger mismatch: {len(assignments)} of {len(records)}"
    for rec in features_out:
        write_json(rdir / f"{rec['id']}.json", rec)
    for r in records:                                   # the records this range ingested get their feature_id
        if r["sha"] in owns and r.get("feature_id") != assignments[r["sha"]]:
            r["feature_id"] = assignments[r["sha"]]
            write_json(cfg.commits_dir / f"{r['sha']}.json", r)

    kept, reverted = split_reverted([index_entry(f) for f in features_out])
    index = {
        "range": label, "project": cfg.name, "frozen": not label.endswith("HEAD"), "generated_at": built_at,
        "from_sha": from_sha, "to_sha": to_sha, "total_commits": len(records),
        "commit_shas": [r["sha"] for r in records],        # membership of the range (a commit may sit in several)
        **({"from_ranges": from_ranges} if from_ranges else {}),
        "features": kept,
        "reverted": reverted,                      # attempts the release reverted back (filled in by the analysis)
        "vocab": vocabulary(),                     # the tags the dashboard shows, with their definitions
        "other_bucket": other_bucket(others, cards.layers_for(cfg.name), carried_other, context),
        "stats": {"features": len(kept), "reverted": len(reverted), "feature_commits": len(used), "other_commits": len(others),
                  "total_commits": len(records), "review": reviewed.get("stats", {})},
    }
    write_json(rdir / "index.json", index)

    ledger = read_json(cfg.assignments_file, {"project": cfg.name, "assignments": {}, "ranges": {}}) or {}
    all_records = read_commit_records(cfg.commits_dir)
    known = {d.name for d in (cfg.features_dir / "ranges").iterdir() if (d / "index.json").exists()}
    # ``x or {}`` must not be used here: an empty dict is falsy, so it would hand back a new
    # dict that is not the ledger's, and the assignments would be written nowhere.
    assign = ledger.setdefault("assignments", {})
    ranges = ledger.setdefault("ranges", {})
    assign = assign if isinstance(assign, dict) else {}
    ranges = ranges if isinstance(ranges, dict) else {}
    for ghost in sorted(k for k in ranges if k not in known):     # a range whose directory is gone leaves the ledger
        for sha, rec in all_records.items():
            if rec.get("first_seen_range") == ghost:
                assign.pop(sha, None)
        del ranges[ghost]
    assign.update({sha: fid for sha, fid in assignments.items() if sha in owns})
    ranges[label] = {"from_sha": from_sha, "to_sha": to_sha, "total": len(records), "assigned": len(used),
                     "other": len(others), "features": len(features_out), "frozen": index["frozen"]}
    ledger["updated_at"] = built_at
    write_json(cfg.assignments_file, ledger)
    rebuild_all_ranges(cfg)
    return index["stats"] | {"dir": str(rdir), "frozen": index["frozen"],
                             "carried": sum(1 for f in features_out if f["provenance"].get("analyzed_at"))}


RANGE_FORMAT = 2             # index.json written by this pipeline; 1 = the retired clustering pipeline

def rebuild_all_ranges(cfg: ProjectConfig) -> None:
    """The range list of every configured project, so that the dashboard can switch between
    them (a project never run through this pipeline still lists its old ranges)."""
    from .config import PROJECTS
    if cfg in PROJECTS.values():
        for other in PROJECTS.values():
            if other.features_dir != cfg.features_dir and (other.features_dir / "ranges").is_dir():
                rebuild_ranges(other)
    rebuild_ranges(cfg)


def rebuild_ranges(cfg: ProjectConfig) -> dict:
    """``_ranges.json``: the materialised ranges of a project, from the indexes on disk -- what
    the dashboard lists.  A range whose index was written by the retired pipeline is listed
    with its old format, so the dashboard can say so instead of failing."""
    out = {"project": cfg.name, "ranges": []}
    for rdir in sorted((cfg.features_dir / "ranges").iterdir()):
        index = read_json(rdir / "index.json") if (rdir / "index.json").exists() else None
        if not index:
            continue
        new = isinstance((index.get("other_bucket") or {}).get("prs"), list)
        spans = [(f.get("first_seen"), f.get("last_seen")) for f in index.get("features", []) if f.get("first_seen")]
        out["ranges"].append({
            "label": index.get("range") or rdir.name, "frozen": bool(index.get("frozen")),
            "generated_at": index.get("generated_at"), "features": len(index.get("features", [])),
            "format": RANGE_FORMAT if new else 1,
            "from_date": min(a for a, _ in spans) if spans else None,
            "to_date": max(b for _, b in spans if b) if spans else None,
            **({"stale_note": index["stale_note"]} if index.get("stale_note") else {})})
    out["ranges"].sort(key=lambda r: r["label"])
    out["updated_at"] = now_iso()
    write_json(cfg.ranges_file, out)
    return out


def mark_stale(cfg: ProjectConfig, label: str, note: str | None) -> dict:
    """Set or clear ``stale_note`` on one materialised range's ``index.json`` and refresh
    ``_ranges.json`` so the dashboard shows the notice in both the selector and page header."""
    rdir = cfg.features_dir / "ranges" / label
    path = rdir / "index.json"
    index = read_json(path)
    if not index:
        raise SystemExit(f"{label}: no index.json in {rdir}")
    clean = str(note or "").strip()
    if clean:
        index["stale_note"] = clean
    else:
        index.pop("stale_note", None)
    write_json(path, index)
    rebuild_ranges(cfg)
    return {"range": label, "stale_note": index.get("stale_note")}
