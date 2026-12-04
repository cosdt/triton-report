"""Automatic clustering metrics for the review loop (reviews/PROTOCOL.md §6: E4, E5, E6).

Everything is computed from committed data: no network, no LLM.

    python -m src.features.cli metrics --project triton --range v3.8.0..v3.9.0
    python -m src.features.cli metrics ... --snapshot FILE     # save sha -> feature_id of this run
    python -m src.features.cli metrics ... --compare FILE      # agreement with a saved snapshot
"""
from __future__ import annotations

import re
import statistics
from collections import defaultdict

from . import clustering, semantic
from .config import ProjectConfig
from .store import read_json, read_commit_records

OTHER_PREFIX = "other-"


def range_assignments(cfg: ProjectConfig, label: str) -> dict[str, str]:
    """sha -> feature_id for the commits first ingested in ``label``."""
    out: dict[str, str] = {}
    for sha, rec in read_commit_records(cfg.commits_dir).items():
        if rec.get("first_seen_range") == label and rec.get("feature_id"):
            out[sha] = rec["feature_id"]
    return out


def _feature_pairs(assign: dict[str, str]) -> set[tuple[str, str]]:
    """Unordered pairs of commits that sit in the same feature (other excluded)."""
    groups: dict[str, list[str]] = defaultdict(list)
    for sha, fid in assign.items():
        if not str(fid).startswith(OTHER_PREFIX):
            groups[fid].append(sha)
    pairs: set[tuple[str, str]] = set()
    for members in groups.values():
        members.sort()
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                pairs.add((members[i], members[j]))
    return pairs


def compare_assignments(a: dict[str, str], b: dict[str, str]) -> dict:
    """E6 stability: co-assignment agreement between two runs over the common commits."""
    common = sorted(set(a) & set(b))
    a2 = {s: a[s] for s in common}
    b2 = {s: b[s] for s in common}
    pa, pb = _feature_pairs(a2), _feature_pairs(b2)
    shared = len(pa & pb)
    union = len(pa | pb)
    feats = lambda m: len({f for f in m.values() if not str(f).startswith(OTHER_PREFIX)})  # noqa: E731
    return {
        "commits": len(common),
        "features_a": feats(a2), "features_b": feats(b2),
        "pairs_a": len(pa), "pairs_b": len(pb), "shared_pairs": shared,
        "jaccard": round(shared / union, 3) if union else None,
        "recall_a_in_b": round(shared / len(pa), 3) if pa else None,
        "precision_b_from_a": round(shared / len(pb), 3) if pb else None,
    }


def range_metrics(cfg: ProjectConfig, label: str) -> dict:
    rdir = cfg.features_dir / "ranges" / label
    idx = read_json(rdir / "index.json", {}) or {}
    feats = [read_json(p, {}) or {} for p in sorted(rdir.glob("f-*.json"))]
    cstats = (read_json(rdir / "_clusters.json", {}) or {}).get("stats", {}) or {}
    recs = {s: r for s, r in read_commit_records(cfg.commits_dir).items()
            if r.get("first_seen_range") == label}

    # E4 ledger
    owner: dict[str, set[str]] = defaultdict(set)
    within_dup = 0
    for f in feats:
        shas = [c["sha"] for c in f.get("commits", [])]
        within_dup += len(shas) - len(set(shas))
        for s in shas:
            owner[s].add(f.get("id", ""))
    multi = [s for s, ids in owner.items() if len(ids) > 1]
    other = {s for s, r in recs.items() if str(r.get("feature_id", "")).startswith(OTHER_PREFIX)}
    both = sorted(set(owner) & other)
    covered = set(owner) | other
    missing = sorted(set(recs) - covered)
    ledger_ok = not (within_dup or multi or both or missing) and len(covered) == len(recs)

    # E5 sizes
    sizes = sorted(len({c["sha"] for c in f.get("commits", [])}) for f in feats)
    n_feat_commits = len(owner)
    n_other = len(other)
    total = len(recs) or idx.get("total_commits") or 0

    # E5 unlinked related (same rule as semantic.prune_unlinked_related)
    common = semantic._common_dirs(recs, depth=3)
    common_a = semantic._common_areas(recs)
    hubs = clustering.hub_files(list(recs.values()), clustering.Params())
    n_related = n_unlinked = n_all_core = 0
    for f in feats:
        shas = list(dict.fromkeys(c["sha"] for c in f.get("commits", [])))
        d = semantic.FeatureDraft(f.get("name", ""), f.get("summary", ""), f.get("kind", ""),
                                  0.0, shas, {c["sha"][:12] for c in f.get("commits", []) if c.get("role") == "core"})
        n_related += len(d.shas) - len(d.core)
        n_unlinked += len(semantic.unlinked_members(d, recs, common, common_a, hubs))
        if d.core and len(d.core) == len(d.shas):
            n_all_core += 1

    # reverts that do not sit with the commit they act on
    by_pr = {r["pr"]: s for s, r in recs.items() if r.get("pr")}
    rev_total = rev_mismatch = 0
    for s, r in recs.items():
        if not semantic._REVERT_RE.match(r.get("title") or ""):
            continue
        refs = [int(x) for x in re.findall(r"#(\d+)", r["title"]) if int(x) != r.get("pr")]
        orig = by_pr.get(refs[0]) if refs else None
        if not orig:
            continue
        rev_total += 1
        mine, theirs = r.get("feature_id") or "", recs[orig].get("feature_id") or ""
        in_other = lambda fid: str(fid).startswith(OTHER_PREFIX)  # noqa: E731
        if in_other(mine) != in_other(theirs) or (not in_other(mine) and mine != theirs):
            rev_mismatch += 1                      # both in other (any other-* id) counts as together

    st = idx.get("stats", {}) or {}
    return {
        "range": label, "project": cfg.name,
        "model": (feats[0].get("provenance") or {}).get("model") if feats else None,
        "features": len(feats), "total_commits": total,
        "feature_commits": n_feat_commits, "other_commits": n_other,
        "other_ratio": round(n_other / total, 3) if total else None,
        "size": {"max": sizes[-1] if sizes else 0,
                 "median": statistics.median(sizes) if sizes else 0,
                 "gt40": sum(1 for n in sizes if n > 40),
                 "single": sum(1 for n in sizes if n == 1)},
        "graph": {k: cstats.get(k) for k in ("edges", "weak_edges", "hub_files", "communities",
                                               "clusters", "singletons", "isolated_nodes", "largest")},
        "related": {"count": n_related, "unlinked": n_unlinked,
                    "unlinked_ratio": round(n_unlinked / n_related, 3) if n_related else None,
                    "features_whose_core_is_everything": n_all_core},
        "grab_bag_names": [f.get("name") for f in feats if semantic._GRAB_BAG_NAME.search(f.get("name", ""))],
        "reverts": {"checked": rev_total, "not_with_original": rev_mismatch},
        "ledger": {"ok": ledger_ok, "duplicates_within_feature": within_dup,
                   "in_several_features": len(multi), "feature_and_other": len(both),
                   "unassigned": len(missing)},
        "cost": {k: st.get(k) for k in ("prompt_tokens", "completion_tokens", "calls", "retries")},
        "pipeline_stats": {k: st.get(k) for k in ("selfcheck_ops", "dedup_merges", "splits", "forced_splits",
                                                  "demoted", "revert_followed", "pruned_related")},
    }
