"""Automatic clustering metrics for the review loop (reviews/PROTOCOL.md §6: E4, E5, E6).

Everything is computed from committed data: no network, no LLM.

    python -m src.features.cli metrics --project triton --range v3.8.0..v3.9.0
    python -m src.features.cli metrics ... --snapshot FILE     # save sha -> feature_id of this run
    python -m src.features.cli metrics ... --compare FILE      # agreement with a saved snapshot
"""
from __future__ import annotations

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


def compare_assignments(a: dict[str, str], b: dict[str, str],
                        strong_pairs: set | None = None) -> dict:
    """E6 stability: co-assignment agreement between two runs over the common commits.
    With ``strong_pairs`` (commit pairs joined by a file-sharing edge) also reports how
    often those pairs are kept together in both runs."""
    common = sorted(set(a) & set(b))
    common_set = set(common)
    a2 = {s: a[s] for s in common}
    b2 = {s: b[s] for s in common}
    pa, pb = _feature_pairs(a2), _feature_pairs(b2)
    shared = len(pa & pb)
    union = len(pa | pb)
    feats = lambda m: len({f for f in m.values() if not str(f).startswith(OTHER_PREFIX)})  # noqa: E731
    out = {
        "commits": len(common),
        "features_a": feats(a2), "features_b": feats(b2),
        "pairs_a": len(pa), "pairs_b": len(pb), "shared_pairs": shared,
        "jaccard": round(shared / union, 3) if union else None,
        "recall_a_in_b": round(shared / len(pa), 3) if pa else None,
        "precision_b_from_a": round(shared / len(pb), 3) if pb else None,
    }
    # feature-vs-other flips: in a feature in one run, in other in the other (R05 ruling: report
    # together with Jaccard -- it is where the 26%~33% swing of the other ratio shows)
    is_other = lambda f: str(f).startswith(OTHER_PREFIX)  # noqa: E731
    flips = sum(1 for s in common if is_other(a2[s]) != is_other(b2[s]))
    out["other_share_a"] = round(sum(1 for s in common if is_other(a2[s])) / len(common), 3) if common else None
    out["other_share_b"] = round(sum(1 for s in common if is_other(b2[s])) / len(common), 3) if common else None
    out["flip_rate"] = round(flips / len(common), 3) if common else None
    if strong_pairs:
        sp = {p for p in strong_pairs if p[0] in common_set and p[1] in common_set}
        if sp:
            out["strong_pairs"] = len(sp)
            out["strong_together_a"] = round(len(sp & pa) / len(sp), 3)
            out["strong_together_b"] = round(len(sp & pb) / len(sp), 3)
            out["strong_together_both"] = round(len(sp & pa & pb) / len(sp), 3)
    return out


def strong_pairs(records: dict[str, dict]) -> set:
    """Commit pairs joined by a file/issue-sharing edge (no weak edges)."""
    edges = clustering.build_edges(list(records.values()), clustering.Params(weak_weight=0.0))
    return {tuple(sorted((a, b))) for a, b, _ in edges}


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

    # reverts that do not sit with the commit they act on (PR number or quoted title)
    by_pr, by_desc = semantic.revert_index(recs)
    rev_total = rev_mismatch = rev_unmatched = 0
    for s, r in recs.items():
        if not semantic._REVERT_RE.match(r.get("title") or ""):
            continue
        orig = semantic.revert_target(r, by_pr, by_desc)
        if not orig or orig not in recs:
            rev_unmatched += 1
            continue
        rev_total += 1
        mine, theirs = r.get("feature_id") or "", recs[orig].get("feature_id") or ""
        in_other = lambda fid: str(fid).startswith(OTHER_PREFIX)  # noqa: E731
        if in_other(mine) != in_other(theirs) or (not in_other(mine) and mine != theirs):
            rev_mismatch += 1                      # both in other (any other-* id) counts as together

    # E4 metadata: the range's own metadata must describe *this* range.  R05 F-034 wrote
    # index["range"] = "Build", ghost range keys and orphan catalog entries, and none of
    # the checks above noticed.
    ranges = ((read_json(cfg.assignments_file, {}) or {}).get("ranges") or {})
    catalog = (read_json(cfg.catalog_file, {}) or {}).get("features") or {}
    valid_keys = {d.name for d in (cfg.features_dir / "ranges").iterdir() if (d / "index.json").exists()} \
        if (cfg.features_dir / "ranges").exists() else set()
    mine = ranges.get(label) or {}
    ids = {f.get("id") for f in feats}
    ghosts = sorted(k for k in ranges if k not in valid_keys)
    orphans = sorted(i for i in catalog if i.startswith(f"f-{cfg.name}-{label}-") and i not in ids)
    empty = [f.get("id") for f in feats if not str(f.get("summary") or "").strip() or not str(f.get("name") or "").strip()]
    meta = {
        "index_range": idx.get("range"),
        "features_without_summary": empty,
        "range_name_ok": idx.get("range") == label,
        "ledger_range_ok": bool(mine) and mine.get("features") == len(feats)
        and mine.get("other") == n_other and mine.get("total") == total,
        "ghost_range_keys": ghosts,
        "catalog_orphans": orphans,
        "catalog_names_ok": all((catalog.get(f.get("id")) or {}).get("name") == f.get("name") for f in feats),
    }
    ledger_ok = ledger_ok and all(meta[k] for k in ("range_name_ok", "ledger_range_ok", "catalog_names_ok")) \
        and not ghosts and not orphans and not empty

    # E5 cluster integrity: pre-clusters (>= 2 commits) whose commits all share one place
    cl_map = (read_json(rdir / "_clusters.json", {}) or {}).get("clusters", {}) or {}
    place = {s: ("other" if str(r.get("feature_id", "")).startswith(OTHER_PREFIX) else r.get("feature_id"))
             for s, r in recs.items()}
    multi_cl = [shas for shas in cl_map.values() if len(shas) >= 2]
    intact = sum(1 for shas in multi_cl if len({place.get(s) for s in shas}) == 1)
    split_c = [cid for cid, shas in sorted(cl_map.items())
               if len(shas) >= 2 and len({place.get(s) for s in shas}) != 1]
    # why a pre-cluster was split: the grouping asked for it, a model split scattered it, or -- the
    # only bad case -- post-processing pulled it apart
    requested = {str(x).split(" -> ")[0].strip()
                 for x in ((idx.get("stats", {}) or {}).get("cluster_splits") or [])}
    by_split = set((idx.get("stats", {}) or {}).get("clusters_scattered_by_split") or [])
    conflicts = set((idx.get("stats", {}) or {}).get("revert_cluster_conflicts") or [])
    integrity = {"multi_commit_clusters": len(multi_cl), "intact": intact, "split": split_c,
                 "split_by_model_request": [c for c in split_c if c in requested],
                 "split_by_split_step": [c for c in split_c if c not in requested and c in by_split],
                 "split_by_revert_conflict": [c for c in split_c if c not in requested and c not in by_split and c in conflicts],
                 "split_by_postprocessing": [c for c in split_c if c not in requested and c not in by_split
                                            and c not in conflicts]}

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
                                               "clusters", "singletons", "isolated_nodes", "largest",
                                               "loose_clusters")},
        "related": {"count": n_related,
                    "features_whose_core_is_everything": n_all_core},
        # residual of the prune rule, NOT a measure of off-theme commits (R03 review §2.1)
        "prune_residual": {"unlinked": n_unlinked,
                           "ratio": round(n_unlinked / n_related, 3) if n_related else None},
        "other_over_threshold": bool(total and n_other / total > semantic.OTHER_RATIO_MAX),
        # name blacklist hits are a hint only since R04 (structural tests replace it)
        "catch_all_name_hints": [f.get("name") for f in feats if semantic._GRAB_BAG_NAME.search(f.get("name", ""))],
        "glued_names": [f.get("name") for f in feats if semantic._JOINT_NAME.search(f.get("name", ""))],
        "reverts": {"checked": rev_total, "not_with_original": rev_mismatch, "target_not_found": rev_unmatched},
        "ledger": {"ok": ledger_ok, "duplicates_within_feature": within_dup,
                   "in_several_features": len(multi), "feature_and_other": len(both),
                   "unassigned": len(missing), **meta},
        "cost": {k: st.get(k) for k in ("prompt_tokens", "completion_tokens", "calls", "retries")},
        "pipeline_stats": {k: st.get(k) for k in ("selfcheck_ops", "dedup_merges", "splits", "forced_splits",
                                                  "demoted_infra", "revert_followed", "pruned_related",
                                                  "core_demoted", "cluster_splits", "link_pairs",
                                                  "link_pairs_candidates", "link_pairs_judged",
                                                  "link_pairs_same", "link_joins", "link_moved_commits",
                                                  "small_features", "demoted_buckets", "groupings",
                                                  "consensus_units", "consensus_ambiguous_pairs",
                                                  "consensus_pairs_judged", "consensus_pairs_same",
                                                  "consensus_clusters_other_in_all_runs",
                                                  "consensus_clusters_dropped_by_vote",
                                                  "consensus_split_majority", "consensus_names_refreshed",
                                                  "consensus_target",
                                                  "rescued_series", "final_other_ratio", "communities_multi",
                                                  "cluster_links")},
        "cluster_integrity": integrity,
    }
