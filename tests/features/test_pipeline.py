"""Unit tests for the feature pipeline's pure parts (no network, no LLM)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features import clustering, semantic  # noqa: E402
from src.features.gitutil import rename_target  # noqa: E402
from src.features.titles import parse_title  # noqa: E402


# --------------------------------------------------------------------------- titles

def test_triton_title_single_and_multi_area():
    p = parse_title("triton", "[Pipeliner] Fix assign latencies (#8628)")
    assert p["area"] == "Pipeliner" and p["areas"] == ["Pipeliner"] and p["pr"] == 8628
    p = parse_title("triton", "[AMD][BACKEND] Add async_copy to Gluon  (#8622)")
    assert p["areas"] == ["AMD", "BACKEND"] and p["desc"] == "Add async_copy to Gluon"
    p = parse_title("triton", "[NVIDIA] [NVIDIA] Double-buffer barriers (#10669)")
    assert p["areas"] == ["NVIDIA", "NVIDIA"] and p["desc"] == "Double-buffer barriers"


def test_triton_title_without_area_or_pr():
    p = parse_title("triton", "fix(autotuner): keep one config")
    assert p["area"] is None and p["pr"] is None and p["desc"].startswith("fix(autotuner)")
    p = parse_title("triton", "Bump version (#12)")
    assert p["pr"] == 12 and p["area"] is None


def test_ascend_title_with_type_and_backport():
    p = parse_title("triton-ascend", "[dtype](feat) hifloat8 support (#3452)")
    assert p == {"area": "dtype", "areas": ["dtype"], "type": "feat", "desc": "hifloat8 support",
                 "pr": 3452, "backport_pr": None}
    p = parse_title("triton-ascend", "[ssbuffer](fix) fix accuracy (#3496) (#3521)")
    assert p["type"] == "fix" and p["pr"] == 3496 and p["backport_pr"] == 3521
    p = parse_title("triton-ascend", "!1790 merge sn into main")
    assert p["area"] is None and p["pr"] is None


def test_rename_target():
    assert rename_target("a/b.c") == "a/b.c"
    assert rename_target("lib/{old => new}.cpp") == "lib/new.cpp"
    assert rename_target("dir/{old => new}/file.h") == "dir/new/file.h"
    assert rename_target("old/path => new/path") == "new/path"
    assert rename_target('"x/{a => b}/c"') == "x/b/c"


# --------------------------------------------------------------------------- helpers

def _rec(sha, paths, area="X", day="2026-09-0", issues=None, cat="improvement"):
    return {"sha": sha, "title": f"[{area}] commit {sha[:4]}", "area": area, "type": None,
            "date": day, "committed_at": day, "files": [{"path": p, "status": "M", "additions": 1,
                                                          "deletions": 0} for p in paths],
            "pr_meta": {"linked_issues": issues or []}, "desc": f"commit {sha[:4]}",
            "phase1": {"intent": f"intent {sha[:4]}", "category": cat, "touched_interfaces": []}}


def test_build_edges_and_precluster():
    a, b, c, d = "aaaa0000", "bbbb1111", "cccc2222", "dddd3333"
    recs = [_rec(a, ["lib/Dialect/Gluon/a.cc", "lib/Dialect/Gluon/b.cc"], "AMD", "2026-09-01"),
            _rec(b, ["lib/Dialect/Gluon/a.cc"], "AMD", "2026-09-03"),      # shares a file with a
            _rec(c, ["python/triton/language/core.py"], "FRONTEND", "2026-09-02"),
            _rec(d, ["python/triton/language/semantic.py"], "FRONTEND", "2026-09-04", issues=[99])]
    recs[2]["pr_meta"]["linked_issues"] = [99]                            # c-d share an issue
    edges = clustering.build_edges(recs, clustering.Params())
    pairs = {tuple(sorted((x, y))) for x, y, _ in edges}
    assert (a, b) in pairs
    assert (c, d) in pairs                                               # shared issue
    assert (a, c) not in pairs
    clusters, stats = clustering.precluster(recs)
    assert stats["commits"] == 4 and sum(len(c.shas) for c in clusters) == 4
    assert stats["edges"] == len(edges)


def test_precluster_splits_oversized_community():
    recs = [_rec(f"{i:08x}", ["lib/Dialect/Gluon/f.cc"], "AMD", "2026-09-01") for i in range(30)]
    clusters, stats = clustering.precluster(recs, clustering.Params(max_cluster=10, hub_df_max=100))
    assert all(len(c.shas) <= 10 for c in clusters)
    assert sum(len(c.shas) for c in clusters) == 30 and stats["split_communities"] == 1


# --------------------------------------------------------------------------- semantic (pure parts)

def _cl(*lists):
    return {f"c{i:03d}": clustering.Cluster(f"c{i:03d}", list(s), "", "")
            for i, s in enumerate(lists, 1)}


def test_validate_grouping_catches_missing_and_duplicate():
    recs = [_rec(f"{i:08x}", ["x"]) for i in range(4)]
    sha12 = semantic._sha12_map(recs)
    clusters = _cl([recs[0]["sha"], recs[1]["sha"]], [recs[2]["sha"]], [recs[3]["sha"]])
    ids = set(clusters)
    good = {"features": [{"name": "A", "definition": "d", "kind": "new_feature", "clusters": ["c001", "c003"]}],
            "other_clusters": ["c002"], "moves": []}
    assert semantic._validate_grouping(good, ids, sha12) is None
    dup = {"features": [{"name": "A", "definition": "d", "clusters": ["c001"]},
                        {"name": "B", "definition": "d", "clusters": ["c001"]}],
           "other_clusters": ["c002", "c003"]}
    assert "more than once" in semantic._validate_grouping(dup, ids, sha12)
    missing = {"features": [{"name": "A", "definition": "d", "clusters": ["c001"]}], "other_clusters": []}
    assert "not assigned" in semantic._validate_grouping(missing, ids, sha12)
    bad_move = {"features": [{"name": "A", "definition": "d", "clusters": ["c001"]}],
                "other_clusters": ["c002", "c003"], "moves": [{"sha": "zzz", "to": 0}]}
    assert "unknown sha" in semantic._validate_grouping(bad_move, ids, sha12)


def test_to_drafts_applies_moves_and_other():
    recs = [_rec(f"{i:08x}", ["x"]) for i in range(4)]
    recs[3]["phase1"]["category"] = "infra_docs_tests"
    rmap = {r["sha"]: r for r in recs}
    sha12 = semantic._sha12_map(recs)
    clusters = _cl([recs[0]["sha"], recs[1]["sha"]], [recs[2]["sha"]], [recs[3]["sha"]])
    data = {"features": [{"name": "A", "definition": "d", "kind": "improvement", "confidence": 0.8,
                          "clusters": ["c001", "c003"], "core": [recs[0]["sha"][:12]]}],
            "other_clusters": ["c002"],
            "moves": [{"sha": recs[1]["sha"], "to": -1}]}
    drafts, other = semantic._to_drafts(data, clusters, rmap, sha12)
    assert len(drafts) == 1
    assert drafts[0].shas == [recs[0]["sha"], recs[3]["sha"]]
    assert drafts[0].core == {recs[0]["sha"][:12]}          # test-only commit stays related
    assert other == {recs[1]["sha"]: "X", recs[2]["sha"]: "X"}


def test_apply_ops_merge_rename_split():
    shared = ["lib/Dialect/Gluon/a.cc", "third_party/amd/x.cc"]
    recs = [_rec(f"{i:08x}", shared if i < 5 else ["python/triton/c.py"], day=f"2026-09-0{i+1}")
            for i in range(6)]
    rmap = {r["sha"]: r for r in recs}
    sha12 = semantic._sha12_map(recs)
    d0 = semantic.FeatureDraft("A", "da", "new_feature", 0.8, [r["sha"] for r in recs[:3]],
                               {r["sha"][:12] for r in recs[:2]}, ["c001"])
    d1 = semantic.FeatureDraft("B", "db", "perf", 0.7, [r["sha"] for r in recs[3:5]], set(), ["c002"])
    d2 = semantic.FeatureDraft("C", "dc", "refactor", 0.6, [recs[5]["sha"]], set(), ["c003"])
    drafts, other = semantic._apply_ops(
        [{"op": "merge", "features": [0, 1], "name": "AB", "definition": "dab"},
         {"op": "rename", "feature": 2, "name": "C2", "definition": "dc2"},
         {"op": "split", "feature": 0, "commits": [recs[0]["sha"][:12]], "name": "A-part",
          "definition": "dp", "kind": "improvement"}],
        [d0, d1, d2], {}, rmap, sha12)
    assert [d.name for d in drafts] == ["AB", "C2", "A-part"]
    ab = drafts[0]
    assert ab.shas == [r["sha"] for r in recs[1:5]]
    assert drafts[2].shas == [recs[0]["sha"]] and drafts[2].kind == "improvement"


def test_target_range():
    assert semantic.target_range(700) == (10, 28)
    assert semantic.target_range(30) == (5, 8)


# --------------------------------------------------------------------------- incremental (pure parts)

def test_inherit_ids_by_overlap():
    from src.features import incremental
    a, b, c, d, e, f = "aaaa0000", "bbbb1111", "cccc2222", "dddd3333", "eeee4444", "ffff5555"
    old = [semantic.FeatureDraft("A", "da", "new_feature", 0.8, [a, b, c], {a[:12]}, ["c"], id="f-1"),
           semantic.FeatureDraft("B", "db", "perf", 0.7, [d], {d[:12]}, ["c"], id="f-2")]
    new = [semantic.FeatureDraft("A2", "da2", "new_feature", 0.9, [a, b, c, e], {a[:12], b[:12]}, ["x"]),
           semantic.FeatureDraft("C", "dc", "refactor", 0.6, [d, e, f], set(), ["y"])]
    report = incremental.inherit_ids(old, new)
    assert new[0].id == "f-1"            # Jaccard 3/4 with old A
    assert new[1].id == "f-2"            # old B is fully absorbed (containment >= 0.8) -> keeps its id
    assert report == {"inherited": 2, "new": 0, "deprecated": 0}


def test_daily_validate_requires_full_coverage():
    from src.features import incremental
    recs = [_rec(f"{i:08x}", ["x"]) for i in range(3)]
    good = {"assignments": [{"sha": r["sha"][:12], "to": "new", "role": "core"} for r in recs],
            "new_features": [{"name": "N", "definition": "d", "kind": "new_feature",
                              "shas": [r["sha"][:12] for r in recs]}]}
    feats = [{"id": "f-1"}, {"id": "f-triton-v3.9.0..HEAD-P016"}]
    assert incremental._validate(good, recs, {"f-1", feats[1]["id"]}, feats) is None
    partial = {"assignments": [{"sha": recs[0]["sha"][:12], "to": "other", "role": "related"}],
               "new_features": []}
    assert "exactly once" in incremental._validate(partial, recs, {"f-1"}, feats)
    bad_to = {"assignments": [{"sha": r["sha"][:12], "to": "f-9", "role": "core"} for r in recs],
              "new_features": []}
    assert "unknown feature id" in incremental._validate(bad_to, recs, {"f-1"}, feats)
    # handles and shorthands resolve to the full id
    assert incremental._resolve_id("#1", feats) == feats[1]["id"]
    assert incremental._resolve_id("P016", feats) == feats[1]["id"]
    assert incremental._resolve_id("f-1", feats) == "f-1"
