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


# --------------------------------------------------------------------------- review round 1 (R02)

def test_area_key_normalises_case_space_punctuation_and_typos():
    from src.features.titles import area_key
    assert area_key("BACKEND") == area_key("Backend") == area_key("BAKCEND") == area_key(" backend ")
    assert area_key("BC Breaking") == area_key("BC-Breaking") == area_key("bc_breaking")
    assert area_key("ConSan") == area_key("CONSAN")
    assert area_key(None) is None and area_key("") is None
    assert area_key("AMD") != area_key("NVIDIA")


def test_triage_does_not_skip_backend_sources_or_headers():
    from src.features.analysis import triage
    from src.features.config import get_project
    cfg = get_project("triton")
    nvidia = {"files": [{"path": "third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp"}]}
    header = {"files": [{"path": "include/triton/Dialect/TritonGPU/IR/TritonGPUOps.td"}, {"path": "lib/Dialect/x.cc"}]}
    cmake = {"files": [{"path": "cmake/llvm-build-info.json"}]}
    tests = {"files": [{"path": "python/test/unit/test_x.py"}, {"path": "docs/foo.md"}]}
    assert triage(cfg, nvidia)["skip"] is False
    assert triage(cfg, header)["skip"] is False
    assert triage(cfg, cmake)["skip"] is False          # analysed; the LLM files it as infra
    assert triage(cfg, tests)["skip"] is True
    assert triage(cfg, nvidia)["hardware_specific"] is True


def test_registry_files_never_create_edges():
    a, b = "aaaa0000", "bbbb1111"
    recs = [_rec(a, ["python/src/passes.cc"], "X", "2026-09-01"),
            _rec(b, ["python/src/passes.cc", "lib/Dialect/Gluon/n.cc"], "X", "2026-09-02")]
    edges, n_weak = clustering.build_edges(recs, clustering.Params(), with_stats=True)
    assert edges == [] and n_weak == 0                 # python/src is no directory signal either


def test_weak_edges_link_isolated_commits_of_the_same_backend_dir():
    a, b, c, d = "aaaa0000", "bbbb1111", "cccc2222", "dddd3333"
    recs = [
        _rec(a, ["third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp"], "NVIDIA", "2026-09-01"),
        _rec(b, ["third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/MatmulOpToLLVM.cpp"], "nvidia", "2026-09-20"),
        _rec(c, ["third_party/amd/lib/TritonAMDGPUToLLVM/LoadStoreOpToLLVM.cpp"], "AMD", "2026-09-05"),
        _rec(d, ["third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/Other.cpp"], "NVIDIA", "2026-12-01"),
    ]
    edges, n_weak = clustering.build_edges(recs, clustering.Params(), with_stats=True)
    pairs = {tuple(sorted((x, y))) for x, y, _ in edges}
    assert (a, b) in pairs and n_weak == 1              # same dir, same area key, within 60 days
    assert (a, c) not in pairs                         # different backend
    assert (a, d) not in pairs and (b, d) not in pairs  # outside the window
    _, stats = clustering.precluster(recs)
    assert stats["isolated_nodes"] == 2 and stats["weak_edges"] == 1


def test_parts_from_split_dedupes_honours_other_and_reports_leftovers():
    recs = [_rec(f"{i:08x}", ["lib/a/b/c.cc"]) for i in range(6)]
    rmap = {r["sha"]: r for r in recs}
    sha12 = semantic._sha12_map(recs)
    s = lambda i: recs[i]["sha"][:12]  # noqa: E731
    d = semantic.FeatureDraft("Big", "def", "improvement", 0.8, [r["sha"] for r in recs], set(), ["c001"])
    data = {"parts": [{"name": "Part A", "definition": "da", "kind": "perf", "shas": [s(0), s(1), s(0)], "core": [s(0)]},
                      {"name": "Part B", "definition": "db", "shas": [s(2), s(3)]}],
            "other": [s(4)]}
    other: dict = {}
    parts, leftover = semantic._parts_from_split(data, d, sha12, rmap, other)
    assert [p.name for p in parts] == ["Part A", "Part B"]
    assert parts[0].shas == [recs[0]["sha"], recs[1]["sha"]]        # listed once, not twice
    assert parts[0].core == {s(0)} and parts[0].kind == "perf"
    assert len(parts[1].core) == 1                                  # fallback core: largest third, not everything
    assert parts[1].kind == "improvement"                           # inherits the parent's kind
    assert other == {recs[4]["sha"]: "X"} and leftover == [recs[5]["sha"]]


def test_apply_ops_rejects_merge_beyond_cap_and_on_area_alone():
    recs = [_rec(f"{i:08x}", [f"lib/x{i}/y/z.cc"], "NVIDIA", "2026-09-01") for i in range(70)]
    rmap = {r["sha"]: r for r in recs}
    sha12 = semantic._sha12_map(recs)
    big0 = semantic.FeatureDraft("NVIDIA redux lowering", "d", "perf", 0.8, [r["sha"] for r in recs[:35]], set(), ["c1"])
    big1 = semantic.FeatureDraft("NVIDIA Blackwell MMA", "d", "perf", 0.8, [r["sha"] for r in recs[35:]], set(), ["c2"])
    drafts, _ = semantic._apply_ops([{"op": "merge", "features": [0, 1], "name": "NVIDIA stuff", "definition": "d"}],
                                    [big0, big1], {}, rmap, sha12)
    assert [x.name for x in drafts] == ["NVIDIA redux lowering", "NVIDIA Blackwell MMA"]   # > 60 commits
    small = recs[:6]
    rmap2 = {r["sha"]: r for r in small}
    d0 = semantic.FeatureDraft("AMD LDS fixes", "d", "improvement", 0.8, [r["sha"] for r in small[:3]], set(), ["c1"])
    d1 = semantic.FeatureDraft("AMD TDM async copy", "d", "new_feature", 0.8, [r["sha"] for r in small[3:]], set(), ["c2"])
    for r in small:
        r["area"] = "AMD"
    drafts, _ = semantic._apply_ops([{"op": "merge", "features": [0, 1], "name": "AMD", "definition": "d"}],
                                    [d0, d1], {}, rmap2, sha12)
    assert [x.name for x in drafts] == ["AMD LDS fixes", "AMD TDM async copy"]   # same [Area] is no reason


def test_merge_same_name_merges_near_twins_sharing_dirs():
    recs = [_rec(f"{i:08x}", [f"third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/f{i}.cpp"]) for i in range(3)]
    recs += [_rec(f"{i:08x}", [f"third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/g{i}.cpp"]) for i in range(3, 6)]
    rmap = {r["sha"]: r for r in recs}
    a = semantic.FeatureDraft("NVIDIA Rubin and Blackwell support", "da", "new_feature", 0.8,
                              [r["sha"] for r in recs[:3]], set(), ["c1"])
    b = semantic.FeatureDraft("NVIDIA Blackwell/Rubin Hardware Support", "db", "hardware_specific", 0.8,
                              [r["sha"] for r in recs[3:]], set(), ["c2"])
    out = semantic.merge_same_name([a, b], rmap)
    assert len(out) == 1 and len(out[0].shas) == 6       # similarity 0.75 + shared backend dirs
    for r in recs[3:]:
        r["files"] = [{"path": f"lib/unrelated/{r['sha'][:2]}.cc", "status": "M", "additions": 1, "deletions": 0}]
    c = semantic.FeatureDraft("NVIDIA Rubin and Blackwell support", "da", "new_feature", 0.8,
                              [r["sha"] for r in recs[:3]], set(), ["c1"])
    d = semantic.FeatureDraft("NVIDIA Blackwell/Rubin Hardware Support", "db", "hardware_specific", 0.8,
                              [r["sha"] for r in recs[3:]], set(), ["c2"])
    assert len(semantic.merge_same_name([c, d], rmap)) == 2   # same names, nothing structurally shared -> left to the model


def test_revert_follows_the_original_commit():
    recs = [_rec(f"{i:08x}", ["lib/a/b/c.cc"]) for i in range(4)]
    rmap = {r["sha"]: r for r in recs}
    recs[0]["pr"] = 1001
    recs[1]["title"], recs[1]["pr"] = 'Revert "[NVIDIA] Do thing (#1001)"', 1002
    recs[2]["title"], recs[2]["pr"] = 'Reland "[NVIDIA] Do thing (#1001)"', 1003
    d0 = semantic.FeatureDraft("Thing", "d", "new_feature", 0.8, [recs[0]["sha"]], {recs[0]["sha"][:12]}, ["c1"])
    d1 = semantic.FeatureDraft("Other feature", "d", "improvement", 0.8, [recs[1]["sha"], recs[3]["sha"]], set(), ["c2"])
    other = {recs[2]["sha"]: "X"}
    assert semantic.follow_reverts([d0, d1], other, rmap) == 2
    assert set(d0.shas) == {recs[0]["sha"], recs[1]["sha"], recs[2]["sha"]}
    assert d0.core == {recs[0]["sha"][:12]}             # followers are related, not core
    assert d1.shas == [recs[3]["sha"]] and other == {}


def test_prune_moves_unlinked_related_to_other():
    recs = [_rec("aaaa0000", ["python/triton/runtime/autotuner.py"]),
            _rec("bbbb1111", ["python/triton/runtime/helpers.py"]),
            _rec("cccc2222", ["third_party/nvidia/backend/driver.c"], "BACKEND"),
            _rec("dddd3333", ["third_party/nvidia/backend/driver.c"], "BACKEND"),
            _rec("eeee4444", ["python/test/unit/runtime/test_autotuner.py"], "python/test")]
    recs[3]["title"], recs[3]["pr"] = 'Revert "x (#9)"', 10
    rmap = {r["sha"]: r for r in recs}
    d = semantic.FeatureDraft("Autotuner", "d", "improvement", 0.8, [r["sha"] for r in recs],
                              {recs[0]["sha"][:12]}, ["c1"])
    other: dict = {}
    out = semantic.prune_unlinked_related([d], other, rmap)
    assert out[0].shas == [recs[0]["sha"], recs[1]["sha"], recs[3]["sha"]]   # same dir kept, revert exempt
    assert set(other) == {recs[2]["sha"], recs[4]["sha"]}  # unrelated backend fix and unlinked test -> other


def test_grab_bag_name_patterns():
    hit = ["AMD backend fixes and optimizations", "AMD and NVIDIA hardware-specific lowering",
           "AMD LLVM pinned updates", "Miscellaneous small fixes", "Python Autotuner and Test Fixes",
           "Frontend language and Gluon updates", "AMD backend codegen fixes",
           "NVIDIA runtime updates", "compiler cleanups", "AMD codegen correctness fixes"]
    miss = ["AMD LDS and barrier fixes", "GSan Multi-CTA and GDC Support",
            "Concurrency Sanitizer (ConSan) Enhancements", "Build system and packaging",
            "Gluon cache policy attributes", "NVIDIA reductions and redux enablement",
            "AMD LDS and barrier fixes", "Interpreter numerical fidelity fixes",
            "Shared memory aliasing & call lowering fixes", "NVIDIA backend correctness fix"]
    assert all(semantic._GRAB_BAG_NAME.search(n) for n in hit), [n for n in hit if not semantic._GRAB_BAG_NAME.search(n)]
    assert not [n for n in miss if semantic._GRAB_BAG_NAME.search(n)]


def test_compare_assignments_co_assignment():
    from src.features import metrics
    a = {"1": "f1", "2": "f1", "3": "f1", "4": "f2", "5": "other-x"}
    b = {"1": "g1", "2": "g1", "3": "g2", "4": "g2", "5": "other-y", "6": "g3"}
    r = metrics.compare_assignments(a, b)
    assert r["commits"] == 5 and r["pairs_a"] == 3 and r["pairs_b"] == 2 and r["shared_pairs"] == 1
    assert r["jaccard"] == 0.25 and r["features_a"] == 2 and r["features_b"] == 2   # "6" is not common


def test_revert_regex_accepts_area_tags_and_variants():
    for t in ('Revert "[NVIDIA] Do thing (#10936)"', "[BACKEND] Reland CUDA 13 ptxas for Hopper (#12035)",
              "[BAKCEND] Revert inline assembly side-effect deduplication (#11564)", "Reapply foo (#1)",
              "Partially revert #10516", "[AMD] Re-land TDM (#7)"):
        assert semantic._REVERT_RE.match(t), t
    for t in ("[NVIDIA] Avoid revert of layout (#2)", "Fix relanding logic (#3)", "Remove reverted test (#4)"):
        assert not semantic._REVERT_RE.match(t), t


def test_prompt_builders_format():
    """Every prompt builder is a pure function; a format error here must never cost an LLM run."""
    items = ["草案 d001：A（3 个 commit）", "草案 d002：B（40 个 commit）"]
    text = semantic._selfcheck_prompt(items, [(0, 1, "共同目录 x")], [3, 40], 30)
    assert '{"ops": []}' in text and "(0, 1)" in text
    assert "下标 1（40 个 commit）" in text and "下标 0" not in text
    text = semantic._selfcheck_prompt(items, None, [3, 5], 30)
    assert "本轮不要执行 merge" in text and "（无）" in text
    p = semantic._prompt("v3.8.0..v3.9.0", 684, ["簇 c001：2 个 commit"], 10, 27, "triton")
    assert '"features"' in p and "10~27" in p and "簇 c001" in p
    m = semantic._merge_prompt("v3.8.0..v3.9.0", ["草案 d001"], 10, 27)
    assert '"clusters"' in m and "10~27" in m
    d = semantic.FeatureDraft("Big", "def", "improvement", 0.8, [], set(), ["c1"])
    sp = semantic._split_prompt(d, {}, 2, 4, 40)
    assert '"parts"' in sp and "2~4" in sp
    from src.features import analysis
    cards = [analysis._card(_rec("aaaa0000", ["lib/x.cc"]))]
    up = analysis._user_prompt(cards, True)
    assert '"commits"' in up and "ascend_relevance" in up and "aaaa0000" in up


def test_cluster_records_end_to_end_with_scripted_model(monkeypatch, tmp_path):
    """Grouping -> self-check -> de-dup -> clean-up -> materialise with a scripted model, so a
    prompt-format or flow error surfaces here instead of after ten minutes of paid calls."""
    import json
    import re
    from src.features import config
    from src.features.llm import LLMResult
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    cfg = config.ProjectConfig(name="t", repo="o/t", clone=tmp_path, remote="upstream",
                               main_branch="main", has_ascend_analysis=True)
    recs = []
    for theme in range(5):
        for i in range(5):
            recs.append(_rec(f"{theme:04x}{i:04x}", [f"lib/theme{theme}/core.cc", f"lib/theme{theme}/p{i % 3}.cpp"],
                             area=f"T{theme}", day=f"2026-09-{i + 1:02d}"))
    seen: list[str] = []

    def fake_chat_json(messages, model, **kw):
        prompt = messages[-1]["content"]
        res = LLMResult("{}", model, {"prompt_tokens": 1, "completion_tokens": 1})
        if prompt.startswith("下面是 Triton 编译器"):
            seen.append("group")
            ids = sorted(set(re.findall(r"簇 (c\d+)", prompt)))
            feats = [{"name": f"Theme {n}", "definition": "d", "kind": "new_feature", "clusters": [c], "core": []}
                     for n, c in enumerate(ids)]
            return {"features": feats, "other_clusters": [], "moves": []}, res
        if prompt.startswith("下面是自动聚类得到的特性列表"):
            seen.append("selfcheck")
            return {"ops": []}, res
        if '"decisions"' in prompt:
            seen.append("dedup")
            return {"decisions": []}, res
        raise AssertionError("unexpected prompt: " + prompt[:80])

    monkeypatch.setattr(semantic, "chat_json", fake_chat_json)
    result = semantic.cluster_records(cfg, "r", recs, clustering.Params(hub_df_max=100), selfcheck_rounds=2)
    assert seen[0] == "group" and "selfcheck" in seen
    assert len(result.features) == 5 and not result.other
    assert all(len(d.shas) == 5 for d in result.features)
    out = semantic.materialize(cfg, "r", "a" * 40, "b" * 40, result, recs)
    assert out["features"] == 5 and out["other"] == 0
    idx = json.loads((cfg.features_dir / "ranges" / "r" / "index.json").read_text())
    assert len(idx["features"]) == 3 + 2 and idx["other_bucket"]["count"] == 0
    ledger = json.loads(cfg.assignments_file.read_text())
    assert len(ledger["assignments"]) == 25


def test_rescue_stranded_series_with_scripted_model(monkeypatch):
    """A whole [GSan] series in other, with no feature covering the tag, gets one explicit decision."""
    from src.features.config import get_project
    from src.features.llm import LLMResult
    gsan = [_rec(f"{i:08x}", [f"lib/gsan/f{i % 3}.cc"], "GSan", f"2026-09-{i % 28 + 1:02d}") for i in range(10)]
    rest = [_rec(f"{i:08x}", ["lib/other/x.cc"], "X", "2026-09-01") for i in range(10, 16)]
    recs = gsan + rest
    rmap = {r["sha"]: r for r in recs}
    d = semantic.FeatureDraft("Other feature", "def", "improvement", 0.8,
                              [r["sha"] for r in rest], {rest[0]["sha"][:12]}, ["c1"])
    other = {r["sha"]: "GSan" for r in gsan}
    assert semantic._stranded_series([d], other, rmap) == [sorted((r["sha"] for r in gsan), key=lambda s: (rmap[s]["date"], s))]
    # a feature whose core carries the tag means the series is not stranded
    d2 = semantic.FeatureDraft("GSan", "def", "new_feature", 0.8, [r["sha"] for r in gsan[:2]],
                               {gsan[0]["sha"][:12]}, ["c2"])
    assert semantic._stranded_series([d, d2], other, rmap) == []

    def fake(messages, model, **kw):
        prompt = messages[-1]["content"]
        assert "GSan" in prompt and "Other feature" in prompt
        return ({"new": {"name": "GSan sanitizer", "definition": "d", "kind": "new_feature",
                         "core": [gsan[0]["sha"][:12]]},
                 "assignments": [{"sha": r["sha"][:12], "to": "new"} for r in gsan[:8]]
                                + [{"sha": gsan[8]["sha"][:12], "to": 0}, {"sha": gsan[9]["sha"][:12], "to": "other"}]},
                LLMResult("{}", model, {"prompt_tokens": 1, "completion_tokens": 1}))

    monkeypatch.setattr(semantic, "chat_json", fake)
    drafts = [d]
    report = semantic.rescue_stranded_series(get_project("triton"), drafts, other, rmap)
    assert len(drafts) == 2 and drafts[1].name == "GSan sanitizer" and len(drafts[1].shas) == 8
    assert drafts[1].core == {gsan[0]["sha"][:12]}
    assert len(drafts[0].shas) == 7 and gsan[8]["sha"] in drafts[0].shas   # attached to the existing feature
    assert list(other) == [gsan[9]["sha"]]                                   # truly misc stays
    assert report == {"GSan (10)": "8 -> new feature, 1 -> existing, 1 stay in other"}
