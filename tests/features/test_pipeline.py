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
    assert "atomic" in semantic._validate_grouping(bad_move, ids, sha12)   # clusters cannot be split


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
    assert [d.name for d in drafts] == ["AB", "C2"]          # self-check splits are ignored since R04
    ab = drafts[0]
    assert ab.shas == [r["sha"] for r in recs[:5]]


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
    recs[3]["title"], recs[3]["pr"] = 'Revert "[NVIDIA] Other thing"', 1004     # quoted title, no PR number
    recs[3]["desc"] = "Other thing"
    recs[0]["desc"] = "Do thing"
    d0 = semantic.FeatureDraft("Thing", "d", "new_feature", 0.8, [recs[0]["sha"]], {recs[0]["sha"][:12]}, ["c1"])
    d1 = semantic.FeatureDraft("Other feature", "d", "improvement", 0.8, [recs[1]["sha"], recs[3]["sha"]], set(), ["c2"])
    other = {recs[2]["sha"]: "X"}
    by_pr, by_desc = semantic.revert_index(rmap)
    assert semantic.revert_target(recs[3], by_pr, by_desc) is None      # no original "Other thing" in range
    assert semantic.follow_reverts([d0, d1], other, rmap) == 2
    assert set(d0.shas) == {recs[0]["sha"], recs[1]["sha"], recs[2]["sha"]}
    assert d0.core == {recs[0]["sha"][:12]}             # followers are related, not core
    assert d1.shas == [recs[3]["sha"]] and other == {}
    # quoted title with the original present in the range
    recs[3]["title"] = 'Revert "[NVIDIA] Do thing (#1001)"'
    assert semantic.revert_target(recs[3], by_pr, by_desc) == recs[0]["sha"]
    recs[3]["title"] = '[BACKEND] Revert "[NVIDIA] Do thing"'
    assert semantic.revert_target(recs[3], by_pr, by_desc) == recs[0]["sha"]   # tags + no PR number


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
    out, demoted = semantic.prune_unlinked_related([d], other, rmap)
    assert demoted == 0 and out[0].shas == [recs[0]["sha"], recs[1]["sha"], recs[3]["sha"]]   # same dir kept, revert exempt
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
        prompt = next((m["content"] for m in messages if m["role"] == "user"), messages[-1]["content"])
        res = LLMResult("{}", model, {"prompt_tokens": 1, "completion_tokens": 1})
        if prompt.startswith("下面是 Triton 编译器"):
            seen.append("group")
            ids = sorted(set(re.findall(r"簇 (c\d+)", prompt)))
            feats = [{"name": f"Theme {n}", "definition": "d", "kind": "new_feature", "clusters": [c], "core": []}
                     for n, c in enumerate(ids[:-1])]                   # the last cluster goes to other ...
            return {"features": feats, "other_clusters": ids[-1:], "moves": []}, res   # ... in every run
        if prompt.startswith("下面是自动聚类得到的特性列表"):
            seen.append("selfcheck")
            return {"ops": []}, res
        if prompt.startswith("下面这些特性的提交集合在多轮共识后"):
            seen.append("refresh")
            return {"features": []}, res
        if '"decisions"' in prompt:
            seen.append("dedup")
            return {"decisions": []}, res
        raise AssertionError("unexpected prompt: " + prompt[:80])

    monkeypatch.setattr(semantic, "chat_json", fake_chat_json)
    result = semantic.cluster_records(cfg, "r", recs, clustering.Params(hub_df_max=100), selfcheck_rounds=2)
    assert seen.count("group") >= 3 and "selfcheck" not in seen   # Step B: 3 groupings, deterministic consensus, no noisy selfcheck
    assert result.stats["groupings"] == 3 and result.stats["consensus_units"] == 4
    assert result.stats["consensus_clusters_dropped_by_vote"] == 1
    assert len(result.features) == 4 and len(result.other) == 5                  # other in every run -> stays in other
    assert all(len(d.shas) == 5 for d in result.features)
    out = semantic.materialize(cfg, "r", "a" * 40, "b" * 40, result, recs)
    assert out["features"] == 4 and out["other"] == 5
    idx = json.loads((cfg.features_dir / "ranges" / "r" / "index.json").read_text())
    assert len(idx["features"]) == 4 and idx["other_bucket"]["count"] == 5
    ledger = json.loads(cfg.assignments_file.read_text())
    assert len(ledger["assignments"]) == 25


def test_consensus_groups_majority_and_avg_linkage():
    cmap = {f"c{i}": clustering.Cluster(f"c{i}", [f"{i:08x}" * 5, f"{i + 10:08x}" * 5], "", "") for i in range(1, 7)}
    # 3 runs:
    # - c1+c2 together in 2/3 -> merged into one group
    # - c3 together with c1+c2 in only 1/3 -> stays separate, appears in ambiguous pairs
    # - c4 in a feature in 2/3 -> kept; c5 in only 1/3 -> dropped to other; c6 in 0/3 -> dropped to other
    run1 = {"features": [{"name": "F1", "definition": "d", "clusters": ["c1", "c2", "c3"]},
                         {"name": "F4", "definition": "d", "clusters": ["c4"]}], "other_clusters": ["c5", "c6"]}
    run2 = {"features": [{"name": "G1", "definition": "d", "clusters": ["c1", "c2"]},
                         {"name": "G3", "definition": "d", "clusters": ["c3", "c4"]}], "other_clusters": ["c5", "c6"]}
    run3 = {"features": [{"name": "H1", "definition": "d", "clusters": ["c1"]},
                         {"name": "H2", "definition": "d", "clusters": ["c2"]},
                         {"name": "H3", "definition": "d", "clusters": ["c3", "c5"]}], "other_clusters": ["c4", "c6"]}
    groups, ambiguous, votes = semantic.consensus_groups([run1, run2, run3], cmap)
    assert groups == [["c1", "c2"], ["c3"], ["c4"]]          # c5 (1/3) and c6 (0/3) voted to other
    assert votes == {"c1": 3, "c2": 3, "c3": 3, "c4": 2, "c5": 1, "c6": 0}
    amb_pairs = {(i, j) for i, j, _ in ambiguous}
    assert amb_pairs == {(0, 1), (1, 2)}                      # (c1+c2, c3) in run1; (c3, c4) in run2
    merged = semantic._merge_consensus_groups(groups, [(1, 2)], cmap)
    assert merged == [["c1", "c2"], ["c3", "c4"]]
    assert semantic.consensus_range(684) == (15, 32) and semantic.consensus_range(25) == (5, 8)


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
    series = semantic._stranded_series([d], other, rmap)
    labels = {why for why, _ in series}
    assert labels == {"都带着 [GSan] 标签", "都改动了目录 lib/gsan"}      # same dir AND same tag
    assert all(len(shas) == 10 for _, shas in series)
    # a feature whose core carries the tag means the tag series is not stranded
    d2 = semantic.FeatureDraft("GSan", "def", "new_feature", 0.8, [r["sha"] for r in gsan[:2]],
                               {gsan[0]["sha"][:12]}, ["c2"])
    assert semantic._stranded_series([d, d2], other, rmap) == []

    def fake(messages, model, **kw):
        prompt = messages[-1]["content"]
        assert "GSan" in prompt and "Other feature" in prompt and "不是特性" in prompt
        return ({"new": {"name": "GSan sanitizer", "definition": "d", "kind": "new_feature",
                         "core": [gsan[0]["sha"][:12]]},
                 "assignments": [{"sha": r["sha"][:12], "to": "new"} for r in gsan[:8]]
                                + [{"sha": gsan[8]["sha"][:12], "to": 0}, {"sha": gsan[9]["sha"][:12], "to": "other"}]},
                LLMResult("{}", model, {"prompt_tokens": 1, "completion_tokens": 1}))

    monkeypatch.setattr(semantic, "chat_json", fake)
    drafts = [d]
    report, _usage = semantic.rescue_stranded_series(get_project("triton"), drafts, other, rmap)
    assert len(drafts) == 2 and drafts[1].name == "GSan sanitizer" and len(drafts[1].shas) == 8
    assert drafts[1].core == {gsan[0]["sha"][:12]}
    assert len(drafts[0].shas) == 7 and gsan[8]["sha"] in drafts[0].shas   # attached to the existing feature
    assert list(other) == [gsan[9]["sha"]]                                   # truly misc stays
    assert len(report) == 1 and "8 -> new feature, 1 -> existing, 1 stay in other" in next(iter(report.values()))
    assert next(iter(report)).endswith("(10)")

    # with pre-clusters: a moved commit takes its cluster-mates out of other (clusters stay atomic)
    # unless the model gave the mate an explicit destination (R05 F-037: an explicit "other" wins)
    other = {r["sha"]: "GSan" for r in gsan}
    drafts = [semantic.FeatureDraft("Other feature", "def", "improvement", 0.8,
                                    [r["sha"] for r in rest], {rest[0]["sha"][:12]}, ["c1"])]
    cmap = {"c009": clustering.Cluster("c009", [gsan[8]["sha"], gsan[9]["sha"]], "", "")}
    monkeypatch.setattr(semantic, "chat_json", fake)
    semantic.rescue_stranded_series(get_project("triton"), drafts, other, rmap, cmap)
    # the two mates got different explicit destinations -> unified to other (tie: conservative)
    assert gsan[8]["sha"] not in drafts[0].shas and gsan[9]["sha"] not in drafts[0].shas
    assert gsan[8]["sha"] in other and gsan[9]["sha"] in other
    other = {r["sha"]: "GSan" for r in gsan}
    drafts = [semantic.FeatureDraft("Other feature", "def", "improvement", 0.8,
                                    [r["sha"] for r in rest], {rest[0]["sha"][:12]}, ["c1"])]
    monkeypatch.setattr(semantic, "chat_json", lambda messages, model, **kw: (
        {"new": None, "assignments": [{"sha": gsan[8]["sha"][:12], "to": 0}]},            # mate not mentioned
        LLMResult("{}", model, {"prompt_tokens": 1, "completion_tokens": 1})))
    semantic.rescue_stranded_series(get_project("triton"), drafts, other, rmap, cmap)
    assert gsan[9]["sha"] in drafts[0].shas and gsan[9]["sha"] not in other   # ... then the mate follows

    # a rescued "feature" that is pure CI/build noise goes back to other
    ci = [_rec(f"aa{i:04x}", [".github/workflows/ci.yml", "cmake/llvm-build-info.json"], "CI", "2026-09-01") for i in range(8)]
    rest2 = [_rec(f"bb{i:04x}", ["lib/other/x.cc"], "X", "2026-09-01") for i in range(30)]   # CI stays a rare tag
    recs2 = ci + rest2
    rmap2 = {r["sha"]: r for r in recs2}
    drafts2 = [semantic.FeatureDraft("Other feature", "def", "improvement", 0.8, [r["sha"] for r in rest2], set(), ["c1"])]
    other2 = {r["sha"]: "CI" for r in ci}
    monkeypatch.setattr(semantic, "chat_json", lambda messages, model, **kw: (
        {"new": {"name": "CI warmup", "definition": "d", "kind": "infra_docs_tests"},
         "assignments": [{"sha": r["sha"][:12], "to": "new"} for r in ci]},
        LLMResult("{}", model, {"prompt_tokens": 1, "completion_tokens": 1})))
    report2, _ = semantic.rescue_stranded_series(get_project("triton"), drafts2, other2, rmap2, None, set(), set())
    assert len(drafts2) == 1 and len(other2) == 8 and "back to other" in next(iter(report2.values()))


# --------------------------------------------------------------------------- review round 3 (R04): structural prior

def _themed(n_themes=4, per=3, prefix="lib/theme"):
    recs = []
    for t in range(n_themes):
        for i in range(per):
            recs.append(_rec(f"{t:04x}{i:04x}", [f"{prefix}{t}/core.cc", f"{prefix}{t}/p{i}.cpp"], area=f"T{t}",
                             day=f"2026-09-{i + 1:02d}"))
    return recs


def test_clusters_carry_community_and_cross_cluster_links():
    recs = _themed(3, 3)
    recs[3]["files"] += [{"path": "lib/theme0/core.cc", "status": "M", "additions": 1, "deletions": 0},
                         {"path": "lib/theme0/p0.cpp", "status": "M", "additions": 1, "deletions": 0}]   # one tight bridge
    clusters, stats = clustering.precluster(recs, clustering.Params(hub_df_max=100))
    assert all(c.community >= 0 for c in clusters) and len(clusters) == 3   # cliques stay separate
    holder = {s: c.cluster_id for c in clusters for s in c.shas}
    links = clustering.cluster_links(recs, clusters, clustering.Params(hub_df_max=100, weak_weight=0.0))
    assert set(links) == {tuple(sorted((holder["00000000"], holder["00010000"])))}
    link = links[next(iter(links))]
    assert link["edges"] == 3 and link["max_weight"] >= 1.0 and "lib/theme0/core.cc" in link["files"]  # one edge per theme-0 commit


def test_validate_grouping_is_hard_checks_only():
    recs = [_rec(f"{i:08x}", ["x"]) for i in range(5)]
    sha12 = semantic._sha12_map(recs)
    clusters = _cl([recs[0]["sha"]], [recs[1]["sha"]], [recs[2]["sha"]], [recs[3]["sha"]], [recs[4]["sha"]])
    ids = set(clusters)
    ok = {"features": [{"name": "A", "definition": "d", "clusters": ["c001", "c002"]},
                       {"name": "B", "definition": "d", "clusters": ["c003", "c004", "c005"]}],
          "other_clusters": []}
    assert semantic._validate_grouping(ok, ids, sha12) is None
    with_moves = {"features": [{"name": "A", "definition": "d", "clusters": sorted(ids)}],
                  "moves": [{"sha": recs[0]["sha"][:12], "to": 0}]}
    assert "atomic" in semantic._validate_grouping(with_moves, ids, sha12)
    missing = {"features": [{"name": "A", "definition": "d", "clusters": ["c001"]}], "other_clusters": ["c002"]}
    assert "not assigned" in semantic._validate_grouping(missing, ids, sha12)
    # a leftover 'separate' list is ignored (there is no community constraint any more)
    leftover = dict(ok, separate=[{"clusters": ["c001", "c002"], "reason": "x"}])
    assert semantic._validate_grouping(leftover, ids, sha12) is None
    notes = semantic._repair_grouping(leftover, ids, sha12)
    assert "separate" not in leftover and notes == []


def _linked_fixture():
    """Three clusters: a and b share a file with a strong edge (max weight >= 1.3),
    c is only loosely tied to a (one edge at the threshold)."""
    recs = _themed(3, 2)
    rmap = {r["sha"]: r for r in recs}
    clusters, _ = clustering.precluster(recs, clustering.Params(hub_df_max=100))
    cmap = {c.cluster_id: c for c in clusters}
    a, b, c = (clusters[i].cluster_id for i in range(3))
    links = {(a, b): {"edges": 3, "max_weight": 1.5, "files": ["lib/x/a.cc"]},
             (a, c): {"edges": 1, "max_weight": 0.7, "files": ["lib/y/b.cc"]}}
    return rmap, cmap, a, b, c, links


def test_link_candidates_rank_strong_pairs_and_skip_weak_ones():
    rmap, cmap, a, b, c, links = _linked_fixture()
    d0 = semantic.FeatureDraft("A", "d", "improvement", 0.8, list(cmap[a].shas), {cmap[a].shas[0][:12]}, [a])
    d1 = semantic.FeatureDraft("B", "d", "improvement", 0.8, list(cmap[b].shas), set(), [b])
    other = {s: "AMD" for s in cmap[c].shas}
    cands = semantic.link_candidates([d0, d1], other, cmap, links)
    assert [x[:2] for x in cands] == [(a, b)]                 # (a, c) is too weak to judge
    d2 = semantic.FeatureDraft("C", "d", "improvement", 0.8, list(cmap[c].shas), set(), [c])
    other = {}
    cands = semantic.link_candidates([d0, d1, d2], other, cmap,
                                     {(a, b): {"edges": 3, "max_weight": 1.5, "files": []},
                                      (b, c): {"edges": 6, "max_weight": 0.8, "files": []},
                                      (a, c): {"edges": 2, "max_weight": 0.7, "files": []}})
    assert [x[:2] for x in cands] == [(a, b), (b, c)]          # strongest edge first, dense pair kept
    # a cluster split over two features (parts of a split) is never a candidate
    d0.cluster_ids, d1.cluster_ids = [a], [a]
    assert semantic.link_candidates([d0, d1], {}, cmap, links) == []


def test_join_linked_moves_whole_clusters_and_keeps_core():
    rmap, cmap, a, b, c, links = _linked_fixture()
    d0 = semantic.FeatureDraft("A", "d", "improvement", 0.8, list(cmap[a].shas), {cmap[a].shas[0][:12]}, [a])
    d1 = semantic.FeatureDraft("B", "d", "improvement", 0.8, list(cmap[b].shas), {cmap[b].shas[0][:12]}, [b])
    other = {s: "AMD" for s in cmap[c].shas}
    joins, moved = semantic._join_linked([d0, d1], other, cmap, {frozenset((a, b)), frozenset((a, c))}, rmap)
    assert joins == 1 and moved == len(cmap[b].shas) + len(cmap[c].shas)
    assert set(d0.shas) == set(cmap[a].shas) | set(cmap[b].shas) | set(cmap[c].shas) and d1.shas == []
    assert d0.core == {cmap[a].shas[0][:12], cmap[b].shas[0][:12]} and not other     # pulled out of other
    assert sorted(d0.cluster_ids) == sorted([a, b, c])
    # a component that already sits in one feature is left alone
    d2 = semantic.FeatureDraft("A", "d", "improvement", 0.8, list(cmap[a].shas) + list(cmap[b].shas), set(), [a, b])
    assert semantic._join_linked([d2], {}, cmap, {frozenset((a, b))}, rmap) == (0, 0)
    # everything in other: nothing to join into
    assert semantic._join_linked([], {s: "AMD" for c_ in (a, b) for s in cmap[c_].shas}, cmap,
                                 {frozenset((a, b))}, rmap) == (0, 0)


def test_resolve_linked_pairs_with_scripted_model(monkeypatch):
    from src.features.llm import LLMResult
    rmap, cmap, a, b, c, links = _linked_fixture()
    recs4 = _themed(4, 2)
    prompts = []

    def fake(messages, model, **kw):
        prompt = messages[-1]["content"]
        prompts.append(prompt)
        assert "逐对判断" in prompt and "same_theme" in prompt
        # the model answers only one of the two pairs; the unanswered pair counts as 'different'
        return {"decisions": [{"pair": [a, b], "same_theme": True}]}, \
               LLMResult("{}", model, {"prompt_tokens": 7, "completion_tokens": 3})

    monkeypatch.setattr(semantic, "chat_json", fake)
    monkeypatch.setattr(semantic, "LINK_PAIR_BATCH", 2)
    d0 = semantic.FeatureDraft("A", "d", "improvement", 0.8, list(cmap[a].shas), set(), [a])
    d1 = semantic.FeatureDraft("B", "d", "improvement", 0.8, list(cmap[b].shas), set(), [b])
    other = {s: "AMD" for s in cmap[c].shas}
    links2 = {(a, b): {"edges": 3, "max_weight": 1.5, "files": ["lib/x/a.cc"]},
              (a, c): {"edges": 4, "max_weight": 1.4, "files": []}}
    stats, usage = semantic.resolve_linked_pairs(None, [d0, d1], other, cmap, links2, rmap)
    assert stats["link_pairs_judged"] == 2 and stats["link_pairs_same"] == 1 and stats["link_joins"] == 1
    assert stats["link_moved_commits"] == len(cmap[b].shas) and set(d0.shas) == set(cmap[a].shas) | set(cmap[b].shas)
    assert usage == {"prompt_tokens": 7, "completion_tokens": 3, "calls": 1}
    assert len(prompts) == 1 and "other（未归属）" in prompts[0] and f"特性 'A'" in prompts[0]
    assert recs4                      # (fixture kept for readability of the test module)
    assert semantic.resolve_linked_pairs(None, [], {}, cmap, {}, rmap)[0]["link_pairs_judged"] == 0


def test_bucket_kind_structural_tests():
    infra = [_rec(f"aaaa{i:04d}", ["cmake/llvm-build-info.json", ".github/workflows/ci.yml"], "CI", "2026-09-01") for i in range(4)]
    code = [_rec(f"bbbb{i:04d}", [f"lib/x{i}/a.cc", f"lib/x{i}/b.cc"], "X", "2026-09-01") for i in range(4)]
    unrelated = [_rec(f"cccc{i:04d}", [f"lib/u{i}/only{i}.cc"], f"U{i}", "2026-09-01") for i in range(12)]
    recs = infra + code + unrelated
    rmap = {r["sha"]: r for r in recs}
    hubs: set = set()
    d_infra = semantic.FeatureDraft("LLVM build & pin maintenance", "d", "infra_docs_tests", 0.7,
                                    [r["sha"] for r in infra] + [r["sha"] for r in code], set(), ["c1"])
    assert semantic.bucket_kind(d_infra, rmap, set(), hubs) == "infra"        # half of the commits are pure build noise
    d_bucket = semantic.FeatureDraft("Lowering micro-optimizations", "d", "perf", 0.7,
                                     [r["sha"] for r in unrelated], set(), ["c2"])
    assert semantic.bucket_kind(d_bucket, rmap, set(), hubs) == "bucket"      # no pair shares anything
    for r in unrelated:
        r["area"] = "ConSan"                                                  # one rare tag: a tree-wide series
    assert semantic.bucket_kind(d_bucket, rmap, set(), hubs) is None          # ... is not a bucket
    assert semantic._area_share(rmap, d_bucket.shas) == 1.0
    d_ok = semantic.FeatureDraft("Theme", "d", "improvement", 0.7, [r["sha"] for r in code], set(), ["c3"])
    assert semantic.bucket_kind(d_ok, rmap, set(), hubs) is None
    assert semantic._JOINT_NAME.search("Blackwell MMA, TMEM & packed arithmetic")
    assert semantic._JOINT_NAME.search("Pipeliner & loop/thread-locality passes")
    assert semantic._JOINT_NAME.search("Warp reduction, histogram and scan lowering")     # ", " and " and " count
    assert semantic._JOINT_NAME.search("NVIDIA Rubin and Blackwell support")               # observed ...
    assert not semantic._JOINT_NAME.search("Gluon CDNA5 MXFP path")
    # ... but only a structural gap in the core turns a glued name into a forced split (R05 F-022)
    left = [_rec(f"aa10{i:04x}", [f"lib/one/src/a{i}.cc"], "L", "2026-09-01") for i in range(8)]
    right = [_rec(f"bb20{i:04x}", [f"lib/two/src/b{i}.cc"], "R", "2026-09-01") for i in range(8)]
    rmap2 = {r["sha"]: r for r in left + right}
    split_me = semantic.FeatureDraft("Alpha & beta", "d", "improvement", 0.7, [r["sha"] for r in left + right],
                                      {r["sha"][:12] for r in left[:3] + right[:3]}, ["c1", "c2"])
    assert semantic.bucket_kind(split_me, rmap2, set(), set()) == "glued"
    one_theme = semantic.FeatureDraft("Alpha & beta", "d", "improvement", 0.7, [r["sha"] for r in left + right],
                                       {r["sha"][:12] for r in left[:6]}, ["c1", "c2"])
    assert semantic.bucket_kind(one_theme, rmap2, set(), set()) is None      # one connected core: no split
    # R05 F-025 (approved wording): catch-all name + >= 15 commits + core over >= 4 source dirs
    grab = [_rec(f"cc30{i:04x}", [f"lib/g{i}/x{i}.cc", f"lib/shared{i % 3}/y.cc"], "AMD", "2026-09-01") for i in range(16)]
    filler = [_rec(f"ff60{i:04x}", ["lib/f/z.cc"], "X", "2026-09-01") for i in range(60)]    # AMD becomes a *common* area
    rmap3 = {r["sha"]: r for r in grab + filler}
    named = semantic.FeatureDraft("AMD backend fixes and cleanup", "d", "improvement", 0.7, [r["sha"] for r in grab],
                                   {r["sha"][:12] for r in grab[:8]}, ["c3"])
    assert semantic.bucket_kind(named, rmap3, set(), set()) == "bucket"
    tagged = [_rec(f"dd40{i:04x}", [f"lib/g{i}/x{i}.cc"], "ConSan", "2026-09-01") for i in range(16)]
    rmap4 = {r["sha"]: r for r in tagged}
    series = semantic.FeatureDraft("Misc fixes and cleanup", "d", "improvement", 0.7, [r["sha"] for r in tagged],
                                    {r["sha"][:12] for r in tagged[:8]}, ["c4"])
    assert semantic.bucket_kind(series, rmap4, set(), set()) is None        # dominant rare tag vetoes
    # infra_docs_tests share >= 0.6 makes a feature infra even when its files are code
    infra_cat = [_rec(f"ee50{i:04x}", [f"lib/x/{i}.cc"], "X", "2026-09-01", cat="infra_docs_tests") for i in range(5)]
    infra_cat.append(_rec("ee5099", ["lib/x/z.cc"], "X", "2026-09-01"))
    rmap5 = {r["sha"]: r for r in infra_cat}
    assert semantic.bucket_kind(semantic.FeatureDraft("Warmup", "d", "perf", 0.7, [r["sha"] for r in infra_cat], set(), ["c5"]),
                                rmap5, set(), set()) == "infra"


def test_core_audit_demotes_stray_core():
    recs = [_rec("aaaa0000", ["python/triton/runtime/autotuner.py"]),
            _rec("bbbb1111", ["python/triton/runtime/autotuner.py"]),
            _rec("cccc2222", ["python/triton/runtime/helpers.py"]),
            _rec("dddd3333", ["third_party/amd/backend/compiler.py"], "AMD")]
    rmap = {r["sha"]: r for r in recs}
    d = semantic.FeatureDraft("Autotuner", "d", "improvement", 0.8, [r["sha"] for r in recs],
                              {recs[0]["sha"][:12], recs[1]["sha"][:12], recs[3]["sha"][:12]}, ["c1"])
    out, demoted = semantic.prune_unlinked_related([d], {}, rmap)
    assert demoted == 1 and recs[3]["sha"][:12] not in out[0].core          # AMD compiler.py is not autotuner core
    assert set(out[0].shas) == {recs[0]["sha"], recs[1]["sha"], recs[2]["sha"]}   # ... and then pruned as a stray


def test_prune_keeps_pre_clusters_atomic():
    recs = [_rec("aaaa0000", ["python/triton/runtime/autotuner.py"]),
            _rec("bbbb1111", ["python/triton/runtime/autotuner.py"]),            # core: autotuner files
            _rec("cccc2222", ["python/triton/runtime/autotuner.py", "lib/x/only.cc"], "Y"),   # linked through autotuner.py
            _rec("dddd3333", ["lib/x/only.cc"], "Y")]                           # same pre-cluster as cccc, no core link
    rmap = {r["sha"]: r for r in recs}
    d = semantic.FeatureDraft("Autotuner", "d", "improvement", 0.8, [r["sha"] for r in recs],
                              {recs[0]["sha"][:12], recs[1]["sha"][:12]}, ["c1"])
    out, _ = semantic.prune_unlinked_related([d], {}, rmap)                     # without clusters: dddd is a stray
    assert recs[3]["sha"] not in out[0].shas
    d = semantic.FeatureDraft("Autotuner", "d", "improvement", 0.8, [r["sha"] for r in recs],
                              {recs[0]["sha"][:12], recs[1]["sha"][:12]}, ["c1"])
    cluster_of = {recs[2]["sha"]: "c009", recs[3]["sha"]: "c009"}               # its cluster-mate stays -> it stays
    out, _ = semantic.prune_unlinked_related([d], {}, rmap, cluster_of)
    assert set(out[0].shas) == {r["sha"] for r in recs}


def test_make_parts_atomic_keeps_pre_clusters_together():
    a, b, c = "aaaa0000", "bbbb1111", "cccc2222"
    p0 = semantic.FeatureDraft("P0", "d", "improvement", 0.8, [a, c], {a[:12]}, ["c1"])
    p1 = semantic.FeatureDraft("P1", "d", "improvement", 0.8, [b], {b[:12]}, ["c1"])
    out = semantic._make_parts_atomic([p0, p1], {"aaaa0000": "c009", "bbbb1111": "c009", "cccc2222": "c023"})
    assert [p.shas for p in out] == [[a, c, b]]              # tie (one member each side): the larger part wins
    assert out[0].core == {a[:12]}                           # b is only related in its new part
    assert semantic._make_parts_atomic([p0, p1], None) == [p0, p1]
    p0 = semantic.FeatureDraft("P0", "d", "improvement", 0.8, [a], set(), ["c1"])
    p1 = semantic.FeatureDraft("P1", "d", "improvement", 0.8, [b, c, "dddd3333"], set(), ["c1"])
    out = semantic._make_parts_atomic([p0, p1], {"aaaa0000": "c009", "bbbb1111": "c009", "cccc2222": "c023"})
    assert [p.shas for p in out] == [[b, c, "dddd3333", a]]  # majority side wins even though it is not larger


def test_micro_features_and_ci_only_series_are_not_features():
    recs = [_rec("aaaa0000", ["lib/x/a.cc"]), _rec("bbbb1111", ["lib/x/b.cc"]), _rec("cccc2222", ["lib/x/c.cc"]),
            _rec("dddd3333", ["lib/y/d.cc"]), _rec("eeee4444", [".github/workflows/ci.yml", "Makefile", "python/test/unit/t.py"]),
            _rec("ffff5555", ["python/test/unit/t.py", "lib/Dialect/A.cc"])]
    rmap = {r["sha"]: r for r in recs}
    big = semantic.FeatureDraft("Theme", "d", "improvement", 0.8, ["aaaa0000", "bbbb1111", "cccc2222"], {"aaaa0000"}, ["c1"])
    micro = semantic.FeatureDraft("One PR", "d", "improvement", 0.8, ["dddd3333"], {"dddd3333"}, ["c2"])
    other: dict = {}
    out, names = semantic.dissolve_micro_features([big, micro], other, rmap)
    assert out == [big] and names == ["One PR -> other"] and list(other) == ["dddd3333"]
    # a micro feature that shares a file with exactly one feature is merged back instead (R05 F-032)
    micro2 = semantic.FeatureDraft("Fragment", "d", "improvement", 0.8, ["eeee5555"], {"eeee5555"}, ["c3"])
    rmap["eeee5555"] = _rec("eeee5555", ["lib/x/b.cc"])                       # shares lib/x/b.cc with bbbb1111
    other = {}
    out, names = semantic.dissolve_micro_features([big, micro2], other, rmap)
    assert out == [big] and "eeee5555" in big.shas and not other and names == ["Fragment -> merged into 'Theme'"]
    assert semantic._ci_test_only(rmap["eeee4444"]) and not semantic._ci_test_only(rmap["ffff5555"])


def test_materialize_keeps_range_label_and_rebuilds_metadata(tmp_path, monkeypatch):
    """R05 F-034: a loop variable shadowed the range label, so index["range"] became the
    last other-area label, the ledger got ghost range keys and the catalog orphans."""
    import json
    from src.features import config, metrics
    from src.features.store import read_json, write_json
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    cfg = config.get_project("triton")
    label = "v1.0.0..v1.1.0"
    recs = [_rec(f"{i:08x}", [f"lib/x/{i}.cc"], "Build" if i % 2 else "BUILD", "2026-09-01") for i in range(6)]
    for r in recs:
        r["first_seen_range"] = label
        write_json(cfg.commits_dir / f"{r['sha']}.json", r)
    feat = semantic.FeatureDraft("Theme", "d", "improvement", 0.8, [r["sha"] for r in recs[:3]],
                                 {recs[0]["sha"][:12]}, ["c001"])
    result = semantic.ClusterResult(features=[feat], other={r["sha"]: r["area"] for r in recs[3:]},
                                    stats={"features": 1}, cluster_map={"c001": [r["sha"] for r in recs[:3]]})
    out = semantic.materialize(cfg, label, "a" * 40, "b" * 40, result, recs)
    rdir = cfg.features_dir / "ranges" / label
    idx = read_json(rdir / "index.json")
    assert idx["range"] == label and out["range"] == label
    assert idx["other_bucket"]["by_area"] in ({"Build": 3}, {"BUILD": 3})          # one bucket, one spelling
    ledger = read_json(cfg.assignments_file)
    assert list(ledger["ranges"]) == [label] and ledger["ranges"][label]["other"] == 3
    catalog = read_json(cfg.catalog_file)
    assert list(catalog["features"]) == [feat.id or idx["features"][0]["id"]]
    assert catalog["features"][idx["features"][0]["id"]]["first_range"] == label
    # corruption as it happened in run I: ghost keys and orphans are cleaned by a rematerialize
    ledger["ranges"]["Build"] = dict(ledger["ranges"][label])
    catalog["features"][f"f-triton-{label}-0042"] = {"name": "orphan", "ranges": [label]}
    write_json(cfg.assignments_file, ledger)
    write_json(cfg.catalog_file, catalog)
    assert metrics.range_metrics(cfg, label)["ledger"]["ok"] is False
    out = semantic.rematerialize(cfg, label)
    assert out["dropped_range_keys"] == ["Build"]
    m = metrics.range_metrics(cfg, label)
    assert m["ledger"]["ok"] is True and m["ledger"]["ghost_range_keys"] == [] and m["ledger"]["catalog_orphans"] == []
    idx["range"] = "Build"                                                       # the original symptom
    write_json(rdir / "index.json", idx)
    m = metrics.range_metrics(cfg, label)
    assert m["ledger"]["ok"] is False and m["ledger"]["range_name_ok"] is False and m["ledger"]["index_range"] == "Build"


def test_follow_reverts_moves_alone_when_the_cluster_holds_conflicting_reverts():
    a, b = "aaaa0000", "bbbb1111"                      # two originals, different features
    r1, r2, m = "cccc2222", "dddd3333", "eeee4444"     # two reverts + a mate, one pre-cluster
    recs = [_rec(a, ["lib/x/a.cc"]), _rec(b, ["lib/y/b.cc"]),
            _rec(r1, ["lib/x/a.cc", "lib/z/c.cc"]), _rec(r2, ["lib/y/b.cc", "lib/z/c.cc"]), _rec(m, ["lib/z/c.cc"])]
    recs[2]["title"], recs[3]["title"] = 'Revert "commit aaaa"', 'Revert "commit bbbb"'
    recs[0]["desc"], recs[1]["desc"] = "commit aaaa", "commit bbbb"
    rmap = {r["sha"]: r for r in recs}
    mk = lambda name, shas: semantic.FeatureDraft(name, "d", "improvement", 0.8, list(shas), set(), ["c1"])
    drafts = [mk("A", [a, r1, r2, m]), mk("B", [b])]
    cluster_of = {r1: "c009", r2: "c009", m: "c009"}
    conflicts: list[str] = []
    assert semantic.follow_reverts(drafts, {}, rmap, cluster_of, conflicts) == 1   # r2 alone (r1 is home already)
    assert r1 in drafts[0].shas and r2 in drafts[1].shas and m in drafts[0].shas and conflicts == ["c009"]
    assert semantic.follow_reverts(drafts, {}, rmap, cluster_of, conflicts) == 0     # no ping-pong
    assert r2 in drafts[1].shas


def test_micro_feature_that_is_a_substantial_theme_is_kept():
    recs = [_rec("aaaa0000", ["lib/x/a.cc"]), _rec("bbbb1111", ["lib/x/b.cc"]), _rec("ffff5555", ["lib/x/c.cc"]),
            _rec("cccc2222", ["lib/bindings/nanobind.cc"]), _rec("dddd3333", ["lib/t/tiny.cc"])]
    recs[3]["diff_stat"] = {"additions": 1159, "deletions": 899}
    recs[3]["phase1"]["category"] = "refactor"
    rmap = {r["sha"]: r for r in recs}
    big = semantic.FeatureDraft("Theme", "d", "improvement", 0.8, ["aaaa0000", "bbbb1111", "ffff5555"], {"aaaa0000"}, ["c1"])
    nano = semantic.FeatureDraft("Switch Python bindings to nanobind", "d", "refactor", 0.7, ["cccc2222"], {"cccc2222"}, ["c2"])
    tiny = semantic.FeatureDraft("One NFC", "d", "improvement", 0.7, ["dddd3333"], {"dddd3333"}, ["c3"])
    other: dict = {}
    out, names = semantic.dissolve_micro_features([big, nano, tiny], other, rmap)
    assert nano in out and tiny not in out and list(other) == ["dddd3333"]
    assert any("kept" in x for x in names) and "One NFC -> other" in names


def test_links_block_and_prompt_show_structural_evidence():
    links = {("c012", "c034"): {"edges": 3, "max_weight": 1.0, "files": ["lib/Dialect/X.cpp"]},
             ("c002", "c005"): {"edges": 9, "max_weight": 1.4, "files": ["a.py"]}}
    text = semantic._links_block(links)
    assert "c002–c005：9 条边，最强 1.40" in text and "lib/Dialect/X.cpp" in text
    assert text.index("c002–c005") < text.index("c012–c034")          # strongest edge first
    assert semantic._links_block({}) == ""
    assert "社区" not in text and "必须放进同一个特性" not in text
    p = semantic._prompt("v3.8.0..v3.9.0", 684, ["簇 c001：2 个 commit"], 10, 27, "triton", text)
    assert "簇是原子的" in p and '"separate"' not in p and '"split_clusters"' in p and '"moves"' not in p
    assert "跨簇强边" in p and "不要用 & 或逗号" in p


def test_precluster_is_reproducible_across_processes():
    """Louvain iterates over node sets; with string nodes the result depended on the
    process hash seed, so every run started from different pre-clusters (found in R04)."""
    import hashlib
    import json
    import os
    import subprocess
    recs = []
    for i in range(60):
        theme = i % 6
        recs.append(_rec(f"{i:08x}", [f"lib/t{theme}/mod{i % 3}.cc", f"lib/t{theme}/shared.cc"], f"T{theme}",
                         f"2026-09-{(i % 27) + 1:02d}", issues=[100 + theme]))
    code = ("import sys; sys.path.insert(0, '.'); import json\n"
            "from src.features import clustering\n"
            "recs = json.load(sys.stdin)\n"
            "clusters, stats = clustering.precluster(recs)\n"
            "print(sorted(tuple(c.shas) for c in clusters))\n")
    sigs = set()
    for seed in ("0", "1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        out = subprocess.run([sys.executable, "-c", code], input=json.dumps(recs), text=True,
                             capture_output=True, env=env, check=True).stdout
        sigs.add(hashlib.md5(out.encode()).hexdigest())
    assert len(sigs) == 1
    rev = clustering.precluster(list(reversed(recs)))[0]
    assert sorted(tuple(c.shas) for c in rev) == sorted(tuple(c.shas) for c in clustering.precluster(recs)[0])


def test_group_with_retry_keeps_the_better_attempt(monkeypatch):
    """A retry that raises the other ratio must not replace the first, better attempt."""
    from src.features.llm import LLMResult
    recs = _themed(10, 2)
    rmap = {r["sha"]: r for r in recs}
    sha12 = semantic._sha12_map(recs)
    clusters, _ = clustering.precluster(recs, clustering.Params(hub_df_max=100))
    cmap = {c.cluster_id: c for c in clusters}
    ids = list(cmap)
    assert len(ids) == 10
    first = {"features": [{"name": f"F{i}", "definition": "d", "clusters": [c]} for i, c in enumerate(ids[:9])]
             + [{"name": "F9", "definition": "d", "clusters": [ids[9]]}],   # 10 features: target for 20 commits is (5, 8)
             "other_clusters": []}
    worse = {"features": [{"name": f"G{i}", "definition": "d", "clusters": [c]} for i, c in enumerate(ids[:5])],
             "other_clusters": ids[5:]}                                           # 50% into other
    answers = [first, worse]

    def fake(messages, model, **kw):
        return answers.pop(0), LLMResult("{}", model, {"prompt_tokens": 10, "completion_tokens": 5})

    monkeypatch.setattr(semantic, "chat_json", fake)
    data, usage = semantic._group_with_retry([{"role": "user", "content": "x"}], set(ids), sha12,
                                             count_range=(5, 8), clusters=cmap, recs_by_sha=rmap)
    assert len(data["features"]) == 10 and not data["other_clusters"]     # first attempt kept
    assert usage["retries"] == 1 and usage["prompt_tokens"] == 20          # both attempts are paid for


def test_demote_grab_bags_counts_commits_not_clusters():
    """R07 F-040: NVIDIA Rubin (11-commit cluster + 3 singletons = 3/4 clusters, 3/14 commits)
    was demoted as a catch-all because singleton share was computed over clusters."""
    recs = [_rec(f"aa00{i:04x}", [f"lib/d{i}/f{i}.cc"], f"A{i % 5}", "2026-09-01") for i in range(14)]
    rmap = {r["sha"]: r for r in recs}
    clusters = {
        "c001": clustering.Cluster("c001", [r["sha"] for r in recs[:11]], "", ""),
        "c002": clustering.Cluster("c002", [recs[11]["sha"]], "", ""),
        "c003": clustering.Cluster("c003", [recs[12]["sha"]], "", ""),
        "c004": clustering.Cluster("c004", [recs[13]["sha"]], "", ""),
    }
    data = {"features": [{"name": "NVIDIA Rubin enablement", "definition": "d",
                          "clusters": ["c001", "c002", "c003", "c004"]}], "other_clusters": []}
    notes = semantic._demote_grab_bags(data, clusters, rmap)
    assert len(data["features"]) == 1 and not data["other_clusters"] and not notes
    # whereas 13 unrelated singletons spread over 13 dirs IS demoted
    singles = {f"s{i:03d}": clustering.Cluster(f"s{i:03d}", [r["sha"]], "", "") for i, r in enumerate(recs)}
    data2 = {"features": [{"name": "Scattered", "definition": "d", "clusters": list(singles)}], "other_clusters": []}
    notes2 = semantic._demote_grab_bags(data2, singles, rmap)
    assert not data2["features"] and len(data2["other_clusters"]) == 14 and any("looks like a catch-all" in x for x in notes2)


def test_small_features_merge_formal_only_and_reject_empty_summary(tmp_path, monkeypatch):
    """R07 F-041 / F-032: fallback merges into formal (>max_size) features BEFORE _substantial,
    never into another micro feature; explicit new_themes stay intact; E4 rejects empty summary."""
    from src.features import config, metrics
    from src.features.llm import LLMResult
    from src.features.store import write_json

    recs = [_rec(f"bb00{i:04x}", [f"lib/formal/f{i}.cc"]) for i in range(3)]
    recs.append(_rec("cc000001", ["lib/formal/f1.cc"]))                    # shares file with formal
    recs[-1]["diff_stat"] = {"additions": 300, "deletions": 10}            # substantial! must STILL merge into formal first
    recs.append(_rec("cc000002", ["lib/micro/m.cc"]))                      # two micro features sharing lib/micro/m.cc ...
    recs.append(_rec("dd000001", ["lib/micro/m.cc"]))                      # ... must NOT merge into each other (formal only)
    rmap = {r["sha"]: r for r in recs}

    formal = semantic.FeatureDraft("Formal", "formal def", "improvement", 0.8, [r["sha"] for r in recs[:3]], {recs[0]["sha"][:12]}, ["c1"])
    m1 = semantic.FeatureDraft("Sub PR", "sub def", "improvement", 0.7, [recs[3]["sha"]], {recs[3]["sha"][:12]}, ["c2"])
    m2 = semantic.FeatureDraft("Micro 2", "m2 def", "improvement", 0.7, [recs[4]["sha"]], {recs[4]["sha"][:12]}, ["c3"])
    m3 = semantic.FeatureDraft("Tiny", "tiny def", "improvement", 0.7, [recs[5]["sha"]], {recs[5]["sha"][:12]}, ["c4"])
    other: dict = {}
    out, _ = semantic.dissolve_micro_features([formal, m1, m2, m3], other, rmap)
    assert len(out) == 1 and out[0] is formal and recs[3]["sha"] in formal.shas
    assert set(other) == {recs[4]["sha"], recs[5]["sha"]}

    # batch LLM assignment: explicit new_theme of 1 commit is kept, and E4 catches empty summary
    m_new = semantic.FeatureDraft("Single PR", "single def", "new_feature", 0.7, [recs[5]["sha"]], {recs[5]["sha"][:12]}, ["c4"])
    drafts = [formal, m_new]

    def fake(messages, model, **kw):
        return ({"new_themes": [{"name": "Standalone", "definition": "独立特性定义", "kind": "new_feature", "candidates": [0]}],
                 "assignments": []}, LLMResult("{}", model, {"prompt_tokens": 5, "completion_tokens": 5}))

    monkeypatch.setattr(semantic, "chat_json", fake)
    names, usage = semantic.assign_small_features(None, drafts, {}, rmap)
    kept = [d for d in drafts if d.shas]
    assert len(kept) == 2 and any(d.name == "Standalone" and d.definition == "独立特性定义" for d in kept)
    assert usage["calls"] == 1 and any("Standalone" in x for x in names)

    # E4 rejects a feature with an empty summary
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    cfg = config.get_project("triton")
    for r in recs[:3]:
        r["first_seen_range"] = "v1..v2"
        write_json(cfg.commits_dir / f"{r['sha']}.json", r)
    bad = semantic.FeatureDraft("No summary", "", "improvement", 0.7, [r["sha"] for r in recs[:3]], {recs[0]["sha"][:12]}, ["c1"])
    semantic.materialize(cfg, "v1..v2", "a" * 40, "b" * 40,
                         semantic.ClusterResult(features=[bad], other={}, stats={"features": 1}, cluster_map={}), recs[:3])
    m = metrics.range_metrics(cfg, "v1..v2")
    assert m["ledger"]["ok"] is False and len(m["ledger"]["features_without_summary"]) == 1

