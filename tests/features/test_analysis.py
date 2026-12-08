"""Unit tests for the phase-1 annotation: file-path rules and orthogonal labels (no network, no LLM)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features import analysis  # noqa: E402
from src.features.config import get_project  # noqa: E402
from src.features.llm import LLMResult  # noqa: E402


def _labels(cat):
    """A phase-1 label block for the tests: ``infra`` / ``None`` = changes no product code,
    ``breaking_change`` = an improvement that breaks downstream code, anything else = a
    product-code change of that type."""
    if cat in ("infra", "infra_docs_tests", None):
        return {"changes_product_code": False, "type": None, "breaking": False}
    return {"changes_product_code": True, "type": "improvement" if cat == "breaking_change" else cat,
            "breaking": cat == "breaking_change"}


def _rec(sha, paths, area="X", day="2026-09-01", cat="improvement"):
    return {"sha": sha, "title": f"[{area}] commit {sha[:4]}", "area": area, "type": None,
            "date": day, "committed_at": day, "files": [{"path": p, "status": "M", "additions": 1,
                                                          "deletions": 0} for p in paths],
            "pr_meta": {"linked_issues": []}, "desc": f"commit {sha[:4]}",
            "phase1": {"intent": f"intent {sha[:4]}", **_labels(cat), "touched_interfaces": [],
                       "version": analysis.PHASE1_VERSION}}


def test_triage_does_not_skip_backend_sources_or_headers():
    cfg = get_project("triton")
    nvidia = {"files": [{"path": "third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp"}]}
    header = {"files": [{"path": "include/triton/Dialect/TritonGPU/IR/TritonGPUOps.td"}, {"path": "lib/Dialect/x.cc"}]}
    pin = {"files": [{"path": "cmake/llvm-build-info.json"}]}
    tests = {"files": [{"path": "python/test/unit/test_x.py"}, {"path": "docs/foo.md"}]}
    assert analysis.triage(cfg, nvidia)["skip"] is False
    assert analysis.triage(cfg, header)["skip"] is False
    assert analysis.triage(cfg, pin)["skip"] is True            # an LLVM version pin: no product code
    assert analysis.triage(cfg, tests)["skip"] is True
    assert set(analysis.triage(cfg, nvidia)) == {"skip", "skip_reason"}   # vendor scope is not asked any more


def test_phase1_labels_are_product_code_and_breaking():
    """Two flags, one question each: does the commit change product code, is it breaking.
    The commit type and the per-commit Ascend relevance are no longer asked."""
    new = {"phase1": {"version": analysis.PHASE1_VERSION, "changes_product_code": True, "breaking": True}}
    assert analysis.labels(new) == {"code": True, "breaking": True}
    off = {"phase1": {"version": analysis.PHASE1_VERSION, "changes_product_code": False, "breaking": True}}   # inconsistent answer
    assert analysis.labels(off) == {"code": False, "breaking": False}
    # records annotated before the type was dropped (version 4) and before the fields were split
    v4 = {"phase1": {"version": 4, "changes_product_code": True, "type": "bugfix", "breaking": True, "ascend_relevance": "likely"}}
    assert analysis.labels(v4) == {"code": True, "breaking": True}
    for cat, code, breaking in (("breaking_change", True, True), ("hardware_specific", True, False),
                                ("perf", True, False), ("infra_docs_tests", False, False), (None, True, False)):
        assert analysis.labels({"phase1": {"category": cat}}) == {"code": code, "breaking": breaking}
    assert analysis.labels({}) == {"code": True, "breaking": False}          # never analysed: not noise
    assert set(analysis.parse_annotation({"sha": "x", "changes_product_code": "false", "type": "perf", "breaking": True})) == {
        "changes_product_code", "breaking", "skip_reason", "version"}       # nothing of the old schema is kept
    p = analysis.parse_annotation({"sha": "x", "changes_product_code": "false", "type": "perf", "breaking": True})
    assert p == {"changes_product_code": False, "breaking": False, "skip_reason": None, "version": analysis.PHASE1_VERSION}
    assert analysis.parse_annotation({"sha": "x", "breaking": "yes"})["breaking"] is True   # a missing code answer counts as product code
    text = analysis._user_prompt([analysis._card(_rec("aaaa0000", ["lib/a.cc"]))])
    assert "changes_product_code" in text and "breaking" in text
    assert all(word not in text for word in ("\"type\"", "hardware_specific", "category", "ascend_relevance", "touched_interfaces"))
    # a card says whether its paths settle product code, so the model never has to second-guess them
    assert "product code: yes" in analysis._card(_rec("aaaa0000", ["lib/a.cc"]))
    assert "product code: unknown" in analysis._card(_rec("eeee0000", ["x"]))          # a bare "x" path
    assert "product code: no" in analysis._card(_rec("bbbb0000", ["python/test/unit/test_a.py"]))


def test_file_paths_settle_product_code(monkeypatch):
    """Asked twice, the model flipped on 12 of 632 commits (triton_kernels library, a C++20
    upgrade of 55 source files, build knobs).  Where the paths are unambiguous they decide."""
    from src.features.analysis import path_kind, product_code_by_paths
    assert path_kind("python/triton_kernels/triton_kernels/matmul.py") == "product"
    assert path_kind("third_party/amd/backend/compiler.py") == "product"
    assert path_kind("third_party/ascend/patch/triton-ascend-3.6.0.patch") == "product"   # applied to the sources
    assert path_kind("bin/RegisterTritonDialects.cpp") == "product"
    assert path_kind("python/triton_kernels/tests/test_tensor.py") == "noise"
    assert path_kind("python/triton_kernels/bench/bench_reduce.py") == "noise"
    assert path_kind("third_party/amd/python/examples/gluon/mxfp_gemm_cdna5.py") == "noise"
    assert path_kind("third_party/ascend/build/setup_patch.py") == "noise"
    assert path_kind("python/triton/_internal_testing.py") == "noise"
    assert path_kind("python/triton/_compile_warmup_pool.py") == "noise"
    assert path_kind("python/triton/testing.py") == "product"
    assert path_kind("python/build_helpers.py") == "noise" and path_kind("setup_ascend.py") == "noise"
    assert path_kind("cmake/llvm-build-info.json") == "noise" and path_kind("cmake/external_llvm.cmake") == "other"
    assert path_kind("third_party/nvidia/backend/lib/libdevice.10.bc") == "noise"
    assert path_kind("python/triton/__init__.py") == "other"              # version bump or imports
    assert path_kind("scripts/build-amd-llvm.sh") == "other"
    rec = lambda *paths: {"files": [{"path": p} for p in paths]}  # noqa: E731
    assert product_code_by_paths(rec("lib/a.cc", "python/test/unit/test_a.py")) is True
    assert product_code_by_paths(rec("python/test/unit/test_a.py", "docs/a.md")) is False
    assert product_code_by_paths(rec("cmake/external_llvm.cmake")) is None
    assert product_code_by_paths(rec()) is None
    # the version line together with the packaging files is a release chore; the same file with a
    # real change (and tests) is left to the model
    bump = lambda: {"files": [{"path": p} for p in ("docs/conf.py", "python/triton/__init__.py", "setup.py")]}  # noqa: E731
    assert product_code_by_paths(bump()) is False
    assert product_code_by_paths(rec("python/triton/__init__.py", "python/test/unit/test_a.py")) is None
    # the paths have the last word, also for records annotated under older rules
    stale = _rec("aaaa0000", ["lib/a.cc"], cat="infra")
    assert analysis.labels(stale)["code"] is True
    stale = _rec("bbbb0000", ["python/test/unit/test_a.py"], cat="perf")
    assert analysis.labels(stale) == {"code": False, "breaking": False}
    # analyze_batch keeps the model's answer only where the paths do not settle the question
    src = _rec("cccc0000", ["python/triton_kernels/triton_kernels/tensor.py"])
    tst = _rec("dddd0000", ["python/test/unit/test_a.py", "python/triton/_internal_testing.py"])
    answers = {src["sha"]: {"changes_product_code": False, "breaking": False},
               tst["sha"]: {"changes_product_code": True, "breaking": True}}

    def fake(messages, model, **kw):
        return ({"commits": [{"sha": s_, **a_} for s_, a_ in answers.items()]},
                LLMResult("{}", model, {"prompt_tokens": 1, "completion_tokens": 1}))

    monkeypatch.setattr(analysis, "chat_json", fake)
    out = analysis.analyze_batch(get_project("triton"), [src, tst])
    assert out[src["sha"]]["changes_product_code"] is True and out[src["sha"]]["breaking"] is False
    assert "breaking_unjudged" not in out[src["sha"]]                  # asked again for breaking only
    assert out[tst["sha"]]["changes_product_code"] is False and out[tst["sha"]]["breaking"] is False
    # ... the re-ask says so in as many words, and its answer is what is stored
    calls = []

    def fake_reask(messages, model, **kw):
        calls.append(messages[-1]["content"])
        commits = ([{"sha": s_, **a_} for s_, a_ in answers.items()] if len(calls) == 1
                   else [{"sha": src["sha"], "breaking": True}])
        return ({"commits": commits}, LLMResult("{}", model, {"prompt_tokens": 1, "completion_tokens": 1}))

    monkeypatch.setattr(analysis, "chat_json", fake_reask)
    out2 = analysis.analyze_batch(get_project("triton"), [src])
    assert len(calls) == 2 and "changes_product_code is true for all" in calls[1]
    assert out2[src["sha"]]["changes_product_code"] is True and out2[src["sha"]]["breaking"] is True
    assert "breaking_unjudged" not in out2[src["sha"]]


def test_a_commit_the_batch_answer_dropped_is_asked_for_again(monkeypatch):
    """v3.6.0..v3.7.0: one of the eight batch answers dropped a commit; it was left without a
    breaking flag until phase 1 ran a second time."""
    a, b = _rec("aaaa0000", ["cmake/external_llvm.cmake"]), _rec("bbbb0000", ["cmake/external_llvm.cmake"])
    prompts = []

    def fake(messages, model, **kw):
        prompts.append(messages[-1]["content"])
        shas = [a["sha"]] if len(prompts) == 1 else [b["sha"]]          # the first answer drops b
        return ({"commits": [{"sha": s, "changes_product_code": True, "breaking": True} for s in shas]},
                LLMResult("{}", model, {"prompt_tokens": 1, "completion_tokens": 1}))

    monkeypatch.setattr(analysis, "chat_json", fake)
    out = analysis.analyze_batch(get_project("triton"), [a, b])
    assert set(out) == {a["sha"], b["sha"]} and out[b["sha"]]["breaking"] is True
    assert len(prompts) == 2 and b["sha"][:12] in prompts[1] and a["sha"][:12] not in prompts[1]   # only the dropped one
