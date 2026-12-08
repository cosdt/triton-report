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


def test_phase1_labels_are_orthogonal_fields():
    """One question per field: does the commit change product code, how, is it breaking; whether
    it is vendor-specific is not asked (the [Area] tag and the paths say so)."""
    new = {"phase1": {"version": analysis.PHASE1_VERSION, "changes_product_code": True, "type": "bugfix",
                      "breaking": True}}
    assert analysis.labels(new) == {"code": True, "type": "bugfix", "breaking": True}
    assert analysis.label_text(new) == "bugfix, breaking"
    off = {"phase1": {"version": analysis.PHASE1_VERSION, "changes_product_code": False, "type": "perf",
                      "breaking": True}}   # inconsistent answer
    assert analysis.labels(off) == {"code": False, "type": None, "breaking": False}
    assert analysis.label_text(off) == "no product code change"
    assert analysis.labels({"phase1": {"version": analysis.PHASE1_VERSION, "changes_product_code": True,
                                       "type": None}})["type"] is None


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
    assert analysis.labels(stale) == {"code": False, "type": None, "breaking": False}
    # analyze_batch keeps the model's answer only where the paths do not settle the question
    src = _rec("cccc0000", ["python/triton_kernels/triton_kernels/tensor.py"])
    tst = _rec("dddd0000", ["python/test/unit/test_a.py", "python/triton/_internal_testing.py"])
    answers = {src["sha"]: {"changes_product_code": False, "type": None, "breaking": False},
               tst["sha"]: {"changes_product_code": True, "type": "bugfix", "breaking": False}}

    def fake(messages, model, **kw):
        return ({"commits": [{"sha": s_, **a_} for s_, a_ in answers.items()]},
                LLMResult("{}", model, {"prompt_tokens": 1, "completion_tokens": 1}))

    monkeypatch.setattr(analysis, "chat_json", fake)
    out = analysis.analyze_batch(get_project("triton"), [src, tst])
    assert out[src["sha"]]["changes_product_code"] is True and out[src["sha"]]["type"] == "improvement"
    assert out[src["sha"]]["type_fallback"] is True            # flagged: no type was ever judged
    # ... and the batch then asks again for the type only, so that no default label stays behind
    calls = []

    def fake_reask(messages, model, **kw):
        calls.append(messages[-1]["content"])
        commits = ([{"sha": s_, **a_} for s_, a_ in answers.items()] if len(calls) == 1
                   else [{"sha": src["sha"], "type": "perf", "breaking": True}])
        return ({"commits": commits}, LLMResult("{}", model, {"prompt_tokens": 1, "completion_tokens": 1}))

    monkeypatch.setattr(analysis, "chat_json", fake_reask)
    out2 = analysis.analyze_batch(get_project("triton"), [src])
    assert len(calls) == 2 and "changes_product_code is true for all" in calls[1]
    assert out2[src["sha"]]["type"] == "perf" and out2[src["sha"]]["breaking"] is True
    assert "type_fallback" not in out2[src["sha"]]
    assert out[tst["sha"]]["changes_product_code"] is False and out[tst["sha"]]["type"] is None
    # records annotated with the old single category
    assert analysis.labels({"phase1": {"category": "breaking_change"}}) == {"code": True, "type": None, "breaking": True}
    assert analysis.labels({"phase1": {"category": "hardware_specific"}})["type"] is None
    assert analysis.labels({"phase1": {"category": "perf"}})["type"] == "perf"
    assert analysis.labels({"phase1": {"category": "infra_docs_tests"}})["code"] is False
    assert analysis.labels({})["code"] is True and analysis.labels({"phase1": {}})["code"] is True   # never analysed: not noise
    # the model's answers are normalised before they are stored
    p = analysis.parse_annotation({"sha": "x", "changes_product_code": "false", "type": "perf", "breaking": True})
    assert p["changes_product_code"] is False and p["type"] is None and p["breaking"] is False and p["version"] == analysis.PHASE1_VERSION
    p = analysis.parse_annotation({"sha": "x", "type": "nonsense", "breaking": "yes"})
    assert p["changes_product_code"] is True and p["type"] == "improvement" and p["breaking"] is True
    text = analysis._user_prompt([analysis._card(_rec("aaaa0000", ["lib/a.cc"]))], False)
    assert "changes_product_code" in text and "bugfix" in text and "hardware_specific" not in text and "category" not in text
    # a card says whether its paths settle product code, so the model never has to second-guess them
    assert "product code: yes" in analysis._card(_rec("aaaa0000", ["lib/a.cc"]))
    assert "product code: unknown" in analysis._card(_rec("eeee0000", ["x"]))          # a bare "x" path
    assert "product code: no" in analysis._card(_rec("bbbb0000", ["python/test/unit/test_a.py"]))
