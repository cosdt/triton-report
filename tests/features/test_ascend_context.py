"""Unit tests for the Ascend context given to the per-feature analysis; no network, no LLM."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features import ascend_context, config  # noqa: E402
from src.features.store import write_json  # noqa: E402

PATCHED = "python/triton/language/core.py"


def _setup(tmp_path, monkeypatch, version: str = "3.6.0") -> Path:
    """A fake triton-ascend checkout (version file, one patch) under a temporary data dir."""
    data, clone = tmp_path / "ascend", tmp_path / "clone"
    monkeypatch.setattr(ascend_context, "ASCEND_DATA_DIR", data)
    monkeypatch.setattr(ascend_context, "ASCEND_CLONE", clone)
    (clone / "python" / "triton").mkdir(parents=True)
    if version:
        (clone / "python" / "triton" / "__init__.py").write_text(f"__version__ = '{version}'\n", encoding="utf-8")
    write_json(data / "patch_catalog.json", {
        "patch_files": [{"name": "triton-ascend-3.6.0.patch", "target_files": [{"path": PATCHED}, {"path": "bin/triton-opt.cpp"}]},
                        {"name": "proton_patch.patch", "target_files": [{"path": "third_party/proton/proton.hpp"}]}]})
    return clone


def test_rules_follow_the_paths_and_skip_what_the_map_ignores(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    map_ = ascend_context.ensure_map()                      # written from DEFAULT_MAP on first use
    assert (tmp_path / "ascend" / "map.json").exists() and ascend_context.ensure_map() == map_
    assert ascend_context._match("python/triton/language/**", PATCHED) and not ascend_context._match("python/triton/language/**", "python/triton/languagex")
    assert ascend_context._match("lib/Analysis/*", "lib/Analysis/AxisInfo.cpp") and not ascend_context._match("lib/Analysis/*", "lib/Analysis/x/y.cpp")
    assert ascend_context._match("CMakeLists.txt", "CMakeLists.txt")
    rules = ascend_context.rules_for(map_, [PATCHED, "python/triton/compiler/compiler.py", "python/test/unit/language/test_core.py",
                                            "third_party/amd/backend/compiler.py", "docs/x.md", "lib/Dialect/TritonGPU/Transforms/X.cpp",
                                            "lib/Analysis/AxisInfo.cpp", "python/triton/experimental/gluon/language/X.py"])
    assert [(r["upstream"], r["touched"]) for r in rules] == [
        ("python/triton/language/**", 1), ("python/triton/compiler/**", 1), ("lib/Dialect/TritonGPU/**", 1),
        ("lib/Analysis/**", 1), ("python/triton/experimental/**", 1)]                     # nothing for tests, docs or AMD
    assert rules[0]["ascend"] and "patch 直接修改" in rules[0]["note"]   # where Ascend has to follow, and why
    assert rules[2]["ascend"] == [] and "不运行" in rules[2]["note"]       # ... and where it cannot be reached
    assert ascend_context.rules_for(map_, ["python/test/unit/test_a.py"]) == []


def test_context_block_states_the_facts(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    text = ascend_context.context_block([PATCHED, "lib/Dialect/Triton/IR/Ops.cpp", "python/test/unit/test_a.py"])
    assert "triton-ascend 的 main 当前对应上游 3.6.0" in text
    # what the Ascend compiler is built on comes first, every time
    assert text.index("没有 ttgir 阶段") < text.index("目录与职责") and "104 个文件" in text and "triton.runtime" in text
    assert "third_party/ascend/backend：" in text and "third_party/ascend/patch：" in text        # the layout
    assert "python/triton/language/** → third_party/ascend/language" in text and "lib/Dialect/Triton/** → " in text
    quiet_rules = ascend_context.context_block(["lib/Dialect/TritonGPU/Transforms/Pipeline.cpp"])
    assert "lib/Dialect/TritonGPU/** → 昇腾用不到" in quiet_rules
    assert "这个特性改动的上游文件里，被 Ascend patch 直接修改的有：" in text and f"- {PATCHED} ← triton-ascend-3.6.0.patch" in text
    assert "python/test/unit" not in text                                  # tests trigger nothing
    quiet = ascend_context.context_block(["python/tutorials/01.py"])
    assert "没有被 Ascend patch 直接修改的" in quiet and "映射规则" not in quiet
    assert ascend_context.baseline_version() == "3.6.0"


def test_context_version_changes_with_the_map_the_patches_and_the_baseline(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    v1 = ascend_context.context_version()
    assert v1 == f"map {ascend_context.DEFAULT_MAP['version']} / baseline 3.6.0 / patches " + v1.rsplit(" ", 1)[1]
    map_ = ascend_context.ensure_map()
    write_json(tmp_path / "ascend" / "map.json", map_ | {"version": "2099-01-01"})
    v2 = ascend_context.context_version()
    assert v2.startswith("map 2099-01-01 / baseline 3.6.0 / patches") and v2.rsplit(" ", 1)[1] == v1.rsplit(" ", 1)[1]
    cat = ascend_context.read_json(tmp_path / "ascend" / "patch_catalog.json")
    write_json(tmp_path / "ascend" / "patch_catalog.json", cat | {"generated_at": "later"})        # a rebuild alone changes nothing
    assert ascend_context.context_version() == v2
    cat["patch_files"][0]["target_files"].append({"path": "python/triton/language/semantic.py"})
    write_json(tmp_path / "ascend" / "patch_catalog.json", cat)
    v3 = ascend_context.context_version()
    assert v3.rsplit(" ", 1)[1] != v2.rsplit(" ", 1)[1]
    (tmp_path / "clone" / "python" / "triton" / "__init__.py").write_text("__version__ = '3.7.0'\n", encoding="utf-8")
    assert "baseline 3.7.0" in ascend_context.context_version()


def test_missing_checkout_is_reported_not_guessed(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, version=None)
    assert ascend_context.baseline_version() == "unknown"
    assert "当前对应上游 unknown" in ascend_context.context_block([PATCHED])
    assert ascend_context.context_version().startswith(f"map {ascend_context.DEFAULT_MAP['version']} / baseline unknown")


def test_context_lists_what_is_in_the_checkout(tmp_path, monkeypatch):
    clone = _setup(tmp_path, monkeypatch)
    (clone / "third_party" / "ascend" / "backend" / "runtime").mkdir(parents=True)
    (clone / "third_party" / "ascend" / "backend" / "compiler.py").write_text("", encoding="utf-8")
    (clone / "third_party" / "ascend" / "backend" / "__pycache__").mkdir()
    (clone / "third_party" / "ascend" / "patch").mkdir()
    (clone / "third_party" / "ascend" / "triton_ascend.cc").write_text("", encoding="utf-8")
    text = ascend_context.context_block(["CMakeLists.txt"])
    assert "（compiler.py, runtime/）" in text and "__pycache__" not in text      # what the model may name
    assert "third_party/ascend 下的其他顶层项：triton_ascend.cc" in text
    assert "third_party/ascend/lib：" in text and "（" not in text.split("third_party/ascend/lib：")[1].split("\n")[0]   # absent: nothing listed
    assert ascend_context.exists("third_party/ascend/backend/compiler.py") and ascend_context.exists("third_party/ascend/backend/runtime")
    assert ascend_context.exists("third_party/ascend/backend/*.py") and ascend_context.exists("third_party/ascend/patch/triton-ascend-*.patch")
    assert not ascend_context.exists("third_party/ascend/knobs.py") and not ascend_context.exists("triton-ascend-*.patch")
