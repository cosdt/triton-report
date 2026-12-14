"""Unit tests for the Ascend context given to the per-feature analysis; no network, no LLM."""
import subprocess
import sys

import pytest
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
    monkeypatch.setattr(ascend_context, "ROOT", clone)                     # read this fake checkout in place of a snapshot
    monkeypatch.setattr(ascend_context, "_META", None)
    monkeypatch.setattr(ascend_context, "_SYMBOLS", None)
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
    assert text.index("没有 ttgir 阶段") < text.index("目录与职责") and "136 个文件" in text and "triton.runtime" in text
    assert "BlockAuto" in text and "没有列出的上游文件就是没有被 patch 修改" in text       # re-verified against the Ascend main of 2026-12-07
    assert "third_party/ascend/backend：" in text and "third_party/ascend/patch：" in text        # the layout
    assert "python/triton/language/** → third_party/ascend/language" in text and "lib/Dialect/Triton/** → " in text
    quiet_rules = ascend_context.context_block(["lib/Dialect/TritonGPU/Transforms/Pipeline.cpp"])
    assert "lib/Dialect/TritonGPU/** → 昇腾用不到" in quiet_rules
    assert "被 Ascend patch 直接修改的只有下面这些：" in text and f"- {PATCHED} ← triton-ascend-3.6.0.patch" in text
    assert "python/test/unit" not in text                                  # tests trigger nothing
    quiet = ascend_context.context_block(["python/tutorials/01.py"])
    assert "没有被 Ascend patch 直接修改的" in quiet and "映射规则" not in quiet
    assert ascend_context.baseline_version() == "3.6.0"


def test_context_version_changes_with_the_map_the_patches_and_the_baseline(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    v1 = ascend_context.context_version()
    assert v1 == f"map {ascend_context.DEFAULT_MAP['version']} / ascend - / baseline 3.6.0 / patches " + v1.rsplit(" ", 1)[1]
    map_ = ascend_context.ensure_map()
    write_json(tmp_path / "ascend" / "map.json", map_ | {"version": "2099-01-01"})
    v2 = ascend_context.context_version()
    assert v2.startswith("map 2099-01-01 / ascend - / baseline 3.6.0 / patches") and v2.rsplit(" ", 1)[1] == v1.rsplit(" ", 1)[1]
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
    assert ascend_context.context_version().startswith(f"map {ascend_context.DEFAULT_MAP['version']} / ascend - / baseline unknown")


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


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout.strip()


def _ascend_repo(tmp_path: Path) -> tuple[Path, str]:
    """A bare repository playing triton-ascend and a clone of it.  The clone's working copy is
    left on the first commit while ``main`` moves on, as on a machine that has not pulled."""
    remote, work, clone = tmp_path / "remote.git", tmp_path / "work", tmp_path / "clone"
    _git("init", "-q", "--bare", "-b", "main", str(remote), cwd=tmp_path)
    _git("init", "-q", "-b", "main", str(work), cwd=tmp_path)
    _git("config", "user.email", "t@example.com", cwd=work)
    _git("config", "user.name", "t", cwd=work)
    for rel, text in {"python/triton/__init__.py": "__version__ = '3.6.0'\n",
                      "third_party/ascend/backend/compiler.py": "def make_ttir(mod):\n    pass\n",
                      "third_party/ascend/patch/triton-ascend-3.6.0.patch":
                          "diff --git a/python/triton/language/core.py b/python/triton/language/core.py\n+x\n"}.items():
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / rel).write_text(text, encoding="utf-8")
    _git("add", "-A", cwd=work)
    _git("commit", "-q", "-m", "first", cwd=work)
    _git("push", "-q", str(remote), "main", cwd=work)
    first = _git("rev-parse", "HEAD", cwd=work)
    _git("clone", "-q", str(remote), str(clone), cwd=tmp_path)
    (work / "python/triton/__init__.py").write_text("__version__ = '3.7.0'\n", encoding="utf-8")
    (work / "third_party/ascend/backend/compiler.py").write_text("def make_ttir(mod):\n    pass\n\ndef make_ttgir(mod):\n    pass\n",
                                                                  encoding="utf-8")
    _git("add", "-A", cwd=work)
    _git("commit", "-q", "-m", "second", cwd=work)
    _git("push", "-q", str(remote), "main", cwd=work)
    return clone, first


def test_the_ascend_code_is_the_latest_main_not_the_working_copy(tmp_path, monkeypatch):
    """2026-12-08: the analysis read a developer's checkout that was a month behind and had the
    patch applied in its working copy.  It now reads an export of ``main`` as last fetched."""
    clone, first = _ascend_repo(tmp_path)
    monkeypatch.setattr(ascend_context, "ASCEND_CLONE", clone)
    monkeypatch.setattr(ascend_context, "ASCEND_DATA_DIR", tmp_path / "ascend")
    monkeypatch.setattr(ascend_context, "ROOT", None)
    monkeypatch.setattr(ascend_context, "_META", None)
    meta = ascend_context.snapshot()
    assert meta["baseline"] == "3.7.0" and meta["commit"] != first and len(meta["commit_date"]) == 10 and len(meta["tree"]) == 40
    assert ascend_context.root() == ascend_context.snapshot_dir() / meta["commit"][:12]
    assert ascend_context.baseline_version() == "3.7.0"            # the clone's working copy still says 3.6.0
    assert ascend_context.exists("third_party/ascend/patch/triton-ascend-3.6.0.patch")
    assert "def make_ttgir" in (ascend_context.root() / "third_party/ascend/backend/compiler.py").read_text(encoding="utf-8")
    assert _git("rev-parse", "HEAD", cwd=clone) == first and (clone / "python/triton/__init__.py").read_text(encoding="utf-8") == "__version__ = '3.6.0'\n"
    assert ascend_context.context_version().startswith(
        f"map {ascend_context.DEFAULT_MAP['version']} / ascend {meta['tree'][:8]} / baseline 3.7.0 / patches ")
    assert "（代码取自 triton-ascend main " in ascend_context.context_block([])
    # the patch catalog follows the snapshot: one built from another commit is rebuilt
    write_json(tmp_path / "ascend" / "patch_catalog.json", {"patch_files": [], "ascend_commit": "0" * 40})
    cat = ascend_context.patch_catalog()
    assert cat["ascend_commit"] == meta["commit"] and [t["path"] for pf in cat["patch_files"] for t in pf["target_files"]] == [
        "python/triton/language/core.py"]
    write_json(tmp_path / "ascend" / "patch_catalog.json", cat | {"generated_at": "x"})    # same commit: kept as it is
    assert ascend_context.patch_catalog()["generated_at"] == "x"
    # offline: no fetch, the state fetched last
    monkeypatch.setenv("FR_ASCEND_OFFLINE", "1")
    monkeypatch.setattr(ascend_context, "_META", None)
    assert ascend_context.snapshot()["commit"] == meta["commit"]
    assert len(list(ascend_context.snapshot_dir().iterdir())) == 1                   # only the current one is kept


def test_a_failed_fetch_stops_the_analysis_unless_offline(tmp_path, monkeypatch):
    clone, first = _ascend_repo(tmp_path)
    monkeypatch.setattr(ascend_context, "ASCEND_CLONE", clone)
    monkeypatch.setattr(ascend_context, "ASCEND_DATA_DIR", tmp_path / "ascend")
    monkeypatch.setattr(ascend_context, "ROOT", None)
    monkeypatch.setattr(ascend_context, "_META", None)
    _git("remote", "set-url", "origin", str(tmp_path / "nowhere.git"), cwd=clone)
    with pytest.raises(SystemExit, match="cannot fetch origin/main of triton-ascend"):
        ascend_context.snapshot()
    monkeypatch.setenv("FR_ASCEND_OFFLINE", "1")
    monkeypatch.setattr(ascend_context, "_META", None)
    assert ascend_context.snapshot()["commit"] == first                       # what the clone fetched when it was made


def test_facts_that_no_longer_hold_are_reported(tmp_path, monkeypatch):
    """Every fact of the map is restated as a grep; when the Ascend code moves past one, the
    analysis is told instead of judging against a stale fact."""
    clone = _setup(tmp_path, monkeypatch)
    (clone / "third_party/ascend/backend").mkdir(parents=True)
    (clone / "third_party/ascend/backend/compiler.py").write_text("def make_ttir(mod):\n    passes.ttir.add_combine(pm)\n", encoding="utf-8")
    (clone / "third_party/ascend/lib").mkdir()
    (clone / "third_party/ascend/lib/a.cc").write_text('#include "triton/Dialect/Triton/IR/Dialect.h"\n', encoding="utf-8")
    (clone / "third_party/ascend/unittest").mkdir()
    (clone / "third_party/ascend/unittest/t.cc").write_text('#include "triton/Dialect/Triton/IR/Dialect.h"\n', encoding="utf-8")
    good = [{"text": "没有 ttgir 阶段", "pattern": r"def make_ttgir\b", "under": "third_party/ascend/backend", "include": ["*.py"], "expect": 0},
            {"text": "combine", "pattern": r"add_combine\(", "under": "third_party/ascend/backend/compiler.py", "include": ["*.py"], "expect": 1},
            {"text": "Dialect.h", "pattern": r"Dialect\.h", "under": "third_party/ascend", "include": ["*.cc"],
             "exclude": ["third_party/ascend/unittest/"], "expect": [1, 5]}]
    assert ascend_context.check_facts({"checks": good}) == []
    bad = ascend_context.check_facts({"checks": good + [good[0] | {"expect": 2}, good[2] | {"expect": 0}]})
    assert len(bad) == 2 and bad[0].startswith("check 4（没有 ttgir 阶段）：应为 2，实际 0")
    assert bad[1].startswith("check 5（Dialect.h）：应为 0，实际 1")


def test_a_pinned_ascend_commit_holds_the_analysis_still(tmp_path, monkeypatch):
    """2026-12-09: several ranges are compared with each other, so they have to be analysed
    against one Ascend commit even while ``main`` moves.  ``FR_ASCEND_COMMIT`` pins it; unset,
    ``main`` is followed as before."""
    clone, first = _ascend_repo(tmp_path)
    monkeypatch.setattr(ascend_context, "ASCEND_CLONE", clone)
    monkeypatch.setattr(ascend_context, "ASCEND_DATA_DIR", tmp_path / "ascend")
    monkeypatch.setattr(ascend_context, "ROOT", None)
    monkeypatch.setattr(ascend_context, "_META", None)
    latest = ascend_context.snapshot()["commit"]                 # main: the fixture's second commit
    assert latest != first and ascend_context.baseline_version() == "3.7.0"
    # pin the earlier commit: its code is exported even though main has moved past it
    monkeypatch.setenv("FR_ASCEND_COMMIT", first[:12])
    monkeypatch.setattr(ascend_context, "_META", None)
    meta = ascend_context.snapshot()
    assert meta["commit"] == first and ascend_context.baseline_version() == "3.6.0"
    assert meta["commit_date"] == _git("show", "-s", "--format=%cs", first, cwd=clone)      # the pinned commit's own date
    assert ascend_context.context_version().startswith(f"map {ascend_context.DEFAULT_MAP['version']} / ascend {meta['tree'][:8]} / baseline 3.6.0")
    # the pin is honoured offline too, and needs no network once the clone holds the commit
    monkeypatch.setenv("FR_ASCEND_OFFLINE", "1")
    monkeypatch.setattr(ascend_context, "_META", None)
    assert ascend_context.snapshot()["commit"] == first
    # an unknown pin is refused, not silently replaced by main
    monkeypatch.delenv("FR_ASCEND_OFFLINE")
    monkeypatch.setenv("FR_ASCEND_COMMIT", "1234567890abcdef1234567890abcdef12345678")
    monkeypatch.setattr(ascend_context, "_META", None)
    with pytest.raises(SystemExit, match="not a commit of triton-ascend"):
        ascend_context.snapshot()
    # unset: main is followed again
    monkeypatch.delenv("FR_ASCEND_COMMIT")
    monkeypatch.setattr(ascend_context, "_META", None)
    assert ascend_context.snapshot()["commit"] == latest and ascend_context.baseline_version() == "3.7.0"


def test_what_ascend_has_in_each_module_is_read_off_the_code(tmp_path, monkeypatch):
    """2026-12-14: the analysis says of each upstream module what Ascend has there -- the classes
    of upstream its code extends and the files its patch changes.  Both are read off the snapshot
    every time; nothing about the Ascend side is written down to go stale."""
    clone = _setup(tmp_path, monkeypatch)
    (clone / "third_party/ascend/backend").mkdir(parents=True)
    (clone / "third_party/ascend/backend/compiler.py").write_text("class AscendBackend(BaseBackend):\n    pass\n", encoding="utf-8")
    (clone / "third_party/ascend/unittest").mkdir()
    (clone / "third_party/ascend/unittest/t.py").write_text("class Fake(BaseBackend):\n    pass\n", encoding="utf-8")
    assert ascend_context.derived_classes() == {"BaseBackend": [("AscendBackend", "backend/compiler.py")]}     # tests do not count
    assert ascend_context.patched_by_module() == {
        "language": ["python/triton/language/core.py"], "tools": ["bin/triton-opt.cpp", "third_party/proton/proton.hpp"]}
