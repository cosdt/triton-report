"""Ascend context for impact analysis: a tiny map + per-feature retrieved slices.

Replaces the old 70-90KB generated architecture.json (docs/design/02 §6):

* ``data/ascend/map.json``       — hand-maintained layout, patch list, path rules (≤5KB)
* ``data/ascend/patch_catalog.json`` — deterministic diffstat of the .patch files
* ``retrieve(...)``              — AST/regex slices of the Ascend files a feature touches

The map is written from ``DEFAULT_MAP`` on first use so it can be edited in place.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

from .config import ASCEND_CLONE, ASCEND_DATA_DIR
from .store import now_iso, read_json, write_json

ASCEND_ROOT = "third_party/ascend"

DEFAULT_MAP = {
    "version": "2026-11-30",
    "source_repo": "triton-lang/triton-ascend (main)",
    "layout": [
        {"path": "third_party/ascend/backend", "role": "Python 后端：编译阶段编排(compiler.py)、驱动(driver.py)、launcher 生成(launcher.py)、运行时调优(runtime/)、开关(knobs.py)、后端注册(backend_register.py)"},
        {"path": "third_party/ascend/lib", "role": "C++ MLIR passes：TritonToLLVM / TritonToStructured / TritonToGraph / TritonToLinalg / TritonToHFusion / TritonToHIVM / TritonMemoryAccess / TritonControlFlowOpt / AutoBlockify / DynamicCVPipeline / Dialect 等"},
        {"path": "third_party/ascend/include", "role": "上述 passes 的头文件与 Ascend Dialect 定义"},
        {"path": "third_party/ascend/AscendNPU-IR", "role": "Ascend NPU IR（设备侧编译输入）"},
        {"path": "third_party/ascend/language", "role": "Python language 扩展：cann / kernels / tla（Ascend 专属 op 与 tile 语言）"},
        {"path": "third_party/ascend/costmodel", "role": "代价模型"},
        {"path": "third_party/ascend/patch", "role": "对上游源码的 patch 集：triton-ascend-<ver>.patch（发布）、*-dev-*.patch（dev 构建）、llvm_patch_*.patch（LLVM）、proton_patch.patch"},
        {"path": "third_party/ascend/unittest", "role": "适配后的单元测试"},
    ],
    "key_interfaces": [
        "third_party/ascend/backend/compiler.py: 编译阶段（make_ir / ttir / ttgir / llir ...）的 Ascend 实现与 pass pipeline 注册",
        "third_party/ascend/backend/backend_register.py: 后端发现与注册（对应上游 python/triton/backends）",
        "third_party/ascend/backend/driver.py: 设备驱动、utils、内存与启动句柄",
        "third_party/ascend/backend/launcher.py + launcher_src/: 内核 launcher 的 C 源码生成",
        "third_party/ascend/backend/runtime/: autotuner、costmodel_runtime、cv_autotune、tile_generator 等运行时",
        "third_party/ascend/backend/op_dtype_config.py: 各 op 的 dtype 支持矩阵",
        "third_party/ascend/language/: language/core.py 与 semantic.py 中 op 的 Ascend 侧语义/实现",
    ],
    "path_rules": [
        {"upstream": "python/triton/language/**", "ascend": ["third_party/ascend/language", "third_party/ascend/backend/compiler.py", "third_party/ascend/backend/op_dtype_config.py"], "note": "核心 language 语义变化通常需要 Ascend 侧同步实现；core/math/semantic/standard.py 被 patch 直接修改"},
        {"upstream": "python/triton/compiler/**", "ascend": ["third_party/ascend/backend/compiler.py", "third_party/ascend/backend/backend_register.py"], "note": "编译器驱动与代码生成器；code_generator.py / compiler.py / errors.py 被 patch 直接修改"},
        {"upstream": "python/triton/backends/**", "ascend": ["third_party/ascend/backend/compiler.py", "third_party/ascend/backend/driver.py", "third_party/ascend/backend/launcher.py", "third_party/ascend/backend/backend_register.py"], "note": "后端接口（compiler/driver/launcher 三件套）的契约变化直接影响 Ascend 后端"},
        {"upstream": "python/src/**", "ascend": ["third_party/ascend/backend/launcher_src", "third_party/ascend/backend/runtime", "third_party/ascend/backend/driver.py"], "note": "C++ 绑定与运行时（ir.cc、runtime、driver）；python/src/ir.cc 被 patch 直接修改"},
        {"upstream": "lib/Dialect/Triton/**", "ascend": ["third_party/ascend/include/Dialect", "third_party/ascend/lib/Dialect", "third_party/ascend/lib/TritonToLLVM", "third_party/ascend/lib/TritonToStructured"], "note": "Triton IR op/attribute/trait 变化：Ascend lowering（TritonToLLVM / ToStructured）需要跟进；TritonAttrDefs.td、Traits.cpp 被 patch 修改"},
        {"upstream": "include/triton/Dialect/Triton/**", "ascend": ["third_party/ascend/include/Dialect", "third_party/ascend/lib/TritonToLLVM", "third_party/ascend/lib/TritonToStructured"], "note": "同上（头文件侧）"},
        {"upstream": "lib/Analysis/**", "ascend": ["third_party/ascend/lib/TritonMemoryAccess", "third_party/ascend/lib/AutoBlockify", "third_party/ascend/lib/DynamicCVPipeline"], "note": "分析 pass（axis info、allocation、membar）的行为变化会被 Ascend passes 继承"},
        {"upstream": "lib/CompilerPasses/**", "ascend": ["third_party/ascend/lib/TritonControlFlowOpt", "third_party/ascend/lib/TritonMemoryAccess", "third_party/ascend/backend/compiler.py"], "note": "上游 pass pipeline 变化需确认 Ascend pipeline 中对应顺序"},
        {"upstream": "third_party/nvidia/backend/**", "ascend": ["third_party/ascend/backend/compiler.py", "third_party/ascend/lib/TritonToLLVM"], "note": "NVIDIA 后端的 pass pipeline / lowering 思路常被其他后端参照；纯 CUDA 逻辑可忽略"},
        {"upstream": "bin/**", "ascend": ["third_party/ascend/patch"], "note": "triton-opt / RegisterTritonDialects 被 patch 修改以注册 Ascend dialect"},
        {"upstream": "CMakeLists.txt", "ascend": ["third_party/ascend/patch"], "note": "顶层 CMake 被 patch 修改（加入 Ascend 目标）"},
        {"upstream": "third_party/proton/**", "ascend": ["third_party/ascend/lib/ProtonToHIVM"], "note": "profiler；proton_patch.patch 修改 proton 以接入 Ascend"},
        {"upstream": "python/triton/runtime/**", "ascend": ["third_party/ascend/backend/driver.py", "third_party/ascend/backend/runtime", "third_party/ascend/backend/knobs.py"], "note": "运行时驱动接口 / 环境开关"},
        {"upstream": "python/triton/__init__.py", "ascend": ["third_party/ascend/backend/knobs.py"], "note": "全局 knobs"},
    ],
    "ignore_prefixes": ["third_party/amd/", "third_party/nvidia/", "python/test/", "unittest/",
                        "docs/", ".github/", "cmake/", "python/tutorials/", "benchmarks/"],
}

_CXX_SYMBOL = re.compile(
    r"^\s*(?:class|struct)\s+(\w+)|^\s*(?:def|let)\s+(\w+)\s*:\s*Triton\w*Op|"
    r"^\s*(?:static\s+)?(?:std::unique_ptr<[\w:]+>|llvm::LogicalResult|LogicalResult|void|bool|FailureOr<[^>]+>)\s+(\w+)\s*\(",
    re.M,
)


def ensure_map() -> dict:
    path = ASCEND_DATA_DIR / "map.json"
    m = read_json(path)
    if not m:
        write_json(path, DEFAULT_MAP, indent=1)
        m = DEFAULT_MAP
    return m


def build_patch_catalog() -> dict:
    from src.data._extract_patches import build_patch_catalog as _build
    cat = _build(str(ASCEND_CLONE))
    cat["generated_at"] = now_iso()
    cat["ascend_repo"] = str(ASCEND_CLONE)
    write_json(ASCEND_DATA_DIR / "patch_catalog.json", cat)
    return cat


def _match(pattern: str, path: str) -> bool:
    if pattern.endswith("/**"):
        return path.startswith(pattern[:-2])
    if pattern.endswith("/*"):
        return path.rsplit("/", 1)[0] == pattern[:-2]
    return path == pattern


def patched_file_hits(cat: dict, paths: list[str]) -> list[dict]:
    """Which patched upstream files does this feature touch (patch-conflict signal)."""
    patched = {}
    for pf in cat.get("patch_files", []):
        for t in pf.get("target_files", []):
            patched.setdefault(t["path"], []).append(pf["name"])
    hits = []
    for p in paths:
        if p in patched:
            hits.append({"path": p, "patches": patched[p]})
    return hits


def _py_symbols(path: Path, terms: list[str]) -> list[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return []
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            out.append(f"class {node.name}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [a.arg for a in node.args.args[:6]]
            out.append(f"def {node.name}({', '.join(args)})")
    if terms:
        low = [t.lower() for t in terms]
        out = [s for s in out if any(t in s.lower() for t in low)] or out[:12]
    return out[:20]


def _cxx_symbols(path: Path, terms: list[str]) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    syms = [m.group(1) or m.group(2) or m.group(3) for m in _CXX_SYMBOL.finditer(text)]
    syms = [s for s in syms if s]
    if terms:
        low = [t.lower() for t in terms]
        syms = [s for s in syms if any(t in s.lower() for t in low)] or syms[:12]
    return syms[:20]


def retrieve(map_: dict, paths: list[str], interfaces: list[str], max_files: int = 12
             ) -> list[dict]:
    """Ascend files/symbols related to the feature's upstream paths and interfaces."""
    ignored = map_.get("ignore_prefixes", [])
    targets: list[str] = []
    notes: list[str] = []
    for rule in map_.get("path_rules", []):
        if any(_match(rule["upstream"], p) for p in paths if not any(p.startswith(i) for i in ignored)):
            for a in rule["ascend"]:
                if a not in targets:
                    targets.append(a)
            if rule.get("note") and rule["note"] not in notes:
                notes.append(rule["note"])
    terms = [t for t in interfaces if len(t) >= 3][:12]
    slices = []
    for t in targets:
        tp = ASCEND_CLONE / t
        files = sorted(tp.rglob("*.py")) + sorted(tp.rglob("*.h")) + sorted(tp.rglob("*.cc")) if tp.is_dir() else [tp]
        files = [f for f in files if f.exists() and f.is_file() and "__pycache__" not in f.parts]
        if tp.is_dir():
            # prefer files whose name matches an interface term, else shallow files
            files.sort(key=lambda f: (0 if any(term.lower() in f.name.lower() for term in terms) else 1, len(f.parts)))
        for f in files[:max(1, max_files // max(1, len(targets)))]:
            syms = _py_symbols(f, terms) if f.suffix == ".py" else _cxx_symbols(f, terms)
            rel = str(f.relative_to(ASCEND_CLONE))
            if syms and not any(s["path"] == rel for s in slices):
                slices.append({"path": rel, "symbols": syms})
            if len(slices) >= max_files:
                break
        if len(slices) >= max_files:
            break
    return {"targets": targets, "rules": notes, "slices": slices}


def render(feature_paths: list[str], interfaces: list[str], cat: dict | None = None,
           max_chars: int = 7000) -> str:
    m = ensure_map()
    cat = cat or read_json(ASCEND_DATA_DIR / "patch_catalog.json") or build_patch_catalog()
    r = retrieve(m, feature_paths, interfaces)
    hits = patched_file_hits(cat, feature_paths)
    lines = ["## 昇腾（triton-ascend）上下文", "### 目录与职责"]
    lines += [f"- {e['path']}：{e['role']}" for e in m.get("layout", [])]
    if hits:
        lines.append("### ⚠ 本特性触及了被 Ascend patch 直接修改的上游文件（patch 冲突风险）")
        lines += [f"- {h['path']} ← {', '.join(h['patches'])}" for h in hits]
    if r["rules"]:
        lines.append("### 相关映射规则")
        lines += [f"- {n}" for n in r["rules"]]
    if r["slices"]:
        lines.append("### 昇腾侧相关文件与符号（自动提取）")
        lines += [f"- {s['path']}: {', '.join(s['symbols'][:12])}" for s in r["slices"]]
    text = "\n".join(lines)
    return text[:max_chars] + ("\n... (truncated)" if len(text) > max_chars else "")
