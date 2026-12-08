"""What the per-feature Ascend analysis is given about triton-ascend: hand-written
knowledge and deterministic facts, nothing guessed.

* ``data/ascend/map.json``          — hand-maintained knowledge about triton-ascend, written
                                       from ``DEFAULT_MAP`` on first use so it can be edited in
                                       place: ``facts`` (how the Ascend compiler is built on
                                       upstream -- which upstream passes, headers and Python
                                       modules it uses and which it does not), the ``layout``
                                       (each directory shown with its actual top-level entries
                                       read from the checkout) and ``path_rules`` (upstream area
                                       -> what Ascend has to do about it)
* ``data/ascend/patch_catalog.json``— deterministic diffstat of the patch files
                                       (``src/data/_extract_patches.py``)
* ``patched_file_hits``             — which upstream files a feature touches that an Ascend
                                       patch also modifies (patch-conflict signal)
* ``baseline_version``              — the upstream version the Ascend checkout is based on
* ``context_version``               — identifies map + baseline + patch set; an analysis made
                                       against another version is not reused
* ``exists``                        — is a path the model names really in the checkout
"""
from __future__ import annotations

import re

from .config import ASCEND_CLONE, ASCEND_DATA_DIR
from .store import now_iso, read_json, write_json


DEFAULT_MAP = {
    "version": "2026-12-08",
    "source_repo": "triton-lang/triton-ascend (main)",
    # What the model has to know to judge "does Ascend have to adapt"; every line was read
    # off the Ascend checkout with grep (counts as of 2026-12-08, upstream 3.6.0 baseline).
    "facts": [
        "编译流程：昇腾后端（third_party/ascend/backend/compiler.py）没有 ttgir 阶段。make_ttir 先跑上游 ttir 层的四个 pass"
        "（rewrite_tensor_descriptor_to_pointer、combine、reorder_broadcast、loop_unroll），再跑昇腾自己的 ttir 层 passes"
        "（triton_to_structure / llvm / linalg / hivm / hfusion / annotation、triton_control_flow_opt 等）和公共 pass"
        "（canonicalize / cse / inliner / licm / dce）。",
        "所以上游这些代码昇腾用不到：lib/Dialect/TritonGPU 下的 pass、lib/Conversion 下的 TritonGPUToLLVM / "
        "TritonInstrumentToLLVM 等 lowering、lib/Analysis 下的 AxisInfo / Allocation / Membar 分析。它们的行为变化不会传到昇腾。",
        "昇腾 C++ 直接依赖的上游头文件：triton/Dialect/Triton/IR/Dialect.h（104 个文件）、Types.h（14）、OpInterfaces.h"
        "（TritonToGraph 的 2 个文件）、Traits.h（1）、Analysis/Utility.h（DynamicCVPipeline 的 2 个文件）。"
        "Triton 的 op、属性、trait 的增删和接口变化会让昇腾编译失败或需要补处理。",
        "昇腾 Python 直接 import 的上游模块：triton.language（core / semantic / math / standard）、triton.knobs、"
        "triton.runtime（jit、autotuner、driver、cache、interpreter、errors）、triton.compiler（compiler、errors、"
        "code_generator）、triton.backends（compiler、driver）、triton._C.libtriton、triton._utils。",
        "昇腾不接入：Gluon（ttgir 层的语言，依赖各硬件后端的 gluon 模块）、上游的 sanitizer（ConSan / GSan / FpSan）、"
        "triton_kernels 算子库、NVIDIA / AMD 专属的后端和 dialect。",
    ],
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
    "path_rules": [
        {"upstream": "python/triton/language/**", "ascend": ["third_party/ascend/language", "third_party/ascend/backend/compiler.py", "third_party/ascend/backend/op_dtype_config.py"], "note": "昇腾的 language 扩展直接 import triton.language 的 core / semantic / math / standard；core / math / semantic / standard.py 被 patch 直接修改"},
        {"upstream": "python/triton/compiler/**", "ascend": ["third_party/ascend/backend/compiler.py", "third_party/ascend/backend/backend_register.py"], "note": "昇腾后端 import triton.compiler.compiler（ASTSource）、errors、code_generator，并实现自己的 make_ttir；code_generator.py / compiler.py / errors.py 被 patch 直接修改"},
        {"upstream": "python/triton/backends/**", "ascend": ["third_party/ascend/backend/compiler.py", "third_party/ascend/backend/driver.py", "third_party/ascend/backend/launcher.py", "third_party/ascend/backend/backend_register.py"], "note": "后端接口（compiler / driver / launcher）的契约变化直接影响昇腾后端，昇腾 import triton.backends.compiler 和 triton.backends.driver"},
        {"upstream": "python/src/**", "ascend": ["third_party/ascend/backend/launcher_src", "third_party/ascend/backend/runtime", "third_party/ascend/backend/driver.py"], "note": "C++ 绑定：昇腾 import triton._C.libtriton 的 ir / passes，自己的绑定（triton_ascend.cc、ascend_ir.cc）建在上游 C++ API 上；ir.cc 被 patch 直接修改"},
        {"upstream": "lib/Dialect/Triton/**", "ascend": ["third_party/ascend/include/Dialect", "third_party/ascend/lib/Dialect", "third_party/ascend/lib/TritonToLLVM", "third_party/ascend/lib/TritonToStructured"], "note": "昇腾的 C++ 在 104 个文件里包含 Triton 的 Dialect.h：op / 属性 / trait 的增删和接口变化会让昇腾编译失败或需要补处理；TritonAttrDefs.td、Traits.cpp 被 patch 修改"},
        {"upstream": "include/triton/Dialect/Triton/**", "ascend": ["third_party/ascend/include/Dialect", "third_party/ascend/lib/TritonToLLVM", "third_party/ascend/lib/TritonToStructured"], "note": "同上（头文件侧）"},
        {"upstream": "lib/Dialect/TritonGPU/**", "ascend": [], "note": "昇腾没有 ttgir 阶段，不运行这些 pass；只有 TritonToGraph 的 1 个文件包含 TritonGPU 的 dialect 头文件"},
        {"upstream": "include/triton/Dialect/TritonGPU/**", "ascend": [], "note": "同上：昇腾用不到"},
        {"upstream": "lib/Conversion/**", "ascend": [], "note": "上游 TritonGPUToLLVM / TritonInstrumentToLLVM 等 lowering 昇腾不走，昇腾在 ttir 层用自己的 TritonToStructured / TritonToLLVM"},
        {"upstream": "lib/Analysis/**", "ascend": [], "note": "昇腾不用上游的 AxisInfo / Allocation / Membar 分析，只有 DynamicCVPipeline 的 2 个文件用到 Analysis/Utility.h；这里的行为变化不会传到昇腾"},
        {"upstream": "lib/CompilerPasses/**", "ascend": ["third_party/ascend/backend/compiler.py"], "note": "昇腾在 ttir 层只用了上游的 rewrite_tensor_descriptor_to_pointer / combine / reorder_broadcast / loop_unroll 四个 pass 和公共 pass；ttgpuir 的 pass 不用"},
        {"upstream": "python/triton/experimental/**", "ascend": [], "note": "Gluon 和上游的 sanitizer（consan / gsan / fpsan）昇腾不接入"},
        {"upstream": "bin/**", "ascend": ["third_party/ascend/patch"], "note": "triton-opt / RegisterTritonDialects 被 patch 修改以注册 Ascend dialect"},
        {"upstream": "CMakeLists.txt", "ascend": ["third_party/ascend/patch"], "note": "顶层 CMake 被 patch 修改（加入 Ascend 目标）"},
        {"upstream": "third_party/proton/**", "ascend": ["third_party/ascend/patch", "third_party/ascend/lib/ProtonToHIVM"], "note": "proton_patch.patch 修改 37 个 Proton 文件以接入昇腾（MSPTI、CANN 驱动、插桩 hook）"},
        {"upstream": "python/triton/runtime/**", "ascend": ["third_party/ascend/backend/driver.py", "third_party/ascend/backend/runtime", "third_party/ascend/backend/knobs.py"], "note": "昇腾 import triton.runtime 的 jit、autotuner、driver、cache、interpreter、errors；autotuner.py / interpreter.py / jit.py 被 patch 直接修改"},
        {"upstream": "python/triton/tools/**", "ascend": ["third_party/ascend/patch"], "note": "AOT 工具：compile.py / link.py 被 patch 修改"},
        {"upstream": "python/triton/__init__.py", "ascend": ["third_party/ascend/backend/knobs.py"], "note": "全局 knobs"},
        {"upstream": "python/triton/knobs.py", "ascend": ["third_party/ascend/backend/knobs.py"], "note": "昇腾有自己的一份 knobs.py，18 处 import triton.knobs；上游开关的增删要同步"},
        {"upstream": "python/triton/_utils.py", "ascend": ["third_party/ascend/patch"], "note": "被 patch 直接修改，昇腾也 import triton._utils"},
    ],
    "ignore_prefixes": ["python/test/", "unittest/", "docs/", ".github/", "cmake/", "python/tutorials/",
                        "python/examples/", "benchmarks/"],
}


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


def patch_catalog() -> dict:
    """The parsed patch files (built from the Ascend checkout when the file is missing)."""
    return read_json(ASCEND_DATA_DIR / "patch_catalog.json") or build_patch_catalog()


def _match(pattern: str, path: str) -> bool:
    if pattern.endswith("/**"):
        return path.startswith(pattern[:-2])
    if pattern.endswith("/*"):
        return path.rsplit("/", 1)[0] == pattern[:-2]
    return path == pattern


def patched_file_hits(cat: dict, paths: list[str]) -> list[dict]:
    """Which patched upstream files does this feature touch (patch-conflict signal)."""
    patched: dict[str, list[str]] = {}
    for pf in cat.get("patch_files", []):
        for t in pf.get("target_files", []):
            patched.setdefault(t["path"], []).append(pf["name"])
    return [{"path": p, "patches": patched[p]} for p in paths if p in patched]


def rules_for(map_: dict, paths: list[str]) -> list[dict]:
    """The hand-written path rules whose upstream area the feature touches.  Areas the map
    says to ignore (tests, docs, other vendors' backends) never trigger a rule."""
    ignored = map_.get("ignore_prefixes", [])
    hits = []
    for rule in map_.get("path_rules", []):
        touched = [p for p in paths if _match(rule["upstream"], p) and not any(p.startswith(i) for i in ignored)]
        if touched:
            hits.append({**rule, "touched": len(touched)})
    return hits


def baseline_version() -> str:
    """The upstream Triton version the Ascend checkout is based on (``python/triton/__init__.py``)."""
    init = ASCEND_CLONE / "python" / "triton" / "__init__.py"
    try:
        m = re.search(r"^__version__\s*=\s*['\"]([^'\"]+)['\"]", init.read_text(encoding="utf-8", errors="replace"), re.M)
    except OSError:
        m = None
    return m.group(1) if m else "unknown"


def context_version() -> str:
    """Names everything a per-feature Ascend analysis depends on besides the feature itself:
    the hand-written map, the baseline version and the set of patch files.  An analysis is
    only reused while this is unchanged."""
    import hashlib
    import json
    map_ = ensure_map()
    patches = sorted((pf.get("name"), tuple(t["path"] for t in pf.get("target_files", [])))
                     for pf in patch_catalog().get("patch_files", []))
    digest = hashlib.sha1(json.dumps(patches, ensure_ascii=False).encode()).hexdigest()[:8]
    return f"map {map_.get('version')} / baseline {baseline_version()} / patches {digest}"


def _entries(rel: str, limit: int = 30) -> str:
    """Top-level names of a directory of the Ascend checkout, directories with a trailing
    ``/``; empty when the directory is not there.  A directory that is a repository of its
    own (a submodule) is shown by its subdirectories only -- its dot files and READMEs say
    nothing about where Ascend code lives."""
    try:
        entries = [p for p in sorted((ASCEND_CLONE / rel).iterdir()) if not p.name.startswith(".") and p.name != "__pycache__"]
    except OSError:
        return ""
    if (ASCEND_CLONE / rel / ".git").exists():
        return "子仓库：" + ", ".join(p.name + "/" for p in entries if p.is_dir())[:limit * 12]
    names = [p.name + ("/" if p.is_dir() else "") for p in entries]
    return ", ".join(names[:limit]) + (f", … (+{len(names) - limit})" if len(names) > limit else "")


def exists(path: str) -> bool:
    """Whether an Ascend path the model names is in the checkout; a name containing ``*``
    stands for any file of its directory."""
    if "*" in path:
        head = path.split("*", 1)[0]
        return (ASCEND_CLONE / (head if head.endswith("/") else head.rsplit("/", 1)[0])).is_dir()
    return (ASCEND_CLONE / path).exists()


def context_block(feature_paths: list[str], cat: dict | None = None) -> str:
    """The Ascend context of one feature: the layout with what is really in each directory,
    the path rules the feature triggers, the patched files it touches, and the baseline
    version."""
    map_ = ensure_map()
    cat = cat or patch_catalog()
    lines = [f"triton-ascend 的 main 当前对应上游 {baseline_version()}。它的实现方式：自己的后端、passes 和 "
             "language（third_party/ascend/ 下），加上对上游源码的 patch。", ""]
    if map_.get("facts"):
        lines += ["", "关于昇腾的既定事实（人工维护、对照昇腾代码核实过）："] + [f"- {f}" for f in map_["facts"]]
    lines += ["", "目录与职责（括号里是目录下实际有的）："]
    layout = map_.get("layout", [])
    for e in layout:
        entries = _entries(e["path"])
        lines.append(f"- {e['path']}：{e['role']}" + (f"（{entries}）" if entries else ""))
    named = {e["path"] for e in layout}
    rest = [n for n in _entries("third_party/ascend").split(", ")
            if n and f"third_party/ascend/{n.rstrip('/')}" not in named and not n.startswith("…")]
    if rest:
        lines.append(f"- third_party/ascend 下的其他顶层项：{', '.join(rest)}")
    rules = rules_for(map_, feature_paths)
    if rules:
        lines += ["", "这个特性触及的上游区域与昇腾的关系（人工维护、对照昇腾代码核实过的规则）："]
        lines += [f"- {r['upstream']} → {', '.join(r['ascend']) or '昇腾用不到'}：{r.get('note', '')}" for r in rules]
    hits = patched_file_hits(cat, feature_paths)
    lines += ["", ("这个特性改动的上游文件里，被 Ascend patch 直接修改的有：" if hits else
                   "这个特性改动的上游文件里，没有被 Ascend patch 直接修改的。")]
    lines += [f"- {h['path']} ← {', '.join(h['patches'])}" for h in hits]
    return "\n".join(lines)
