"""What the per-feature Ascend analysis is given about triton-ascend: hand-written
knowledge and deterministic facts, nothing guessed.

The Ascend code is never read from a working copy.  ``snapshot`` fetches the ``main`` of
triton-lang/triton-ascend and exports it (``git archive``) into ``data/ascend/snapshot/<commit>/``;
everything below reads that directory, so the analysis follows the latest Ascend code whether it
runs on a developer's machine or in CI, whatever state the local clone is in.

* ``data/ascend/map.json``          — hand-maintained knowledge about triton-ascend, written
                                       from ``DEFAULT_MAP`` on first use so it can be edited in
                                       place: ``facts`` (how the Ascend compiler is built on
                                       upstream -- which upstream passes, headers and Python
                                       modules it uses and which it does not), the ``layout``
                                       (each directory shown with its actual top-level entries
                                       read from the snapshot) and ``path_rules`` (upstream area
                                       -> what Ascend has to do about it)
* ``map["checks"]``                 — the facts restated as greps with the values verified
                                       against the snapshot; ``check_facts`` runs them and the
                                       analysis refuses to run while one fails
* ``data/ascend/patch_catalog.json``— deterministic diffstat of the patch files
                                       (``src/data/_extract_patches.py``)
* ``patched_file_hits``             — which upstream files a feature touches that an Ascend
                                       patch also modifies (patch-conflict signal)
* ``patched_by_module`` / ``derived_classes`` — what Ascend has in each upstream module it
                                       follows: the files its patch changes there and the
                                       classes it derives from upstream
* ``baseline_version``              — the upstream version the Ascend snapshot is based on
* ``context_version``               — identifies map + Ascend code + baseline + patch set; an
                                       analysis made against another version is not reused
* ``exists``                        — is a path the model names really in the snapshot
"""
from __future__ import annotations

import fnmatch
import os
import re
import subprocess
import tarfile
from pathlib import Path

from .config import ASCEND_CLONE, ASCEND_DATA_DIR
from .store import now_iso, read_json, write_json
from .vocab import modules_of

ASCEND_BRANCH = "main"
# ``FR_ASCEND_COMMIT`` pins the Ascend code every range of a comparison is analysed against,
# so that the verdicts of several ranges are comparable.  Unset (the default) the analysis
# follows the latest ``main``, which is the rule; a pin is an explicit choice to hold still.
PIN_ENV = "FR_ASCEND_COMMIT"
SNAPSHOT_DIR = ASCEND_DATA_DIR / "snapshot"
EXPORTED = ("third_party/ascend", "python/triton/__init__.py")     # what the analysis reads from the Ascend repository
ROOT: Path | None = None            # tests point this at a fake checkout; otherwise the snapshot is used
_META: dict | None = None
_SYMBOLS: dict[str, list] | None = None

DEFAULT_MAP = {
    "version": "2026-12-08-3",
    "verified_against": "triton-lang/triton-ascend main bca3862a3a (2026-12-08)",
    "source_repo": "triton-lang/triton-ascend (main)",
    # What the model has to know to judge "does Ascend have to adapt"; every line was read
    # off the Ascend snapshot with grep (counts as of 2026-12-07, upstream 3.6.0 baseline).
    # ``checks`` below restates the numbers as greps, so a new Ascend commit cannot make a
    # fact silently false.
    "facts": [
        "编译流程：昇腾后端（third_party/ascend/backend/compiler.py）没有 ttgir 阶段。make_ttir 先跑上游 ttir 层的四个 pass"
        "（rewrite_tensor_descriptor_to_pointer、combine、reorder_broadcast、loop_unroll），再跑昇腾自己的 ttir 层 passes"
        "（triton_to_structure / llvm / linalg / hivm / hfusion / annotation、triton_control_flow_opt 等）和公共 pass"
        "（canonicalize / cse / inliner / licm / dce）。",
        "所以上游这些代码昇腾用不到：lib/Dialect/TritonGPU 下的 pass、lib/Conversion 下的 TritonGPUToLLVM / "
        "TritonInstrumentToLLVM 等 lowering、lib/Analysis 下的 Allocation / Membar 分析。它们的行为变化不会传到昇腾。"
        "例外：昇腾的 BlockAuto（lib/BlockAuto/Analysis.cpp）用上游的 AxisInfo（ModuleAxisInfoAnalysis），"
        "lib/Analysis/AxisInfo 的接口变化要昇腾跟着改。",
        "昇腾 C++ 直接依赖的上游头文件：triton/Dialect/Triton/IR/Dialect.h（136 个文件）、Types.h（14）、OpInterfaces.h"
        "（TritonToGraph 的 2 个文件）、Traits.h（TritonMemoryAccess 的 1 个文件）、Analysis/Utility.h（DynamicCVPipeline 的 2 个文件）。"
        "只有 TritonToGraph 的 1 个文件（TransposePointwiseReorderRule.cpp）包含 TritonGPU 的 dialect 头文件。"
        "Triton 的 op、属性、trait 的增删和接口变化会让昇腾编译失败或需要补处理。",
        "昇腾 Python 直接 import 的上游模块：triton.language（core / semantic / math；cann / tla 是昇腾自己的扩展，"
        "注册在 triton.language.extra 下）、triton.runtime（jit、autotuner、driver、cache、interpreter、errors）、"
        "triton.compiler（compiler、errors、code_generator）、triton.backends（compiler、driver）、triton.knobs、"
        "triton._C.libtriton、triton._utils。",
        "昇腾不接入：Gluon（ttgir 层的语言，依赖各硬件后端的 gluon 模块；backend/reuse/bridge.py 只是对 gluon 函数跳过复用）、"
        "上游的 sanitizer（ConSan / GSan / FpSan；昇腾自己的 --enable-sanitizer 编译选项与它们无关）、"
        "triton_kernels 算子库、NVIDIA / AMD 专属的后端和 dialect。",
    ],
    "layout": [
        {"path": "third_party/ascend/backend", "role": "Python 后端：编译阶段编排(compiler.py)、驱动(driver.py)、launcher 生成(launcher.py)、运行时调优(runtime/)、编译复用(reuse/)、开关(knobs.py)、后端注册(backend_register.py)"},
        {"path": "third_party/ascend/lib", "role": "C++ MLIR passes：TritonToLLVM / TritonToStructured / TritonToUnstructure / TritonToGraph / TritonToLinalg / TritonToHFusion / TritonToHIVM / TritonToAnnotation / TritonMemoryAccess / TritonControlFlowOpt / AutoBlockify / BlockAuto / DynamicCVPipeline / DiscreteMaskAccessConversion / ProtonToHIVM / Dialect 等"},
        {"path": "third_party/ascend/include", "role": "上述 passes 的头文件与 Ascend Dialect 定义"},
        {"path": "third_party/ascend/AscendNPU-IR", "role": "Ascend NPU IR（设备侧编译输入；子仓库，不在这里展开）"},
        {"path": "third_party/ascend/language", "role": "Python language 扩展：cann / kernels / tla（Ascend 专属 op 与 tile 语言）"},
        {"path": "third_party/ascend/costmodel", "role": "代价模型"},
        {"path": "third_party/ascend/patch", "role": "对上游源码的 patch 集：triton-ascend-<ver>.patch（发布）、*-dev-*.patch（dev 构建）、llvm_patch_*.patch（LLVM）、proton_patch.patch"},
        {"path": "third_party/ascend/tools", "role": "NPU 的 AOT 工具（tools/npu：aot.py、compile.c）"},
        {"path": "third_party/ascend/build", "role": "构建脚本：setup_patch.py（把 patch 应用到上游源码）、build_npuir.py"},
        {"path": "third_party/ascend/tutorials", "role": "昇腾的示例教程"},
        {"path": "third_party/ascend/unittest", "role": "适配后的单元测试"},
    ],
    "path_rules": [
        {"upstream": "python/triton/language/**", "ascend": ["third_party/ascend/language", "third_party/ascend/backend/compiler.py", "third_party/ascend/backend/op_dtype_config.py"], "note": "昇腾的 language 扩展直接 import triton.language 的 core / semantic / math / standard；core / math / semantic / standard.py 和 language/__init__.py 被 patch 直接修改"},
        {"upstream": "python/triton/compiler/**", "ascend": ["third_party/ascend/backend/compiler.py", "third_party/ascend/backend/backend_register.py"], "note": "昇腾后端 import triton.compiler.compiler（ASTSource）、errors、code_generator，并实现自己的 make_ttir；code_generator.py / compiler.py / errors.py 被 patch 直接修改"},
        {"upstream": "python/triton/backends/**", "ascend": ["third_party/ascend/backend/compiler.py", "third_party/ascend/backend/driver.py", "third_party/ascend/backend/launcher.py", "third_party/ascend/backend/backend_register.py"], "note": "后端接口（compiler / driver / launcher）的契约变化直接影响昇腾后端，昇腾 import triton.backends.compiler 和 triton.backends.driver"},
        {"upstream": "python/src/**", "ascend": ["third_party/ascend/backend/launcher_src", "third_party/ascend/backend/runtime", "third_party/ascend/backend/driver.py"], "note": "C++ 绑定：昇腾 import triton._C.libtriton 的 ir / passes，自己的绑定（triton_ascend.cc、ascend_ir.cc）建在上游 C++ API 上；ir.cc 被 patch 直接修改"},
        {"upstream": "lib/Dialect/Triton/**", "ascend": ["third_party/ascend/include/Dialect", "third_party/ascend/lib/Dialect", "third_party/ascend/lib/TritonToLLVM", "third_party/ascend/lib/TritonToStructured"], "note": "昇腾的 C++ 在 136 个文件里包含 Triton 的 Dialect.h：op / 属性 / trait 的增删和接口变化会让昇腾编译失败或需要补处理；Ops.cpp、Combine.cpp、ReorderBroadcast.cpp（昇腾 make_ttir 运行的 ttir pass）、TritonAttrDefs.td、Traits.cpp 被 patch 修改"},
        {"upstream": "include/triton/Dialect/Triton/**", "ascend": ["third_party/ascend/include/Dialect", "third_party/ascend/lib/TritonToLLVM", "third_party/ascend/lib/TritonToStructured"], "note": "同上（头文件侧）；TritonTypes.td 被 patch 修改"},
        {"upstream": "lib/Dialect/TritonGPU/**", "ascend": [], "note": "昇腾没有 ttgir 阶段，不运行这些 pass；只有 TritonToGraph 的 1 个文件包含 TritonGPU 的 dialect 头文件"},
        {"upstream": "include/triton/Dialect/TritonGPU/**", "ascend": [], "note": "同上：昇腾用不到"},
        {"upstream": "lib/Conversion/**", "ascend": [], "note": "上游 TritonGPUToLLVM / TritonInstrumentToLLVM 等 lowering 昇腾不走，昇腾在 ttir 层用自己的 TritonToStructured / TritonToLLVM"},
        {"upstream": "lib/Analysis/**", "ascend": ["third_party/ascend/lib/BlockAuto", "third_party/ascend/lib/DynamicCVPipeline"], "note": "昇腾不用上游的 Allocation / Membar 分析；BlockAuto 的 Analysis.cpp 用上游的 AxisInfo（ModuleAxisInfoAnalysis），AxisInfo 的接口变化要昇腾跟着改；DynamicCVPipeline 的 2 个文件用到 Analysis/Utility.h。其余分析的行为变化不会传到昇腾"},
        {"upstream": "lib/CompilerPasses/**", "ascend": ["third_party/ascend/backend/compiler.py"], "note": "昇腾在 ttir 层只用了上游的 rewrite_tensor_descriptor_to_pointer / combine / reorder_broadcast / loop_unroll 四个 pass 和公共 pass；ttgpuir 的 pass 不用"},
        {"upstream": "python/triton/experimental/**", "ascend": [], "note": "Gluon 和上游的 sanitizer（consan / gsan / fpsan）昇腾不接入"},
        {"upstream": "bin/**", "ascend": ["third_party/ascend/patch"], "note": "triton-opt / RegisterTritonDialects 被 patch 修改以注册 Ascend dialect"},
        {"upstream": "CMakeLists.txt", "ascend": ["third_party/ascend/patch"], "note": "顶层 CMake 被 patch 修改（加入 Ascend 目标）"},
        {"upstream": "third_party/proton/**", "ascend": ["third_party/ascend/patch", "third_party/ascend/lib/ProtonToHIVM"], "note": "proton_patch.patch 修改 37 个 Proton 文件以接入昇腾（MSPTI、CANN 驱动、插桩 hook）"},
        {"upstream": "python/triton/runtime/**", "ascend": ["third_party/ascend/backend/driver.py", "third_party/ascend/backend/runtime", "third_party/ascend/backend/knobs.py"], "note": "昇腾 import triton.runtime 的 jit、autotuner、driver、cache、interpreter、errors；autotuner.py / interpreter.py / jit.py / cache.py 被 patch 直接修改"},
        {"upstream": "python/triton/tools/**", "ascend": ["third_party/ascend/patch", "third_party/ascend/tools/npu"], "note": "AOT 工具：compile.py / link.py 被 patch 修改，昇腾另有自己的 tools/npu"},
        {"upstream": "python/triton/__init__.py", "ascend": ["third_party/ascend/backend/knobs.py"], "note": "全局 knobs"},
        {"upstream": "python/triton/knobs.py", "ascend": ["third_party/ascend/backend/knobs.py"], "note": "昇腾的 backend/knobs.py 继承 triton.knobs.base_knobs 并挂载 knobs.ascend，不修改也不复制上游 knobs.py；仅当 base_knobs / env_* / toenv / get_cache_invalidating_env_vars 机制变化，或昇腾共用的通用默认开关（如 language.default_fp_fusion）语义变化时受影响；上游新增 NVIDIA / AMD / Proton 专属开关不需要昇腾同步"},
        {"upstream": "python/triton/_utils.py", "ascend": ["third_party/ascend/patch"], "note": "被 patch 直接修改，昇腾也 import triton._utils"},
    ],
    "ignore_prefixes": ["python/test/", "unittest/", "docs/", ".github/", "cmake/", "python/tutorials/",
                        "python/examples/", "benchmarks/"],
    # Each check restates a fact as a grep so that a new Ascend commit cannot make it
    # silently false.  ``pattern`` is a regex looked for line by line in the files under
    # ``under`` whose name matches ``include`` and whose path does not start with one of
    # ``exclude``; ``expect`` is the number of files with a match, an int or ``[min, max]``
    # (counts that only describe how widely something is used get a range).  The values were
    # verified against triton-ascend main 83178052fc (2026-12-07).
    "checks": [
        {"text": "昇腾后端没有 ttgir 阶段", "pattern": r"def make_ttgir\b", "under": "third_party/ascend/backend", "include": ["*.py"], "expect": 0},
        {"text": "make_ttir 在 backend/compiler.py", "pattern": r"def make_ttir\b", "under": "third_party/ascend/backend/compiler.py", "include": ["*.py"], "expect": 1},
        {"text": "make_ttir 运行上游的 rewrite_tensor_descriptor_to_pointer", "pattern": r"add_rewrite_tensor_descriptor_to_pointer\(", "under": "third_party/ascend/backend/compiler.py", "include": ["*.py"], "expect": [1, 20]},
        {"text": "make_ttir 运行上游的 combine", "pattern": r"ttir\.add_combine\(", "under": "third_party/ascend/backend/compiler.py", "include": ["*.py"], "expect": [1, 20]},
        {"text": "make_ttir 运行上游的 reorder_broadcast", "pattern": r"ttir\.add_reorder_broadcast\(", "under": "third_party/ascend/backend/compiler.py", "include": ["*.py"], "expect": [1, 20]},
        {"text": "make_ttir 运行上游的 loop_unroll", "pattern": r"ttir\.add_loop_unroll\(", "under": "third_party/ascend/backend/compiler.py", "include": ["*.py"], "expect": [1, 20]},
        {"text": "昇腾 C++ 广泛包含 Triton 的 Dialect.h", "pattern": r"triton/Dialect/Triton/IR/Dialect\.h", "under": "third_party/ascend", "include": ["*.cpp", "*.cc", "*.h", "*.hpp"], "exclude": ["third_party/ascend/unittest/"], "expect": [100, 200]},
        {"text": "昇腾 C++ 包含 Triton 的 Types.h", "pattern": r"triton/Dialect/Triton/IR/Types\.h", "under": "third_party/ascend", "include": ["*.cpp", "*.cc", "*.h", "*.hpp"], "exclude": ["third_party/ascend/unittest/"], "expect": [10, 30]},
        {"text": "昇腾 C++ 用到上游的 Analysis/Utility.h", "pattern": r"triton/Analysis/Utility\.h", "under": "third_party/ascend", "include": ["*.cpp", "*.cc", "*.h", "*.hpp"], "exclude": ["third_party/ascend/unittest/"], "expect": [1, 6]},
        {"text": "BlockAuto 用上游的 AxisInfo", "pattern": r"triton/Analysis/AxisInfo\.h", "under": "third_party/ascend/lib/BlockAuto", "include": ["*.cpp", "*.cc", "*.h", "*.hpp"], "expect": [1, 3]},
        {"text": "昇腾不用上游的 TritonGPUToLLVM", "pattern": r"TritonGPUToLLVM", "under": "third_party/ascend", "include": ["*.cpp", "*.cc", "*.h", "*.hpp"], "exclude": ["third_party/ascend/unittest/"], "expect": 0},
        {"text": "昇腾不用上游的 Allocation 分析", "pattern": r"triton/Analysis/Allocation\.h", "under": "third_party/ascend", "include": ["*.cpp", "*.cc", "*.h", "*.hpp"], "exclude": ["third_party/ascend/unittest/"], "expect": 0},
        {"text": "昇腾不用上游的 Membar 分析", "pattern": r"triton/Analysis/Membar\.h", "under": "third_party/ascend", "include": ["*.cpp", "*.cc", "*.h", "*.hpp"], "exclude": ["third_party/ascend/unittest/"], "expect": 0},
        {"text": "昇腾不接入 Gluon", "pattern": r"triton\.experimental\.gluon|triton\.experimental import gluon", "under": "third_party/ascend", "include": ["*.py"], "exclude": ["third_party/ascend/unittest/", "third_party/ascend/tutorials/"], "expect": 0},
        {"text": "昇腾不接入上游的 sanitizer", "pattern": r"triton\.experimental\.(consan|gsan|fpsan)", "under": "third_party/ascend", "include": ["*.py"], "expect": 0},
        {"text": "昇腾不接入 triton_kernels", "pattern": r"\btriton_kernels\b", "under": "third_party/ascend", "include": ["*.py"], "exclude": ["third_party/ascend/unittest/", "third_party/ascend/tutorials/"], "expect": 0},
        {"text": "昇腾 import triton.language.core", "pattern": r"^\s*(from|import) triton\.language\.core\b", "under": "third_party/ascend", "include": ["*.py"], "exclude": ["third_party/ascend/unittest/", "third_party/ascend/tutorials/"], "expect": [1, 999]},
        {"text": "昇腾 import triton.runtime（jit / cache / autotuner）", "pattern": r"^\s*(from|import) triton\.runtime\.(jit|cache|autotuner)\b", "under": "third_party/ascend", "include": ["*.py"], "exclude": ["third_party/ascend/unittest/", "third_party/ascend/tutorials/"], "expect": [3, 999]},
        {"text": "昇腾 import triton.compiler（compiler / code_generator）", "pattern": r"^\s*(from|import) triton\.compiler\.(compiler|code_generator)\b", "under": "third_party/ascend", "include": ["*.py"], "exclude": ["third_party/ascend/unittest/", "third_party/ascend/tutorials/"], "expect": [2, 999]},
        {"text": "昇腾 import triton.backends（compiler / driver）", "pattern": r"^\s*(from|import) triton\.backends\.(compiler|driver)\b", "under": "third_party/ascend", "include": ["*.py"], "exclude": ["third_party/ascend/unittest/", "third_party/ascend/tutorials/"], "expect": [2, 999]},
        {"text": "昇腾 import triton.knobs", "pattern": r"^\s*(from|import) triton\.knobs\b", "under": "third_party/ascend", "include": ["*.py"], "exclude": ["third_party/ascend/unittest/", "third_party/ascend/tutorials/"], "expect": [1, 999]},
        {"text": "昇腾 import triton._utils", "pattern": r"^\s*(from|import) triton\._utils\b", "under": "third_party/ascend", "include": ["*.py"], "exclude": ["third_party/ascend/unittest/", "third_party/ascend/tutorials/"], "expect": [1, 999]},
    ],
}


def ensure_map() -> dict:
    path = ASCEND_DATA_DIR / "map.json"
    m = read_json(path)
    if not m:
        write_json(path, DEFAULT_MAP, indent=1)
        m = DEFAULT_MAP
    return m


# ---------------------------------------------------------------- the snapshot of the Ascend code

def _git(clone: Path, *args: str, check: bool = True) -> str:
    proc = subprocess.run(["git", "-C", str(clone), *args], capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout).strip()[:300])
    return proc.stdout.strip()


def ascend_remote(clone: Path) -> str:
    """``upstream`` in a clone that is a fork of triton-ascend, ``origin`` in a plain clone (CI)."""
    return "upstream" if "upstream" in _git(clone, "remote").split() else "origin"


def _export(clone: Path, sha: str, target: Path) -> None:
    """``git archive`` of the Ascend code at ``sha`` into ``target``; no working copy is involved."""
    proc = subprocess.Popen(["git", "-C", str(clone), "archive", sha, *EXPORTED], stdout=subprocess.PIPE)
    with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:  # type: ignore[arg-type]
        tar.extractall(target, filter="data")
    proc.stdout.close()  # type: ignore[union-attr]
    if proc.wait() != 0:
        raise RuntimeError(f"git archive {sha[:12]} failed")


def snapshot_dir() -> Path:
    return ASCEND_DATA_DIR / "snapshot"


def snapshot() -> dict:
    """The Ascend code the analysis reads: triton-ascend ``main`` as last fetched from its
    remote, exported to ``snapshot/<commit>/``.  Returns ``{commit, commit_date, tree,
    baseline}``; ``tree`` is the git tree of ``third_party/ascend`` at that commit, so an
    analysis is only repeated when the Ascend code itself moved.  The local clone is used as
    the object store only -- its branch and working copy are never touched."""
    global _META
    if _META is None:
        clone = ASCEND_CLONE
        if not (clone / ".git").exists():
            raise SystemExit(f"triton-ascend clone not found at {clone}; point TRITON_ASCEND_REPO_PATH at a clone of triton-lang/triton-ascend")
        remote = ascend_remote(clone)
        ref = f"refs/remotes/{remote}/{ASCEND_BRANCH}"
        pin = os.environ.get(PIN_ENV, "").strip()
        sha = ""
        if pin:                                   # a pinned commit is still fetched, so the clone need not hold it
            try:
                _git(clone, "fetch", "--quiet", remote, pin)
            except RuntimeError:
                pass
            full = _git(clone, "rev-parse", "--verify", "-q", f"{pin}^{{commit}}", check=False)
            if not full:
                raise SystemExit(f"{PIN_ENV}={pin!r}: not a commit of triton-ascend in {clone}; unset it to follow {remote}/{ASCEND_BRANCH}")
            sha = full
        if pin:
            pass                                             # pinned: main is deliberately not followed
        elif os.environ.get("FR_ASCEND_OFFLINE") != "1":
            try:
                _git(clone, "fetch", "--quiet", remote, ASCEND_BRANCH)
                sha = _git(clone, "rev-parse", "FETCH_HEAD")
            except RuntimeError as exc:
                last = _git(clone, "rev-parse", "--verify", "-q", ref, check=False)
                raise SystemExit(
                    f"cannot fetch {remote}/{ASCEND_BRANCH} of triton-ascend: {exc}. The analysis has to follow the latest "
                    f"Ascend code, so it stops here. Fix the network and run again, or set FR_ASCEND_OFFLINE=1 to analyse "
                    f"against the last fetched state{f' ({ref} = {last[:12]})' if last else ', which does not exist yet'}.")
        if not sha:
            sha = _git(clone, "rev-parse", "--verify", ref)
        meta = {"commit": sha,
                "commit_date": _git(clone, "show", "-s", "--format=%cs", sha),
                "tree": _git(clone, "rev-parse", "--verify", "-q", f"{sha}:{EXPORTED[0]}", check=False)}
        target = snapshot_dir() / sha[:12]
        if read_json(target / ".snapshot.json") != meta or not (target / EXPORTED[0]).is_dir():
            import shutil
            shutil.rmtree(target, ignore_errors=True)              # with the symbol cache that belonged to it
            target.mkdir(parents=True)
            _export(clone, sha, target)
            write_json(target / ".snapshot.json", meta)          # complete only once the export is
        for old in snapshot_dir().iterdir():                      # one snapshot is kept: the current one
            if old != target:
                import shutil
                shutil.rmtree(old, ignore_errors=True)
        _META = meta | {"baseline": _baseline_of(target)}
    return _META


def _baseline_of(at: Path) -> str:
    """The upstream Triton version an Ascend checkout is based on (``python/triton/__init__.py``)."""
    try:
        text = (at / "python" / "triton" / "__init__.py").read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    m = re.search(r"^__version__\s*=\s*['\"]([^'\"]+)['\"]", text, re.M)
    return m.group(1) if m else "unknown"


def root() -> Path:
    """Where the Ascend code is read from: the checkout a test set up, or the snapshot."""
    return ROOT if ROOT is not None else snapshot_dir() / snapshot()["commit"][:12]


def meta() -> dict:
    """``{commit, commit_date, tree, baseline}`` of the snapshot; empty for a checkout that is not one."""
    return {} if ROOT is not None else snapshot()


def baseline_version() -> str:
    return _baseline_of(root())


def check_facts(map_: dict | None = None, at: Path | None = None) -> list[str]:
    """Run the map's ``checks`` against the Ascend code; the failures, empty when every fact holds."""
    map_ = map_ or ensure_map()
    at = at or root()
    failures: list[str] = []
    listed: dict[tuple, list[Path]] = {}
    for i, c in enumerate(map_.get("checks", []), 1):
        under, include, exclude = c.get("under", ""), tuple(c.get("include", ["*"])), tuple(c.get("exclude", []))
        if (under, include, exclude) not in listed:
            base = at / under
            if base.is_file():
                found = [base]
            elif base.is_dir():
                found = [p for p in sorted(base.rglob("*")) if p.is_file() and any(fnmatch.fnmatch(p.name, g) for g in include)
                         and not any(p.relative_to(at).as_posix().startswith(x) for x in exclude)]
            else:
                found = []
            listed[(under, include, exclude)] = found
        rx = re.compile(c["pattern"])
        n = 0
        for p in listed[(under, include, exclude)]:
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if any(rx.search(line) for line in text.splitlines()):
                n += 1
        low, high = (c["expect"], c["expect"]) if isinstance(c["expect"], int) else c["expect"]
        if not low <= n <= high:
            failures.append(f"check {i}（{c['text']}）：应为 {c['expect']}，实际 {n}"
                            f"（{under or '.'} 里匹配 /{c['pattern']}/ 的文件数）")
    return failures


# ---------------------------------------------------------------- the names the Ascend code uses

_CODE_SUFFIXES = (".py", ".cpp", ".cc", ".c", ".h", ".hpp", ".td")
_NOT_CALL_SITES = ("third_party/ascend/unittest/", "third_party/ascend/tutorials/")
_SYMBOL = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")


def symbols() -> dict[str, list]:
    """Every identifier of the Ascend sources (tests and tutorials left out) mapped to
    ``[file_count, files]``, where ``files`` lists the relative paths under
    ``third_party/ascend/`` whenever ``file_count <= 3`` (otherwise empty).  Naming the files
    for rare symbols lets the analysis distinguish a real call site (e.g.
    ``lib/BlockAuto/Analysis.cpp``) from an unrelated struct field of the same name (e.g.
    ``costmodel/.../Utils.h``).  Cached next to the snapshot."""
    global _SYMBOLS
    if _SYMBOLS is None:
        cache = None if ROOT is not None else root() / ".symbols_v2.json"
        _SYMBOLS = read_json(cache) if cache else None
        if not _SYMBOLS:
            files_of: dict[str, list[str]] = {}
            base = root() / "third_party/ascend"
            for p in sorted(base.rglob("*")) if base.is_dir() else []:
                if not p.is_file() or p.suffix not in _CODE_SUFFIXES or p.relative_to(root()).as_posix().startswith(_NOT_CALL_SITES):
                    continue
                try:
                    text = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                rel = p.relative_to(base).as_posix()
                for name in set(_SYMBOL.findall(text)):
                    files_of.setdefault(name, []).append(rel)
            table = {name: [len(paths), paths if len(paths) <= 3 else []] for name, paths in files_of.items()}
            if cache:
                write_json(cache, table)
            _SYMBOLS = table
    return _SYMBOLS


# ---------------------------------------------------------------- the patch files

def build_patch_catalog() -> dict:
    from src.data._extract_patches import build_patch_catalog as _build
    cat = _build(str(root()))
    cat["generated_at"] = now_iso()
    cat["ascend_commit"] = meta().get("commit")
    cat["ascend_repo"] = "triton-lang/triton-ascend"
    write_json(ASCEND_DATA_DIR / "patch_catalog.json", cat)
    return cat


def patch_catalog() -> dict:
    """The parsed patch files of the Ascend snapshot (rebuilt when the snapshot moved)."""
    cat = read_json(ASCEND_DATA_DIR / "patch_catalog.json")
    if not cat or cat.get("ascend_commit") != meta().get("commit"):
        return build_patch_catalog()
    return cat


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


def patched_by_module(cat: dict | None = None) -> dict[str, list[str]]:
    """``{module: [files]}`` of every upstream file an Ascend patch modifies -- where Ascend
    has a hand in each module it follows (``vocab.MODULE_PATHS``)."""
    cat = cat or patch_catalog()
    return modules_of(t["path"] for pf in cat.get("patch_files", []) for t in pf.get("target_files", []))


# ---------------------------------------------------------------- what Ascend builds on upstream

_UPSTREAM_BASES = ("BaseBackend", "GPUDriver", "DriverBase", "CodeGenerator", "InterpreterBuilder")
_CLASS = re.compile(r"^class\s+(\w+)\((\w+)\)", re.M)
_DERIVED: tuple[str, dict] | None = None


def derived_classes() -> dict[str, list[tuple[str, str]]]:
    """The classes of the Ascend sources that extend a class of the upstream Python API, read
    off the snapshot: ``{upstream base: [(Ascend class, file under third_party/ascend)]}``.  It
    is what the analysis says about a module's counterpart on the Ascend side, so it is computed
    from the code every time rather than written down and left to go stale."""
    global _DERIVED
    at = root()
    if _DERIVED and _DERIVED[0] == str(at):
        return _DERIVED[1]
    base = at / "third_party/ascend"
    out: dict[str, list[tuple[str, str]]] = {}
    for p in sorted(base.rglob("*.py")) if base.is_dir() else []:
        rel = p.relative_to(base).as_posix()
        if p.relative_to(at).as_posix().startswith(_NOT_CALL_SITES):
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for m in _CLASS.finditer(text):
            if m.group(2) in _UPSTREAM_BASES:
                out.setdefault(m.group(2), []).append((m.group(1), rel))
    _DERIVED = (str(at), out)
    return out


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


def context_version() -> str:
    """Names everything a per-feature Ascend analysis depends on besides the feature itself:
    the hand-written map, the Ascend code (the tree of third_party/ascend at the analysed
    commit), the baseline version and the set of patch files.  An analysis is only reused
    while this is unchanged."""
    import hashlib
    import json
    map_ = ensure_map()
    patches = sorted((pf.get("name"), tuple(t["path"] for t in pf.get("target_files", [])))
                     for pf in patch_catalog().get("patch_files", []))
    digest = hashlib.sha1(json.dumps(patches, ensure_ascii=False).encode()).hexdigest()[:8]
    tree = meta().get("tree") or "-"
    return f"map {map_.get('version')} / ascend {tree[:8]} / baseline {baseline_version()} / patches {digest}"


def _entries(rel: str, limit: int = 30) -> str:
    """Top-level names of a directory of the Ascend snapshot, directories with a trailing
    ``/``; empty when the directory is not there.  A directory that is a repository of its
    own (a submodule) is shown by its subdirectories only -- its dot files and READMEs say
    nothing about where Ascend code lives."""
    try:
        entries = [p for p in sorted((root() / rel).iterdir()) if not p.name.startswith(".") and p.name != "__pycache__"]
    except OSError:
        return ""
    if (root() / rel / ".git").exists():
        return "子仓库：" + ", ".join(p.name + "/" for p in entries if p.is_dir())[:limit * 12]
    names = [p.name + ("/" if p.is_dir() else "") for p in entries]
    return ", ".join(names[:limit]) + (f", … (+{len(names) - limit})" if len(names) > limit else "")


def exists(path: str) -> bool:
    """Whether an Ascend path the model names is in the snapshot; a name containing ``*``
    stands for any file of its directory."""
    if "*" in path:
        head = path.split("*", 1)[0]
        return (root() / (head if head.endswith("/") else head.rsplit("/", 1)[0])).is_dir()
    return (root() / path).exists()


def context_block(feature_paths: list[str], cat: dict | None = None, include_patches: bool = True) -> str:
    """The Ascend context of one feature (or a batch of single PRs when ``include_patches=False``,
    because each PR in a batch carries its own patch hits): the layout with what is really in
    each directory, the path rules touched, the patched files touched, and the baseline version."""
    map_ = ensure_map()
    cat = cat or patch_catalog()
    m = meta()
    where = f"（代码取自 triton-ascend main {m['commit_date']} 的版本，commit {m['commit'][:12]}）" if m.get("commit") else ""
    lines = [f"triton-ascend 的 main 当前对应上游 {baseline_version()}{where}。它的实现方式：自己的后端、passes 和 "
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
        lines += ["", "这批改动触及的上游区域与昇腾的关系（人工维护、对照昇腾代码核实过的规则）："]
        lines += [f"- {r['upstream']} → {', '.join(r['ascend']) or '昇腾用不到'}：{r.get('note', '')}" for r in rules]
    if include_patches:
        hits = patched_file_hits(cat, feature_paths)
        lines += ["", ("这个特性改动的上游文件里，被 Ascend patch 直接修改的只有下面这些：" if hits else
                       "这个特性改动的上游文件里，没有被 Ascend patch 直接修改的。")]
        lines += [f"- {h['path']} ← {', '.join(h['patches'])}" for h in hits]
        lines.append("这份清单是脚本按 patch 文件核对出来的：没有列出的上游文件就是没有被 patch 修改，不要在理由里假设别的文件被 patch 修改。")
    return "\n".join(lines)
