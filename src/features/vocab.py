"""The two fixed vocabularies the analysis stage chooses from and the dashboard shows as tags:
what kind of change a feature is, and in which upstream modules Ascend has to adapt.

``{code: (label, definition)}``.  The code is what is stored; the label is what is shown; the
definition is what the tag says on hover.
"""
from __future__ import annotations

import fnmatch

# What kind of change a feature is -- one, the main one; the tag in front of the feature.
CATEGORIES = {
    "new": ("新功能", "新增的能力：新的算子、API、语言特性、后端能力"),
    "perf": ("性能优化", "让编译或运行更快、更省资源，不改变语义"),
    "fix": ("缺陷修复", "围绕同一个问题的一批正确性修复：误编译、崩溃、结果错误"),
    "refactor": ("重构", "结构调整、重命名、代码整理，行为不变"),
    "api": ("接口变更", "用户可见的 API 或语义发生了变化（含破坏性变更），不是新增能力"),
    "tooling": ("工具与调试", "Proton、profiler、调试与诊断工具、AOT 工具"),
    "build": ("构建与依赖", "工具链升级、构建系统、依赖、CI"),
}

# Why Ascend has to adapt: the upstream modules Ascend has work in -- several per feature, in the
# order its adaptation steps name them.  ``patch`` stands alone: Ascend's own code stays as it is
# and only the Ascend patch has to be applied to the new upstream code again.
REASONS = {
    "language": ("language Op", "tl 的 op、dtype、语义或默认行为变了，昇腾要补实现、改自己 patch 里的语义处理，或同步默认值"),
    "ttir": ("TTIR 定义与 pass", "Triton IR 的 op、类型、属性定义，或 TTIR 上的 pass 与分析变了"),
    "codegen": ("Code generator", "AST 到 TTIR 的生成规则变了"),
    "pipeline": ("编译流水线", "编译流程、阶段调度、CompiledKernel 或后端基类变了"),
    "autotune": ("Autotune", "自动调优的流程、配置、测时或回调变了"),
    "jit": ("JIT 与缓存", "JIT 的特化规则、启动路径、缓存键或钩子变了"),
    "driver": ("Driver / Launcher", "设备管理、模块加载、启动器或内存分配变了"),
    "tools": ("工具", "昇腾接入的 Proton、解释器、AOT、triton-opt、插件等工具变了"),
    "build": ("构建与依赖", "LLVM 版本、CMake、绑定框架或打包变了"),
    "patch": ("纯 patch 变更", "昇腾代码不用改，只是 Ascend patch 要在新版本上重新应用"),
}
MODULES = tuple(code for code in REASONS if code != "patch")     # what an adaptation step that changes code follows

# What one adaptation step does: apply the Ascend patch to the new upstream code again, change
# Ascend's own code (naming the one module it follows), or only verify.
KINDS = {"patch": "只重新应用 patch", "code": "改昇腾代码", "verify": "只验证"}

# Where each module lives upstream.  The script reads off these which modules a change touches
# and which patched files lie in a module.  A file in none of them is either code Ascend does not
# run at all (``UNUSED_PATHS``) or one to be judged by what it is for (knobs.py, tests, docs).
MODULE_PATHS = {
    "language": ("python/triton/language/**",),
    "ttir": ("include/triton/Dialect/Triton/**", "lib/Dialect/Triton/**", "lib/Analysis/**", "include/triton/Analysis/**",
             "python/src/ir.cc", "python/src/ir.h", "python/src/passes.cc"),
    "codegen": ("python/triton/compiler/code_generator.py",),
    "pipeline": ("python/triton/compiler/compiler.py", "python/triton/compiler/errors.py", "python/triton/compiler/__init__.py",
                 "python/triton/backends/compiler.py", "python/triton/backends/__init__.py", "python/triton/errors.py"),
    "autotune": ("python/triton/runtime/autotuner.py",),
    "jit": ("python/triton/runtime/jit.py", "python/triton/runtime/cache.py", "python/triton/runtime/_async_compile.py",
            "python/src/specialize.cc", "python/triton/_compile_warmup*.py"),
    "driver": ("python/triton/backends/driver.py", "python/triton/runtime/driver.py", "python/triton/runtime/build.py",
               "python/triton/runtime/_allocation.py", "third_party/*/backend/driver.py", "third_party/*/backend/*launcher*"),
    "tools": ("third_party/proton/**", "python/triton/experimental/**", "lib/Dialect/Gluon/**", "include/triton/Dialect/Gluon/**",
              "lib/Dialect/TritonInstrument/**", "include/triton/Dialect/TritonInstrument/**", "lib/Conversion/TritonInstrument*/**",
              "lib/Tools/**", "include/triton/Tools/**", "python/triton/runtime/interpreter.py", "python/src/interpreter.cc",
              "python/triton/tools/**", "bin/**", "python/src/gluon_ir.cc", "python/triton/_instrumentation.py"),
    "build": ("CMakeLists.txt", "**/CMakeLists.txt", "cmake/**", "python/build_helpers.py", "setup.py", "pyproject.toml", "Makefile",
              "scripts/**", "python/requirements*.txt", "test-requirements.txt", "python/src/main.cc", "third_party/f2reduce/**"),
}
UNUSED_PATHS = ("lib/Dialect/TritonGPU/**", "include/triton/Dialect/TritonGPU/**", "lib/Conversion/**", "include/triton/Conversion/**",
                "lib/Dialect/TritonNvidiaGPU/**", "include/triton/Dialect/TritonNvidiaGPU/**", "lib/Target/**", "include/triton/Target/**",
                "third_party/nvidia/**", "third_party/amd/**", "python/triton_kernels/**")

REASON_ORDER = tuple(REASONS)          # the order the Ascend view lists the groups in
CATEGORY_ORDER = tuple(CATEGORIES)


def module_of(path: str) -> str | None:
    """The module a repository path lies in; ``None`` when it lies in none."""
    return next((m for m, patterns in MODULE_PATHS.items() if any(fnmatch.fnmatchcase(path, p) for p in patterns)), None)


def is_unused(path: str) -> bool:
    """Whether a path lies in code Ascend does not run at all."""
    return any(fnmatch.fnmatchcase(path, p) for p in UNUSED_PATHS)


def modules_of(paths) -> dict[str, list[str]]:
    """``{module: [paths]}`` of the paths that lie in a module, each path once."""
    out: dict[str, list[str]] = {}
    for path in sorted(set(paths)):
        module = module_of(path)
        if module:
            out.setdefault(module, []).append(path)
    return out


def vocabulary() -> dict:
    """Both vocabularies as written into every range index, so that the dashboard shows the
    same labels and definitions the model chose from (and the names of the step kinds)."""
    return {"category": {c: {"label": l, "definition": d} for c, (l, d) in CATEGORIES.items()},
            "reason": {c: {"label": l, "definition": d} for c, (l, d) in REASONS.items()},
            "kinds": dict(KINDS), "reason_order": list(REASON_ORDER), "category_order": list(CATEGORY_ORDER)}
