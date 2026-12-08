"""The two fixed vocabularies the analysis stage chooses from and the dashboard shows as
tags: what kind of change a feature is, and why Ascend has to adapt to it.

``{code: (label, definition)}``.  The code is what is stored; the label is what is shown; the
definition is what the model is told and what the tag says on hover.
"""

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

# Why Ascend has to adapt -- one, the main one; only for a feature that needs adaptation.
REASONS = {
    "op": ("op 变更", "上游新增、修改或删除了 op、类型、属性、trait（IR 定义），昇腾要实现或补处理"),
    "interface": ("接口变更", "昇腾代码有真实调用点的上游接口（函数、类、Python 模块）变了"),
    "behavior": ("行为变化", "昇腾共用的代码（前端语义、运行时、昇腾运行的公共 pass 和分析）行为变了，需要验证或同步"),
    "patch": ("patch 冲突", "只是昇腾 patch 改过的上游文件变了，要 rebase patch，不改逻辑"),
    "deps": ("依赖升级", "LLVM / MLIR / 工具链版本变化，昇腾的 C++ 要适配"),
}

REASON_ORDER = tuple(REASONS)          # the order the Ascend view lists the groups in
CATEGORY_ORDER = tuple(CATEGORIES)


def vocabulary() -> dict:
    """Both vocabularies as written into every range index, so that the dashboard shows the
    same labels and definitions the model chose from."""
    return {"category": {c: {"label": l, "definition": d} for c, (l, d) in CATEGORIES.items()},
            "reason": {c: {"label": l, "definition": d} for c, (l, d) in REASONS.items()},
            "reason_order": list(REASON_ORDER), "category_order": list(CATEGORY_ORDER)}
