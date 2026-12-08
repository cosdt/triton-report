# 03 triton-ascend 流水线

> 状态：部分过时。共用流程以 [02c](02c-cards-and-features.md) 为准（卡片 → 特性清单 → 逐卡归类 → 复核 → 落盘 → 分析），数据格式见 [01 数据模型](01-data-model.md)。本文里引用 [02b](02b-feature-clustering.md) 聚类的段落已过时；仍然有效的差异只有：triton-ascend 只做特性、不写昇腾结论；release 线与区间的处理；卡片需要自己的层表。

## 1. 定位

给**想了解 triton-ascend 新特性**的人看：triton-ascend 在某个大版本之间、或最近一段时间（例如 1 个月）做了哪些新特性、有哪些相关 commit。

- 做特性聚类，**不做**昇腾影响与适配方案（它自己就是昇腾后端，谈不上"适配自己"）。
- **不做**测试覆盖类分析。
- 不使用 release notes（与 triton 一致，原因见 [02 §4](02-pipeline-triton.md)）。
- 监控主线：`main`。

## 2. 与 triton 流水线的差异

| 阶段 | triton | triton-ascend |
|---|---|---|
| ingest | 标题 `[Area] 描述 (#PR)`；release 从 main 切点锚定 | 标题 `[Area](feat\|fix) 描述 (#PR)`，多出 `type`；release 锚点不可靠，以时间段为主 |
| commit_analysis | `ascend_relevance`、`touched_interfaces` 都要 | 不产出 `ascend_relevance`；`touched_interfaces` 可选 |
| feature_building | 聚类（同一引擎） | 聚类（同一引擎） |
| feature_analysis | 影响 + 适配方案 + 摘要 | 跳过；改为轻量的 **summary 阶段**只写摘要 |
| 昇腾上下文 | 需要 | 不需要 |
| 特性记录 | 全字段 | `impact`、`adaptation` 为 `null` |
| MCP | 全部工具 | `project=triton-ascend` 时只返回特性与 commit 相关内容 |

## 3. 主线与区间

**主线**：`upstream/main`（triton-lang/triton-ascend），只监控这一条；`release/*`、`master` 等其他分支不监控。

**区间的三种情况**

| 情况 | 处理 |
|---|---|
| 时间段（主视角） | 最近 1 / 3 / 6 个月，或自定义起止日期；直接按 commit 日期切 main |
| release 锚点（尽力） | release 分支跟随 main 的线（如 3.6.0 线，`merge-base` 在 2026-10-12，之后 main 还有 259 个 commit）：锚点 = `merge-base(tag, main)` |
| release 锚点（不可靠） | cherry-pick 维护的 release 线（如 3.2.x）：`merge-base` 远早于 tag 或不在合理位置，退化为 `tag_date_fallback`——取 main 上日期 ≤ tag 日期的最后一个 commit，并在 `releases.json` 标 `anchor_method` |

**tag 冲突**：triton-ascend 的 tag 名与 triton 完全相同（都是 `vX.Y.Z`），而本地克隆通常同时 fetch 了两个 remote 的 tag，本地 tag 不可信。流水线一律用 GitHub API 按 repo 取 release 列表与 tag sha，数据里所有 ID 带 `triton-ascend` 命名空间。

**triton-ascend 自己的 release**（2026-11-29 实测）：v3.2.2（2026-07-31）、v3.2.2.post2（10-16）、v3.6.0（10-16）、v3.6.0.post2（10-29）。补丁版本（`.postN`）记录但不作默认边界。

## 4. ingest 的差异

- 标题解析增加 `type`（`feat` / `fix`），实测 273/300 带 Area、286/300 带 PR。
- 历史上 main 有 gitcode 镜像时期的 merge commit（`!1790 merge sn into main` 一类）。处理规则：只遍历 first-parent，跳过 merge commit 本身；这类旧时期的 commit 若无 Area，`area` 由路径推断。
- 2025 年前的 PR 元数据来自 gitcode，GitHub API 拿不到，`pr_meta` 允许为空；近期（GitHub 原生 squash 时期）正常获取。

## 5. feature_building 的差异

- 与 triton 同一引擎（[02b](02b-feature-clustering.md)）：路径共现 + `area` + `(feat|fix)` 类型 + 时间邻近做预聚类，再语义聚类。
- 目标密度按 commit 数等比：triton 一个区间约 700 commit 对应 10~30 个特性；triton-ascend 时间段按每 25~70 个 commit 一个特性估算。

## 6. summary 阶段（替代 feature_analysis）

对每个特性，用 pro 模型写一段人话摘要：是什么、解决了什么问题、怎么用（若有新 API）。输入：特性下的 commit `intent`、PR 正文摘要、关键 diff。输出：填充 `summary`。成本远低于 feature_analysis。

## 7. 看板与 MCP 上的表现

- 看板：项目切换到 triton-ascend 时，隐藏影响与适配区块；总览的 KPI 为特性数、`feat/fix` 比例、热点区域、时间线。
- MCP：`list_features(project="triton-ascend", range=...)`、`get_feature` 返回摘要与 commit；`impact` / `adaptation` 字段为 `null`。

## 8. Phase 1 验收（triton-ascend 部分）

目标区间：**最近 3 个月**（main）。

1. 特性数与 commit 数等比（每 25~70 个 commit 一个特性）。
2. 覆盖率 100%，"其他变更"占比 ≤ 30%。
3. 人工抽查：命名可理解、`feat` 类特性没有被 `fix` 淹没、边界合理。
4. 每个特性有一段可读摘要。
5. 验证"不做适配分析"的分支确实零成本跳过 feature_analysis。

## 9. 可参考的旧实现

- 现有流水线对 triton-ascend 的抓取逻辑（路径、remote 解析）。
- `data/triton-ascend/lessons/` 的经验结构（与本篇无关，但 MCP 复用）。
