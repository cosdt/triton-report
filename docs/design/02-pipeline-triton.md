# 02 triton 流水线

> 状态：**旧方案，仅作历史参考**。2026-12-08 起本文描述的结构聚类实现已从代码里移除；现行流程见 [02c](02c-cards-and-features.md)，数据格式见 [01](01-data-model.md)。
>
> 以下为当时的草案，仅作历史参考。

## 1. 总览

```
ingest ──► commit_analysis ──► feature_building ──► feature_analysis ──► publish
 (抓取)       (Phase-1 便宜模型)      (聚类)             (影响 + 适配方案)     (聚合 + 部署)
                                                                              ▲
                                                              昇腾上下文：地图 + 检索切片
```

| 阶段 | 输入 | 输出 | LLM |
|---|---|---|---|
| ingest | GitHub API、源码克隆、release | `releases.json`、`commits/{sha}.json`（元数据部分） | 无 |
| commit_analysis | commit 元数据 + diff 摘要 | `phase1` 字段 | 便宜模型，批量 |
| feature_building | 全部 commit 的 `phase1` + 结构信号 | 特性记录（含 `commits`）、`_assignments.json` | pro，少量 |
| feature_analysis | 特性记录 + 上游源码 + 昇腾上下文切片 | `impact`、`adaptation`、`summary` | pro + 读源码的 agent |
| publish | 以上全部 | `index.json`、`views/`、Pages 部署 | 无 |

## 2. ingest

**数据源**
- 源码克隆：CI 中 `actions/checkout` triton-lang/triton（`fetch-depth: 0`），用于 `git log`、文件变更统计、按需取 diff。
- GitHub API：PR 正文、label、关联 issue；release 列表（tag、日期，只用于锚点）。
- 全部在 CI 用 `GITHUB_TOKEN` 完成；本机 HTTPS 间歇被墙，本地只做读取和调试。

**抓取范围**
- 闭区间：主线 `(from_sha, to_sha]`，锚点见 01 §3。
- 开放区间：`(latest_anchor_sha, HEAD]`，每日增量。
- 回填：按区间分批、断点续跑；每个 commit 的元数据一旦落盘不再重抓，除非 `--force`。

**标题解析**：`[Area] 描述 (#PR)`，实测 289/300 带 Area、299/300 带 PR。解析失败的进入告警列表，不静默丢弃。

## 3. commit_analysis（Phase-1）

**目的**：给聚类提供每个 commit 的一句话语义，给分诊提供昇腾相关性初判。便宜模型，批量。

**分诊（跳过 LLM）**
- 路径规则：所有文件都是测试、文档、CI、教程、示例、基准、构建脚本、依赖版本固定文件（`cmake/*.json`、`*.bc`）的 commit 直接标 `skip_reason`，`changes_product_code = false`，不送模型。v3.8.0..v3.9.0 的 684 个 commit 中 104 个属于这一类。
- 路径优先于模型：只要改了 Triton 自己的源码文件（`lib/`、`include/`、`bin/`、`tools/`、`third_party/<vendor>/` 下除测试 / 示例 / 构建以外的源码、`python/triton/`、`python/src/`、`python/triton_kernels/triton_kernels/`、`proton/`、triton-ascend 的 `patch/*.patch`），`changes_product_code` 就是 true，模型说不是也被覆盖。同一个提示词问两遍，模型在 12/632 个 commit 上翻转过（triton_kernels 库、一次改了 55 个源文件的 C++20 升级、构建开关），路径没有这个问题。路径定不了的（`cmake/` 里的非版本文件、顶层脚本、`python/triton/__init__.py`）才由模型判断。
- 面积规则：`area ∈ {AMD, NVIDIA, ...}` 且路径不含共享目录的，`ascend_relevance = none`，仍产出 `intent`（聚类需要）但可跳过 `touched_interfaces`。
- 实测 AMD + NVIDIA 占 44%，这部分成本很低。

**批量 Prompt 要点**
- 一次 20 个 commit，输入：标题、PR 正文摘要、变更文件列表、diff 的 stat（不含全文）。
- 输出每个 commit：`intent`（一句）、`changes_product_code`（是否修改产品代码（编译器 / 运行时 / Python API / 工具，重构也算；只改测试 / CI / 构建 / 文档 / 依赖版本为 false））、`type`（`new_feature / bugfix / improvement / perf / refactor`，按此优先顺序取第一个符合的）、`breaking`（下游是否需要适配；修明显错误的行为和纯新增不算）、`touched_modules`、`touched_interfaces`、`ascend_relevance`。
- 标签各回答一个问题、互相正交（2026-12-05 起取代单一 `category`）：旧分类把性质（新功能 / 修复 / 性能 / 重构）、破坏性、厂商范围、是否噪声挤在一个单选里，124 个 `[AMD]` commit 有 77 个被标成 `hardware_specific` 而只有 5 个 `new_feature`，109 个 Fix 标题散在 6 个类别里。厂商范围不再问 LLM：标题标签和文件路径说明代码在哪，`ascend_relevance` 说明昇腾是否需要关心。
- 卡片上直接写明路径的结论（`product code: yes / no / unknown`）：模型不再对已经由路径判定的 commit 二次猜测，只对 unknown 自己判断；它把改了源码的 commit 答成"不改产品代码"的比例从 4% 降到 1% 以下，剩下的由一次只问 type 的小调用补上（`_reask_type`），不留默认标签。
- 标签没有标准答案，用"同一提示词问两遍的一致率"衡量边界是否清楚（v3.8.0..v3.9.0，579 个改产品代码的 commit）：`changes_product_code` 由路径决定；`type` 两遍一致 87.7%（bugfix 94%、perf 92%、refactor 90%、new_feature 86%、improvement 63%）；`breaking` 97.2%。旧的单选 `category` 只有 69.2%。给 type 规则加关键词判据的版本测出来更低（84.9%），没有采用。
- 结构化输出，解析失败重试一次，仍失败则该 commit 标 `phase1_error` 并进入告警，不写占位数据。

## 4. feature_building

目标：把区间内几百个 commit 组织成 10~30 个主题级特性，加上一个"其他变更"桶。**唯一机制是聚类**，不使用 release notes：追上版本之后，新变更在合入时就要被归类，那时并不存在 notes；算法不能依赖一个将来会消失的输入。算法细节见 [02b 聚类算法](02b-feature-clustering.md)。

### 4.1 结构预聚类（零 LLM）

- 信号：`area` 前缀、文件路径共现（改同一批文件的 commit）、时间邻近、同一 PR 关联 issue、commit 标题中的共同关键词。
- 产出候选簇：每簇一组 sha + 共同路径 + 时间跨度。只作为下一步的输入，不直接成为特性。

### 4.2 两种运行模式，同一个引擎

- **回填（batch）**：对一个历史区间，按时间顺序把全部 commit 卡片一次交给 4.3 的聚类流程。用于首次建立 v3.6.0 之后各区间的特性，是一次性的。
- **增量（每日）**：开放区间每天只处理新来的 commit（4.5）。这是产品长期运行的**主模式**——追上版本后，上游每合入一批变更就立刻被归类，不等任何 release。

两种模式产出同一套数据结构；回填得到的闭区间特性与增量得到的开放区间特性通过 `continues` 关联。release notes 不进入任何一种模式；Phase 1 可用它做离线对照（§10）。

### 4.3 语义聚类（pro 模型）

- 输入：候选簇摘要 + 未归属 commit 的 `intent`。
- 输出：特性列表，每个含名称、一句话定义、成员 sha 及 `core/related` 角色、`confidence`；特性的 `type` / `breaking` / `ascend_relevance` 落盘时由成员 commit 的 Phase-1 标签推导。
- 约束：目标 10~30 个；过大的簇（> 80 个 commit）必须拆分；单 commit 的簇除非是独立新特性，否则并入"其他变更"。
- 多轮：第一轮生成，第二轮自检（重复、过粗、命名质量），必要时第三轮修正。

### 4.4 兜底与账本

- 未归入任何特性的 commit 进"其他变更"，按 `area` 分组，`feature_id = other-{area}`。
- 写 `_assignments.json`，校验 `total == assigned`。覆盖率不是 100% 则该区间不进入下一阶段。

### 4.5 增量（开放区间）与封板

- 每日：新 commit 先尝试分配给已有特性（LLM 二选一：归入已有 / 新建），新建的进下一周整合。
- 每周整合：合并相近特性、重命名、拆分过大特性，按 01 §7 的 ID 规则处理。
- 新 release 发布：对刚闭合的区间跑一次整合（4.3 的自检轮：合并碎片、拆分过大），然后标记 `frozen = true`，之后不再变动；开放区间从新锚点重新开始。

### 4.6 质量指标（每次构建产出）

- 特性数、其他变更占比、平均每特性 commit 数、单 commit 特性数（碎片率）、置信度分布、周整合时的合并/拆分次数。

## 5. feature_analysis（影响 + 适配方案）

**目的**：对每个特性，用 pro 模型 + 可读源码的 agent，产出人话摘要、昇腾影响、文件级适配方案。

**输入**：特性记录（含 commit 列表与 `intent`）、上游源码（commit 的 diff 与相关文件）、昇腾上下文切片（§6）、相关经验（按路径/关键词检索 lessons）。

**Agent 流程**
1. 读特性下的 commit diff，归纳这个特性改了哪些接口、数据结构、运行时行为。
2. 读上游相关源码，确认对外接口面的变化（新增/修改的 IR、Python API、backend 约定）。
3. 用 `map.json` 的路径规则定位昇腾侧对应组件，检索切片（§6），看现有实现与 patch。
4. 判定影响等级，写依据；列出涉及组件、上游接口、patch 冲突风险。
5. 写适配方案：工作量、前置特性、步骤（文件级）、测试、风险；引用相关经验。
6. 产出摘要。

**输出**：填充特性记录的 `summary`、`impact`、`adaptation`。

**缓存与失效**：`input_hash = hash(commit 集合, ascend/map.json version, patch_catalog version)`。哈希不变则跳过；昇腾上下文刷新时只重算 `affected_components` 命中变化范围的特性。

**失败处理**：单个特性分析失败不影响其他；重试两次后标 `analysis_error`，看板显示"分析缺失"，不写占位。

## 6. 昇腾上下文：极简地图 + 按特性检索切片

现有做法是 opencode 读整个 triton-ascend 源码生成 70~90KB 的 `architecture.json`，每次分析全量塞进 prompt，目的是省 token。问题是全量依然贵、大部分与当前特性无关、且容易过期。新做法：

1. **全局地图** `ascend/map.json`（≤5KB，基本静态）：目录结构与模块职责一句话、patch 清单、关键接口、上游路径 → 昇腾组件的映射规则。每次分析都带。
2. **按特性检索**：分析特性 X 时，按 X 的 `paths` / `touched_interfaces` 用映射规则找到昇腾侧对应的 patch 文件 / backend 目录 / 接口实现；用 AST 只提取相关切片（函数签名、类、patch 入口）与必要源码片段。
3. **patch 目录**由 `_extract_patches.py` 确定性解析，零 LLM 成本。

"架构上下文"从一个大文件变成"地图 + 检索过程"，比现有形式更省 token，切片直接来自源码不会过期。

**地图维护**：初始人工编写；patch 清单自动合并；每次 release 后人工 review 一次。MCP 的 `get_ascend_context` 对应提供地图与按需切片。

## 7. publish

- 生成每个区间的 `index.json`、`_catalog.json`、`views/{project}/{range}.json`。
- 校验账本不变量（01 §6）后才写。
- 触发 Pages 部署；MCP 直接读 `data/`。

## 8. 调度、成本、回填

| 项 | 方案 |
|---|---|
| 每日 | 开放区间增量：ingest 新 commit → Phase-1 → 增量分配 → 新特性分析 → publish |
| 每周 | 开放区间整合 |
| release 事件 | 闭区间整合 + 封板；新开放区间开始 |
| 回填 | 首次对 v3.6.0 之后各区间分批回填（约 2000 commit）；按区间一个 workflow run，断点续跑 |

成本量级（每区间约 700 commit）：Phase-1 约 35 次批量调用；聚类 3 轮约 50~100 次；特性分析约 20 个 × 5~20 次 agent 调用。相对现有逐 commit 深分析总量更低。

## 9. 幂等与失败处理

- 每个阶段以输入哈希判断是否已产出，重跑安全。
- LLM 调用带重试与结构校验；失败标错进告警，不写占位。
- GitHub API 限额：PR 元数据按 PR 号缓存，命中不重取。

## 10. Phase 1 验收（triton 部分）

目标区间：**v3.8.0 → v3.9.0**（主线上 684 个 commit）用**回填模式**；**v3.9.0 → main**（开放区间，400+ commit）用**增量模式**按天重放。两种模式都要验证，因为增量是长期主模式。

1. 特性数 10~30，允许 1~2 个单 commit 特性。
2. 覆盖率 100%，"其他变更"占比 ≤ 30%。
3. 人工抽查：命名可理解、边界合理、无重复；影响判定与对代码的了解一致。
4. 每个 `medium` / `high` 影响的特性有文件级可执行方案。
5. 增量重放的稳定性：按天重放得到的特性集合与整段回填的结果在 ID 继承规则下大体一致；一周内新建又合并掉的特征数量可控。
6. 产出评估报告：质量指标（§4.6）、失败清单、标注样例，用于校准标签定义与迭代 Prompt。可选对照：用 v3.9.0 的 release notes 离线检查自动聚类是否复现了官方列出的特性——**只作评估，不作输入**。

## 11. 可参考的旧实现

- `fetch_commits.py`：本地仓读取、diff 抽取。
- `_source_repo.py`：remote 解析。
- `_source_cache.py`：AST 接口提取——正是 §6 检索切片需要的能力。
- `_extract_patches.py`：patch 目录解析。
- `analyze_commits.py` 的 fail-loud 原则：LLM 失败不写占位数据。
