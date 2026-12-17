# triton-report 功能设计：数据模型与存储

> 英文标题：[RFC] triton-report Design: Data Model and Storage
> 状态：草案
> 上级文档：[00 总览与架构](00-architecture.md)
> 需求依据：[01 数据模型所对应的需求](../requirements/README.md)——RC-01、RC-09、RF-01、RF-07、RF-09、RF-11、RA-07、RA-09、RD-05、RD-06、R0-05、R0-09、R0-10、R0-11

## 1. 存储原则

- **一切数据都是仓库里的 JSON 文件。** 人能直接读，git 能管版本，看板和接口直接读，不需要数据库和服务端。
- **一次写入，原子替换。** 每个文件先写到临时文件再替换，任何时刻磁盘上的文件都是完整的。
- **格式稳定。** 同一份数据写两次得到逐字节相同的文件（时间戳字段除外），便于比较和发现变化。
- **可以重建。** 提交记录能从上游仓库和 GitHub 重新取到；卡片、归类、结论能按规则重新生成；昇腾上下文能从昇腾主干重新快照。存储里不保存任何无法重建的中间状态。
- **原始字段与派生字段分开。** 从外部取到的内容原样保留；解释、归类、结论写在各自的字段里，互不覆盖。
- **上游文本是不可信内容。** 标题、正文、PR 描述按原样存储和传输，展示和导出的一方负责不让其中的内容被执行。

## 2. 目录布局

```
data/
  projects/<project>/
    upstream/
      releases.json                 release tag 在主干上的锚点
      commits/<sha>.json            提交记录
      commits-by-date/<date>.json   日索引：某天合入的提交
      commits-by-date/_dates.json   日期清单：每个日期的条数、数据的截止时间
    features/
      ranges/<label>/               一个版本区间一个目录
        index.json                  区间索引：特性列表、不归属、统计、词表
        f-<project>-<label>-NNNN.json   特性记录
        export.xlsx                 导出文件
      _assignments.json             账本：每条提交在每个区间的归属
      _ranges.json                  可查区间的清单
      _debug/                       模型的原始回答（不入库）
  ascend/
    map.json                        昇腾上下文里人工写下的事实与核对规则
    patch_catalog.json              昇腾 patch 修改的上游文件（由快照解析生成）
    context.json                    当前昇腾快照的元信息与核对结果
    snapshot/<commit>/              昇腾主干的快照（不入库，只留当前一份）
site/                               静态看板
```

## 3. 实体与关系

```mermaid
erDiagram
  RELEASES ||--o{ COMMIT_RECORD : contains
  COMMIT_RECORD ||--o| CARD : has
  COMMIT_RECORD ||--o| PHASE1 : has
  COMMIT_RECORD ||--o| RELEVANCE : has
  RANGE_INDEX ||--o{ FEATURE_RECORD : lists
  RANGE_INDEX ||--o{ OTHER_ENTRY : lists
  FEATURE_RECORD ||--o{ COMMIT_RECORD : member
  FEATURE_RECORD }o--|| FEATURE_RECORD : merged_from
  RANGE_INDEX }o--o| ASCEND_CONTEXT : judged_against
  LEDGER ||--o{ RANGE_INDEX : covers
  ASCEND_CONTEXT ||--o{ PATCH_CATALOG : builds
```

| 实体 | 存在哪里 | 谁写 | 谁读 |
|---|---|---|---|
| RELEASES | `upstream/releases.json` | ingest | 全部阶段（解析区间） |
| DAY_INDEX | `upstream/commits-by-date/` | ingest | commit 看板、接口 |
| UPSTREAM_STRUCTURE | `upstream/architecture.json`（目录职责说明及其依据的源码树版本） | 结构说明阶段 | 提交详情页、接口 |
| COMMIT_RECORD | `upstream/commits/<sha>.json` | ingest、phase1、cards、relevance | 全部阶段、看板、接口 |
| CARD / PHASE1 / RELEVANCE | 提交记录里的三个块 | cards、phase1、relevance | 归纳、归类、分析、看板 |
| FEATURE_RECORD | `ranges/<label>/f-*.json` | materialize、analyze | 看板、导出、接口 |
| RANGE_INDEX | `ranges/<label>/index.json` | materialize、analyze | 看板、导出、接口 |
| OTHER_ENTRY | 区间索引的 `other_bucket.prs[]` | materialize、analyze | 看板、导出、接口 |
| LEDGER | `_assignments.json` | materialize | 不变量校验、接口 |
| ASCEND_CONTEXT | `ascend/` | ascend_context | relevance、analyze、接口 |
| PATCH_CATALOG | `ascend/patch_catalog.json` | ascend_context | 同上 |

一条提交记录只有一个，卡片、标签、与昇腾的关系各只有一块；特性记录属于一个区间，跨版本合并而来的特性通过 `sources` 指回它来自的单版本特性。

## 4. 记录定义

### 4.1 提交记录

| 字段 | 内容 | 来源 |
|---|---|---|
| `sha`、`committed_at`、`date`、`author` | 提交本身 | 规则（git） |
| `title`、`body_excerpt` | 标题与正文 | 规则（git） |
| `desc`、`area`、`areas`、`type` | 标题解析出的描述、区域标签、类型 | 规则（标题格式 `[Area] 描述 (#PR)`） |
| `pr`、`backport_pr` | PR 编号 | 规则（标题） |
| `pr_meta` | PR 描述全文与节选、引用的 issue 与 PR、关闭的 issue、来源标记 | 规则（GraphQL，一批 40 个） |
| `files[]` | 改动文件：路径、状态、增删行数 | 规则（git） |
| `diff_stat` | 文件数、增删行数合计 | 规则 |
| `first_seen_range` | 由哪个区间首次取入 | 规则 |
| `feature_id` | 在首次取入它的那个区间里的归属 | materialize |
| `phase1` | `version`、`changes_product_code`、`breaking`、是否由路径判定 | phase1 |
| `card` | `version`、`summary`、`changes[]`、`layers[]` | cards |
| `ascend_relevance` | `version`、`related`、`reason`、`basis`（依据：patch 命中 / 调用点 / 只在昇腾不用的代码 / 非产品代码 / 模型判断） | relevance |

回退和重新落地不单独存储：由 `reverts` 模块按标题和正文里的标记在任何需要的时候从记录里读出来（RC-08、RF-07），这样规则变了不用迁移数据。

### 4.2 特性记录

| 字段 | 内容 | 来源 |
|---|---|---|
| `id`、`project` | 标识 | materialize |
| `name`、`definition` | 名称、清单里的定义 | catalog（跨版本合并的由 union 写） |
| `what`、`steps[]`、`one_thing`、`category` | 做了什么、分了几步、是不是一件事、类别 | analyze |
| `reverted`、`revert_note` | 是否已回退、回退说明 | analyze |
| `verdict`、`verdict_reason` | 昇腾结论与理由 | analyze（脚本落定） |
| `impact` | `level`、`reasons[]`、`rationale`、`affected_components[]`、`upstream_interfaces[]`、`patch_conflict_risk`、`context_note`、`patch_hits[]`、`corrected`（结论被规则改过） | analyze |
| `adaptation` | `effort`、`steps[]`（每步 `title`、`kind`、`module`、`files[]`、`detail`）、`tests[]`、`risks[]` | analyze |
| `range` | `from`、`to`、`from_sha`、`to_sha` | materialize |
| `first_seen`、`last_seen` | 成员的起止日期 | materialize |
| `commits[]` | 成员：`sha`、`date`、`title`、`pr`、`votes`（归类的一致程度）、`breaking` | materialize |
| `layers[]`、`areas[]`、`paths[]` | 成员的层、标题标签、改动目录的计数前几名 | materialize |
| `confidence` | 成员归类可信度的平均 | materialize |
| `sources[]` | 跨版本合并而来时，来自哪些单版本特性（`range`、`id`、`name`） | union、materialize |
| `provenance` | `built_at`、`pipeline`、`model`、`members_hash`、`analyzed_at`、`analysis_model`、`context`、`analysis_version`、`carried_from` | materialize、analyze |

### 4.3 区间索引

一个区间一份 `index.json`，看板的区间页只读它。

| 字段 | 内容 |
|---|---|
| `range`、`project`、`frozen`、`generated_at` | 区间标识、是否已封板、生成时间 |
| `from_sha`、`to_sha`、`total_commits`、`commit_shas[]` | 边界与成员：一条提交可以属于多个区间，成员关系由区间持有 |
| `from_ranges[]` | 跨版本区间由哪些单版本区间组成 |
| `features[]` | 保留的特性，只放列表页要用的字段：`id`、`name`、`what`、`category`、`verdict`、`verdict_reason`、`layers`、`areas`、`first_seen`、`last_seen`、`confidence`、`one_thing`、`commit_count`、`adapt_level`、`adapt_reasons`、`effort` |
| `reverted[]` | 已回退的尝试，字段同上，没有结论 |
| `other_bucket` | 不属于任何特性的提交：`count`、`product_count`、`non_product_count`、`by_layer`、`by_area`、`flagged`（破坏性的数量）、`prs[]` |
| `other_bucket.prs[]` | 每条：`sha`、`pr`、`title`、`date`、`layer`、`layers`、`summary`、`product`、`breaking`、`category`、`verdict`、`reasons`、`verdict_reason`、`patch_hits`、`verdict_version`、`context` |
| `vocab` | 类别、结论、模块、步骤种类的代码、显示名、定义与顺序 |
| `ascend` | 结论对应的昇腾基线版本、`map.json` 版本、昇腾代码的提交与日期 |
| `stale_note` | 规则更新后尚未重算时的过期标注 |
| `stats` | 特性数、各类提交数、复核的改动统计 |

`features[]` 和 `reverted[]` 的条目一律由特性记录生成，不单独编辑；特性记录变了，重新生成索引就同步了。

### 4.4 账本与区间清单

- **账本 `_assignments.json`**：`assignments` 记每条提交在它首次取入的区间里的归属（特性 ID 或 `other`）；`ranges` 记每个已落盘区间的边界与计数（`total == assigned + other`）。一个区间的目录被删掉后，它的条目在下一次落盘时从账本里去掉。
- **区间清单 `_ranges.json`**：看板可选的区间列表，由各区的 `index.json` 汇总：`label`、`frozen`、`generated_at`、`features`、`format`、`from_date`、`to_date`，以及 `stale_note`。`format` 标明这份索引是哪一代流水线写的，旧格式的区间只提示、不展示。

### 4.5 昇腾上下文

| 文件 | 内容 |
|---|---|
| `map.json` | `version`；`verified_against`（对照的是昇腾主干的哪个提交）；`facts[]`（人工写下的事实：接入方式、编译流程、依赖的上游代码、不接入的部分）；`layout[]`（每个昇腾目录的职责）；`path_rules[]`（上游区域与昇腾实现的对应关系）；`ignore_prefixes[]`；`checks[]`（每条事实重述成一次对昇腾代码的核对：在哪个目录、哪些文件、匹配什么、期望多少个文件命中） |
| `patch_catalog.json` | 每个昇腾 patch 文件修改了哪些上游文件，由快照里的 patch 文件解析得到 |
| `context.json` | 当前快照的提交、日期、对应的上游基线版本、`map.json` 版本、事实核对的结果 |
| `snapshot/<commit>/` | 昇腾主干 `third_party/ascend` 与版本文件的导出，只留当前一份 |

详见 [04 §3](04-ascend-analysis.md)。

## 5. 标识、版本与重算

**标识。** 特性 ID 的格式是 `f-{project}-{label}-{NNNN}`，`NNNN` 是复核结果里的序号；序号不连续是正常的（复核后没有成员的特性不落盘）。已封板的闭区间里 ID 不变。提交用 `sha` 定位，PR 用编号定位。

**版本号。** 每一类规则有自己的版本号，规则一变就升号：

| 版本号 | 管什么 | 升号意味着 |
|---|---|---|
| `PHASE1_VERSION` | 产品代码与破坏性的判定规则 | 旧标签重判 |
| `CARD_VERSION` | 卡片的字段与提示词 | 卡片重写 |
| `ANALYSIS_VERSION` | 逐特性分析的提示词与后处理 | 特性的说明与结论重问 |
| `OTHER_ANALYSIS_VERSION` | 不归属 PR 的判断 | 单点结论重问 |
| `context_version` | `map.json` 版本、昇腾代码的 tree、基线版本、patch 集合的哈希 | 昇腾侧变了，依赖它的结论要重算 |

**重算的范围。** 重跑一个区间时，归纳类的阶段（清单、归类、复核、并集）整体重做——它们是对整个区间的一次性判断；分析和单点判断按条判断是否保留：

```mermaid
flowchart TD
  S["重跑分析"] --> V{"结论的 analysis_version 是当前值?"}
  V -- 否 --> R["重问"]
  V -- 是 --> M{"members_hash 相同?"}
  M -- 否 --> R
  M -- 是 --> C{"context 相同?"}
  C -- 否 --> R
  C -- 是 --> K["保留已有结论"]
```

跨版本区间里的特性，成员和名称与某个单版本特性相同的，沿用那个单版本区间的结论——除非它被这个区间里新出现的回退或重新落地触及；被触及的按新情况重问（RF-11）。保留来的结论在 `provenance.carried_from` 里写明来自哪个区间的哪条特性。

## 6. 不变量与校验

这些不变量在 `materialize` 写完时成立；任何一条不成立就拒绝落盘或报错。

1. 区间里的每条提交恰有一个归属：保留的特性、已回退的尝试、不归属、非产品代码。`total_commits` 等于各归属之和。
2. 一条提交不能同时属于两个特性；复核结果里同一个 PR 出现在两个特性里，拒绝落盘。
3. 一个特性不能没有成员；复核后没有成员的特性不落盘。
4. 有卡片的提交恰好等于特性成员与不归属的产品代码 PR 之和（并集阶段在合并前校验）。
5. 结论是需要适配，当且仅当 `reasons` 非空；`纯 patch 变更` 的条目没有改昇腾代码的步骤。
6. 已回退的尝试没有结论、没有影响、没有方案。
7. 方案里出现的昇腾路径都在昇腾快照里存在。
8. 跨版本区间里的每条特性都能追溯到单版本特性，每个单版本特性在跨版本区间里恰有一个去处。
9. 一个 PR 号在一个区间里只有一条带卡片的记录。

校验分两层：落盘时由脚本在内存里校验（拒绝、报错），落盘后由独立的核对脚本对着文件复算（见 [07 §5](07-constraints.md)）。

## 7. 词表

类别（七种）、昇腾结论（三种）、适配原因（九个模块加纯 patch 变更）、适配步骤的种类（三种）定义在代码里，每个区间索引的 `vocab` 块把它们的代码、显示名、一句话定义和展示顺序随数据一起发布。看板悬浮提示里的一句话和模型读到的定义是同一套；改词表只需要改一处。

## 8. 安全

上游文本（标题、正文、PR 描述、文件名）原样存储。看板把它们当作不可信内容：先解析进惰性文档、去掉可执行节点再放进页面，所有动态文本转义；导出时以文本写入，以 `=` 开头的标题不会被当成公式；接口原样返回，由调用方自己处理。

## 附：需求完成情况

> 本节是追加的实现状态记录，不属于设计正文，不影响上面按「还没实现」口径写的内容；状态截至 2026-12-15，对着代码、数据目录和 CI 核过。

本文对应的 14 条需求：已完成 11、部分 2、未做 1。

| 编号 | 需求 | 状态 | 说明 |
|---|---|---|---|
| R0-05 | 不漏 | 已完成 | 落盘时账本校验，不等就报错 |
| R0-09 | 可追溯、可重算 | 已完成 | 版本号 + 结转规则 |
| R0-10 | 数据完整、同源 | 已完成 | 看板和导出读同一份 JSON；接口还没有 |
| R0-11 | 上游文本按不可信内容处理 | 已完成 | 看板先解析进惰性文档再去可执行节点；导出按文本写 |
| RC-01 | 每日取数 | 已完成 | release 锚点、PR 元数据批量取、增量补齐都有；每日自动跑的仍是旧流水线的取数 |
| RC-09 | 与特性维度的关联 | 已完成 | feature_id 回填，提交详情能跳特性；只显示首次取入的那个区间 |
| RF-01 | 共用同一份卡片 | 已完成 | 两个维度读同一份 card 字段 |
| RF-07 | 已回退的尝试 | 已完成 | 回退证据由脚本给出，reverted[] 分列 |
| RF-09 | 版本区间 | 已完成 | 任意 A..B 区间，账本保证每条提交恰有一个归属 |
| RF-11 | 同一条提交属于多个区间 | 已完成 | commit_shas 由区间持有，结论带回退守卫的结转 |
| RA-07 | 稳定与追溯 | 部分 | analysis_version、context、members_hash 都记了；一致率没有常设测量 |
| RA-09 | 机器可读接口 | 未做 | MCP 工具还没有面向新数据 |
| RD-05 | 导出 | 部分 | 区间工作簿两张表、超链接、自动筛选都有；「只导出当前筛选结果」没做 |
| RD-06 | 数据文件 | 已完成 | 静态 JSON 按区间和对象组织，带版本 |

下一阶段（详见 [README](README.md#下一阶段的计划)）：

- D · RA-07 稳定与追溯：用同一个脚本量结论一致率，每个区间跑两次
- C · RA-09 机器可读接口：结论、理由、模块、方案步骤、patch 命中随特性 / PR 一起返回；词表工具
- A · RD-05 导出：看板上的导出用页面当前筛好的行当场生成文件
