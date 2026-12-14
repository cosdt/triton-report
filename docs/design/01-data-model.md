# 01 数据模型

> 状态：草稿。本文是两条流水线、MCP、前端之间的共同契约。上层文档：[总览](README.md)。

## 1. 设计原则

1. **一对象一文件**：一个 commit、一个特性各一个 JSON，便于按需加载、缓存、局部重算。
2. **项目维度隔离**：所有被监控的数据都在 `data/projects/{project}/` 下，`project ∈ {triton, triton-ascend}`。release 信息、tag、ID 一律带项目命名空间，绝不跨项目复用。
3. **覆盖率账本**：区间内每个 commit 必须出现在 `_assignments.json` 里，要么属于某特性，要么在"其他变更"桶。
4. **ID 在一次落盘内确定**：特性 ID 是区间内的序号（§7）；开放区间每日重排时的稳定性还没有设计。
5. **可追溯、可复用**：每条 LLM 产出带 `provenance`（模型、时间、成员哈希、昇腾上下文版本）；成员和上下文都不变的分析，重建区间时原样保留。
6. **轻目录、重详情**：`index.json` 只放列表页需要的字段，详情按需取。

## 2. 目录布局

```
data/
  projects/{project}/
    upstream/
      releases.json                  # 该项目自己的 release 列表（来自 GitHub API，不依赖本地 tag）
      commits/{sha}.json             # 一 commit 一文件
      commits-by-date/{date}.json    # 按天索引：[{sha, title, feature_id}]
    features/
      ranges/{anchor_from}..{anchor_to}/index.json   # 区间特性目录（轻量）
      ranges/{anchor_from}..{anchor_to}/{feature_id}.json
      _assignments.json              # sha → feature_id，覆盖所有已处理区间
      _ranges.json                   # 看板可选的区间列表（由各区间 index 汇总；旧流水线写的区间标 format 1）
      _debug/                        # 最近一次模型调用的原始回答（本地排查用，不应入库）
  ascend/                            # 适配目标上下文（只服务 triton 的影响/适配分析）
    map.json                         # 极简地图（≤5KB，基本静态）
    patch_catalog.json               # 确定性解析 patch/__init__.py
    lessons/{lesson_id}.json
  views/                             # 已废弃：看板直接读各区的 index.json 和特性记录（§9）
```

> 过渡期注意：逐 commit 的旧流水线仍向 `data/triton/`、`data/triton-ascend/` 写数据并用 `git add data/` 提交。新流水线落地时需把旧 workflow 的 `git add` 范围收窄。
>
> 2026-12-08：结构预聚类 + 语义聚类的旧实现（`semantic.py` 等）已从代码里移除。它写出的区间数据（triton `v3.9.0..HEAD`、triton-ascend `2026-08-29..2026-11-29`）还是旧格式，等新流水线跑到这些区间时替换。

## 3. 项目与版本区间

### 3.1 releases.json

```json
{
  "project": "triton",
  "releases": [
    {
      "tag": "v3.9.0", "published_at": "2026-10-26", "tag_sha": "b7ddcf86",
      "anchor_sha": "aad2a60d95", "anchor_date": "2026-10-01",
      "anchor_method": "merge_base | tag_date_fallback",
      "is_patch": false, "monitored": true
    }
  ],
  "main_branch": "main"
}
```

- `anchor_sha`：release 在主线上的切点，优先 `merge-base(tag, main)`；release 分支不跟随 main 时退化为 `tag_date_fallback`（取 main 上日期 ≤ tag 日期的最后一个 commit）。
- `is_patch`：`vX.Y.Z.postN` 之类的补丁 release，记录但不作为默认区间边界。
- `monitored`：triton-ascend 存在多条 release 线（3.2.x、3.6.0…），只有跟随 main 的线才标记为可做锚点。
- release 列表**从 GitHub API 按 repo 获取**。triton-ascend 的 tag 名与 triton 完全相同（都是 `vX.Y.Z`），共享克隆里的本地 tag 不可信。

### 3.2 区间表示

| 形态 | 写法 | 说明 |
|---|---|---|
| 闭区间 | `v3.8.0..v3.9.0` | 两端都是 release 锚点；发布后封板 |
| 开放区间 | `v3.9.0..HEAD` | 自最新锚点到现在；每日增量 |
| 时间段 | `2026-10-01..2026-10-31` | 备选视角，由 `_assignments.json` + commit 日期投影得到，不单独存储 |

目录名用 `{from}..{to}`，其中 `from`/`to` 为 tag 名（闭区间）或 `HEAD`（开放区间）。时间段不落盘为独立区间。

## 4. commit 记录 `projects/{project}/upstream/commits/{sha}.json`

```json
{
  "sha": "8628c4d...", "title": "[Pipeliner] Fix assign latencies when local_alloc src is a block argument (#8628)",
  "area": "Pipeliner", "type": "fix", "pr": 8628, "author": "...", "date": "2026-10-20",
  "files": [{"path": "lib/Analysis/Utilities.cpp", "status": "M", "additions": 12, "deletions": 3}],
  "diff_stat": {"files": 3, "additions": 40, "deletions": 12},
  "pr_meta": {"labels": ["llvm"], "body": "...", "body_excerpt": "...", "linked_issues": [8611],
              "closing_issues": [8610], "closing_external": [], "link_source": "github"},
  "card": {
    "summary": "一两句中文：做了什么、改了哪里",
    "changes": ["具体改动 1", "具体改动 2"],
    "layers": ["instrument"], "version": 2
  },
  "first_seen_range": "v3.8.0..v3.9.0",
  "phase1": {"changes_product_code": true, "breaking": false, "skip_reason": null, "version": 5},
  "feature_id": "f-triton-v3.8.0..v3.9.0-0012"
}
```

| 字段 | 来源 | 说明 |
|---|---|---|
| `title` / `area` / `type` / `pr` | git log + 标题解析 | triton：`[Area] ... (#PR)`；triton-ascend：`[Area](feat\|fix) ... (#PR)`，`type` 从标题取 |
| `files` / `diff_stat` | git | 路径级变更统计；diff 正文按需从源码克隆取，不落盘 |
| `pr_meta` | GitHub GraphQL | 完整描述、label、描述里提到的编号（`linked_issues`）、GitHub 记录的关闭 issue（`closing_issues`）；一条查询取 40 个 PR。triton-ascend 镜像自 gitcode 的历史 commit 可能没有，允许为空 |
| `card` | cards 阶段（pro 模型） | PR 卡片的模型字段：概要、改动、层（预设表）。脚本字段在记录顶层。只有改了产品代码的 PR 才有；见 [02c](02c-cards-and-features.md) |
| `first_seen_range` | ingest | 这个 commit 第一次被取数时的区间；之后按它挑出区间的全部记录 |
| `phase1` | `phase1` 命令（便宜模型） | 只有两项：`changes_product_code`（文件路径定不了的那几条才问模型；其余由路径规则直接写）和 `breaking`（下游代码可能要跟着改）。前者决定要不要做卡片，后者是不归属的破坏性 PR 单独判结论的依据。以前的 `intent`（被卡片取代）、`type`、`touched_*`、`ascend_relevance`（流水线里没有读者）2026-12-08 起不再问；triton-ascend 的记录还是版本 4，读取时按同样的两个字段解释 |
| `skip_reason` | 分诊 | 纯测试/文档/CI 跳过 LLM 时记录原因 |
| `feature_id` | `materialize` 阶段（[02c §6d](02c-cards-and-features.md)） | 回填：所属特性的 ID；不属于任何特性的统一是 `other` |

不再有"测试覆盖"类字段。

## 5. 特性记录 `projects/{project}/features/ranges/{range}/{feature_id}.json`

```json
{
  "id": "f-triton-v3.8.0..v3.9.0-0012",
  "project": "triton",
  "name": "近似除法 tt.approx_divf",
  "definition": "提清单时写的定义：做成了什么，边界在哪。",
  "what": "新增 tt.approx_divf IR op，前端通过 tl.fdiv(…, approx=True) 暴露近似除法，NVIDIA/AMD 各自 lowering。",
  "steps": ["定义 TT_ApproxDivFOp 与 tl.fdiv 的 approx 参数，AMD/NVIDIA lowering 与测试（#11900）",
            "NVIDIA 侧把常量分母的除法规范化为近似倒数（#11901）"],
  "one_thing": "是",
  "category": "new",
  "reverted": false,
  "revert_note": "",
  "verdict": "需要适配",
  "verdict_reason": "新增 IR op 与前端语义，昇腾不实现 lowering 就编译不了；改动的四个文件都被 Ascend patch 修改。",
  "impact": {
    "level": "medium",
    "reasons": ["language", "ttir"],
    "rationale": "……",
    "affected_components": ["third_party/ascend/lib/TritonToLLVM", "third_party/ascend/language"],
    "upstream_interfaces": ["tt.approx_divf", "tl.fdiv(approx=True)"],
    "patch_conflict_risk": "high",
    "context_note": "昇腾基线对应上游 3.6.0，rebase 时 patch 冲突"
  },
  "adaptation": {
    "effort": "M",
    "steps": [{"title": "…", "kind": "code", "module": "ttir", "files": ["third_party/ascend/lib/TritonToLLVM"], "detail": "…"},
              {"title": "rebase Ascend patch", "kind": "patch", "module": null, "files": ["third_party/ascend/patch"], "detail": "…"},
              {"title": "……", "kind": "verify", "module": null, "files": ["…"], "detail": "…"}],
    "tests": ["python/test/unit/language/test_core.py 的 fdiv approx 用例"],
    "risks": ["昇腾没有原生近似除法 intrinsic"]
  },
  "range": {"from": "v3.8.0", "to": "v3.9.0", "from_sha": "3bb23dde", "to_sha": "aad2a60d"},
  "first_seen": "2026-09-03", "last_seen": "2026-09-10",
  "commits": [
    {"sha": "…", "date": "2026-09-03", "title": "…", "pr": 11900, "votes": "3/3", "breaking": false}
  ],
  "layers": ["IR 定义", "前端语言"], "areas": ["LANG", "AMD"], "paths": ["lib/Dialect/Triton/IR", "python/triton/language"],
  "confidence": 1.0,
  "provenance": {"built_at": "…", "model": "glm-5.4", "pipeline": "cards > feature list > assignment > review",
                 "members_hash": "…", "analyzed_at": "…", "analysis_model": "glm-5.4", "analysis_version": 3,
                 "context": "map 2026-12-08-2 / ascend … / baseline 3.6.0 / patches …"}
}
```

| 字段 | 谁写 | 说明 |
|---|---|---|
| `name` / `definition` | `materialize`，照抄复核结果 | 定义来自提清单阶段 |
| `what` / `steps` / `one_thing` | `analyze`（pro 模型） | 一句话说做成了什么；按时间分几步、每步合入了哪些 PR；`one_thing` 是"是不是一件事"的最后一次检查（是，或混了什么） |
| `category` | `analyze` | 这个特性是哪一类改动，七选一（`vocab.CATEGORIES`：`new` 新功能 / `perf` 性能优化 / `fix` 缺陷修复 / `refactor` 重构 / `api` 接口变更 / `tooling` 工具与调试 / `build` 构建与依赖） |
| `reverted` / `revert_note` | `analyze` | `reverted` 为 `true` 表示该特性在区间结束前已被上游全部回退（最终版本里不存在）；模型结合脚本从 commit 标题和 PR 正文提取的回退记录（`reverts.py`）和卡片内容判定，并在 `revert_note` 写明哪几个 PR 引入、被哪几个回退。被回退的特性不给昇腾结论（`verdict` / `impact` / `adaptation` 为 `null`），在 `index.json` 里单独放进 `reverted[]` |
| `verdict` / `verdict_reason` | `analyze` | 仅 triton（且非已回退）：**需要适配 / 不需要 / 与昇腾无关** 三选一，必须明确；理由引用具体改动。triton-ascend 没有这两个字段 |
| `impact` / `adaptation` | `analyze` | 仅 triton（且非已回退）。`与昇腾无关` 时为 `null`。`impact.level` 与结论对应：无关 → none，不需要 → low，需要适配 → medium / high。`impact.reasons` 是昇腾要跟的上游模块，可以不止一个（`vocab.REASONS`，见 §10），**不由模型填、由脚本从 `adaptation.steps` 汇总**：每步标 `kind`（`patch` 只是重新应用 Ascend patch / `code` 改昇腾代码或 patch 里的逻辑 / `verify` 只验证），`code` 步骤再标跟的是哪一个 `module`；有 `code` 步骤，标签就是这些步骤的模块，否则是 `["patch"]`。`impact.patch_hits` 列出这个特性改动的、被 Ascend patch 直接修改的上游文件——**有这样文件的特性一定是需要适配（脚本定的，不看模型怎么说）**；没有任何 `code` 步骤又没有 patch 命中的「需要适配」自相矛盾，重问一次，仍如此按定义读作 `不需要`。`affected_components` 只收昇腾仓里真实存在的路径 |
| `commits[].votes` | `materialize` | 这个成员在归类阶段的投票结果：`3/3`、`2/3`、`裁定`（三次都不一致后对照裁定）、`复核补入` |
| `layers` / `areas` / `paths` | `materialize` | 成员卡片的层、标题标签、改动目录各自的计数前几名 |
| `confidence` | `materialize` | 成员投票可信度的平均（3/3 = 1.0，复核补入 0.8，2/3 = 0.67，裁定 0.5） |
| `sources` | `materialize`（仅 `union`） | 跨版本并集合并区间的溯源列表：`[{"range", "id", "name"}]`（合并特性有多项，未合并单版本特性有一项） |
| `provenance.context` | `analyze` | 分析时依据的昇腾上下文版本（§8）。`members_hash`、`context` 与 `analysis_version` 都相同的特性，重建区间时分析原样保留；跨版本并集里未参与合并且未被源区间外回退/重落地触及的单版本特性也会结转源区间分析（记 `provenance.carried_from`）；否则重新分析 |

字段里不再有由成员标签推导的 `type` / `breaking` / `ascend_relevance`，也没有跨区间的 `continues`：特性类别由 `analyze` 基于成员整体直接判 `category`，跨区间延续要等开放区间的处理定了再说。

### 5.1 index.json（区间目录）

```json
{"range": "v3.8.0..v3.9.0", "project": "triton", "frozen": true, "generated_at": "…",
 "from_sha": "…", "to_sha": "…", "total_commits": 684,
 "features": [
   {"id": "…", "name": "…", "what": "一句话", "category": "new",
    "verdict": "需要适配", "verdict_reason": "…", "reverted": false, "revert_note": "", "one_thing": "是",
    "layers": ["…"], "areas": ["…"], "first_seen": "…", "last_seen": "…", "confidence": 1.0,
    "commit_count": 9, "adapt_level": "medium", "adapt_reasons": ["language", "ttir"], "effort": "M"}
 ],
 "reverted": [
   {"id": "…", "name": "…", "what": "一句话", "category": "perf",
    "verdict": null, "verdict_reason": null, "reverted": true, "revert_note": "#11458 等引入，#11518 回退", "one_thing": "是",
    "layers": ["…"], "areas": ["…"], "first_seen": "…", "last_seen": "…", "confidence": 1.0,
    "commit_count": 4, "adapt_level": null, "adapt_reasons": [], "effort": null}
 ],
 "vocab": {"category": {"new": {"label": "新功能", "definition": "…"}}, "reason": {"language": {"label": "language Op", "definition": "…"}},
           "kinds": {"patch": "只重新应用 patch", "code": "改昇腾代码", "verify": "只验证"},
           "category_order": ["new", "…"], "reason_order": ["language", "…"]},
 "other_bucket": {"count": 237, "product_count": 132, "non_product_count": 105,
                  "by_layer": {"非产品代码": 105, "AMD 后端": 38}, "by_area": {"AMD": 61},
                  "flagged": 7,
                  "prs": [{"sha": "…", "pr": 11053, "title": "…", "date": "…", "layer": "前端语言",
                           "layers": ["前端语言"], "summary": "卡片中文概要", "product": true,
                           "breaking": true, "category": "api", "verdict": "需要适配", "reasons": ["patch"],
                           "verdict_reason": "…", "patch_hits": [{"path": "…", "patches": ["…"]}]}]},
 "stats": {"features": 61, "reverted": 1, "feature_commits": 447, "other_commits": 237, "total_commits": 684, "review": {…}}}
```

- `features[]` 只放主体保留特性（「明确特性」）在列表页要用的字段；详情读特性记录。
- `reverted[]` 放在区间结束前已被上游全部回退的尝试（与 `features[]` 隔离，不计入主体特性数与昇腾结论统计；仍然保留特性记录文件可供点开看）。
- `vocab`：特性类别和昇腾适配原因（上游模块）的代码、显示名、一句话定义及展示顺序，以及适配步骤的种类名（来自 `src/features/vocab.py`；每次 `analyze` 都按代码重写）。悬浮提示里显示的一句话和模型读到的模块表是同一套词表。
- `other_bucket`：未归入大型主线特性的 commit，按 `product` 分为两类：
  - `product: true`（`product_count`）：改了产品代码、有卡片的 PR（看板展示为「小特性与单点变更」），`analyze` 阶段按 12 条一批用统一上下文 + 逐 PR 符号/patch 证据补齐 `category`、`verdict`、`reasons`、`verdict_reason`、`patch_hits`（带 `verdict_version` 与 `context`，重建区间时保留已有结论）。
  - `product: false`（`non_product_count`）：纯测试 / 文档 / CI / 打包脚本（`layer == "非产品代码"`），不做卡片、不做昇腾分析。
  区间里的每个 commit 要么在某个特性（`features` 或 `reverted`）里，要么在这里。
- `frozen`：闭区间为 true，`..HEAD` 的开放区间为 false。
- `from_ranges`（可选）：由 `union` 并集合并得到的跨版本区间列出其源区间列表（如 `["v3.6.0..v3.7.0", "v3.7.0..v3.8.0", "v3.8.0..v3.9.0"]`）。
- `stale_note`（可选）：由 `mark-stale` 写入的过期标注（如 `"旧数据未刷新"`），同步进 `_ranges.json` 供看板在下拉框和页面顶部提示。

## 6. 分配账本 `_assignments.json` 与区间列表 `_ranges.json`

```json
{"project": "triton",
 "assignments": {"8628c4d...": "f-triton-v3.8.0..v3.9.0-0012", "a1b2c3d...": "other"},
 "ranges": {"v3.8.0..v3.9.0": {"from_sha": "…", "to_sha": "…", "total": 684, "assigned": 447, "other": 237,
                              "features": 62, "frozen": true}},
 "updated_at": "…"}
```

不变量（`materialize` 写完时成立）：

- 对任一已落盘的区间，区间里的每个 commit 记录都在 `assignments` 里恰有一项，值为特性 ID 或 `other`；`total == assigned + other`。
- 一个 commit 只属于一个特性：复核结果里同一个 PR 出现在两个特性时，`materialize` 拒绝落盘。
- 区间目录被删掉后，下一次落盘会把该区间的项从账本里去掉。

`_ranges.json`：`{"project", "ranges": [{"label", "frozen", "generated_at", "features", "format", "from_date", "to_date", "stale_note"?}], "updated_at"}`，每次落盘或分析后从各区的 `index.json` 汇总。`format` 是 2 表示本流水线写的，1 表示旧聚类流水线留下的数据（看板只提示、不展示）；带 `stale_note` 的区间在下拉框与页面顶部标出该说明。跨区间的特性总目录（原来的 `_catalog.json`）没有读者，不再生成。

## 7. 特性 ID

- 格式：`f-{project}-{range}-{NNNN}`，`NNNN` 是复核结果里的特性序号，落盘时确定；`NNNN` 不连续是正常的（复核后没有成员的特性不落盘）。
- 闭区间封板后 ID 不变。开放区间（`..HEAD`）每日重跑时序号会变，稳定 ID 和跨区间延续（原设计的 `continues`）还没有设计，放到"每日增量"那一步再定；在那之前看板和 MCP 只用 ID 做定位，不当长期键。

## 8. 昇腾上下文 `data/ascend/`

只服务 triton 的逐特性分析。原则：给模型的是确定性的东西——人写下并对照昇腾代码核实过的事实、从昇腾代码读出来的目录内容、确定性解析的 patch 清单——不让它猜。

**昇腾代码取最新的 main，不取任何人的工作区**（2026-12-08 起）。此前的分析读的是开发机上的一份 clone：落后 upstream 201 个提交，工作区里还打着 patch，子仓库里带着一份完整的 Triton 拷贝，grep 出来的数字是混的。现在 `ascend_context.snapshot()`：在 clone 里 `git fetch` triton-lang/triton-ascend 的 `main`（clone 只当对象库用，分支和工作区都不动；CI 里给一个 clone，`actions/checkout` 即可），用 `git archive` 把 `third_party/ascend` 和 `python/triton/__init__.py` 导出到 `data/ascend/snapshot/<commit>/`（不入库，只留当前这一份），所有读取——patch 文件、`exists`、目录内容、事实核对——都对着这份快照。取不到远端时分析直接停下并说明原因，`FR_ASCEND_OFFLINE=1` 才退回到上一次取到的状态。

```json
// map.json（人工维护；代码里的 DEFAULT_MAP 是初值，落盘后不会被覆盖）
{"version": "2026-12-08-2", "verified_against": "triton-lang/triton-ascend main 83178052fc (2026-12-07)",
 "facts": ["编译流程：昇腾后端没有 ttgir 阶段。make_ttir 先跑上游 ttir 层的四个 pass……",
           "所以上游这些代码昇腾用不到：……例外：BlockAuto 用上游的 AxisInfo……",
           "昇腾 C++ 直接依赖的上游头文件：triton/Dialect/Triton/IR/Dialect.h（136 个文件）……",
           "昇腾 Python 直接 import 的上游模块：triton.language…、triton.runtime…",
           "昇腾不接入：Gluon、上游 sanitizer、triton_kernels、NVIDIA / AMD 专属后端"],
 "layout": [{"path": "third_party/ascend/backend", "role": "Python 后端：编译阶段编排……"}],
 "path_rules": [{"upstream": "python/triton/language/**", "ascend": ["third_party/ascend/language"], "note": "……"},
                {"upstream": "lib/Analysis/**", "ascend": ["third_party/ascend/lib/BlockAuto"], "note": "BlockAuto 用上游的 AxisInfo……"}],
 "ignore_prefixes": ["python/test/", "docs/", ".github/", "cmake/"],
 "checks": [{"text": "昇腾后端没有 ttgir 阶段", "pattern": "def make_ttgir\\b", "under": "third_party/ascend/backend",
             "include": ["*.py"], "expect": 0},
            {"text": "BlockAuto 用上游的 AxisInfo", "pattern": "triton/Analysis/AxisInfo\\.h",
             "under": "third_party/ascend/lib/BlockAuto", "include": ["*.cpp", "*.h"], "expect": [1, 3]}]}
```

每次分析都带给模型的：

- `facts`：全部带上。最重要的是编译流程——昇腾在 ttir 层用自己的 passes 编译，不运行上游 TritonGPU 的 pass、lowering 和分析。没有这条时，模型会把"昇腾继承上游 pass 的行为变化"当成要适配的理由（2026-12-08 第一次全量分析里 ConSan、GSan、Blackwell TMEM 等都因此被判成需要适配）。
- `layout`：每个目录的职责，括号里列出该目录在昇腾代码里**实际有的**顶层项（现读快照；子仓库只列子目录）。模型写 `affected_components` 时照这里写，昇腾里不存在的路径丢掉。
- `path_rules`：只列这个特性**触及**的上游区域；`ignore_prefixes` 里的路径不触发。`ascend` 为空的规则是明确告诉模型"这块昇腾用不到"。
- patch 清单（`patch_catalog.json`，由 `_extract_patches.py` 确定性解析，快照换了就重建）：这个特性改动的上游文件里被 Ascend patch 直接修改的。triton-ascend main 2026-12-07 的 `triton-ascend-3.6.0.patch` 改 26 个上游文件（一个月前是 20 个：新加了 `cache.py`、`language/__init__.py`、`Combine.cpp`、`ReorderBroadcast.cpp`、`Ops.cpp`、`TritonTypes.td`），`proton_patch.patch` 改 37 个。清单后面明写一句：没列出的文件就是没有被 patch 修改（模型曾凭空说 `driver.py` 被 patch 改过）。
- 基线版本：读快照里的 `python/triton/__init__.py`（当前 3.6.0）。区间目录的 `ascend` 记下结论对着哪个 commit、哪一天的昇腾代码做的。
- 符号调用点对照（`ascend_context.symbols()` × `insight.changed_symbols()`）：把特性成员 commit 的非测试代码 diff 里 `+`/`-` 行涉及的命名标识符，与昇腾快照源码（不含 `unittest/`、`tutorials/`）里的全部标识符逐一比对，拆成"昇腾代码里没有出现的"与"昇腾代码里出现过的（带文件数）"带进提示词。接口变更是否算需要适配以此为准：昇腾没有调用点的函数 / 类改名或改签名不会破坏昇腾编译，只包含同一个头文件不算。
- 模块表（2026-12-14）：给模型的上游模块、每个模块的上游位置和"什么情况下昇腾有活要干"（`insight._MODULE_NOTES`），加上昇腾在每个模块里有什么（`patched_by_module`、`derived_classes`，现读快照）和昇腾不用的代码清单；并按成员改动的文件路径指出这个特性动到了哪些模块（`insight.modules_line`，只是提示——模块按昇腾要跟的是哪块功能判，不按 diff 的目录）。
- `context_version()`：`map 版本 / 昇腾代码（third_party/ascend 的 git tree）/ 基线版本 / patch 集合哈希`，记录在特性的 `provenance.context`；任一变化，已有的分析不再复用。用 tree 而不是 commit：昇腾仓里只改文档、CI 的提交不会让全部特性重问。

**事实不能悄悄过期**：`checks` 把每条事实重述成一次 grep（在哪个目录、哪些文件、期望多少个文件命中；只是描述"用得很广"的计数给一个区间）。`ascend-context` 命令取最新 main、重建 patch 清单、跑一遍 checks、写 `context.json`；`analyze` 开跑前也跑一遍，有一条不成立就拒绝分析并指出是哪一条，等人对照昇腾代码重新核实、改 `map.json`。2026-12-08 在一个月前的 clone 上跑这 22 条，7 条不成立——包括 BlockAuto 已经用上了上游的 AxisInfo、"昇腾不用 TritonGPUToLLVM / Allocation / Membar"在那份带着子仓库拷贝的工作区里根本不成立。

## 9. 看板聚合 `data/views/`

不再有单独的聚合层：看板直接读 §5.1 的 `index.json`（KPI、特性列表、不归属的改动都在里面）和点开后的特性记录、commit 记录。旧的 `publish.py` 和 `data/views/` 随旧聚类实现一起移除。看板的两个视图（triton 特性按规模、昇腾适配按结论）共用这一份 `index.json`，见 [05](05-frontend.md)。

## 10. 标签定义（2026-12-08 定稿，`src/features/vocab.py`）

- **特性类别**（`category`，七选一，单选最主要的）：
  - `new` **新功能**：新增的能力：新的算子、API、语言特性、后端能力
  - `perf` **性能优化**：让编译或运行更快、更省资源，不改变语义
  - `fix` **缺陷修复**：围绕同一个问题的一批正确性修复：误编译、崩溃、结果错误
  - `refactor` **重构**：结构调整、重命名、代码整理，行为不变
  - `api` **接口变更**：用户可见的 API 或语义发生了变化（含破坏性变更），不是新增能力
  - `tooling` **工具与调试**：Proton、profiler、调试与诊断工具、AOT 工具
  - `build` **构建与依赖**：工具链升级、构建系统、依赖、CI
- **昇腾结论**（仅 triton，且非已回退，三选一）：`需要适配` 昇腾要改自己的后端、passes 或 patch 才能跟上（新增 op 要补 lowering、**昇腾有真实调用点**的接口变了、默认行为变了、或改到 patch 文件）。**动了昇腾 patch 改过的上游文件，就算需要适配**，由脚本按 patch 清单判定，不交给模型；`不需要` 合入上游代码就能用，至多做验证；`与昇腾无关` 只涉及昇腾没有的硬件（NVIDIA、AMD 的后端代码），或是昇腾不运行的 pass / Gluon / sanitizer / 非产品代码。判不准时的判据：昇腾合入这批代码、自己一行不改，昇腾上的对应测试或行为会不会与上游不一致。
- **昇腾适配原因**（`impact.reasons`，仅 `需要适配`，2026-12-14 起按**昇腾要跟的上游模块**标注，可多选，按适配步骤的先后排）：
  - `language` **language Op**：tl 的 op、dtype、语义或默认行为变了，昇腾要补实现、改自己 patch 里的语义处理，或同步默认值
  - `ttir` **TTIR 定义与 pass**：Triton IR 的 op、类型、属性定义，或 TTIR 上的 pass 与分析变了
  - `codegen` **Code generator**：AST 到 TTIR 的生成规则变了
  - `pipeline` **编译流水线**：编译流程、阶段调度、`CompiledKernel` 或后端基类变了
  - `autotune` **Autotune**：自动调优的流程、配置、测时或回调变了
  - `jit` **JIT 与缓存**：JIT 的特化规则、启动路径、缓存键或钩子变了
  - `driver` **Driver / Launcher**：设备管理、模块加载、启动器或内存分配变了
  - `tools` **工具**：昇腾接入的 Proton、解释器、AOT、triton-opt、插件等工具变了（Gluon、上游 sanitizer 也归这里；只动它们的，昇腾没有活）
  - `build` **构建与依赖**：LLVM 版本、CMake、绑定框架或打包变了
  - `patch` **纯 patch 变更**：昇腾代码不用改，只是 Ascend patch 要在新版本上重新应用；只单独出现
  - 每个模块的上游位置在 `vocab.MODULE_PATHS`（`vocab.module_of` 把改动文件归到模块，`vocab.UNUSED_PATHS` 是昇腾不用的代码）；昇腾在每个模块里有什么（patch 改了哪些文件、昇腾的哪个类继承上游的哪个类）由 `ascend_context.patched_by_module` / `derived_classes` 现读快照，不写死。TritonGPU、NVIDIA / AMD 后端、算子库昇腾不用，不产生标签。
- **影响等级**（仅 triton，由结论推出）：无关 → `none`；不需要 → `low`；需要适配 → `medium`（改 patch 或新增局部适配）或 `high`（核心接口变更、patch 冲突、新增 backend 能力）。
- **工作量**（仅 triton）：`S` ≤ 1 人日；`M` 数人日至两周；`L` 超过两周或需跨团队。
- **置信度**：成员投票可信度的平均；它只说明成员归属有多稳，不是特性的质量分。

## 11. 可参考的旧实现

- `docs/data-spec.md` 的按天索引与 `commits-index.json` 思路（SHA → 日期/消息）。
- `data/triton-ascend/lessons/` 的经验结构。
- `_extract_patches.py` 的 patch 目录结构。
