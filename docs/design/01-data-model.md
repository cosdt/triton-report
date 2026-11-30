# 01 数据模型

> 状态：草稿。本文是两条流水线、MCP、前端之间的共同契约。上层文档：[总览](README.md)。

## 1. 设计原则

1. **一对象一文件**：一个 commit、一个特性各一个 JSON，便于按需加载、缓存、局部重算。
2. **项目维度隔离**：所有被监控的数据都在 `data/projects/{project}/` 下，`project ∈ {triton, triton-ascend}`。release 信息、tag、ID 一律带项目命名空间，绝不跨项目复用。
3. **覆盖率账本**：区间内每个 commit 必须出现在 `_assignments.json` 里，要么属于某特性，要么在"其他变更"桶。
4. **ID 稳定**：特性 ID 创建后不变，重命名、合并都有明确规则（§7），供看板链接和 MCP 引用。
5. **可追溯、可缓存**：每条 LLM 产出带 `provenance`（模型、时间、输入哈希），输入不变则不重算。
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
      _catalog.json                  # 跨区间的特性总目录（ID、名称、首次区间、延续关系）
  ascend/                            # 适配目标上下文（只服务 triton 的影响/适配分析）
    map.json                         # 极简地图（≤5KB，基本静态）
    patch_catalog.json               # 确定性解析 patch/__init__.py
    lessons/{lesson_id}.json
  views/                             # 看板聚合（KPI、分布、时间线），publish 阶段生成
    {project}/{range}.json
```

> 过渡期注意：旧流水线仍向 `data/triton/`、`data/triton-ascend/` 写数据并用 `git add data/` 提交。新流水线落地时需把旧 workflow 的 `git add` 范围收窄。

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
  "pr_meta": {"labels": ["llvm"], "body_excerpt": "...", "linked_issues": [8611]},
  "phase1": {
    "intent": "一句话：做了什么",
    "category": "new_feature | improvement | perf | refactor | breaking_change | hardware_specific | infra_docs_tests",
    "touched_modules": ["lib/Analysis"], "touched_interfaces": ["AssignLatencies"],
    "ascend_relevance": "none | potentially | likely",
    "skip_reason": null
  },
  "feature_id": "f-triton-v3.8.0..v3.9.0-0012"
}
```

| 字段 | 来源 | 说明 |
|---|---|---|
| `title` / `area` / `type` / `pr` | git log + 标题解析 | triton：`[Area] ... (#PR)`；triton-ascend：`[Area](feat\|fix) ... (#PR)`，`type` 从标题取 |
| `files` / `diff_stat` | git | 路径级变更统计；diff 正文按需从源码克隆取，不落盘 |
| `pr_meta` | GitHub API | 正文摘要、label、关联 issue；按 PR 号缓存。triton-ascend 镜像自 gitcode 的历史 commit 可能没有，允许为空 |
| `phase1` | commit_analysis 阶段 | 便宜模型批量产出；`ascend_relevance` 仅 triton 有 |
| `skip_reason` | 分诊 | 纯测试/文档/CI 跳过 LLM 时记录原因 |
| `feature_id` | feature_building 阶段 | 回填；"其他变更"桶用 `other-{area}` |

不再有"测试覆盖"类字段。

## 5. 特性记录 `projects/{project}/features/ranges/{range}/{feature_id}.json`

```json
{
  "id": "f-triton-v3.8.0..v3.9.0-0012",
  "project": "triton",
  "name": "Gluon async_copy", "kind": "new_feature",
  "summary": "……（人话，一段）",
  "range": {"from": "v3.8.0", "to": "v3.9.0", "from_sha": "3bb23dde", "to_sha": "aad2a60d"},
  "first_seen": "2026-09-03", "last_seen": "2026-10-20",
  "commits": [
    {"sha": "...", "date": "2026-09-03", "title": "...", "pr": 8622, "role": "core", "area": "AMD"}
  ],
  "areas": ["AMD", "BACKEND", "Gluon"], "paths": ["lib/Dialect/Gluon/..."],
  "confidence": 0.86,
  "impact": {
    "level": "none | low | medium | high",
    "rationale": "……",
    "affected_components": ["third_party/ascend/backend/...", "patch_balance_schedule.py"],
    "upstream_interfaces": ["AsyncCopy op", "..."],
    "patch_conflict_risk": "low | medium | high",
    "context_note": "triton-ascend main 对应上游 3.6.0；该特性依赖 3.7 引入的 X"
  },
  "adaptation": {
    "effort": "S | M | L",
    "prerequisites": ["f-triton-v3.6.0..v3.7.0-0007"],
    "steps": [{"title": "...", "files": ["..."], "detail": "..."}],
    "tests": ["python/test/gluon/..."], "risks": ["..."],
    "lessons": ["ascend/lessons/..."]
  },
  "continues": "f-triton-v3.7.1..v3.8.0-0004 | null",
  "provenance": {"clustered_at": "...", "analyzed_at": "...", "model": "...", "input_hash": "..."}
}
```

| 字段 | 说明 |
|---|---|
| `kind` | `new_feature / improvement / perf / refactor / breaking_change / hardware_specific / infra_docs_tests` |
| `summary` | 两个项目都有；triton 由 feature_analysis 顺带产出，triton-ascend 由 summary 阶段单独产出 |
| `commits[].role` | `core` 构成主体；`related` 配套测试、文档、小修 |
| `confidence` | 聚类置信度。所有特性均由聚类产生，不区分来源，不使用 release notes |
| `impact` / `adaptation` | 仅 triton；triton-ascend 项目为 `null` |
| `continues` | 跨区间延续的长周期特性：指向上一区间中同一特性的 ID，不重复建档 |
| `provenance.input_hash` | commit 集合 + 昇腾上下文版本的哈希，用于缓存失效 |

### 5.1 index.json（目录项）

```json
{"range": "v3.8.0..v3.9.0", "project": "triton", "frozen": true, "generated_at": "...",
 "features": [
   {"id": "...", "name": "...", "kind": "...", "summary": "一句话", "impact_level": "high",
    "effort": "M", "commit_count": 9, "first_seen": "...", "last_seen": "...", "confidence": 0.86}
 ],
 "other_bucket": {"count": 120, "by_area": {"AMD": 80, "Docs": 20}}}
```

## 6. 分配账本 `_assignments.json` 与总目录 `_catalog.json`

```json
{"project": "triton",
 "assignments": {"8628c4d...": "f-triton-v3.8.0..v3.9.0-0012", "a1b2c3d...": "other-AMD"},
 "ranges": {"v3.8.0..v3.9.0": {"total": 684, "assigned": 684, "other": 120, "frozen": true}}}
```

不变量：
- 对任一已处理区间，`total == assigned`，其中 `total` 为主线上 `(from_sha, to_sha]` 的 commit 数。
- 每个 `feature_id` 在 `_catalog.json` 中存在，且其 `commits` 与账本一致（publish 前校验）。

`_catalog.json`：跨区间的特性总目录，记录 `id`、`name`、`first_range`、`ranges`（出现过的区间）、`merged_into`、`deprecated`，供 ID 继承和 MCP 的跨区间查询。

## 7. 特性 ID 与稳定性规则

- 格式：`f-{project}-{range}-{NNNN}`，`NNNN` 为区间内序号，创建后持久化。
- **继承**：区间重建时，若新簇与旧特性的 commit 集合 Jaccard ≥ 0.5，或共享 ≥ 60% 的 `core` commit，继承旧 ID。
- **重命名**不改 ID；**合并**保留 commit 数较多者的 ID，被合并者标 `merged_into`；**拆分**原 ID 归主体，新分出来的用新 ID。
- 删除过的 ID 不复用。开放区间每日增量同理。
- 跨区间延续：新区间中与上一区间某特性核心 commit 高度相关、且主题相同的，记 `continues` 指向旧 ID，本身仍是新 ID（区间内的对象）。

## 8. 昇腾上下文 `data/ascend/`

只服务 triton 的影响与适配分析，详见 [02 §6](02-pipeline-triton.md)。

```json
// map.json（≤5KB，基本静态）
{"version": "2026-11-29",
 "layout": [{"path": "third_party/ascend/backend", "role": "Ascend 后端：算子 lowering、调度"},
            {"path": "third_party/ascend/patch", "role": "对上游的 patch 集"}],
 "patches": ["triton-ascend-3.6.0.patch", "..."],
 "key_interfaces": ["AscendLLVM IR", "..."],
 "path_rules": [{"upstream": "lib/Dialect/Gluon/**", "ascend": ["third_party/ascend/language/**"], "note": "..."}]}
```

- `map.json`：人工维护或低频更新；每次分析都带。
- `patch_catalog.json`：由 `_extract_patches.py` 确定性解析，零 LLM 成本。
- `lessons/`：经验库，结构沿用现有（症状 / 根因 / 修法），MCP `submit_lesson` 回写。

## 9. 看板聚合 `data/views/`

每个 `{project}/{range}.json` 包含：KPI（特性总数、影响分布、工作量分布、其他变更占比）、时间线（特性 first/last seen）、热点区域（按 commit 数）、基线提示文字。时间段视图由前端在 `index.json` 基础上按日期投影，不单独生成。

## 10. 标签定义（初始版本，Phase 1 评估后校准）

- **影响等级**（仅 triton）：`none` 纯 CUDA/AMD/ROCm/测试/文档，昇腾不涉及；`low` 无需改代码或仅需验证；`medium` 需修改现有 patch 或新增局部适配代码；`high` 涉及核心接口变更、与现有 patch 冲突、或需要新增 backend 能力。
- **工作量**（仅 triton）：`S` ≤ 1 人日；`M` 数人日至两周；`L` 超过两周或需跨团队。
- **置信度**：聚类阶段给出；低于阈值的特性在看板标"待确认"，仅提示不阻塞。

## 11. 可参考的旧实现

- `docs/data-spec.md` 的按天索引与 `commits-index.json` 思路（SHA → 日期/消息）。
- `data/triton-ascend/lessons/` 的经验结构。
- `_extract_patches.py` 的 patch 目录结构。
