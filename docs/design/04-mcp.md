# 04 MCP

> 状态：草稿。上层文档：[总览](README.md)；数据契约：[01 数据模型](01-data-model.md)。

## 1. 定位与消费者

**消费者只有一个**：未来的 triton-ascend 上游 main 同步流水线。它的 Agent 持续把上游 triton 的新能力同步到 triton-ascend，通过我们的 MCP 获取"这批 commit 属于什么特性、对昇腾的影响、适配方案、相关昇腾上下文、历史经验"，并在同步过程中回写新经验。**我们提供分析输入，它执行任务。**

现有 29 个工具没有明确的消费者，按新设计精简为 **7 个**。

## 2. 调用协议（同步 Agent 的典型流程）

```
Agent 拿到一批待同步 commit
  │
  ├─► map_commits_to_features(shas)            这批 commit 属于哪些特性（去重后的特性清单 + 影响等级）
  │
  ├─► get_feature(id, ["impact","adaptation_plan"])   逐个取影响与方案
  │       ├─► get_ascend_context(section="map")                      地图
  │       ├─► get_ascend_context(query="AsyncCopy")                  按接口检索昇腾侧切片
  │       └─► get_adaptation_lessons(query="...")                    相关经验
  │
  ├─► get_commit_analysis(sha)                  需要看单个 commit 细节时
  │
  └─► submit_lesson(...)                        同步中发现的新坑，回写
```

## 3. 设计原则

- 少而稳；面向任务而不是面向数据表。
- 渐进加载：先轻后重，目录项只含列表字段，详情按 `sections` 取。
- 用 ID 引用，不重复传全文。
- 所有工具带 `project` 参数（默认 `triton`）；`project=triton-ascend` 时影响/适配类字段为 `null`。
- 返回体大小可控：列表分页，diff 不内联（给引用）。

## 4. 传输与接入

- 传输：stdio（沿用现有 `python -m src.mcp_server_app` 形态）。
- 同步流水线接入：在同一 CI job 内以 stdio 启动，数据目录指向仓库内 `data/`；若将来需要跨进程/跨机，再增加 HTTP 封装（非本期）。
- 只读，唯一写入是 `submit_lesson`（经 git 提交，沿用现有方式）。

## 5. 工具定义

### 5.1 `list_features`

列出某个区间的特性目录。

```json
// input
{"project": "triton", "range": {"from": "v3.8.0", "to": "v3.9.0"} | {"from_date": "...", "to_date": "..."} | "open",
 "filters": {"impact_level": ["high", "medium"], "type": ["new_feature"], "breaking": [true], "area": ["Gluon"], "q": "attention"},
 "limit": 50, "cursor": null}
// output
{"project": "triton", "range": {...}, "frozen": true,
 "features": [{"id": "...", "name": "...", "type": "...", "breaking": false, "summary": "一句话", "impact_level": "high",
               "effort": "M", "commit_count": 9, "first_seen": "...", "last_seen": "...", "confidence": 0.86}],
 "other_bucket": {"count": 120}, "next_cursor": null}
```

### 5.2 `get_feature`

取一个特性的详情，按 `sections` 选择。

```json
// input
{"project": "triton", "id": "f-triton-v3.8.0..v3.9.0-0012", "sections": ["summary", "commits", "impact", "adaptation_plan"]}
// output：特性记录的对应子集（见 01 §5）；sections 缺省为 ["summary","impact"]
```

### 5.3 `map_commits_to_features`（同步 Agent 的入口）

```json
// input
{"project": "triton", "shas": ["...", "..."]} | {"range": {...}}
// output
{"features": [{"id": "...", "name": "...", "type": "...", "breaking": false, "impact_level": "high", "effort": "M",
               "matched_commits": ["..."], "commit_count": 9, "prerequisites": ["f-..."], "summary": "一句话"}],
 "other": {"8628c4d": "other-AMD", ...},          // 落入"其他变更"的 commit
 "unknown": ["..."],                               // 不在任何已处理区间内的 commit
 "range_hint": {"from": "v3.8.0", "to": "v3.9.0", "frozen": true}}
```

设计要点：按特性聚合而不是逐 commit 返回；`unknown` 明确告知 Agent 这些 commit 尚未被分析（例如比当前数据更新），Agent 可等待或降级处理。

### 5.4 `get_commit_analysis`

```json
// input
{"project": "triton", "sha": "..."} | {"project": "triton", "filters": {"date": "2026-10-20", "area": "AMD", "feature_id": "..."}, "limit": 50}
// output：commit 记录（01 §4）+ diff_ref（源码克隆内的路径/命令），不内联 diff 全文
```

### 5.5 `get_ascend_context`

替代现有 13 个架构类工具。

```json
// input（三选一）
{"section": "map"}                                   // 极简地图
{"section": "patch_catalog", "filter": "platform_patches"}
{"section": "interface_surface"}                     // 关键接口清单（来自 map）
{"query": "AsyncCopy", "upstream_paths": ["lib/Dialect/Gluon/**"]}   // 检索：返回昇腾侧相关文件切片（AST 签名 + 关键片段）
// output
{"section": "...", "version": "2026-11-29", "data": {...}}
{"query": "...", "matches": [{"path": "third_party/ascend/...", "symbols": [...], "snippet": "..."}], "truncated": false}
```

`query` 形态是 02 §6 "按特性检索切片"的 MCP 出口，结果带 `truncated` 标志。

### 5.6 `get_adaptation_lessons`

```json
// input
{"query": "...", "tags": [...], "paths": ["third_party/ascend/backend/..."], "limit": 10}
// output：经验列表（id、标题、症状、根因、修法、关联路径），详情按 id 取
```

### 5.7 `submit_lesson`

语义不变：记录一条经验（症状 / 根因 / 修法 / 关联特性或路径），经 git 提交到 `data/ascend/lessons/`。推送目标 `cosdt/triton-report`，失败时回退 `origin`。

## 6. 渐进加载与体积控制

| 层级 | 内容 | 典型大小 |
|---|---|---|
| 目录项 | `list_features` 的单项 | < 300 B |
| 摘要层 | `get_feature(["summary","impact"])` | 1~3 KB |
| 方案层 | `get_feature(["adaptation_plan"])` | 2~8 KB |
| commit 列表 | `get_feature(["commits"])` | 按数量，分页 |
| 昇腾切片 | `get_ascend_context(query)` | 按 `truncated` 控制 |

## 7. 错误与一致性

- 未知 ID / 区间：返回结构化错误 `{"error": {"code": "not_found", ...}}`，不抛裸异常。
- 区间正在重建：返回 `{"status": "rebuilding", "eta_hint": ...}`，Agent 可稍后重试。
- 数据版本：每个响应带 `data_version`（`_ranges.json` 的 `updated_at` 或 git sha），便于 Agent 判断是否需刷新缓存。

## 8. 旧工具映射

| 旧工具 | 新归属 |
|---|---|
| get_architecture_overview / get_module_info / get_interface_surface / get_key_abstractions / get_implementation_principles / get_hardware_abstraction / get_development_workflows / get_testing_guide / get_cross_project_mapping / get_patch_catalog / get_architecture_context | `get_ascend_context` |
| get_architecture_at_commit / get_architecture_diff / get_architecture_freshness / get_commit_arch_delta | 不做（上下文版本号在返回值里） |
| get_daily_analysis / search_analysis / get_module_history / get_commit_impact_batch / get_commit_diff | `get_commit_analysis` |
| get_ascend_impact_summary / get_adaptation_roadmap / get_pending_adaptations | `list_features` |
| get_adaptation_guide | `get_feature(["impact","adaptation_plan"])` |
| （新增） | `map_commits_to_features` |
| get_adaptation_baseline / detect_adaptation / update_adaptation_status | 不做（基线与状态跟踪暂不引入） |
| get_adaptation_lessons / submit_lesson | 保留 |

## 9. 非目标

- HTTP 传输、鉴权（同步流水线同 job 内使用）。
- 工具级的写操作（除 `submit_lesson`）。
- 兼容旧工具名（旧 MCP 随旧流水线在 Phase 3 下线；过渡期两套并存但不在同一进程）。

## 10. 可参考的旧实现

- `src/mcp_server_app.py` 的 stdio 框架、`submit_lesson` 的 git 提交与 rebase 逻辑。
- `docs/mcp-usage-guide.md` 中的渐进加载思路。
