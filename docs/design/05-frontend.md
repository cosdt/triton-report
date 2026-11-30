# 05 前端

> 状态：草稿。上层文档：[总览](README.md)；数据契约：[01 数据模型](01-data-model.md)。
> 本文只定信息架构与数据消费方式；视觉风格单独一期，后置。

## 1. 信息架构

```
顶部全局栏：项目切换（triton / triton-ascend） + 区间选择器（版本对 / 进行中 / 时间段预设）
│
├─ 总览页（首页）      KPI、图表、时间线
├─ 特性列表            筛选、排序、分页
├─ 特性详情            摘要 → commit 时间线 →（triton）影响 →（triton）适配方案
├─ commit 详情         diff、所属特性、Phase-1 分析
└─ 时间段视角          自定义起止日期 / 最近 1、3、6 个月
```

四级下钻：**看板总览 → 特性列表 → 特性详情 → commit 详情**。所有数据是流水线产出的静态 JSON，部署在 GitHub Pages。

## 2. 全局栏

- **项目切换**：`triton` / `triton-ascend`。切到 triton-ascend 时，所有页面隐藏影响与适配相关区块（见 §4）。
- **区间选择器**：
  - 版本对：默认最新闭区间（如 v3.8.0 → v3.9.0）；可选任意版本对。
  - 进行中：开放区间（自最新锚点到现在）。
  - 时间段预设：最近 1 / 3 / 6 个月，自定义起止日期。triton-ascend 以时间段为主视角。
- 状态写入 URL（`#/triton/v3.8.0..v3.9.0/features/…`），可分享、可刷新。
- 封板标识：闭区间显示"已封板"，开放区间显示"每日更新，可能变动"。

## 3. 页面与数据来源

### 3.1 总览页

| 区块 | 内容 | 数据 |
|---|---|---|
| KPI 卡 | 特性总数；（triton）涉及昇腾的特性数按等级分色、工作量分布 S/M/L；"其他变更"占比；（triton-ascend）`feat` / `fix` 比例 | `views/{project}/{range}.json` |
| 特性时间线 | 每个特性一条横条（first_seen → last_seen），按影响等级或 kind 着色，点击进详情 | `index.json` |
| 分布图 | （triton）影响等级分布；热点区域（按 commit 数的 `area` Top N） | `views` |
| 版本提示 | （triton）一行文字："triton-ascend main 当前对应上游 3.6.0"（只作阅读上下文，不做差距计算） | `views` |

### 3.2 特性列表

- 筛选：影响等级（triton）、`kind`、`area`、工作量（triton）、关键词。
- 排序：影响、commit 数、时间、名称。
- 每行：名称、一句话摘要、影响徽标、工作量、commit 数、时间范围、"待确认"标记（低置信度）。
- 分页或虚拟滚动，一次只加载 `index.json`。

### 3.3 特性详情

分层呈现，自上而下信息逐渐变深：

1. **摘要**：是什么、为什么重要、置信度。
2. **相关 commit 时间线**：标题、PR 链接、角色（core / related）、日期；点击进 commit 详情。
3. **（triton）昇腾影响**：等级、依据、涉及组件、patch 冲突风险、依赖的上游接口、上下文提示。
4. **（triton）适配方案**：工作量、前置特性（可点击跳转）、步骤（文件级）、测试、风险、相关经验——默认折叠。

### 3.4 commit 详情

diff（从源码克隆按需取，或流水线预生成精简版）、所属特性、Phase-1 分析（意图、类别、区域、触及接口/模块；（triton）初步昇腾相关性）。

### 3.5 时间段视角

输入起止日期，列出在该时间段内有 commit 的所有特性（跨区间时合并同一 `continues` 链）；是场景 D / E 的主入口。

## 4. 项目差异的呈现规则

| 区块 | triton | triton-ascend |
|---|---|---|
| 影响徽标 / 工作量 / 影响分布图 | 显示 | 隐藏 |
| 特性详情第 3、4 节 | 显示 | 隐藏 |
| 总览 KPI | 影响分布、工作量 | `feat` / `fix` 比例、热点区域 |
| 区间默认值 | 最新闭区间 | 最近 3 个月 |
| commit 详情的 `ascend_relevance` | 显示 | 隐藏 |

实现上以 `project` 决定渲染哪些区块，而不是维护两套页面。

## 5. 数据消费

- 静态 JSON 路径：`data/projects/{project}/features/ranges/{range}/index.json`、`.../{feature_id}.json`、`data/views/{project}/{range}.json`、`data/projects/{project}/upstream/commits/{sha}.json`。
- 加载策略：进页面只取 `index.json` / `views`；点进特性再取详情；点进 commit 再取 commit 记录与 diff。
- 时间段视角在 `index.json` 上按日期投影，不单独请求。
- 缓存：文件名带内容哈希或 `data_version`，避免旧缓存。

## 6. 技术形态

- 首期继续**纯静态**（现有 `site/` 形态：HTML + CSS + 原生 JS），由 `pages.yml` 部署，不引入构建工具。
- 视觉风格重做时再决定是否引入框架；信息架构不受影响。

## 7. 视觉风格（后置，待定项）

- 配色与主题（现为深色）。
- 特性卡 vs 表格的列表形态。
- 时间线的呈现方式（甘特 / 轨道 / 日历热力）。
- diff 展示组件（沿用现有或替换）。

## 8. 可参考的旧实现

- `site/app.js` 的数据路径自动探测、diff 展示、按天索引交互。
- `site/style.css` 的深色主题基础。
