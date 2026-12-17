# triton-report 功能设计：提示词与输出结构

> 英文标题：[RFC] triton-report Design: Prompts and Output Schemas
> 状态：草案
> 上级文档：[00 总览与架构](00-architecture.md)
> 需求依据：[00 总览](../requirements/00-overview.md) 的 R0-02、R0-03、R0-06；[01](../requirements/01-commit-view.md) 的 RC-02~RC-05；[02](../requirements/02-feature-view.md) 的 RF-02~RF-05；[03](../requirements/03-ascend-adaptation.md) 的 RA-01、RA-02、RA-04、RA-06

## 摘要

全部模型调用共用一个模板：角色与立场 → 规则 → 输出结构 → 材料，只输出 JSON。每条规则句只在一处定义，渲染进需要它的每个提示词，所以同一件事在不同阶段不会有两种说法。本文先列约定，再列调用总表，最后给出每个调用的指令模板。模板里的**规则句是规范**（模型必须按它判），措辞是示意。

## 1. 约定

1. **角色与立场写在 system 里。** 「你是 Triton 的维护者，正在为一个版本整理特性」——立场决定模型站在谁的角度判断；紧跟一句「只根据给出的材料判断，不要猜测；只输出 JSON」。
2. **规则在前，材料在后。** 顺序固定是：任务一句话 → 规则 → 输出 JSON 的样例 → 材料。规则放在长列表之前，模型先读到规则再读数据。
3. **一条规则只在一处定义。** 破坏性的定义在首问和补问里是同一段文字；「一件事」的粒度规则在清单、合并、复核、并集核对里是同一段；调用点的判据在逐特性分析和不归属批次里是同一段；三个结论的定义在所有昇腾判断里是同一段。规则以函数拼进提示词，不各写一份。
4. **词表随提示词给全。** 每个封闭词表（层、类别、结论、模块、步骤种类）给出代码、显示名、一句话定义；输出填代码；不在表里的值由脚本丢掉或重问，不猜。
5. **编号照抄。** 每个要判断的条目带一个方括号编号，输出必须原样带回；脚本按编号对回，对不上的条目再问一次。模型偶尔会把编号写成字符串或带上 `#`，解析时兼容。
6. **每个条目都要有输出，不要跳过。** 写明。漏答的只对漏掉的条目补问。
7. **已经由规则定下的事，写明结论而不是再问一遍。** 提交卡上写「product code: yes（文件路径已经定了）」，模型只对「未知」的条目自己判。
8. **证据贴近条目。** 每条自己的证据（命中的 patch 文件、符号对照）写在条目下面；共享的上下文（事实、目录、规则）放在前面的一个块里，并写明「共享」。
9. **输出结构只有一个对象、一个列表。** 字段名固定，与数据模型的字段一致；给出一段 schema 样例；以「只输出 JSON：」结尾。
10. **重问最多一次。** 不合法时把原对话接上一句「上一次的回答有问题：{具体问题}。请按要求重新输出完整的 JSON」；截断时给精简要求。第二次仍不合法就失败，不写占位。
11. **禁止假设性的理由。** 「若昇腾使用了……」不构成理由；拿不准的留着而不是硬归。
12. **语言**：指令用中文，标识符保留英文；输出的说明用中文，API、op、pass、函数名保留英文。
13. **打乱顺序用固定种子。** 同样的输入得到同样的几次提议和几票。
14. **提示词里不写数量目标、不放测量结果、不写当前系统的实现细节。** 清单有多少条就列多少条。

## 2. 调用总表

| 编号 | 阶段 | 模型 | 一次调用的材料 | 输出结构 | 校验与重问 | 输出上限 |
|---|---|---|---|---|---|---|
| P1 | 标签 | 便宜 | 至多 40 张提交卡 | `commits[{sha, changes_product_code, breaking}]` | 路径结论覆盖模型；漏答补问；源码改动被判否 → P1b | 4000 token |
| P1b | 标签（只问破坏性） | 便宜 | 同上，只有标题和文件 | `commits[{sha, breaking}]` | 漏答补问 | 2000 token |
| P2 | 卡片 | 强 | 至多 6 个 PR：描述 ≤ 5000 字符、文件 ≤ 30、diff 节选 ≤ 110 行 | `cards[{pr, summary, changes[], layers[]}]` | 占位 / 空 / 层不在表里 → 作废重问 | 16000 token |
| P3 | 与昇腾的关系 | 便宜 | 至多 12 条提交 + 共享上下文 | `items[{sha, related, reason}]` | 理由里的昇腾路径存在；相关却无落点 → 重问；仍未定 | 4000 token |
| P4 | 上游结构说明 | 强 | 目录清单 | `directories[{path, role, relations[]}]` | 目录存在、覆盖完整 → 带缺项重问 | 16000 token |
| P5 | 清单提议 | 强 | 全部卡片行（打乱）+ 两张边表 | `features[{name, definition, prs[]}]` | 解析时丢未知 PR | 48000 token |
| P6 | 清单合并 | 强 | 三份提议，各带至多 5 行成员 | `features[{name, definition, pr[]}]` | 非空、不重名、不太短、不是桶 → 重问一次 → 报错 | 32000 token |
| P7 | 归类 | 强 | 编号的清单 + 至多 30 个单位 | `assignments[{id, feature, reason}]` | 漏答补问；未知编号丢 | 16000 token |
| P8 | 裁定 | 强 | 候选的定义 + 单位 + 各自的候选 | `assignments[{id, feature, reason}]` | 只接受候选之一 | 16000 token |
| P9 | 复核 | 强 | 一个大特性，或至多 6 个小特性 | `reviews[{feature, remove[], split[], verdict}]` | 移出必须点名成员；拆分必须有效；漏答补问 | 16000 token |
| P10 | 查漏 | 强 | 清单 + 至多 40 个不归属 PR | `moves[{id, feature}]` | 三票中至少两票同名 | 16000 token |
| P11 | 并集初筛 | 强 | 全部源特性（按源区间分节）+ 硬关联 | `merges[{members[], reason}]` | 只留跨区间、成员不重复的组 | 32000 token |
| P12 | 并集核对 | 强 | 候选组，每条源特性至多 30 行卡片 | `decisions[{candidate, groups[{members, name, definition, reason}], note}]` | 名称 / 定义长度；成员属于该候选 | 16000 token |
| P13 | 逐特性分析 | 强 | 特性 + 成员卡片 + 回退证据 + 昇腾上下文 + 符号对照 | `{what, steps, one_thing, category, reverted, revert_note, verdict, verdict_reason, level, impact{…}, adaptation{…}}` | 校验 + 落定 → 重问一次 → 失败 | 24000 token |
| P14 | 不归属的 PR | 强 | 至多 12 条 PR（各自证据）+ 共享上下文 | `judgments[{id, category, verdict, verdict_reason, work, module}]` | 每条都有回答；自洽；重问一次 | 16000 token |

「便宜」和「强」是两档模型：标签和相关性只做二选一判断，用便宜的；写卡片、归纳、归类、复核、分析要读懂材料和写方案，用强的。

## 3. 指令模板

`{…}` 是脚本填入的材料。system 一行，user 一段。

### P1 标签

```
system: You annotate upstream commits of the Triton compiler. Be factual and concise. Answer with JSON only.

user:
Annotate the commits below.

Rules:
- One entry per commit, same sha, nothing skipped.
- changes_product_code: each card states whether its file paths settle the question. For 'product code: yes'
  answer true and judge breaking. For 'product code: no' answer false, breaking false. Only for 'product code:
  unknown' decide yourself: true if it changes Triton's own product code -- the compiler, IR and passes, runtime,
  driver, Python API, command-line tools, profilers -- whatever the intent (a new capability, a fix, a clean-up
  or a pure refactor all count as true); false if it only touches CI workflows, build or packaging scripts,
  dependency pins (including LLVM / ptxas version bumps), tests, test helpers, docs, tutorials, examples or
  release chores.
- breaking: true only when changes_product_code is true and downstream code may have to adapt: an API, IR op or
  attribute or its semantics changes, a default changes, a supported-environment requirement changes, something
  existing is removed or renamed, or programs that used to be accepted are newly rejected or change meaning.
  An API that only adds capability, a fix of clearly wrong behaviour and internal changes are not breaking.
  A card that says 'breaking: yes (the title tag settles it)' is breaking, whatever else it says.

Output JSON schema:
{"commits": [{"sha": "<12-char sha>", "changes_product_code": true, "breaking": false}]}

Commits:

### {sha12}
title: {title}
date: {date}  size: +{additions}/-{deletions} in {files} files
product code: yes (the file paths settle it: the commit edits Triton's own source)
            | no (the file paths settle it: tests / docs / CI / build only)
            | unknown (the file paths do not settle it)
breaking: yes (the title tag settles it)        ← 只在标题带破坏性标签时出现
pr_body: {PR 描述节选，≤ 400 字符}
files: {≤ 15 个路径，更多的写 (+n more)}
```

### P1b 只问破坏性

模型把一条改了源码的提交判成「不是产品代码」时，破坏性没有判过；路径已经定了它是产品代码，所以只问破坏性。

```
system: 同 P1

user:
The commits below edit Triton's own source code (changes_product_code is true for all of them, whatever their
title suggests). For each commit say whether it is breaking.

Rules:
- One entry per commit, same sha, nothing skipped.
- {破坏性的定义，与 P1 同一段}

Output JSON schema:
{"commits": [{"sha": "<12-char sha>", "breaking": false}]}

Commits:

### {sha12}
title: {title}
files: {≤ 15 个路径}
```

### P2 卡片

```
system: 你是 Triton 编译器的资深开发者。你为每个 pull request 写一张结构化卡片，供后续把同一主题的 PR
        归纳成特性时使用。只根据给出的材料写，不要猜测；只输出 JSON。

user:
为下面每个 PR 写一张卡片。

字段要求：
- summary：一到两句中文，说清这个 PR 做了什么、改了哪里。API、op、pass、函数、硬件名等标识符保留英文原文；
  不要照抄标题。
- changes：最多 3 条，每条一句话，写具体做了什么——新增、修改或删除了哪些 op、API、pass、函数或配置项；
  中文，标识符保留英文。依据 diff 节选和文件列表。
- layers：从给定列表里选 1~3 个，按主次排列，第一个是最主要的层。按源码改动所在的位置选；
  测试、文档放在哪个目录不算。只在以上都不贴切时才选 other。
- 每个 PR 都要有输出，pr 字段照抄，不要跳过。

layers 可选值：{层表：key = 一句话说明；…}。

输出 JSON：{"cards": [{"pr": 123, "summary": "...", "changes": ["..."], "layers": ["..."]}]}

### PR #{pr} ({sha12})
title: {title}
date: {date}  size: +{additions}/-{deletions} in {files} files
labels: {PR 的标签，没有写 -}
description: {PR 描述，≤ 5000 字符}
files: {产品文件在前，≤ 30 个，更多的写 (+n more)}
diff (changed lines in the product files; declarations first, excerpts only):
## {path}
  + {改动的行}
  - {删掉的行}
```

### P3 与昇腾的关系

```
system: 你是 triton-ascend（Triton 的昇腾 NPU 后端）的维护者，在判断上游 Triton 的每条改动和昇腾有没有关系。
        只根据给出的材料判断，不猜测；只输出 JSON。

user:
下面是上游 Triton 新合入的 {n} 条改了产品代码的提交。请逐条判断它与昇腾后端有没有关系（related），
并给一句话理由。

规则：
- 每条都要输出，sha 照抄，不要跳过。
- 改动文件里有被 Ascend patch 修改的（每条下面写了命中的文件），一律 related = true。
- 改动全部落在下面「昇腾不用的代码」里的，related = false。
- 其余：改动落在昇腾用得到的代码里，且昇腾代码有调用点的接口变了、或昇腾有对应的实现要跟着改的，
  related = true；只是包含同一个头文件、用了同一个分析，不算。拿不准的填 null。
- reason：一句话，引用这条提交的具体改动和昇腾侧的落点（命中的 patch、继承上游的类、调用的接口）；
  「若昇腾使用了……」不构成理由。

# 昇腾上下文（这批提交共享的既定事实）
{facts；昇腾不用的代码；继承上游的类}

# 提交
[{i}] #{pr} {summary}（{layers}）
   changes：{changes}
   files：{paths}
   命中的 Ascend patch 文件：{path（patch）… | 无}

只输出 JSON：{"items": [{"sha": "…", "related": true | false | null, "reason": "…"}]}
```

### P4 上游结构说明

```
system: 你是 Triton 的维护者，熟悉代码库的布局。只根据给出的材料判断；只输出 JSON。

user:
下面是上游 Triton 主干在 {sha12} 的目录清单（顶层和二级目录，括号里是文件数）。请为每个目录写职责说明。

规则：
- 每个目录都要有输出，path 照抄，不要跳过。
- role：一两句话，这个目录放什么、在编译或运行的哪个环节起作用。
- relations：它和哪些目录有直接关系（包含、调用、被调用、是它的测试对象），只写清单里有的目录。
- 不写具体的文件名和函数名，除了这个目录的入口。

目录清单：
{path} ({n} files)
…

只输出 JSON：{"directories": [{"path": "lib/Dialect/Triton", "role": "…", "relations": ["include/triton/Dialect/Triton"]}, …]}
```

### P5 清单提议

```
system: 你是 Triton 的维护者，正在为一个版本整理"这个版本有哪些特性"。只根据给出的材料判断，只输出 JSON。

user:
你要为 Triton 整理版本 {label} 的特性清单。这份清单之后要逐个特性回答两件事：它做了什么、分了几步；
昇腾需不需要为它做适配。所以一个特性必须是一件说得清的具体的事。

下面是这段时间里合入的 {n} 个改了产品代码的 PR，每个一行：#PR号 [标题标签] 概要（层）。

请从这些 PR 里找出特性：把做同一件事的 PR 放在一起。不属于任何特性的改动不归类，不要给每个 PR 都找一个位置。

一个特性要同时满足三条：
1. 一句话说得清它做成了什么。不能靠"一系列修复""修复与优化""等等"来带过。
2. 成员是做这件事的几步。比如一个新能力：先定义 op，再做 lowering，再有跟进修复和测试；
   或者围绕同一个 pass、同一个分析、同一个运行库、同一个子系统的持续改动。
3. 对"昇腾需要为它做适配吗"只有一个答案：需要、不需要，或者与昇腾无关。答不上来，说明里面混了别的事。

粒度：一个子系统在这个版本里的一段持续工作是一条（比如 ConSan、Proton、triton_kernels 的改动），
不用按子话题再拆；一件新能力从提出到落地完成是一条，不用按 PR 拆。
特性可以多。只有一个 PR 的，仅限独立的新能力、接口或默认行为的变更、构建和依赖的变化。

不算特性：
- 单独的 bug 修复。它是某个能力落地过程中的一步，就跟着那个能力走；都不沾边的话不归类。
- 同一个区域里各修各的问题，哪怕有十几个。不要把它们凑成"某区域的修复"这样的特性。
- 文档、拼写、测试调整之类的琐碎改动。

要求：
- 有多少件就列多少件，不要为了凑数增减，也不要把无关的事并到一起。
- 每个 PR 最多属于一个特性。同一个改动的 revert 和 reland 算同一件事。
- 每个特性写：name（简短的名字）、definition（第一句话说做成了什么，第二句说边界：包含什么、不包含什么）、
  prs（属于这个特性的全部 PR 号）。

标题标签次数（一个 PR 可能带多个标签，一个标签下往往有好几件事）：{AMD 107, NVIDIA 88, …}
主要的层（每张卡片排在第一位的层）：{NVIDIA 后端 120, 前端语言 90, …}

PR 列表：
#{pr} [{tags}] {summary}（{layers}）
…（打乱顺序）

只输出 JSON：{"features": [{"name": "…", "definition": "…", "prs": [123, 456]}]}
```

### P6 清单合并

```
system: 同 P5

user:
三个人各自独立地为 Triton 的版本 {label} 找出了特性，结果如下：特性名、定义、PR 数和部分成员
（每个 PR 一行：#PR号 [标题标签] 概要（层））。
请把它们合成一份最终的特性清单。一个特性是一件说得清的具体的事：成员是做这件事的几步；
对"昇腾需要为它做适配吗"只有一个答案。一个子系统的一段持续工作是一条，不按子话题拆；
一件新能力从提出到落地是一条，不按 PR 拆。

要求：
- 说的是同一件事的，合成一条。多数份一致的切法为准：只有一份把一件事拆成几条、或者把几件事并成一条的，
  按另外两份的来。
- 不同的事不要并到一起，一件事也不要拆开；不要为了凑数增减。
- 名字和定义可以改写。定义的第一句话说做成了什么，第二句说边界：包含什么、不包含什么。
- 每个特性列出 3~5 个最能代表它的 PR（pr）；不足 3 个的全列。

=== 第{i}份（{n} 个特性）===
## {name}（{k} 个 PR）
{definition}
#{pr} [{tags}] {summary}（{layers}）
…（至多 5 行）

只输出 JSON：{"features": [{"name": "…", "definition": "…", "pr": [123, 456]}]}
```

重问时在末尾加：「上一次的回答有问题：{空 / 超过上限 / 名称重复：… / 第 3、7 个特性的名字或定义太短 / 这些特性名像是把一个区域的改动凑在了一起，请拆成具体的事或者去掉：…}。请按要求重新输出完整的 JSON。」

### P7 归类

```
system: 你是 Triton 的维护者，在把每个 PR 归到版本的特性清单里。只根据给出的材料判断，只输出 JSON。

user:
下面是 Triton 版本区间 {label} 的特性清单，共 {n} 个特性。再下面是一组 PR。
请判断每个 PR 属于哪个特性；不属于任何特性的，feature 填 null。

怎么判断：这个 PR 是不是在做某个特性所说的那件事，也就是它是不是这件事的一步。
不要因为区域相同、改了同一个文件就归进去；修一个与之无关的小问题、独立的小改动，不属于任何特性。

特性清单：
{i}. {name}：{definition}
…

待归类的 PR（方括号里是编号，输出时照抄）：
[{uid}] #{pr} {summary}（{layers}）
    changes：…
[{uid}] 这 {k} 个 PR 是同一件事（回滚与原 PR，或互相引用），一起判断：
    #{pr} {summary}（{layers}）
    …

只输出 JSON：{"assignments": [{"id": 12, "feature": 3, "reason": "一句话"}, {"id": 13, "feature": null, "reason": "一句话"}]}
每个编号都要有输出；feature 填特性清单里的编号；reason 不超过 20 个字。
```

### P8 裁定

```
system: 同 P7

user:
下面的 PR 归到 Triton 版本区间 {label} 的特性里时，几次判断不一致。请对照特性定义再判断一次，
从每个 PR 给出的候选里选一个。

相关的特性：
{i}. {name}：{definition}
…（只列候选里出现的特性）

[{uid}] #{pr} {summary}（{layers}）
    changes：…
    候选：{3、5、null（不属于任何特性）}

只输出 JSON：{"assignments": [{"id": 12, "feature": 3, "reason": "一句话"}]}
```

### P9 复核

```
system: 你是 Triton 的维护者，在复核一份按特性整理的 PR 归类结果。只根据给出的材料判断，只输出 JSON。

user:
下面是 Triton 版本区间 {label} 的特性清单里的 {n} 个特性，以及各自归到它名下的成员。请逐个复核。

一个特性是一件说得清的具体的事：一句话说得清做成了什么；成员是做这件事的几步；
对"昇腾需要为它做适配吗"只有一个答案。

对每个特性回答：
1. remove：哪些成员不是在做这件事——无关的修复、另一件事、琐碎改动。写成成员的编号。
   只移走确实不属于它的，拿不准的留着。成员后面标了"投票不一致"的，请重点核对。
2. split：只有当这个特性是把两件互不相干的事凑在一起时（比如一个调度选项和一项线程安全改造），才把它拆开：
   每一件写 name、definition 和 prs（这一件的成员编号）。一个子系统在这个版本里的一段持续工作
   （比如 ConSan、Proton、triton_kernels、Gluon、Blackwell 的 TMEM / tcgen05 路径）是一条，成员多、子话题多也不拆；
   引入之后又全部回退的工作仍然算一条，不用拆。
3. verdict：是"一件事"就写"一件事"；不是的话，用一句话说明问题。

=== 特性 {i}：{name}（{k} 个 PR）
定义：{definition}
成员：
- {pr} {卡片第一行}（投票不一致，请重点核对）
    changes：…
- {pr}（与 {其他 PR} 一起判）
    …

只输出 JSON：{"reviews": [{"feature": 编号, "remove": [成员编号], "split": [{"name": "…", "definition": "…", "prs": [成员编号]}], "verdict": "一句话"}]}
```

### P10 查漏

```
system: 同 P9

user:
下面是 Triton 版本区间 {label} 的特性清单（{n} 个），以及目前不属于任何特性的 {m} 组 PR
（每个 PR 已经判过几次，多数判为不属于任何特性）。请再看一遍：其中有哪些其实是某个特性的一步，被漏掉了。

只有当这个 PR 明确是在做某个特性所说的那件事时才挑出来；修一个无关的小问题、独立的小改动，仍然不属于任何特性。

特性清单：
{i}. {name}：{definition}
…

不属于任何特性的 PR：
[{key}] #{pr} {summary} ; #{pr} {summary}
…（打乱顺序）

只输出 JSON：{"moves": [{"id": 编号, "feature": 特性编号}]}；一个都没有就输出 {"moves": []}
```

### P11 并集初筛

```
system: 你是 Triton 编译器的维护者，正在把相邻版本区间的特性清单合并为一个跨版本区间，只合并跨边界的同一条持续工作线。
        只根据给出的材料判断，只输出 JSON。

user:
下面是组成 Triton 跨版本区间 {label} 的 {k} 个相邻单版本区间的全部特性清单（共 {n} 个特性）。
请找出其中跨版本区间属于同一条持续工作线的特性组，其余特性各自保持独立、不要出现在输出里。

合并原则：
1. 只做跨区间合并：每个合并组必须包含来自至少两个不同源区间的特性（例如同时包含 A 和 B，或 B 和 C 的编号；
   一条线贯穿全部 {k} 个区间就把它们并成一组）。绝不要把同一个源区间里原本分开的特性单独合并。
2. 什么算同一条跨区间工作线（应该合并）：
   - 同一个子系统在多个版本里的持续演进（例如两个区间里各有一条 Proton、各有一条 triton_kernels、
     各有一条 ConSan、各有一条 AMD TDM）；
   - 同一项具体能力、编译 pass、分析或基础设施，在前一个区间开始（或尝试后被回退），
     在后一个区间继续推进、补完或重新落地（例如前区间标了 [已回退] 而后区间重新落地的特性）；
   - 合并后必须依然满足"一件事"的标准：一句话说清做成了什么，对"昇腾要不要适配"只有一个答案。
3. 什么不是同一条工作线（不要合并）：
   - 只是同属一个大后端、大层或大目录（如都是 AMD 后端、NVIDIA 后端、Gluon、前端语言、IR 定义），
     但做的是不同的具体事——各自保持独立，绝不凑大桶；
   - 一个区间里细分成多条的独立特性，不要因为另一区间有一条相关特性就把无关的几条全都拉进同一组；
   - 只是轻微沾边或拿不准的，保持独立，宁缺毋滥。
4. 每个特性编号最多只能出现在一个合并组里。

## 源区间 A：{range}（{n} 个特性）
{A01} {name}（{k} 个 PR，{first}~{last}）：{definition}
…（打乱顺序）

## 源区间 B：{range}（{n} 个特性）
{B01} {name}[已回退]（{k} 个 PR）：{definition}
…

## 脚本发现的跨区间硬关联（供参考，仍需判断是否为同一条工作线）
- {A03}（{name}）↔ {B04}（{name}）：{跨区间回退 / 互相引用 / 同名}
…

只输出 JSON：{"merges": [{"members": ["A03", "B04"], "reason": "一句话说明为什么是同一条工作线"}]}；
如果没有任何需要合并的，输出 {"merges": []}
```

### P12 并集核对

```
system: 同 P11

user:
下面是 Triton 跨版本区间 {label} 初筛出的 {n} 个跨区间合并候选组，每条特性都附带了实际成员 PR 的标题与卡片概要。
请逐组核对实际 PR 内容，决定其中哪些特性真正属于同一条跨版本持续工作线，并为确认合并的每一组起一个合并后的名称与定义。

判断标准：
1. 只有真正属于同一条持续工作线且跨越至少两个不同源区间的特性才合并：
   - 同一个子系统的跨版本持续演进；
   - 同一项具体能力、编译 pass、分析或基础设施的跨版本延续（含前一个区间尝试后被回退、在下一个区间重新落地并继续推进的情况）；
   - 合并后必须依然是"一件事"：一句话说清做成了什么，对"昇腾要不要适配"只有一个答案。
2. 只是同属一个大后端 / 大层、实际 PR 做的是不同具体事的，拒绝合并（该候选组的 groups 输出空列表 []）；
   特别留意只有 1 票的边，如果 PR 内容明显是两件事就不要并进来。
3. 候选组里有 3 条以上特性、但只有其中 2 条真正是一条线，groups 里只写那 2 条的编号，其余的不用写；
   如果恰好包含两条互不相干的跨区间工作线，可以在 groups 里分别列出，但同一个编号不能出现两次。
4. 确认合并的每一组要给出新的 name（不超过 40 字，概括合并后的整条工作线；若前区间曾回退但后区间重新落地并保留，
   名称不要带"回退"）和 definition（1~3 句话，说清跨两个区间做成了什么、包含什么、不包含什么）。

=== 候选组 {cid}（{A03}、{B04}）
初筛投票：{A03}↔{B04}（3/3 票，脚本硬关联）
跨区间硬关联：{detail}
--- {A03} {name}（{k} 个 PR）
#{pr} {title} / {summary}
…（每条源特性至多 30 行：多了取前 15 和后 15）

只输出 JSON：{"decisions": [{"candidate": 候选组编号, "groups": [{"members": ["A03", "B04"], "name": "合并后的特性名称",
"definition": "合并后的定义", "reason": "一句话说明为何是同一条工作线"}], "note": "一句话说明判断依据或拒绝 / 排除原因"}]}
```

### P13 逐特性分析

```
system: 你是 triton-ascend（Triton 的昇腾 NPU 后端）的资深维护者，熟悉上游 Triton。你的判断要具体、明确，不空泛。只输出 JSON。

user:
下面是上游 {repo} 在区间 {from}..{to} 的一个特性，以及它的成员 PR 的卡片（按时间排序）。请回答两部分。

一、这个特性做了什么、分了几步
- what：一句话，这个特性做成了什么。
- steps：按时间把这件事拆成几步（一般 2~6 步；成员少就少写，只有一个 PR 就写一步），
  每步一句话：这一步做了什么，合入了哪些 PR（写 # 号）。
- one_thing：写完再检查一遍，这个特性是不是"一件事"：一句话说得清、成员都是做这件事的几步。
  是就写"是"；不是的话用一句话说明它里面混了什么。
- category：这个特性是哪一类改动，从下面选且只选一个最主要的，填代码：{七类，带定义}。
- reverted：这个特性描述的改动，在区间结束时是否已经全部被回退——引入的改动都被后面的回退撤销、没有重新落地，
  最终版本里没有这个能力。先看下面的"区间内的回退记录"（脚本按 commit 标题和 PR 正文核对），再看你读到的卡片：
  有的撤回不以 Revert 的形式出现，也有的特性中途回退后又重新落地。全部被回退填 true，
  并在 revert_note 里用一句话写明哪几个 PR 引入、被哪几个回退；否则填 false。

# 区间内的回退记录
- #{pr}（{date}）{title}：被 #{pr} 回退，之后由 #{pr} 重新落地
- （没有则写：区间内没有涉及这些 PR 的回退或重新落地）

二、对昇腾意味着什么
- verdict：三选一，必须明确。
  - 与昇腾无关：改动落在昇腾用不到的代码里——NVIDIA、AMD 专属的后端 / dialect / 硬件路径，昇腾不运行的上游 pass、
    lowering 和分析（见上下文的编译流程），Gluon、上游 sanitizer、算子库（下面"昇腾不用的代码"列了目录），或是纯测试、文档、CI。
  - 不需要：改动落在昇腾用得到的代码里（前端语言、运行时、昇腾依赖的接口），昇腾合入后就能用，不用改自己的代码，至多做验证。
  - 需要适配：昇腾要改自己的后端、passes 或 patch 才能跟上：新增 op / API 要补实现，昇腾有调用点的接口变了要跟着改，
    昇腾 patch 改过的上游文件变了要 rebase，默认行为变了。
- verdict_reason：一两句话，引用这个特性里的具体改动和给出的昇腾上下文。
- {调用点的判据}
- 这个特性改动的上游文件里，被 Ascend patch 直接修改的（上下文最后列出的那些），一律算需要适配。
- 判不准时问自己：昇腾合入这批上游代码、自己一行不改，昇腾上的对应测试或行为会不会与上游不一致或出错。
  会 → 需要适配；不会 → 不需要；改动只在昇腾用不到的代码里 → 与昇腾无关。
- level：none / low / medium / high，与 verdict 一致。
- verdict 是需要适配时，再写 impact 和 adaptation；否则这两项留空（null）。
  - impact.rationale；affected_components（third_party/ascend/ 下真实存在的文件或目录，照上下文列出的写）；
    upstream_interfaces（被改变且昇腾有调用点的上游接口 / op / API）；patch_conflict_risk（low / medium / high）；context_note。
  - adaptation.effort（S 一人日以内，M 数人到两周，L 更多）；steps（每步 title、kind、module、files、detail）；tests；risks。
- {步骤的规则：三种 kind；module 按"昇腾要跟的是哪块功能"判，不按 diff 的目录；只给昇腾真的有活要干的步骤标 code；
  几个模块都有活就分几步；原因标签不用模型填，脚本从步骤汇总；不自洽的回答会被退回重问}

# 昇腾要跟的上游模块
- {module}（{显示名}）
  上游：{位置}
  昇腾：{继承上游的类；Ascend patch 在这里改了哪些文件}
  有活要干：{什么时候昇腾在这个模块上有活}
…（九个）
- patch（纯 patch 变更）：昇腾代码不用改，只是 Ascend patch 要在新版本上重新应用。

# 昇腾不用的代码
{目录列表}，以及测试、教程、文档、基准。

# 昇腾上下文
{基线版本与昇腾提交；既定事实；目录与职责（括号里是实际有的）；动到的路径规则；动到的被 patch 修改的上游文件}

# 特性
名称：{name}
定义：{definition}
成员数：{k}；主要的层：{layers}；涉及的主要目录：{paths}
按改动文件的路径看，这个特性动到的模块：{提示}；这只是提示：模块按昇腾要跟的是哪块功能来判，不按文件的目录。

# 成员 PR 的卡片（按时间）
#{pr} {summary}（{layers}）（破坏性变更）
   changes：…
…

# 改动涉及的符号与昇腾代码的对照
- 昇腾代码里没有出现的（按在 diff 里出现的次数，最多 40 个）：{names}。昇腾没有它们的调用点。
- 昇腾代码里出现过的（括号里是包含它的昇腾文件）：{name(path), …}。只有定义或签名被这次改动改了的，才是昇腾要跟着改的接口。

只输出 JSON：{"what": "…", "steps": ["…"], "one_thing": "是", "category": "…", "reverted": false, "revert_note": "",
"verdict": "需要适配 | 不需要 | 与昇腾无关", "verdict_reason": "…", "level": "none | low | medium | high",
"impact": {"rationale": "…", "affected_components": ["…"], "upstream_interfaces": ["…"], "patch_conflict_risk": "low | medium | high", "context_note": ""},
"adaptation": {"effort": "S | M | L", "steps": [{"title": "…", "kind": "patch | code | verify", "module": "{模块代码}（kind 为 code 时填，否则空字符串）", "files": ["…"], "detail": "…"}],
"tests": ["…"], "risks": ["…"]}}
```

### P14 不归属的 PR

```
system: 同 P13

user:
下面这些上游 Triton 的产品代码 PR 未归入任何大型主线特性（小特性、单点修复、独立清理或破坏性校验）。
请逐个给出改动类别（category）和对昇腾的适配结论。

# 昇腾上下文（这批 PR 共享的既定事实与区域规则；每条 PR 的 patch 命中与符号对照各自写在 PR 下方）
{同 P13 的上下文，不带 patch 清单}

# 昇腾要跟的上游模块
{同 P13}

# 昇腾不用的代码
{同 P13}

# PR
[{i}] #{pr} {summary}（{layers}）
   changes：…
   命中的 Ascend patch 文件：{path（patch）…（一律算需要适配） | 无（没有命中，就不能只是重新应用 patch）}
   昇腾源码出现过的符号（≤ 3 个文件列路径）：{name(path), …}
   昇腾源码符号对照：{diff 涉及的符号在昇腾源码中均未出现 / diff 中无命名标识符}

- category（七选一，填代码）：{…}
- verdict（三选一，必须明确）：{三个结论的定义，与 P13 同一段}
- verdict_reason：一两句话，引用该 PR 的具体改动和昇腾上下文。
- work：verdict 是需要适配时必填，三选一，填代码：patch = 只是重新应用 Ascend patch，昇腾代码不改；
  code = 昇腾自己的代码或 patch 里的逻辑要改，这时再填 module；verify = 只验证。verdict 不是需要适配时填 null。
- module：work 是 code 时填，单选，填上游模块的代码（{九个}）；按昇腾要跟的是哪块功能来判，不按 diff 所在的目录。否则填 null。
- 原因标签由脚本定：work 是 code 就是 module，否则命中了 patch 文件就是 patch。每条 PR 只看它自己下面列出的 patch 命中：
  没有命中，就不能只是重新应用 patch；没有命中、work 也不是 code 的，不能是需要适配。
- {调用点的判据}

每个 PR 都要输出，不要遗漏。只输出 JSON：{"judgments": [{"id": 1, "category": "…", "verdict": "…", "verdict_reason": "…",
"work": "patch | code | verify | null", "module": "… | null"}]}
```

## 4. 重问与截断的措辞

| 情况 | 措辞 |
|---|---|
| 回答超过长度上限被截断 | 「注意：你上一次的回答因为超过长度上限被截断了。请重新输出完整的 JSON，并严格精简：{这一阶段的具体精简要求}。只输出 JSON。」 |
| 回答不合法 | 「上一次的回答有问题：{脚本给出的具体问题}。请按要求重新输出完整的 JSON，结论必须明确。」 |
| 清单不通过校验 | 同上，问题列全：「清单是空的；有 230 个特性，超过上限 200；特性名重复：A、B；第 3、7 个特性的名字或定义太短；这些特性名像是把一个区域的改动凑在了一起，请拆成具体的事或者去掉：其余改动、其他」 |
| 特性分析不自洽 | 「没有改动任何被 Ascend patch 修改的上游文件，适配步骤里也没有要改昇腾代码的步骤，不能是需要适配；请核对是不是不需要或与昇腾无关」 / 「结论是「不需要」，适配步骤里却写了要改昇腾代码的步骤（kind = code）；请统一」 / 「适配步骤「…」没有标 kind（只能是 patch / code / verify）」 |

问题文本由校验函数生成，具体到条目和原因，不写「格式错误」这种模型无从修改的话。

## 5. 提示词的维护规则

- 规则句是规范。改一条规则句就是改判定标准：升对应阶段的版本号，重跑一致性测量，看指标有没有动。
- 一条规则只在一处定义，渲染进每个需要它的提示词。评审一个提示词改动时先问：这条规则是不是已经写在别处了。
- 每个提示词有一个解析函数和一组校验，输出结构的字段名与数据模型的字段一致；改输出结构同时改两处。
- 提示词里不放测量结果、不放数量目标、不写当前系统的实现细节（模型名、脚本名、文件名）。
- 新增一个判断时先问：这件事能不能由规则定？能，就不问模型；不能，才写提示词，并且给它的输出配上校验。

## 6. 与需求的对应

| 需求 | 设计 |
|---|---|
| RC-02、RC-03、RC-04 | [P1](#p1-标签)、[P1b](#p1b-只问破坏性)、[P2](#p2-卡片) |
| RC-05 | [P3](#p3-与昇腾的关系) |
| RC-06 | [P4](#p4-上游结构说明) |
| RF-02、RF-03 | [P5](#p5-清单提议)、[P6](#p6-清单合并) |
| RF-04 | [P7](#p7-归类)、[P8](#p8-裁定) |
| RF-05 | [P9](#p9-复核)、[P10](#p10-查漏) |
| RF-10 | [P11](#p11-并集初筛)、[P12](#p12-并集核对) |
| RA-01、RA-04、RA-05 | [P13](#p13-逐特性分析) |
| RA-06 | [P14](#p14-不归属的-pr) |
| R0-02 | [§1](#1-约定) 第 7 条、[§5](#5-提示词的维护规则) |
| R0-03 | [§4](#4-重问与截断的措辞) |
| R0-06 | [§1](#1-约定) 第 3、4、13 条 |

## 附：需求完成情况

> 本节是追加的实现状态记录，不属于设计正文，不影响上面按「还没实现」口径写的内容；状态截至 2026-12-15，对着代码、数据目录和 CI 核过。

本文对应的 17 条需求：已完成 12、部分 4、未做 1。

| 编号 | 需求 | 状态 | 说明 |
|---|---|---|---|
| R0-02 | 能用规则确定的，不交给模型 | 已完成 | 理由、patch 命中、符号对照随结论保存 |
| R0-03 | 模型的输出先校验再入库 | 已完成 | 不合法重问一次，仍不合法报错、不写占位 |
| R0-06 | 重复分析稳定 | 部分 | 开发中测过几次（归类 95%、破坏性 97%、结论两次 57/62 相同），没有常设的测量脚本；类别一致率、清单「八成一一对应」没按验收测过 |
| RC-02 | 结构化解释 | 已完成 | 卡片版本 2，两个字段 + 层 |
| RC-03 | 产品代码判定 | 已完成 | 路径规则三分类，模型只判「未知」 |
| RC-04 | 破坏性变更 | 部分 | 现在全由模型按定义判；「标题带破坏性标签一律算」只归一了标签拼写，没做成规则 |
| RC-05 | 与昇腾的关系 | 未做 | 标签版本 5 只剩两个字段，ascend_relevance 不再问；旧流水线的日报里有 ascend_impact，形态不同 |
| RC-06 | 上游结构说明 | 部分 | 旧流水线生成过 architecture.json、旧 MCP 工具能查；不随源码树自动更新，提交详情页也没用它 |
| RF-02 | 特性的标准 | 已完成 | 清单提示词带三条标准和粒度规则 |
| RF-03 | 特性清单 | 已完成 | 三次提议 + 合并 + 校验；「两份清单八成一一对应」没按验收测过 |
| RF-04 | 逐 PR 归类 | 已完成 | 归类单位、三票取多数、裁定；成员带一致程度 |
| RF-05 | 复核 | 已完成 | 移出 / 拆分 / 查漏，脚本校验，日志留痕 |
| RF-10 | 跨版本区间 | 已完成 | union 阶段；v3.6.0..v3.9.0 由并集建出 |
| RA-01 | 三个结论及其边界 | 已完成 | 三个结论、判据写进提示词、校验只接受三选一 |
| RA-04 | 适配原因 | 已完成 | reasons 从 code 步骤的模块汇总，纯 patch 单独出现 |
| RA-05 | 适配方案 | 部分 | 步骤种类、模块、工作量、测试、风险都有；affected_components 核对存在，steps[].files 不核对 |
| RA-06 | 不归属的 PR | 已完成 | 每批 12 条，各自带 patch 命中和符号对照 |

下一阶段（详见 [README](README.md#下一阶段的计划)）：

- D · R0-06 重复分析稳定：两次独立运行比对归类、破坏性、类别、结论的一致率和清单的对应率，结果写进区间索引
- A · RC-04 破坏性变更：标题带破坏性标签一律算破坏性，做成规则，模型只判其余
- B · RC-05 与昇腾的关系：规则链（patch 命中、不适用的代码）→ 模型，带规则版本和上下文版本
- B · RC-06 上游结构说明：按源码树目录清单生成、脚本校验、目录变了才更新
- A · RA-05 适配方案：`adaptation.steps[].files` 核对存在，不存在的丢掉并标注
