"""Stage 2 of the feature pipeline: the feature list of one version range.

One PR is one line: its number, the title tags, the card's summary and layers.  The pro
model reads every line of the range and picks out *features* -- named and defined work
lines.  A feature is the unit of everything that follows, above all of the per-feature
analysis of what a change means for Ascend and whether Ascend has to adapt, so it has to
be one coherent piece of work.  The model reads the list ``PROPOSALS`` times, each on a
differently shuffled order (what a long list yields depends on where one starts reading);
one more call merges the proposals into the list the assignment and review stages use.

What a feature is not: a tag such as ``[AMD]`` says where a change lives, and 107 PRs of
one version carry it; a feature says what was done, and a large area holds several of
them.  Nor is it a bucket: the unrelated small fixes every area collects are left
unassigned instead of being swept into "fixes of area X" -- there is nothing to analyse
in such a bucket.

A feature is one specific thing, told in one sentence, whose members are the steps of
doing it (define an op, lower it, fix what follows), and that has one answer to "does
Ascend have to adapt to it" -- a feature without a single answer holds more than one
thing.  How many there are is not fixed and not capped in any practical sense: they may
be many, or a single PR long; ``MAX_FEATURES`` is a sanity bound against runaway lists.
"""
from __future__ import annotations

import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from . import cards
from .config import MODEL_PRO, ProjectConfig
from .llm import LLMError, chat_json
from .store import range_records

MAX_FEATURES = 200           # a sanity bound against runaway lists; the prompt names no number
PROPOSALS = 3
SEEDS = (1, 2, 3)
EXAMPLES = 5                 # member lines shown per proposed feature when the proposals are merged
MAX_TOKENS_PROPOSAL = 48000  # room for the hidden reasoning glm-5.4 does on long prompts
MAX_TOKENS_MERGE = 32000
_COMPACT = "注意：你上一次的回答因为超过长度上限被截断了。请重新输出完整的 JSON，并严格精简：定义不超过 60 个字，列表只保留必要项。只输出 JSON。"


# --------------------------------------------------------------------------- the lines

def range_cards(cfg: ProjectConfig, label: str) -> list[dict]:
    """The PRs of a range that can carry a feature -- product code with a usable card --
    oldest first.  Membership comes from the materialised range when there is one (a commit
    may belong to several ranges), else from the commits the range ingested itself."""
    return sorted((r for r in range_records(cfg.commits_dir, cfg.features_dir, label) if cards.valid_card(r.get("card"))),
                  key=lambda r: (r.get("committed_at", ""), r["sha"]))


# Upstream spells a few [Area] tags more than one way; one spelling is kept for each.
TAG_SPELLINGS = {"BCBREAKING": "BC BREAKING", "TRITONKERNELS": "TRITON_KERNELS", "BAKCEND": "BACKEND"}


def title_tags(rec: dict) -> list[str]:
    """Title tags in upper case, without repeats, each in one spelling:
    ``[AMD][gfx1250]`` -> ``["AMD", "GFX1250"]``; ``BC-Breaking`` and ``BAKCEND`` read as
    ``BC BREAKING`` and ``BACKEND``."""
    return list(dict.fromkeys(TAG_SPELLINGS.get(re.sub(r"[^A-Z0-9]", "", t), t)
                              for t in (str(a).strip().upper() for a in (rec.get("areas") or []) if str(a).strip())))


def _layer_label(key: str, table: dict[str, str]) -> str:
    return table.get(key, key).split("：")[0]


def feature_line(rec: dict, table: dict[str, str] | None = None) -> str:
    """One PR as the models read it in this stage: number, tags, the card's summary, layers."""
    table = table or cards.LAYERS
    tags = "|".join(title_tags(rec)) or "-"
    layers = ", ".join(_layer_label(k, table) for k in rec["card"]["layers"])
    return f"#{rec.get('pr')} [{tags}] {rec['card']['summary']}（{layers}）"


def side_tables(recs: list[dict], table: dict[str, str] | None = None) -> tuple[str, str]:
    """How many PRs carry each title tag, and how many cards have each primary layer."""
    tags = Counter(t for r in recs for t in dict.fromkeys(title_tags(r)))     # each PR counts a tag once
    layers = Counter(_layer_label(r["card"]["layers"][0], table or cards.LAYERS) for r in recs if r["card"]["layers"])
    return (", ".join(f"{t} {n}" for t, n in tags.most_common() if n > 1),
            ", ".join(f"{l} {n}" for l, n in layers.most_common()))


# --------------------------------------------------------------------------- one proposal

_SYSTEM = "你是 Triton 的维护者，正在为一个版本整理“这个版本有哪些特性”。只根据给出的材料判断，只输出 JSON。"


def proposal_prompt(label: str, lines: list[str], tags_table: str, layers_table: str) -> str:
    return (
        f"你要为 Triton 整理版本 {label} 的特性清单。这份清单之后要逐个特性回答两件事：它做了什么、分了几步；"
        "昇腾需不需要为它做适配。所以一个特性必须是一件说得清的具体的事。\n\n"
        f"下面是这段时间里合入的 {len(lines)} 个改了产品代码的 PR，每个一行：#PR号 [标题标签] 概要（层）。\n\n"
        "请从这些 PR 里找出特性：把做同一件事的 PR 放在一起。不属于任何特性的改动不归类，不要给每个 PR 都找一个位置。\n\n"
        "一个特性要同时满足三条：\n"
        "1. 一句话说得清它做成了什么。不能靠“一系列修复”“修复与优化”“等等”来带过。\n"
        "2. 成员是做这件事的几步。比如一个新能力：先定义 op，再做 lowering，再有跟进修复和测试；"
        "或者围绕同一个 pass、同一个分析、同一个运行库、同一个子系统的持续改动。\n"
        "3. 对“昇腾需要为它做适配吗”只有一个答案：需要、不需要，或者与昇腾无关。答不上来，说明里面混了别的事。\n\n"
        "粒度：一个子系统在这个版本里的一段持续工作是一条（比如 ConSan、Proton、triton_kernels 的改动），"
        "不用按子话题再拆；一件新能力从提出到落地完成是一条，不用按 PR 拆。\n"
        "特性可以多。只有一个 PR 的，仅限独立的新能力、接口或默认行为的变更、构建和依赖的变化。\n\n"
        "不算特性：\n"
        "- 单独的 bug 修复。它是某个能力落地过程中的一步，就跟着那个能力走；都不沾边的话不归类。\n"
        "- 同一个区域里各修各的问题，哪怕有十几个。不要把它们凑成“某区域的修复”这样的特性。\n"
        "- 文档、拼写、测试调整之类的琐碎改动。\n\n"
        "要求：\n"
        "- 有多少件就列多少件，不要为了凑数增减，也不要把无关的事并到一起。\n"
        "- 每个 PR 最多属于一个特性。同一个改动的 revert 和 reland 算同一件事。\n"
        "- 每个特性写：name（简短的名字）、definition（第一句话说做成了什么，第二句说边界：包含什么、不包含什么）、"
        "prs（属于这个特性的全部 PR 号）。\n\n"
        f"标题标签次数（一个 PR 可能带多个标签，一个标签下往往有好几件事）：{tags_table}\n"
        f"主要的层（每张卡片排在第一位的层）：{layers_table}\n\n"
        "PR 列表：\n" + "\n".join(lines) + "\n\n"
        '只输出 JSON：{"features": [{"name": "…", "definition": "…", "prs": [123, 456]}]}'
    )


def _one(value, limit: int) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def _get(item: dict, *keys):
    """The first present key -- models now and then answer with Chinese key names."""
    for k in keys:
        if k in item and item[k] is not None:
            return item[k]
    return None


def _prs(value, known: set[int]) -> list[int]:
    out: list[int] = []
    for x in (value if isinstance(value, list) else []):
        try:
            pr = int(str(x).strip().lstrip("#"))
        except ValueError:
            continue
        if pr in known and pr not in out:
            out.append(pr)
    return out


def parse_proposal(data, known: set[int]) -> dict:
    """One model answer -> ``{"features": [{"name", "definition", "prs"}], "other": [...],
    "notes": [...]}``.  Unknown PR numbers are dropped; a PR named in two features stays
    in the first."""
    data = data if isinstance(data, dict) else {}
    seen: set[int] = set()
    feats, notes = [], []
    for item in _get(data, "features", "特性") or []:
        if not isinstance(item, dict):
            continue
        name = _one(_get(item, "name", "名称"), 60)
        named = _prs(_get(item, "prs", "pr", "members"), known)
        prs = [p for p in named if p not in seen]
        if len(named) > len(prs):
            notes.append(f"{name or '(unnamed)'}: {len(named) - len(prs)} PR(s) already in an earlier feature")
        if not name or not prs:
            notes.append(f"dropped a feature without a name or without PRs: {name!r}")
            continue
        seen.update(prs)
        feats.append({"name": name, "definition": _one(_get(item, "definition", "定义"), 400), "prs": prs})
    return {"features": feats, "other": _prs(_get(data, "other", "其他"), known), "notes": notes}


def propose(cfg: ProjectConfig, label: str, recs: list[dict], seed: int) -> dict:
    """One pass over all the lines of the range, in an order that depends on ``seed``."""
    table = cards.layers_for(cfg.name)
    lines = [feature_line(r, table) for r in recs]
    random.Random(seed).shuffle(lines)
    tags, layers = side_tables(recs, table)
    data, res = chat_json([{"role": "system", "content": _SYSTEM},
                           {"role": "user", "content": proposal_prompt(label, lines, tags, layers)}],
                          model=MODEL_PRO, max_tokens=MAX_TOKENS_PROPOSAL, compact=_COMPACT)
    LAST_RAW.append(res.content)
    return parse_proposal(data, {r.get("pr") for r in recs})


# --------------------------------------------------------------------------- merging the proposals

def merge_prompt(label: str, proposals: list[dict], by_pr: dict[int, dict], table: dict[str, str]) -> str:
    parts = []
    for i, prop in enumerate(proposals, 1):
        parts.append(f"=== 第{i}份（{len(prop['features'])} 个特性）===")
        for f in prop["features"]:
            parts.append(f"## {f['name']}（{len(f['prs'])} 个 PR）")
            parts.append(f["definition"])
            parts += [feature_line(by_pr[p], table) for p in f["prs"][:EXAMPLES]]
        parts.append("")
    return (
        f"三个人各自独立地为 Triton 的版本 {label} 找出了特性，结果如下：特性名、定义、PR 数和部分成员"
        "（每个 PR 一行：#PR号 [标题标签] 概要（层））。\n"
        "请把它们合成一份最终的特性清单。一个特性是一件说得清的具体的事：成员是做这件事的几步；"
        "对“昇腾需要为它做适配吗”只有一个答案。一个子系统的一段持续工作是一条，不按子话题拆；"
        "一件新能力从提出到落地是一条，不按 PR 拆。\n\n"
        "要求：\n"
        "- 说的是同一件事的，合成一条。多数份一致的切法为准：只有一份把一件事拆成几条、或者把几件事并成一条的，"
        "按另外两份的来。\n"
        "- 不同的事不要并到一起，一件事也不要拆开；不要为了凑数增减。\n"
        "- 名字和定义可以改写。定义的第一句话说做成了什么，第二句说边界：包含什么、不包含什么。\n"
        "- 每个特性列出 3~5 个最能代表它的 PR（pr）；不足 3 个的全列。\n\n"
        + "\n".join(parts) + "\n\n"
        '只输出 JSON：{"features": [{"name": "…", "definition": "…", "pr": [123, 456]}]}'
    )


def parse_catalog(data, known: set[int]) -> list[dict]:
    data = data if isinstance(data, dict) else {}
    out = []
    for item in _get(data, "features", "特性") or []:
        if isinstance(item, dict):
            out.append({"name": _one(_get(item, "name", "名称"), 60),
                        "definition": _one(_get(item, "definition", "定义"), 400),
                        "pr": _prs(_get(item, "pr", "prs", "representatives"), known)[:5]})
    return out


# A name that says "the fixes of area X" is the bucket the prompt forbids.
_BUCKETISH = re.compile(r"^其余|^其他|其他改动|其余改动|杂项|^misc", re.I)


def catalog_errors(catalog: list[dict]) -> list[str]:
    errs = []
    if not catalog:
        errs.append("清单是空的")
    if len(catalog) > MAX_FEATURES:
        errs.append(f"有 {len(catalog)} 个特性，超过上限 {MAX_FEATURES}")
    names = Counter(f["name"] for f in catalog)
    dup = [n for n, c in names.items() if c > 1]
    if dup:
        errs.append(f"特性名重复：{', '.join(dup)}")
    blank = [i for i, f in enumerate(catalog, 1) if len(f["name"]) < 2 or len(f["definition"]) < 10]
    if blank:
        errs.append(f"第 {', '.join(map(str, blank))} 个特性的名字或定义太短")
    buckets = [f["name"] for f in catalog if _BUCKETISH.search(f["name"])]
    if buckets:
        errs.append(f"这些特性名像是把一个区域的改动凑在了一起，请拆成具体的事或者去掉：{', '.join(buckets)}")
    return errs


def merge_proposals(cfg: ProjectConfig, label: str, proposals: list[dict], recs: list[dict]) -> list[dict]:
    """The feature list the later stages work with: at most ``MAX_FEATURES`` features with a
    definition and representative PRs.  An invalid list is asked for once more."""
    table = cards.layers_for(cfg.name)
    known = {r.get("pr") for r in recs}
    messages = [{"role": "system", "content": _SYSTEM},
                {"role": "user", "content": merge_prompt(label, proposals, {r.get("pr"): r for r in recs}, table)}]
    data, res = chat_json(messages, model=MODEL_PRO, max_tokens=MAX_TOKENS_MERGE, compact=_COMPACT)
    LAST_RAW.append(res.content)
    catalog = parse_catalog(data, known)
    errs = catalog_errors(catalog)
    if errs:
        print(f"  [catalog] re-asked: {'; '.join(errs)}", flush=True)
        again = messages + [{"role": "user", "content": "上一次的回答有问题：" + "；".join(errs) + "。请按要求重新输出完整的 JSON。"}]
        data, res = chat_json(again, model=MODEL_PRO, max_tokens=MAX_TOKENS_MERGE, compact=_COMPACT)
        LAST_RAW.append(res.content)
        catalog = parse_catalog(data, known)
        errs = catalog_errors(catalog)
        if errs:
            raise LLMError(f"feature list still invalid: {'; '.join(errs)}")
    return catalog


LAST_RAW: list[str] = []      # raw answers of the most recent calls (written to _debug by the CLI)


# --------------------------------------------------------------------------- the stage

def _proposal_stats(prop: dict, n: int) -> dict:
    sizes = [len(f["prs"]) for f in prop["features"]]
    placed = sum(sizes)
    return {"features": len(prop["features"]), "in_features": placed, "other": len(prop["other"]),
            "unassigned": n - placed - len(prop["other"]),
            "largest": max(sizes, default=0), "smallest": min(sizes, default=0), "notes": prop["notes"]}


def run_catalog(cfg: ProjectConfig, label: str, proposals: int = PROPOSALS, workers: int = PROPOSALS) -> dict:
    """``proposals`` independent passes over the cards of the range, merged into one feature
    list.  Returns the list, the proposals and their statistics; writes nothing."""
    recs = range_cards(cfg, label)
    if not recs:
        raise SystemExit(f"{label}: no PR with a card")

    def one(i: int) -> dict:
        print(f"  [catalog] proposal {i + 1}/{proposals} over {len(recs)} cards", flush=True)
        return propose(cfg, label, recs, SEEDS[i % len(SEEDS)])

    if workers > 1 and proposals > 1:
        with ThreadPoolExecutor(max_workers=min(workers, proposals)) as ex:
            props = list(ex.map(one, range(proposals)))
    else:
        props = [one(i) for i in range(proposals)]
    for i, prop in enumerate(props, 1):
        print(f"  [catalog] proposal {i}: {_proposal_stats(prop, len(recs))}", flush=True)
    result = {"range": label, "cards": len(recs), "features": [], "proposals": props, "error": None,
              "proposal_stats": [_proposal_stats(p, len(recs)) for p in props]}
    try:
        result["features"] = merge_proposals(cfg, label, props, recs)
    except LLMError as exc:      # the proposals are kept: they cost minutes each, and show what went wrong
        result["error"] = str(exc)
    return result


# --------------------------------------------------------------------------- reading it

def match_proposals(catalog: list[dict], proposals: list[dict]) -> list[list[tuple[str, int, int] | None]]:
    """For every feature of the list, the most overlapping feature of each proposal:
    ``(name, size, representatives it holds)``, or ``None`` when nothing overlaps."""
    out = []
    for f in catalog:
        reps = set(f["pr"])
        row: list[tuple[str, int, int] | None] = []
        for prop in proposals:
            best, hit = None, 0
            for g in prop["features"]:
                n = len(reps & set(g["prs"]))
                if n > hit:
                    best, hit = g, n
            row.append((best["name"], len(best["prs"]), hit) if best else None)
        out.append(row)
    return out


def to_markdown(result: dict, recs: list[dict]) -> str:
    """The list for a person: every feature with its definition, representative PRs and the
    proposal features it matches; then the proposals themselves."""
    by_pr = {r.get("pr"): r for r in recs}
    lines = [f"# {result['range']} 特性清单", "",
             f"从 {result['cards']} 张卡片提出：独立找 {len(result['proposals'])} 次（每次换一种打乱顺序），再一次调用合并。"
             "没归入任何特性的是零散改动。" if result['cards'] else "", "",
             f"## 最终清单（{len(result['features'])} 个特性）", ""]
    if result.get("error"):
        lines += [f"**合并没有通过校验，下面只有各份提议。** {result['error']}", ""]
    for i, (f, row) in enumerate(zip(result["features"], match_proposals(result["features"], result["proposals"])), 1):
        lines += [f"### {i}. {f['name']}", "", f["definition"], ""]
        for pr in f["pr"]:
            lines.append(f"- #{pr} {by_pr[pr]['title']}" if pr in by_pr else f"- #{pr}")
        found = "；".join(f"第{j}份「{name}」（{size} 个 PR，含代表 {hit}/{len(f['pr'])}）"
                          for j, m in enumerate(row, 1) if m for (name, size, hit) in [m])
        lines += ["", f"各份提案里最接近的：{found or '没有对得上的'}", ""]
    for i, prop in enumerate(result["proposals"], 1):
        st = result["proposal_stats"][i - 1]
        lines += [f"## 第 {i} 份原始提议：{st['features']} 个特性，归入特性 {st['in_features']} 个，未归类 "
                  f"{result['cards'] - st['in_features']} 个", ""]
        for f in sorted(prop["features"], key=lambda f: -len(f["prs"])):
            lines.append(f"- **{f['name']}**（{len(f['prs'])}）：{f['definition']}")
        lines.append("")
    return "\n".join(lines) + "\n"
