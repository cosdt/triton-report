"""Stage 3 of the feature pipeline: every pull request of a range goes to one feature of
the stored feature list -- or to none.

The list (stage 2) is read as it is; this stage only classifies, which is what makes the
result repeatable where free grouping was not.  A PR belongs to a feature when it is a
step of doing that thing, not because it lives in the same area; the unrelated small
fixes go unassigned on purpose.  Every unit is judged ``VOTES`` times, in three
differently composed batches, and the majority wins; a unit without a majority is judged
once more against its own candidates only.

A unit is one PR, or the few PRs that must travel together: a revert / reland and its
original, PRs that reference each other and share a title tag, PRs closing the same issue.
A linked group larger than ``MAX_UNIT`` is not forced together (an eight-PR stack can
straddle two features); its members are classified on their own.
"""
from __future__ import annotations

import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import cards, catalog as catalog_mod
from .config import MODEL_PRO, ProjectConfig
from .llm import chat_json
from .store import read_json

VOTES = 3
SEEDS = (1, 2, 3)
BATCH = 30                  # units per call
MAX_UNIT = 4                # a linked group larger than this is not forced together
MAX_TOKENS = 16000
_COMPACT = ("注意：你上一次的回答因为超过长度上限被截断了。请重新输出完整的 JSON，并严格精简：reason 不超过 10 个字。"
            "只输出 JSON。")

_SYSTEM = "你是 Triton 的维护者，在把每个 PR 归到版本的特性清单里。只根据给出的材料判断，只输出 JSON。"
_NONE = {"", "none", "null", "other", "n/a", "其他", "不属于任何特性", "无", "不归属"}
_REVERT = re.compile(r"^\s*(re-?vert|re-?land|reapply|re-?apply)\b", re.I)


# --------------------------------------------------------------------------- units

def load_catalog(path) -> list[dict]:
    feats = (read_json(Path(path), {}) or {}).get("features")
    if not feats:
        raise SystemExit(f"{path}: no features in the file")
    return feats


def _mentions(rec: dict) -> list[int]:
    out = []
    for n in (rec.get("pr_meta") or {}).get("linked_issues") or []:
        try:
            out.append(int(n))
        except (TypeError, ValueError):
            continue
    return out


def linked_pairs(recs: list[dict]) -> list[tuple[int, int]]:
    """PRs that must be classified together, as ``(pr, pr)``."""
    by_pr = {r.get("pr"): r for r in recs}
    out: list[tuple[int, int]] = []
    for r in recs:
        tags = set(catalog_mod.title_tags(r))
        mentioned = [n for n in _mentions(r) if n in by_pr and n != r.get("pr")]
        if mentioned and _REVERT.match(r.get("title") or ""):
            out.append((r["pr"], mentioned[0]))                      # a revert / reland follows its original
        for n in mentioned:
            if tags & set(catalog_mod.title_tags(by_pr[n])):
                out.append((r["pr"], n))                             # a reference inside the same area
    closing: dict[int, list[int]] = {}
    for r in recs:
        for n in (r.get("pr_meta") or {}).get("closing_issues") or []:
            closing.setdefault(n, []).append(r["pr"])
    for prs in closing.values():
        out += [(prs[0], p) for p in prs[1:]]
    return sorted(set(tuple(sorted(p)) for p in out))


def link_units(recs: list[dict]) -> list[list[dict]]:
    """The records grouped into units, oldest first.  Single PRs that link to nothing are
    units of one."""
    by_pr = {r.get("pr"): r for r in recs}
    parent = {r.get("pr"): r.get("pr") for r in recs}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in linked_pairs(recs):
        parent[find(a)] = find(b)
    groups: dict[int, list[dict]] = {}
    for r in recs:
        groups.setdefault(find(r["pr"]), []).append(r)
    units = [sorted(g, key=lambda r: (r.get("committed_at", ""), r["sha"])) for g in groups.values()]
    out: list[list[dict]] = []
    for g in units:
        if len(g) <= MAX_UNIT:
            out.append(g)
        else:
            out.extend([r] for r in g)              # too large to force: classified one by one
    return sorted(out, key=lambda u: (u[0].get("committed_at", ""), u[0]["sha"]))


# --------------------------------------------------------------------------- one call

def _one(value, limit: int) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def unit_lines(uid: int, unit: list[dict], table: dict[str, str]) -> list[str]:
    if len(unit) == 1:
        first, *rest = cards.card_text(unit[0], table).split("\n")
        return [f"[{uid}] " + first] + ["    " + x for x in rest]
    head = f"[{uid}] 这 {len(unit)} 个 PR 是同一件事（回滚与原 PR，或互相引用），一起判断："
    return [head] + ["    " + line for r in unit for line in cards.card_text(r, table).split("\n")]


def catalog_block(catalog: list[dict]) -> str:
    return "\n".join(f"{i}. {f['name']}：{f['definition']}" for i, f in enumerate(catalog, 1))


def assignment_prompt(label: str, catalog: list[dict], batch: list[tuple[int, list[dict]]],
                      table: dict[str, str]) -> str:
    body = "\n".join(line for uid, unit in batch for line in unit_lines(uid, unit, table))
    return (
        f"下面是 Triton 版本区间 {label} 的特性清单，共 {len(catalog)} 个特性。再下面是一组 PR。"
        "请判断每个 PR 属于哪个特性；不属于任何特性的，feature 填 null。\n\n"
        "怎么判断：这个 PR 是不是在做某个特性所说的那件事，也就是它是不是这件事的一步。"
        "不要因为区域相同、改了同一个文件就归进去；修一个与之无关的小问题、独立的小改动，不属于任何特性。\n\n"
        f"特性清单：\n{catalog_block(catalog)}\n\n"
        f"待归类的 PR（方括号里是编号，输出时照抄）：\n{body}\n\n"
        '只输出 JSON：{"assignments": [{"id": 12, "feature": 3, "reason": "一句话"}, '
        '{"id": 13, "feature": null, "reason": "一句话"}]}\n'
        "每个编号都要有输出；feature 填特性清单里的编号；reason 不超过 20 个字。"
    )


def parse_assignments(data, ids: set[int], catalog: list[dict]) -> dict[int, dict]:
    """One model answer -> ``{unit id: {"feature": int | None, "reason": str}}``.  A feature
    given by name is accepted; an unknown number is dropped (the unit is asked again)."""
    data = data if isinstance(data, dict) else {}
    by_name = {f["name"]: i for i, f in enumerate(catalog, 1)}
    out: dict[int, dict] = {}
    for item in data.get("assignments") or []:
        if not isinstance(item, dict):
            continue
        try:
            uid = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        if uid not in ids or uid in out:
            continue
        raw = item.get("feature")
        if raw is None or isinstance(raw, bool) or (isinstance(raw, str) and raw.strip().lower() in _NONE):
            feat = None
        elif isinstance(raw, str) and raw.strip().isdigit():
            feat = int(raw)
        elif isinstance(raw, str):                                       # a name -- it has to be one of the list
            feat = by_name.get(raw.strip(), -1)
        elif isinstance(raw, float):
            feat = int(raw)
        else:
            feat = raw
        if feat is not None and not (isinstance(feat, int) and 1 <= feat <= len(catalog)):
            continue                                                     # unknown feature: the unit is asked again
        out[uid] = {"feature": feat, "reason": _one(item.get("reason"), 60)}
    return out


LAST_RAW: list[str] = []


def classify_batch(cfg: ProjectConfig, label: str, catalog: list[dict], batch: list[tuple[int, list[dict]]],
                   prompt_fn=None) -> dict[int, dict]:
    """Classify one batch; units the model left out are asked for once more."""
    table = cards.layers_for(cfg.name)
    prompt_fn = prompt_fn or assignment_prompt
    got: dict[int, dict] = {}
    for _ in range(2):
        todo = [(uid, unit) for uid, unit in batch if uid not in got]
        if not todo:
            break
        data, res = chat_json([{"role": "system", "content": _SYSTEM},
                               {"role": "user", "content": prompt_fn(label, catalog, todo, table)}],
                              model=MODEL_PRO, max_tokens=MAX_TOKENS, compact=_COMPACT)
        LAST_RAW.append(res.content)
        got.update(parse_assignments(data, {uid for uid, _ in todo}, catalog))
    return got


# --------------------------------------------------------------------------- ties

def tie_prompt(label: str, catalog: list[dict], batch: list[tuple[int, list[dict]]], table: dict[str, str],
               candidates: dict[int, list]) -> str:
    parts = []
    for uid, unit in batch:
        parts += unit_lines(uid, unit, table)
        opts = "、".join(str(c) if c is not None else "null（不属于任何特性）" for c in candidates[uid])
        parts.append(f"    候选：{opts}")
    defs = "\n".join(f"{i}. {catalog[i - 1]['name']}：{catalog[i - 1]['definition']}"
                     for i in sorted({c for cs in candidates.values() for c in cs if c is not None}))
    return (
        f"下面的 PR 归到 Triton 版本区间 {label} 的特性里时，几次判断不一致。请对照特性定义再判断一次，"
        "从每个 PR 给出的候选里选一个。\n\n"
        f"相关的特性：\n{defs}\n\n"
        + "\n".join(parts) + "\n\n"
        '只输出 JSON：{"assignments": [{"id": 12, "feature": 3, "reason": "一句话"}]}'
    )


def resolve_ties(cfg: ProjectConfig, label: str, catalog: list[dict], units: list[list[dict]],
                 candidates: dict[int, list]) -> dict[int, dict]:
    """A last judgment for the units without a majority, each against its own candidates."""
    table = cards.layers_for(cfg.name)
    out: dict[int, dict] = {}
    todo = list(candidates)
    for i in range(0, len(todo), BATCH):
        batch = [(uid, units[uid - 1]) for uid in todo[i:i + BATCH]]
        cands = {uid: candidates[uid] for uid, _ in batch}
        data, res = chat_json([{"role": "system", "content": _SYSTEM},
                               {"role": "user", "content": tie_prompt(label, catalog, batch, table, cands)}],
                              model=MODEL_PRO, max_tokens=MAX_TOKENS, compact=_COMPACT)
        LAST_RAW.append(res.content)
        got = parse_assignments(data, {uid for uid, _ in batch}, catalog)
        for uid, answer in got.items():
            if answer["feature"] in cands[uid]:                 # only a offered candidate is accepted
                out[uid] = answer
    return out


# --------------------------------------------------------------------------- the stage

def _majority(vals: list):
    """The answer held by at least two of the votes, or ``None, False``."""
    if not vals:
        return None, False
    top, n = Counter(vals).most_common(1)[0]
    return top, n >= 2


def run_assignment(cfg: ProjectConfig, label: str, catalog: list[dict], votes: int = VOTES,
                   workers: int = VOTES) -> dict:
    """Classify every unit of the range against ``catalog``.  Returns the units, each unit's
    votes and final feature, and statistics; writes nothing."""
    recs = catalog_mod.range_cards(cfg, label)
    units = link_units(recs)
    ids = list(range(1, len(units) + 1))
    jobs = []
    for v in range(votes):
        order = list(zip(ids, units))
        random.Random(SEEDS[v % len(SEEDS)]).shuffle(order)
        jobs += [(v, order[i:i + BATCH]) for i in range(0, len(order), BATCH)]
    print(f"  [assign] {len(recs)} PRs in {len(units)} units; {votes} votes, {len(jobs)} calls", flush=True)

    def one(job):
        v, batch = job
        return v, classify_batch(cfg, label, catalog, batch)

    if workers > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            results = list(ex.map(one, jobs))
    else:
        results = [one(j) for j in jobs]
    by_vote: dict[int, list] = {uid: [] for uid in ids}
    reasons: dict[int, list[str]] = {uid: [] for uid in ids}
    for v, got in results:
        for uid, a in got.items():
            by_vote[uid].append((v, a["feature"]))
            reasons[uid].append(a["reason"])
    final: dict[int, dict] = {}
    candidates: dict[int, list] = {}
    for uid in ids:
        vals = [f for _, f in sorted(by_vote[uid])]
        if not vals:                       # never answered in any vote: not forced anywhere
            final[uid] = {"feature": None, "votes": [], "agreement": "无票"}
            continue
        top, ok = _majority(vals)
        if ok:
            final[uid] = {"feature": top, "votes": vals, "agreement": f"{Counter(vals)[top]}/{len(vals)}"}
        else:
            candidates[uid] = list(dict.fromkeys(vals))
    print(f"  [assign] {len(final)} units with a majority, {len(candidates)} to be judged again", flush=True)
    if candidates:
        for uid, a in resolve_ties(cfg, label, catalog, units, candidates).items():
            final[uid] = {"feature": a["feature"], "votes": [f for _, f in sorted(by_vote[uid])],
                          "agreement": "裁定", "reason": a["reason"]}
    result = {"range": label, "features": catalog, "units": [[r["pr"] for r in u] for u in units],
              "votes": {uid: [f for _, f in sorted(by_vote[uid])] for uid in ids},
              "reasons": {uid: reasons[uid] for uid in ids},
              "final": {uid: final[uid] for uid in sorted(final)},
              "unresolved": [uid for uid in ids if uid not in final]}
    result["stats"] = assignment_stats(result)
    return result


def assignment_stats(result: dict) -> dict:
    units, final = result["units"], result["final"]
    per_feature = Counter()
    for uid, f in final.items():
        if f["feature"] is not None:
            per_feature[f["feature"]] += len(units[uid - 1])
    agreement = Counter(f["agreement"] for f in final.values())
    return {"units": len(units), "prs": sum(map(len, units)),
            "assigned_prs": sum(per_feature.values()),
            "unassigned_prs": sum(len(units[uid - 1]) for uid in final if final[uid]["feature"] is None),
            "unresolved_units": len(result["unresolved"]),
            "agreement": dict(sorted(agreement.items())),
            "feature_prs": {i: per_feature.get(i, 0) for i in range(1, len(result["features"]) + 1)}}


# --------------------------------------------------------------------------- reading it

def to_markdown(result: dict, recs: list[dict]) -> str:
    by_pr = {r.get("pr"): r for r in recs}
    table = cards.LAYERS
    units, final = result["units"], result["final"]
    st = result["stats"]
    lines = [f"# {result['range']} 逐卡归类结果", "",
             f"{st['prs']} 个 PR、{st['units']} 个归类单位；归入特性的 {st['assigned_prs']} 个，不属于任何特性的 "
             f"{st['unassigned_prs']} 个；没判出来的 {st['unresolved_units']} 个。投票一致情况：{st['agreement']}。", ""]
    for i, f in enumerate(result["features"], 1):
        members = [(min(by_pr[p].get("date", "") for p in units[uid - 1] if p in by_pr), uid) for uid, a in final.items()
                   if a["feature"] == i]
        lines += [f"## {i}. {f['name']}（{st['feature_prs'].get(i, 0)} 个 PR）", "", f["definition"], ""]
        for _, uid in sorted(members):
            for p in units[uid - 1]:
                r = by_pr.get(p)
                mark = final[uid]["agreement"]
                lines.append(f"- {' '.join('#' + str(x) for x in units[uid - 1]) if len(units[uid - 1]) > 1 else '#' + str(p)}"
                             f" {(r or {}).get('title', '')}（{mark}）")
        lines.append("")
    lines += [f"## 不属于任何特性（{st['unassigned_prs']} 个）", ""]
    none = sorted((min(by_pr[p].get("date", "") for p in units[uid - 1] if p in by_pr), uid) for uid, a in final.items()
                  if a["feature"] is None)
    for _, uid in none:
        for p in units[uid - 1]:
            r = by_pr.get(p) or {}
            lines.append(f"- #{p} {r.get('title', '')}（{cards.layer_names(r, table)}；{final[uid]['agreement']}）")
    if result["unresolved"]:
        lines += ["", "## 没判出来的", ""] + [f"- 单位 {uid}：{units[uid - 1]}" for uid in result["unresolved"]]
    return "\n".join(lines) + "\n"
