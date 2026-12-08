"""Stage 4 of the feature pipeline: review the classified features.

Everything here is checked against one test -- is this one thing, and is this PR a step
of it:

* every feature, with its members: members that are not steps of it go back to
  "unassigned"; a feature that turns out to hold two things is split into its parts.
  Members whose votes disagreed are marked, so they are looked at first.
* the unassigned PRs, judged ``MISS_VOTES`` more times against the list: a PR moves into
  a feature only when ``MISS_MOVE`` of the votes name the same one.

Nothing the model says is taken as it is: a removal must name a member, a split must
divide the feature into non-empty named parts, a move must name an existing feature and
win its votes.  Every change is kept in a log, because this stage edits the result the
later stages read.
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from . import cards
from .config import MODEL_PRO, ProjectConfig
from .llm import chat_json

BIG = 6                      # a feature with at least this many PRs gets a call of its own
BATCH_PRS = 30               # members shown in one call
BATCH_FEATURES = 6           # small features per call
MISS_VOTES = 3
MISS_MOVE = 2                # votes needed to pull an unassigned PR into a feature
MISS_BATCH = 40              # unassigned PRs judged in one call
SEEDS = (1, 2, 3)
MAX_TOKENS = 16000
_COMPACT = "注意：你上一次的回答因为超过长度上限被截断了。请重新输出完整的 JSON，并严格精简：只保留必要项。只输出 JSON。"

_SYSTEM = "你是 Triton 的维护者，在复核一份按特性整理的 PR 归类结果。只根据给出的材料判断，只输出 JSON。"


def _one(value, limit: int) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def _keys(value) -> list[int]:
    """PR numbers out of a model list (``11367``, ``"#11367"``); anything else is dropped."""
    out = []
    for x in value if isinstance(value, list) else []:
        try:
            out.append(int(str(x).strip().lstrip("#")))
        except ValueError:
            continue
    return out


# --------------------------------------------------------------------------- state

def _state(catalog: list[dict], assignment: dict, recs: list[dict]) -> dict:
    """Features with their member units, the unassigned units and each unit's vote record.
    A unit is named by its first PR (the oldest)."""
    units = assignment["units"]
    key_of = [u[0] for u in units]
    by_key = {u[0]: u for u in units}
    by_pr = {r["pr"]: r for r in recs}
    date = {p: by_pr[p].get("date", "") for u in units for p in u if p in by_pr}

    def order(k: int):
        return (min(date.get(p, "") for p in by_key[k]), k)

    members: dict[int, list[int]] = defaultdict(list)
    agreement, unassigned = {}, []
    for uid_s, a in assignment["final"].items():
        key = key_of[int(uid_s) - 1]
        agreement[key] = a.get("agreement", "")
        if a["feature"] is None:
            unassigned.append(key)
        else:
            members[a["feature"]].append(key)
    feats = [{"name": f["name"], "definition": f["definition"], "units": sorted(members.get(i, []), key=order)}
             for i, f in enumerate(catalog, 1)]
    return {"feats": feats, "unassigned": sorted(set(unassigned), key=order), "agreement": agreement,
            "by_key": by_key, "by_pr": by_pr, "order": order}


# --------------------------------------------------------------------------- per-feature review

def _member_lines(key: int, st: dict, table: dict[str, str]) -> list[str]:
    unit = st["by_key"][key]
    mark = "（投票不一致，请重点核对）" if st["agreement"].get(key) in ("2/3", "裁定") else ""
    if len(unit) == 1:
        first, *rest = cards.card_text(st["by_pr"][unit[0]], table).split("\n")
        return [f"- {key} " + first.split(" ", 1)[1] + mark] + ["    " + x for x in rest]
    head = f"- {key}（与 {'、'.join(str(p) for p in unit[1:])} 一起判）{mark}"
    lines = [head]
    for p in unit:
        first, *rest = cards.card_text(st["by_pr"][p], table).split("\n")
        lines += ["    " + first] + ["        " + x for x in rest]
    return lines


def review_prompt(label: str, batch: list[tuple[int, dict]], st: dict, table: dict[str, str]) -> str:
    parts = []
    for i, f in batch:
        n = sum(len(st["by_key"][k]) for k in f["units"])
        parts += [f"=== 特性 {i}：{f['name']}（{n} 个 PR）", "定义：" + f["definition"], "成员："]
        parts += [line for k in f["units"] for line in _member_lines(k, st, table)]
        parts.append("")
    return (
        f"下面是 Triton 版本区间 {label} 的特性清单里的 {len(batch)} 个特性，以及各自归到它名下的成员。请逐个复核。\n\n"
        "一个特性是一件说得清的具体的事：一句话说得清做成了什么；成员是做这件事的几步；"
        "对“昇腾需要为它做适配吗”只有一个答案。\n\n"
        "对每个特性回答：\n"
        "1. remove：哪些成员不是在做这件事——无关的修复、另一件事、琐碎改动。写成成员的编号。"
        "只移走确实不属于它的，拿不准的留着。成员后面标了“投票不一致”的，请重点核对。\n"
        "2. split：只有当这个特性是把两件互不相干的事凑在一起时（比如一个调度选项和一项线程安全改造），才把它拆开："
        "每一件写 name、definition 和 prs（这一件的成员编号）。一个子系统在这个版本里的一段持续工作"
        "（比如 ConSan、Proton、triton_kernels、Gluon、Blackwell 的 TMEM / tcgen05 路径）是一条，成员多、子话题多也不拆；"
        "引入之后又全部回退的工作仍然算一条，不用拆。\n"
        "3. verdict：是“一件事”就写“一件事”；不是的话，用一句话说明问题。\n\n"
        + "\n".join(parts) + "\n"
        '只输出 JSON：{"reviews": [{"feature": 编号, "remove": [成员编号], "split": [{"name": "…", "definition": "…", '
        '"prs": [成员编号]}], "verdict": "一句话"}]}'
    )


def parse_reviews(data, batch_ids: set[int]) -> dict[int, dict]:
    data = data if isinstance(data, dict) else {}
    out: dict[int, dict] = {}
    for item in data.get("reviews") or []:
        if not isinstance(item, dict):
            continue
        try:
            i = int(item.get("feature"))
        except (TypeError, ValueError):
            continue
        if i in batch_ids and i not in out:
            out[i] = {"remove": _keys(item.get("remove")),
                      "split": item.get("split") if isinstance(item.get("split"), list) else [],
                      "verdict": _one(item.get("verdict"), 200)}
    return out


LAST_RAW: list[str] = []      # raw answers of the most recent calls (written to _debug by the CLI)


def review_batch(cfg: ProjectConfig, label: str, batch: list[tuple[int, dict]], st: dict) -> dict[int, dict]:
    """Review one batch of features; a feature left out of the answer is asked for once more."""
    table = cards.layers_for(cfg.name)

    def ask(part):
        data, res = chat_json([{"role": "system", "content": _SYSTEM},
                               {"role": "user", "content": review_prompt(label, part, st, table)}],
                              model=MODEL_PRO, max_tokens=MAX_TOKENS, compact=_COMPACT)
        LAST_RAW.append(res.content)
        return parse_reviews(data, {i for i, _ in part})

    got = ask(batch)
    todo = [b for b in batch if b[0] not in got]
    if todo:
        got.update(ask(todo))
    return got


def _valid_split(children: list, units: list[int]) -> list[dict] | None:
    """The split as ``[{"name", "definition", "units"}]``, or ``None`` when it is not a
    real split: at least two parts, each named, defined and holding members of the feature."""
    if len(children) < 2:
        return None
    out, used = [], set()
    for c in children:
        if not isinstance(c, dict):
            return None
        name, definition = _one(c.get("name"), 60), _one(c.get("definition"), 400)
        part = [k for k in _keys(c.get("prs")) if k in units and k not in used]
        if len(name) < 2 or len(definition) < 10 or not part:
            return None
        used.update(part)
        out.append({"name": name, "definition": definition, "units": part})
    return out


def plan_review_batches(feats: list[dict], st: dict) -> list[list[tuple[int, dict]]]:
    """Big features one per call, small ones grouped up to ``BATCH_PRS`` members or
    ``BATCH_FEATURES`` features per call."""
    def size(f):
        return sum(len(st["by_key"][k]) for k in f["units"])

    batches, cur, prs = [], [], 0
    for i, f in enumerate(feats, 1):
        if size(f) >= BIG:
            if cur:
                batches.append(cur)
            cur, prs = [], 0
            batches.append([(i, f)])
            continue
        if cur and (prs + size(f) > BATCH_PRS or len(cur) >= BATCH_FEATURES):
            batches.append(cur)
            cur, prs = [], 0
        cur.append((i, f))
        prs += size(f)
    if cur:
        batches.append(cur)
    return batches


# --------------------------------------------------------------------------- the misses

def miss_prompt(label: str, catalog: list[dict], pool: list[int], st: dict, table: dict[str, str]) -> str:
    lines = [f"[{key}] " + " ; ".join(f"#{p} {st['by_pr'][p]['card']['summary']}" for p in st["by_key"][key])
             for key in pool]
    defs = "\n".join(f"{i}. {f['name']}：{f['definition']}" for i, f in enumerate(catalog, 1))
    return (
        f"下面是 Triton 版本区间 {label} 的特性清单（{len(catalog)} 个），以及目前不属于任何特性的 {len(pool)} 组 PR"
        "（每个 PR 已经判过几次，多数判为不属于任何特性）。请再看一遍：其中有哪些其实是某个特性的一步，被漏掉了。\n\n"
        "只有当这个 PR 明确是在做某个特性所说的那件事时才挑出来；修一个无关的小问题、独立的小改动，仍然不属于任何特性。\n\n"
        f"特性清单：\n{defs}\n\n"
        "不属于任何特性的 PR：\n" + "\n".join(lines) + "\n\n"
        '只输出 JSON：{"moves": [{"id": 编号, "feature": 特性编号}]}；一个都没有就输出 {"moves": []}'
    )


def parse_moves(data, pool: set[int], n: int) -> dict[int, int]:
    data = data if isinstance(data, dict) else {}
    out: dict[int, int] = {}
    for item in data.get("moves") or []:
        if not isinstance(item, dict):
            continue
        try:
            key, feat = int(item.get("id")), int(item.get("feature"))
        except (TypeError, ValueError):
            continue
        if key in pool and 1 <= feat <= n and key not in out:
            out[key] = feat
    return out


def find_misses(cfg: ProjectConfig, label: str, catalog: list[dict], pool: list[int], st: dict,
                votes: int = MISS_VOTES, workers: int = 3) -> dict[int, list[int]]:
    """``votes`` more judgments of the unassigned PRs, each on a differently ordered list:
    ``{key: [feature named by each vote, ...]}``."""
    table = cards.layers_for(cfg.name)

    def one(seed: int) -> dict[int, int]:
        order = list(pool)
        random.Random(seed).shuffle(order)
        out: dict[int, int] = {}
        for i in range(0, len(order), MISS_BATCH):
            part = order[i:i + MISS_BATCH]
            data, res = chat_json([{"role": "system", "content": _SYSTEM},
                                   {"role": "user", "content": miss_prompt(label, catalog, part, st, table)}],
                                  model=MODEL_PRO, max_tokens=MAX_TOKENS, compact=_COMPACT)
            LAST_RAW.append(res.content)
            out.update(parse_moves(data, set(part), len(catalog)))
        return out

    seeds = SEEDS[:votes]
    if workers > 1 and votes > 1:
        with ThreadPoolExecutor(max_workers=min(workers, votes)) as ex:
            results = list(ex.map(one, seeds))
    else:
        results = [one(s) for s in seeds]
    tally: dict[int, list[int]] = defaultdict(list)
    for res in results:
        for key, feat in res.items():
            tally[key].append(feat)
    return dict(tally)


# --------------------------------------------------------------------------- the stage

def apply_reviews(st: dict, reviews: dict[int, dict]) -> tuple[list[dict], list[int], dict]:
    """The features as they stand after the reviews (split parts replace their feature in
    place), the unassigned units afterwards, and the log."""
    order = st["order"]
    feats, unassigned = [], list(st["unassigned"])
    log = {"removed": [], "split": [], "dropped": [], "verdicts": {}, "invalid_split": []}
    for i, f in enumerate(st["feats"], 1):
        units = list(f["units"])
        rv = reviews.get(i)
        if rv is not None:
            log["verdicts"][f["name"]] = rv["verdict"]
            for k in [k for k in rv["remove"] if k in units]:
                units.remove(k)
                unassigned.append(k)
                log["removed"].append({"pr": k, "feature": i, "name": f["name"]})
            parts = _valid_split(rv["split"], units)
            if rv["split"] and parts is None:
                log["invalid_split"].append(f["name"])
            if parts:
                log["split"].append({"feature": i, "name": f["name"], "into": [p["name"] for p in parts]})
                placed = {k for p in parts for k in p["units"]}
                feats.extend({"name": p["name"], "definition": p["definition"], "units": sorted(p["units"], key=order)}
                             for p in parts)
                unassigned.extend(k for k in units if k not in placed)      # the split left them out
                continue
        if units:
            feats.append({"name": f["name"], "definition": f["definition"], "units": units})
        else:
            log["dropped"].append({"feature": i, "name": f["name"]})
    return feats, sorted(set(unassigned), key=order), log


def run_review(cfg: ProjectConfig, label: str, catalog: list[dict], assignment: dict, recs: list[dict],
               workers: int = 3, miss_votes: int = MISS_VOTES) -> dict:
    """Review every feature and the unassigned PRs.  Returns the feature list as it stands
    afterwards, each unit's final feature, the log of changes and the statistics; writes
    nothing."""
    st = _state(catalog, assignment, recs)
    batches = plan_review_batches(st["feats"], st)
    print(f"  [review] {len(catalog)} features in {len(batches)} calls", flush=True)
    if workers > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(batches))) as ex:
            results = list(ex.map(lambda b: review_batch(cfg, label, b, st), batches))
    else:
        results = [review_batch(cfg, label, b, st) for b in batches]
    reviews: dict[int, dict] = {}
    for r in results:
        reviews.update(r)
    feats, unassigned, log = apply_reviews(st, reviews)
    print(f"  [review] removed {len(log['removed'])}, split {len(log['split'])}, dropped {len(log['dropped'])}; "
          f"{len(unassigned)} units unassigned", flush=True)

    # the misses: the unassigned PRs against the list as it stands now
    tally = find_misses(cfg, label, feats, unassigned, st, votes=miss_votes, workers=workers) if unassigned else {}
    log["moved_in"] = []
    for key in sorted(unassigned, key=st["order"]):
        votes = tally.get(key) or []
        top, n = (Counter(votes).most_common(1)[0] if votes else (None, 0))
        if top is not None and n >= MISS_MOVE:
            feats[top - 1]["units"].append(key)
            unassigned.remove(key)
            log["moved_in"].append({"pr": key, "feature": top, "name": feats[top - 1]["name"], "votes": f"{n}/{miss_votes}"})
    print(f"  [review] moved in {len(log['moved_in'])}", flush=True)
    for f in feats:
        f["units"].sort(key=st["order"])
    return build_result(label, assignment, recs, feats, unassigned, log, st)


def build_result(label: str, assignment: dict, recs: list[dict], feats: list[dict], unassigned: list[int],
                 log: dict, st: dict) -> dict:
    """The reviewed feature list (each with up to five representative PRs), every unit's
    final feature and how it got there, the log and the statistics."""
    units = assignment["units"]
    where: dict[int, tuple[int | None, str]] = {}
    for key in unassigned:
        where[key] = (None, "复核移出" if key not in st["unassigned"] else "不归属")
    for i, f in enumerate(feats, 1):
        for key in f["units"]:
            moved = any(m["pr"] == key for m in log.get("moved_in", []))
            where[key] = (i, "复核补入" if moved else st["agreement"].get(key, ""))
    features = []
    for f in feats:
        prs = [p for key in f["units"] for p in st["by_key"][key]]
        prs = sorted(prs, key=lambda p: (st["by_pr"].get(p, {}).get("date", ""), p))
        features.append({"name": f["name"], "definition": f["definition"], "pr": prs[:5]})
    sizes = {i: sum(len(st["by_key"][k]) for k in f["units"]) for i, f in enumerate(feats, 1)}
    final = {uid: {"feature": where[u[0]][0], "status": where[u[0]][1]} for uid, u in enumerate(units, 1)}
    for f in feats:                                                  # the list order is the numbering from here on
        f.setdefault("pr", [])
    return {"range": label, "features": features, "units": units, "final": final,
            "sizes": {i: sizes[i] for i in sizes}, "log": log,
            "stats": {"features": len(feats), "prs": sum(map(len, units)),
                      "assigned_prs": sum(sizes.values()), "unassigned_prs": sum(len(st["by_key"][k]) for k in unassigned),
                      "removed": len(log["removed"]), "split": len(log["split"]), "dropped": len(log["dropped"]),
                      "moved_in": len(log.get("moved_in", []))}}


# --------------------------------------------------------------------------- reading it

_OK_VERDICT = {"一件事", "一句话", "是", "是一件事", "一件事一件事", "没问题", "是一件件事"}   # wording varies; "一句话" means the same


def _is_one_thing(verdict: str) -> bool:
    return re.sub(r"[\s。．.!！,，]", "", str(verdict or "")) in _OK_VERDICT


def _at(d: dict, k):
    """``d[k]`` whether the key is the number or its string (a result read back from JSON)."""
    return d[k] if k in d else d[str(k)]


def to_markdown(result: dict, recs: list[dict]) -> str:
    by_pr = {r["pr"]: r for r in recs}
    table = cards.LAYERS
    lines = [f"# {result['range']} 复核结果", ""]
    s, log = result["stats"], result["log"]
    lines += [f"{s['prs']} 个 PR：属于某个特性的 {s['assigned_prs']} 个，不属于任何特性的 {s['unassigned_prs']} 个；"
              f"特性 {s['features']} 个。复核改动：移出成员 {s['removed']} 个，拆分特性 {s['split']} 个，"
              f"整条去掉 {s['dropped']} 个，补入成员 {s['moved_in']} 个。", "", "## 改动", ""]
    for m in log["split"]:
        lines.append(f"- 拆分：{m['name']} → {'；'.join(m['into'])}")
    for m in log["dropped"]:
        lines.append(f"- 去掉（成员全部被移走）：{m['name']}")
    for m in log["removed"]:
        lines.append(f"- 移出：#{m['pr']} {by_pr.get(m['pr'], {}).get('title', '')[:80]}（原属 {m['name']}）")
    for m in log.get("moved_in", []):
        lines.append(f"- 补入：#{m['pr']} {by_pr.get(m['pr'], {}).get('title', '')[:80]} → {m['name']}（{m['votes']}）")
    if log["invalid_split"]:
        lines.append(f"- 拆分无效、保留原样：{', '.join(log['invalid_split'])}")
    lines += ["", "## 不是“一件事”的评语", ""]
    bad = {k: v for k, v in log["verdicts"].items() if not _is_one_thing(v)}
    lines += [f"- {k}：{v}" for k, v in bad.items()] or ["- 都被判为“一件事”"]
    where = {}
    for uid, f in result["final"].items():
        where.setdefault(f["feature"], []).append(int(uid))        # int: the keys are strings once read back from JSON
    lines += ["", f"## 特性（{s['features']} 个）", ""]
    for i, f in enumerate(result["features"], 1):
        lines += [f"### {i}. {f['name']}（{_at(result['sizes'], i)} 个 PR）", "", f["definition"], ""]
        for uid in sorted(where.get(i, []), key=lambda u: min(by_pr.get(p, {}).get("date", "") for p in result["units"][u - 1])):
            unit = result["units"][uid - 1]
            title = by_pr.get(unit[0], {}).get("title", "")
            more = f"（与 {'、'.join('#' + str(p) for p in unit[1:])} 一起）" if len(unit) > 1 else ""
            lines.append(f"- {' '.join('#' + str(p) for p in unit)}{more} {title[:90]}（{_at(result['final'], uid)['status']}）")
    lines += ["", f"## 不属于任何特性（{s['unassigned_prs']} 个）", ""]
    for uid in sorted(where.get(None, []), key=lambda u: min(by_pr.get(p, {}).get("date", "") for p in result["units"][u - 1])):
        unit = result["units"][uid - 1]
        lines.append(f"- {' '.join('#' + str(p) for p in unit)} {by_pr.get(unit[0], {}).get('title', '')[:90]}"
                     f"（{cards.layer_names(by_pr.get(unit[0], {}), table)}；{_at(result['final'], uid)['status']}）")
    return "\n".join(lines) + "\n"
