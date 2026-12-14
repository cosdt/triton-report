"""Combine already-materialised ranges into one composite range by union, then one
cross-boundary merge pass for duplicate work lines.

Running ``catalog`` from scratch over a multi-release window makes the list much coarser than
the single-version ranges inside it (a 2x card list gets squeezed into roughly the same number
of entries, swallowing small features into large subsystem buckets).  Building a composite
range from its component ranges avoids that:

1. Take the disjoint union of the source ranges' features (kept and reverted alike) and their
   unassigned product-code PRs, checked against the composite range's commit set.
2. Ask the model ``VOTES`` independent times (each with every source range's features in a
   different order) which features across different source ranges are continuations of the
   same specific work line.
3. Verify every candidate group (majority pairs plus 1-vote borderline pairs and script-found
   cross-boundary revert/reland or same-name links) with the members' full PR cards, keeping
   only true cross-boundary continuations and naming/defining each merged work line.
4. Emit a ``review.json``-shaped result that ``materialize`` consumes directly, carrying each
   feature's ``sources`` and ``from_ranges`` so untouched single-range features keep their
   exact identity (and can carry over their verified analysis on the same Ascend context).
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from . import assignment as asg, cards, catalog, reverts
from .config import MODEL_PRO, ProjectConfig
from .llm import chat_json
from .store import read_commit_records, read_json

VOTES = 3
SEEDS = (1, 2, 3)
MAX_TOKENS_PROPOSE = 32000
MAX_TOKENS_VERIFY = 16000
VERIFY_BIG_PRS = 25          # a candidate group with at least this many PRs gets its own call
VERIFY_BIG_FEATS = 4         # or at least this many source features
VERIFY_BATCH_GROUPS = 5
VERIFY_BATCH_PRS = 45
MAX_CARD_LINES = 30          # per source feature in the verify prompt (first 15 + last 15 if larger)

_COMPACT = ("注意：你上一次的回答因为超过长度上限被截断了。请重新输出完整的 JSON，并严格精简："
            "reason 不超过 30 个字，definition 不超过 100 个字。只输出 JSON。")
_SYSTEM = ("你是 Triton 编译器的维护者，正在把相邻版本区间的特性清单合并为一个跨版本区间，只合并跨边界的同一条持续工作线。"
           "只根据给出的材料判断，只输出 JSON。")
_REAPPLY_TITLE = re.compile(r'^\s*(?:Re-?apply|Reland|\[RELAND\])\s+"(.*)"', re.I)
_PR_MENTION = re.compile(r"#(\d+)")

LAST_RAW: list[str] = []      # raw model answers of the most recent run (written to _debug by the CLI)


def _one(value, limit: int) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


MAX_DEFINITION = 600      # a merged definition names what was done across the ranges and what it leaves out


def _definition(value) -> str:
    """A merged definition as written, cut after its last full sentence when it runs long
    (a hard cut left ``…无关修`` on the dashboard on 2026-12-14)."""
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) <= MAX_DEFINITION:
        return text
    head = text[:MAX_DEFINITION]
    ends = [head.rfind(x) for x in ("。", "！", "？")]
    cut = max(ends)
    return head[:cut + 1] if cut >= MAX_DEFINITION // 2 else head.rstrip("，,、；;： ")


def _side_prefix(index: int) -> str:
    """Short code per source range: A, B, C, ..., Z, AA, ..."""
    out = ""
    n = index
    while True:
        out = chr(ord("A") + (n % 26)) + out
        n = n // 26 - 1
        if n < 0:
            return out


# --------------------------------------------------------------------------- loading & validation

def load_sources(cfg: ProjectConfig, label: str, from_ranges: list[str]) -> dict:
    """Load the materialised source ranges and verify they form a clean disjoint partition
    matching ``label`` (when ``label`` already has an index on disk)."""
    if len(from_ranges) < 2:
        raise SystemExit("union needs at least two --from ranges")
    if len(set(from_ranges)) != len(from_ranges):
        raise SystemExit(f"duplicate range in --from: {from_ranges}")
    if label in from_ranges:
        raise SystemExit(f"target range {label!r} cannot also be in --from")

    recs = read_commit_records(cfg.commits_dir)
    ranges_dir = cfg.features_dir / "ranges"
    items: list[dict] = []
    unassigned_prs: list[dict] = []
    seen_shas: dict[str, str] = {}
    seen_prs: dict[int, str] = {}
    all_shas: list[str] = []
    range_stats: list[dict] = []

    for side, src in enumerate(from_ranges):
        rdir = ranges_dir / src
        index = read_json(rdir / "index.json")
        if not index:
            raise SystemExit(f"{src}: not materialised (no index.json in {rdir})")
        shas = list(index.get("commit_shas") or [])
        if not shas:
            raise SystemExit(f"{src}: index.json has no commit_shas (old format?)")
        for s in shas:
            if s in seen_shas:
                raise SystemExit(f"source ranges overlap on commit {s[:12]} ({seen_shas[s]} and {src})")
            if s not in recs:
                raise SystemExit(f"{src}: commit record {s[:12]} missing from {cfg.commits_dir}")
            seen_shas[s] = src
        all_shas.extend(shas)

        prefix = _side_prefix(side)
        entries = list(index.get("features") or []) + list(index.get("reverted") or [])
        assigned_count = 0
        for num, entry in enumerate(entries, 1):
            rec = read_json(rdir / f"{entry['id']}.json")
            if not rec:
                raise SystemExit(f"{src}: feature file {entry['id']}.json missing")
            commits = []
            for c in rec.get("commits") or []:
                sha = c["sha"]
                if sha not in seen_shas or seen_shas[sha] != src:
                    raise SystemExit(f"{src}/{entry['id']}: commit {sha[:12]} not in {src}'s commit_shas")
                pr = c.get("pr") if c.get("pr") is not None else recs[sha].get("pr")
                if pr is None:
                    raise SystemExit(f"{src}/{entry['id']}: commit {sha[:12]} has no PR number")
                if pr in seen_prs:
                    raise SystemExit(f"duplicate PR #{pr} across sources ({seen_prs[pr]} and {src}/{entry['id']})")
                seen_prs[pr] = f"{src}/{entry['id']}"
                commits.append({"sha": sha, "pr": pr, "votes": c.get("votes", ""), "date": c.get("date") or recs[sha].get("date", "")})
            if not commits:
                continue
            assigned_count += len(commits)
            items.append({
                "key": f"{prefix}{num:02d}",
                "side": side,
                "range": src,
                "id": rec["id"],
                "name": rec["name"],
                "definition": rec.get("definition") or "",
                "reverted": rec.get("reverted") is True,
                "layers": list(rec.get("layers") or []),
                "commits": commits,
            })

        other_prod = 0
        for p in (index.get("other_bucket") or {}).get("prs") or []:
            if not p.get("product"):
                continue
            sha = p["sha"]
            pr = p.get("pr") if p.get("pr") is not None else recs[sha].get("pr")
            if pr is None:
                raise SystemExit(f"{src}: unassigned product commit {sha[:12]} has no PR number")
            if pr in seen_prs:
                raise SystemExit(f"duplicate PR #{pr} across sources ({seen_prs[pr]} and {src}/other)")
            seen_prs[pr] = f"{src}/other"
            unassigned_prs.append({"sha": sha, "pr": pr, "range": src, "date": p.get("date") or recs[sha].get("date", "")})
            other_prod += 1

        range_stats.append({
            "range": src, "prefix": prefix,
            "features": len(index.get("features") or []),
            "reverted": len(index.get("reverted") or []),
            "assigned_prs": assigned_count, "unassigned_prs": other_prod, "commits": len(shas),
        })

    # Verify target range commit set when already on disk, and verify card coverage
    target_index = read_json(ranges_dir / label / "index.json") or {}
    target_shas = list(target_index.get("commit_shas") or [])
    if target_shas and set(target_shas) != set(all_shas):
        extra = len(set(target_shas) - set(all_shas))
        missing = len(set(all_shas) - set(target_shas))
        raise SystemExit(f"{label}: existing commit_shas ({len(target_shas)}) do not match union of {from_ranges} "
                         f"({len(all_shas)}; only in target={extra}, only in sources={missing})")

    card_shas = {s for s in all_shas if cards.valid_card(recs[s].get("card"))}
    covered_shas = {c["sha"] for it in items for c in it["commits"]} | {p["sha"] for p in unassigned_prs}
    if card_shas != covered_shas:
        raise SystemExit(f"card coverage mismatch: {len(card_shas)} card holders in union vs "
                         f"{len(covered_shas)} in source features + other_bucket")

    ordered_shas = [r["sha"] for r in sorted((recs[s] for s in all_shas), key=lambda r: (r.get("committed_at", ""), r["sha"]))]
    return {"range": label, "from_ranges": list(from_ranges), "commit_shas": ordered_shas,
            "items": items, "unassigned": unassigned_prs, "range_stats": range_stats, "recs": recs}


# --------------------------------------------------------------------------- deterministic cross-boundary hints

def cross_hints(items: list[dict], recs: dict[str, dict]) -> tuple[list[dict], set[tuple[str, str]]]:
    """Hard cross-boundary links found deterministically in commit metadata:
    revert/reland/reapply links, explicit PR cross-references (``assignment.linked_pairs``),
    and identical feature names.  Returns ``(hints, forced_pairs)`` where ``forced_pairs`` are
    always sent to the card-level verification step."""
    by_key = {it["key"]: it for it in items}
    owner_of_pr: dict[int, str] = {}
    all_feat_recs: list[dict] = []
    by_stem: dict[str, set[int]] = defaultdict(set)
    for it in items:
        for c in it["commits"]:
            owner_of_pr[c["pr"]] = it["key"]
            r = recs[c["sha"]]
            all_feat_recs.append(r)
            by_stem[reverts.stem(str(r.get("title") or ""))].add(c["pr"])

    hints: list[dict] = []
    forced: set[tuple[str, str]] = set()
    seen_hint: set[tuple[str, str, str]] = set()

    def add(kind: str, k1: str, k2: str, detail: str, force: bool = False) -> None:
        a, b = sorted((k1, k2))
        if by_key[a]["side"] == by_key[b]["side"]:
            return
        if (kind, a, b) in seen_hint:
            return
        seen_hint.add((kind, a, b))
        hints.append({"kind": kind, "pair": [a, b], "detail": detail})
        if force:
            forced.add((a, b))

    # 1. Revert / reland events (also catches same-title re-land in a later range after a revert)
    date_of_pr = {c["pr"]: (recs[c["sha"]].get("date") or "") for it in items for c in it["commits"]}
    for ev in reverts.events(all_feat_recs):
        k1 = owner_of_pr.get(ev["pr"])
        if not k1:
            continue
        ev_date = ev.get("date") or ""
        for t in sorted(ev["targets"]):
            k2 = owner_of_pr.get(t)
            if not k2 or k1 == k2:
                continue
            if ev["kind"] == "revert" and date_of_pr.get(t, "") > ev_date:
                add("reland", k1, k2, f"跨区间回退后重新落地（#{ev['pr']} 回退的标题在 #{t} 重新合入）", force=True)
            else:
                add("revert", k1, k2, f"跨区间 {ev['kind']} 关联（#{ev['pr']} ↔ #{t}）", force=True)

    # 2. Reapply "<title>" (#orig) (#new) in commit titles
    for r in all_feat_recs:
        title = str(r.get("title") or "")
        m = _REAPPLY_TITLE.match(title)
        if not m:
            continue
        pr = r.get("pr")
        k1 = owner_of_pr.get(pr)
        if not k1:
            continue
        targets = set(by_stem.get(reverts.stem(m.group(1)), set()))
        targets |= {int(n) for n in _PR_MENTION.findall(title)}
        targets.discard(pr)
        for t in sorted(targets):
            k2 = owner_of_pr.get(t)
            if k2 and k1 != k2:
                add("reapply", k1, k2, f"跨区间重新落地（#{pr} 重新应用 #{t}）", force=True)

    # 3. Explicit PR cross-references inside the same area / closing same issue
    card_recs = [r for r in all_feat_recs if cards.valid_card(r.get("card"))]
    for p1, p2 in asg.linked_pairs(card_recs):
        k1, k2 = owner_of_pr.get(p1), owner_of_pr.get(p2)
        if k1 and k2 and k1 != k2:
            add("ref", k1, k2, f"PR 相互引用（#{p1} ↔ #{p2}）", force=False)

    # 4. Identical names across ranges
    by_name: dict[str, list[str]] = defaultdict(list)
    for it in items:
        by_name[it["name"].strip()].append(it["key"])
    for name, keys in by_name.items():
        if len(keys) >= 2:
            for i, k1 in enumerate(keys):
                for k2 in keys[i + 1:]:
                    add("same_name", k1, k2, f"同名特性「{name}」", force=True)

    return hints, forced


# --------------------------------------------------------------------------- Step 1: propose merges (3 votes)

def _feature_line(it: dict) -> str:
    layer = it["layers"][0] if it["layers"] else "其他"
    rev = "[已回退] " if it["reverted"] else ""
    return f"- {it['key']}（{len(it['commits'])} PR，{layer}）{rev}{it['name']}：{it['definition']}"


def propose_prompt(label: str, from_ranges: list[str], items: list[dict], hints: list[dict], seed: int) -> str:
    rng = random.Random(seed)
    by_side: dict[int, list[dict]] = defaultdict(list)
    for it in items:
        by_side[it["side"]].append(it)
    sections = []
    for side, src in enumerate(from_ranges):
        group = list(by_side[side])
        rng.shuffle(group)
        prefix = _side_prefix(side)
        sections.append(f"## 源区间 {prefix}：{src}（{len(group)} 个特性）\n" + "\n".join(_feature_line(it) for it in group))

    hint_block = ""
    if hints:
        by_key = {it["key"]: it for it in items}
        hlines = [f"- {h['pair'][0]}（{by_key[h['pair'][0]]['name']}）↔ {h['pair'][1]}（{by_key[h['pair'][1]]['name']}）：{h['detail']}"
                  for h in hints]
        hint_block = "\n## 脚本发现的跨区间硬关联（供参考，仍需判断是否为同一条工作线）\n" + "\n".join(hlines) + "\n"

    return (
        f"下面是组成 Triton 跨版本区间 {label} 的 {len(from_ranges)} 个相邻单版本区间的全部特性清单"
        f"（共 {len(items)} 个特性）。\n"
        "请找出其中**跨版本区间属于同一条持续工作线**的特性组，其余特性各自保持独立、不要出现在输出里。\n\n"
        "合并原则：\n"
        "1. **只做跨区间合并**：每个合并组必须包含来自至少两个不同源区间的特性（例如同时包含 A 和 B，或 B 和 C 的编号；"
        f"一条线贯穿全部 {len(from_ranges)} 个区间就把它们并成一组）。绝不要把同一个源区间里原本分开的特性单独合并。\n"
        "2. **什么算同一条跨区间工作线（应该合并）**：\n"
        "   - 同一个子系统在多个版本里的持续演进（例如两个区间里各有一条 Proton、各有一条 triton_kernels、"
        "各有一条 ConSan、各有一条 AMD TDM）；\n"
        "   - 同一项具体能力、编译 pass、分析或基础设施，在前一个区间开始（或尝试后被回退），"
        "在后一个区间继续推进、补完或重新落地（例如 TMA im2col、AxisInfo 分析、RemoveLayoutConversions、"
        "Membar 分析、树外插件机制、内置 LLVM 升级、前区间标了 [已回退] 而后区间重新落地的特性）；\n"
        "   - 合并后必须依然满足“一件事”的标准：一句话说清做成了什么，对“昇腾要不要适配”只有一个答案。\n"
        "3. **什么不是同一条工作线（不要合并）**：\n"
        "   - 只是同属一个大后端、大层或大目录（如都是 AMD 后端、NVIDIA 后端、Gluon、前端语言、IR 定义），"
        "但做的是不同的具体事——比如 Gluon 里几个各自独立的小能力、AMD 里几个独立 pass，各自保持独立，绝不凑大桶；\n"
        "   - 一个区间里细分成多条的独立特性，不要因为另一区间有一条相关特性就把无关的几条全都拉进同一组；\n"
        "   - 只是轻微沾边或拿不准的，保持独立，宁缺毋滥。\n"
        "4. 每个特性编号最多只能出现在一个合并组里。\n\n"
        + "\n\n".join(sections) + "\n" + hint_block + "\n"
        '只输出 JSON：{"merges": [{"members": ["A03", "B04"], "reason": "一句话说明为什么是同一条工作线"}]}；'
        '如果没有任何需要合并的，输出 {"merges": []}'
    )


def parse_merges(data, valid_keys: set[str], side_of: dict[str, int]) -> list[dict]:
    """Keep only well-formed cross-boundary merge groups, each key used at most once."""
    data = data if isinstance(data, dict) else {}
    out: list[dict] = []
    used: set[str] = set()
    for item in data.get("merges") or []:
        if not isinstance(item, dict):
            continue
        raw = item.get("members") if isinstance(item.get("members"), list) else []
        members: list[str] = []
        for k in raw:
            key = str(k or "").strip().upper()
            if key in valid_keys and key not in used and key not in members:
                members.append(key)
        if len(members) < 2 or len({side_of[k] for k in members}) < 2:
            continue
        used.update(members)
        out.append({"members": sorted(members, key=lambda k: (side_of[k], k)),
                    "reason": _one(item.get("reason"), 200)})
    return out


def propose_merges(label: str, from_ranges: list[str], items: list[dict], hints: list[dict],
                   votes: int = VOTES, workers: int = 3) -> list[list[dict]]:
    """Run ``votes`` independent passes over the full union of features."""
    valid_keys = {it["key"] for it in items}
    side_of = {it["key"]: it["side"] for it in items}

    def one(seed: int) -> list[dict]:
        data, res = chat_json([{"role": "system", "content": _SYSTEM},
                               {"role": "user", "content": propose_prompt(label, from_ranges, items, hints, seed)}],
                              model=MODEL_PRO, max_tokens=MAX_TOKENS_PROPOSE, compact=_COMPACT)
        LAST_RAW.append(res.content)
        return parse_merges(data, valid_keys, side_of)

    seeds = SEEDS[:votes]
    if workers > 1 and votes > 1:
        with ThreadPoolExecutor(max_workers=min(workers, votes)) as ex:
            return list(ex.map(one, seeds))
    return [one(s) for s in seeds]


# --------------------------------------------------------------------------- candidate groups

def tally_pairs(votes_list: list[list[dict]]) -> dict[tuple[str, str], int]:
    """How many votes placed each unordered pair of features in the same merge group."""
    counts: Counter[tuple[str, str]] = Counter()
    for groups in votes_list:
        seen_in_vote: set[tuple[str, str]] = set()
        for g in groups:
            ms = g["members"]
            for i, a in enumerate(ms):
                for b in ms[i + 1:]:
                    seen_in_vote.add(tuple(sorted((a, b))))
        for pair in seen_in_vote:
            counts[pair] += 1
    return dict(counts)


def build_candidates(pair_votes: dict[tuple[str, str], int], forced_pairs: set[tuple[str, str]],
                     side_of: dict[str, int], majority: int = 2) -> list[dict]:
    """Disjoint candidate groups for card-level verification.

    * First form connected components from majority pairs (votes >= ``majority``) and
      script-forced cross-boundary pairs (revert/reland/reapply or identical name).
    * Attach any 1-vote neighbour outside every core group to the core group it connects to
      most strongly, without bridging two separate core groups on a single 1-vote edge.
    * Remaining 1-vote pairs form their own small borderline candidate groups.
    """
    nodes = {k for p in pair_votes for k in p} | {k for p in forced_pairs for k in p}
    if not nodes:
        return []

    def components(edges: list[tuple[str, str]]) -> list[list[str]]:
        parent: dict[str, str] = {}

        def find(x: str) -> str:
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b in edges:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        groups: dict[str, list[str]] = defaultdict(list)
        for x in parent:
            groups[find(x)].append(x)
        return [sorted(g, key=lambda k: (side_of[k], k)) for g in groups.values()]

    strong_edges = [tuple(sorted(p)) for p, c in pair_votes.items() if c >= majority]
    strong_edges += [tuple(sorted(p)) for p in forced_pairs if tuple(sorted(p)) not in strong_edges]
    core_groups = [set(g) for g in components(strong_edges)]
    in_core: dict[str, int] = {k: idx for idx, g in enumerate(core_groups) for k in g}

    weak_edges = [tuple(sorted(p)) for p, c in pair_votes.items() if 0 < c < majority and tuple(sorted(p)) not in forced_pairs]
    # Attach lone weak neighbours to one core group (never bridge two distinct core groups)
    attached: dict[str, int] = {}
    free_weak: list[tuple[str, str]] = []
    links_to_core: dict[str, Counter[int]] = defaultdict(Counter)
    for a, b in weak_edges:
        ca, cb = in_core.get(a), in_core.get(b)
        if ca is not None and cb is not None:
            continue
        if ca is not None:
            links_to_core[b][ca] += pair_votes.get((a, b), 1)
        elif cb is not None:
            links_to_core[a][cb] += pair_votes.get((a, b), 1)
        else:
            free_weak.append((a, b))
    for k, counts in sorted(links_to_core.items()):
        best_idx = sorted(counts.items(), key=lambda x: (-x[1], x[0]))[0][0]
        core_groups[best_idx].add(k)
        attached[k] = best_idx

    # Any weak edge touching an attached node is dropped from free_weak so nodes stay disjoint
    free_weak = [(a, b) for a, b in free_weak if a not in attached and b not in attached]
    raw_groups = [sorted(g, key=lambda k: (side_of[k], k)) for g in core_groups] + components(free_weak)

    out = []
    for members in sorted(raw_groups, key=lambda g: (side_of[g[0]], g[0])):
        if len(members) < 2 or len({side_of[k] for k in members}) < 2:
            continue
        edges = []
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                pair = tuple(sorted((a, b)))
                v = pair_votes.get(pair, 0)
                if v or pair in forced_pairs:
                    edges.append({"pair": list(pair), "votes": v, "forced": pair in forced_pairs})
        out.append({"members": members, "edges": edges})
    for idx, c in enumerate(out, 1):
        c["id"] = idx
    return out


# --------------------------------------------------------------------------- Step 2: verify & name with PR cards

def _feature_card_block(it: dict, recs: dict[str, dict]) -> str:
    commits = sorted(it["commits"], key=lambda c: (c.get("date", ""), c["pr"]))
    if len(commits) > MAX_CARD_LINES:
        half = MAX_CARD_LINES // 2
        shown = commits[:half] + [None] + commits[-half:]
    else:
        shown = commits
    lines = []
    for c in shown:
        if c is None:
            lines.append(f"  …（中间省略 {len(commits) - MAX_CARD_LINES} 个 PR）…")
            continue
        r = recs[c["sha"]]
        summary = (r.get("card") or {}).get("summary") or ""
        lines.append(f"  - #{c['pr']}（{c.get('date', '')}）{r.get('title', '')}")
        if summary:
            lines.append(f"    {summary}")
    layer = "、".join(it["layers"][:2]) if it["layers"] else "其他"
    rev = "，原区间已回退" if it["reverted"] else ""
    return (f"### {it['key']}（来自 {it['range']}，{len(commits)} 个 PR，层：{layer}{rev}）{it['name']}\n"
            f"定义：{it['definition']}\n" + "\n".join(lines))


def verify_prompt(label: str, batch: list[dict], by_key: dict[str, dict], recs: dict[str, dict],
                  hints: list[dict], total_votes: int) -> str:
    blocks = []
    for cand in batch:
        mset = set(cand["members"])
        edge_desc = "；".join(
            f"{e['pair'][0]}↔{e['pair'][1]}（{e['votes']}/{total_votes} 票"
            f"{'，脚本硬关联' if e['forced'] else ''}）"
            for e in cand["edges"]
        )
        chints = [h["detail"] for h in hints if h["pair"][0] in mset and h["pair"][1] in mset]
        parts = [f"=== 候选组 {cand['id']}（{'、'.join(cand['members'])}）",
                 f"初筛投票：{edge_desc}"]
        if chints:
            parts.append("跨区间硬关联：" + "；".join(chints))
        parts.extend(_feature_card_block(by_key[k], recs) for k in cand["members"])
        blocks.append("\n".join(parts))

    return (
        f"下面是 Triton 跨版本区间 {label} 初筛出的 {len(batch)} 个跨区间合并候选组，每条特性都附带了实际成员 PR 的标题与卡片概要。\n"
        "请逐组核对实际 PR 内容，决定其中哪些特性真正属于同一条跨版本持续工作线，并为确认合并的每一组起一个合并后的名称与定义。\n\n"
        "判断标准：\n"
        "1. 只有真正属于**同一条持续工作线**且跨越至少两个不同源区间的特性才合并：\n"
        "   - 同一个子系统的跨版本持续演进（如 Proton、triton_kernels、ConSan、AMD TDM）；\n"
        "   - 同一项具体能力、编译 pass、分析或基础设施的跨版本延续（含前一个区间尝试后被回退、在下一个区间重新落地并继续推进的情况）；\n"
        "   - 合并后必须依然是“一件事”：一句话说清做成了什么，对“昇腾要不要适配”只有一个答案。\n"
        "2. 只是同属一个大后端/大层、实际 PR 做的是不同具体事的，**拒绝合并**（该候选组的 groups 输出空列表 []）；"
        "特别留意只有 1 票的边，如果 PR 内容明显是两件事就不要并进来。\n"
        "3. 如果候选组里有 3 条以上特性、但只有其中 2 条真正是一条线，groups 里只写那 2 条的编号，其余的不用写（它们会自动保持独立）；"
        "如果恰好包含两条互不相干的跨区间工作线，可以在 groups 里分别列出，但同一个编号不能出现两次。\n"
        "4. 确认合并的每一组要给出新的 name（不超过 40 字，概括合并后的整条工作线；若前区间曾回退但后区间重新落地并保留，名称不要带「回退」）"
        "和 definition（1~3 句话，说清跨两个区间做成了什么、包含什么、不包含什么）。\n\n"
        + "\n\n".join(blocks) + "\n\n"
        '只输出 JSON：{"decisions": [{"candidate": 候选组编号, "groups": [{"members": ["A03", "B04"], '
        '"name": "合并后的特性名称", "definition": "合并后的定义", "reason": "一句话说明为何是同一条工作线"}], '
        '"note": "一句话说明判断依据或拒绝/排除原因"}]}'
    )


def parse_decisions(data, batch: list[dict], side_of: dict[str, int]) -> tuple[dict[int, dict], list[str]]:
    data = data if isinstance(data, dict) else {}
    by_cid = {c["id"]: c for c in batch}
    out: dict[int, dict] = {}
    invalid: list[str] = []
    for item in data.get("decisions") or []:
        if not isinstance(item, dict):
            continue
        try:
            cid = int(item.get("candidate"))
        except (TypeError, ValueError):
            continue
        cand = by_cid.get(cid)
        if not cand or cid in out:
            continue
        allowed = set(cand["members"])
        used: set[str] = set()
        groups: list[dict] = []
        for g in item.get("groups") or []:
            if not isinstance(g, dict):
                continue
            members = []
            for k in g.get("members") if isinstance(g.get("members"), list) else []:
                key = str(k or "").strip().upper()
                if key in allowed and key not in used and key not in members:
                    members.append(key)
            name = _one(g.get("name"), 60)
            definition = _definition(g.get("definition"))
            reason = _one(g.get("reason"), 200)
            if len(members) < 2 or len({side_of[k] for k in members}) < 2:
                invalid.append(f"candidate {cid}: group {members} does not span two ranges")
                continue
            if len(name) < 2 or len(definition) < 15:
                invalid.append(f"candidate {cid}: group {members} name/definition too short ({name!r})")
                continue
            used.update(members)
            groups.append({"members": sorted(members, key=lambda k: (side_of[k], k)),
                           "name": name, "definition": definition, "reason": reason})
        out[cid] = {"groups": groups, "note": _one(item.get("note"), 200)}
    return out, invalid


def plan_verify_batches(candidates: list[dict], by_key: dict[str, dict]) -> list[list[dict]]:
    def prs_of(cand: dict) -> int:
        return sum(len(by_key[k]["commits"]) for k in cand["members"])

    batches, cur, prs = [], [], 0
    for c in candidates:
        n = prs_of(c)
        if n >= VERIFY_BIG_PRS or len(c["members"]) >= VERIFY_BIG_FEATS:
            if cur:
                batches.append(cur)
                cur, prs = [], 0
            batches.append([c])
            continue
        if cur and (prs + n > VERIFY_BATCH_PRS or len(cur) >= VERIFY_BATCH_GROUPS):
            batches.append(cur)
            cur, prs = [], 0
        cur.append(c)
        prs += n
    if cur:
        batches.append(cur)
    return batches


def verify_candidates(label: str, candidates: list[dict], by_key: dict[str, dict], recs: dict[str, dict],
                      hints: list[dict], total_votes: int, workers: int = 3) -> tuple[dict[int, dict], list[str]]:
    if not candidates:
        return {}, []
    side_of = {k: it["side"] for k, it in by_key.items()}
    batches = plan_verify_batches(candidates, by_key)
    print(f"  [union] verifying {len(candidates)} candidate groups in {len(batches)} calls", flush=True)

    def run_batch(batch: list[dict]) -> tuple[dict[int, dict], list[str]]:
        def ask(part: list[dict]):
            data, res = chat_json([{"role": "system", "content": _SYSTEM},
                                   {"role": "user", "content": verify_prompt(label, part, by_key, recs, hints, total_votes)}],
                                  model=MODEL_PRO, max_tokens=MAX_TOKENS_VERIFY, compact=_COMPACT)
            LAST_RAW.append(res.content)
            return parse_decisions(data, part, side_of)

        got, bad = ask(batch)
        todo = [c for c in batch if c["id"] not in got]
        if todo:
            more, bad2 = ask(todo)
            got.update(more)
            bad.extend(bad2)
        return got, bad

    if workers > 1 and len(batches) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(batches))) as ex:
            results = list(ex.map(run_batch, batches))
    else:
        results = [run_batch(b) for b in batches]

    decisions: dict[int, dict] = {}
    invalid: list[str] = []
    for got, bad in results:
        decisions.update(got)
        invalid.extend(bad)
    return decisions, invalid


# --------------------------------------------------------------------------- assembling the review-shaped result

def build_result(loaded: dict, votes_list: list[list[dict]], pair_votes: dict[tuple[str, str], int],
                 hints: list[dict], candidates: list[dict], decisions: dict[int, dict],
                 invalid: list[str]) -> dict:
    """Assemble the final union + confirmed cross-boundary merges in the exact shape
    ``materialize.materialize`` consumes (``review.json``)."""
    items = loaded["items"]
    by_key = {it["key"]: it for it in items}
    merged_keys: set[str] = set()
    assembled: list[dict] = []
    merged_log: list[dict] = []
    rejected_log: list[dict] = []

    def _detail(keys: list[str]) -> list[dict]:
        return [{"key": k, "range": by_key[k]["range"], "id": by_key[k]["id"],
                 "name": by_key[k]["name"], "pr_count": len(by_key[k]["commits"])} for k in keys]

    for cand in candidates:
        dec = decisions.get(cand["id"]) or {"groups": [], "note": "未返回结果，保持独立"}
        if not dec["groups"]:
            rejected_log.append({"candidate": cand["id"], "members": cand["members"],
                                 "details": _detail(cand["members"]),
                                 "edges": cand["edges"], "note": dec["note"]})
            continue
        placed_in_cand: set[str] = set()
        for g in dec["groups"]:
            if any(k in merged_keys for k in g["members"]):
                continue
            members = [by_key[k] for k in g["members"]]
            commits = [c for it in members for c in it["commits"]]
            sources = [{"range": it["range"], "id": it["id"], "name": it["name"],
                        "pr_count": len(it["commits"]), "reverted": it["reverted"]} for it in members]
            merged_keys.update(g["members"])
            placed_in_cand.update(g["members"])
            assembled.append({"name": g["name"], "definition": g["definition"], "commits": commits, "sources": sources})
            merged_log.append({"candidate": cand["id"], "name": g["name"], "definition": g["definition"],
                               "members": g["members"], "sources": sources, "pr_count": len(commits),
                               "edges": [e for e in cand["edges"] if e["pair"][0] in g["members"] and e["pair"][1] in g["members"]],
                               "reason": g["reason"], "note": dec["note"]})
        leftover = [k for k in cand["members"] if k not in placed_in_cand]
        if leftover:
            rejected_log.append({"candidate": cand["id"], "members": leftover,
                                 "details": _detail(leftover),
                                 "edges": [e for e in cand["edges"] if e["pair"][0] in leftover or e["pair"][1] in leftover],
                                 "note": f"部分合并后保持独立：{dec['note']}"})

    # Untouched single-range features
    unmerged_names = Counter(it["name"] for it in items if it["key"] not in merged_keys)
    used_names = {f["name"] for f in assembled}
    for it in items:
        if it["key"] in merged_keys:
            continue
        name = it["name"]
        if unmerged_names[name] > 1 or name in used_names:
            name = f"{name}（{it['range']}）"
        used_names.add(name)
        assembled.append({
            "name": name, "definition": it["definition"], "commits": list(it["commits"]),
            "sources": [{"range": it["range"], "id": it["id"], "name": it["name"],
                         "pr_count": len(it["commits"]), "reverted": it["reverted"]}],
        })

    # Deterministic order: largest first, then earliest date, then name
    def feat_sort(f: dict):
        dates = [c.get("date", "") for c in f["commits"] if c.get("date")]
        return (-len(f["commits"]), min(dates) if dates else "", f["name"])

    assembled.sort(key=feat_sort)

    # Units (1 PR per unit so each commit preserves its exact original vote status)
    features_out: list[dict] = []
    sizes: dict[int, int] = {}
    units: list[list[int]] = []
    final: dict[int, dict] = {}
    uid = 0
    for idx, f in enumerate(assembled, 1):
        commits = sorted(f["commits"], key=lambda c: (c.get("date", ""), c["pr"]))
        features_out.append({"name": f["name"], "definition": f["definition"],
                             "pr": [c["pr"] for c in commits[:5]], "sources": f["sources"]})
        sizes[idx] = len(commits)
        for c in commits:
            uid += 1
            units.append([c["pr"]])
            final[uid] = {"feature": idx, "status": c.get("votes", "")}

    for p in sorted(loaded["unassigned"], key=lambda x: (x.get("date", ""), x["pr"])):
        uid += 1
        units.append([p["pr"]])
        final[uid] = {"feature": None, "status": "不归属"}

    assigned_prs = sum(sizes.values())
    unassigned_prs = len(loaded["unassigned"])
    return {
        "range": loaded["range"],
        "from_ranges": loaded["from_ranges"],
        "commit_shas": loaded["commit_shas"],
        "features": features_out,
        "units": units,
        "final": final,
        "sizes": sizes,
        "log": {
            "from_ranges": loaded["range_stats"],
            "hints": hints,
            "votes": votes_list,
            "pair_votes": {f"{a}+{b}": c for (a, b), c in sorted(pair_votes.items())},
            "candidates": candidates,
            "merged": merged_log,
            "rejected": rejected_log,
            "invalid": invalid,
        },
        "stats": {
            "from_ranges": loaded["from_ranges"],
            "source_features": len(items),
            "features": len(features_out),
            "merged_groups": len(merged_log),
            "merged_source_features": len(merged_keys),
            "unmerged_features": len(items) - len(merged_keys),
            "candidate_groups": len(candidates),
            "rejected_candidates": len(rejected_log),
            "prs": assigned_prs + unassigned_prs,
            "assigned_prs": assigned_prs,
            "unassigned_prs": unassigned_prs,
        },
    }


def run_union(cfg: ProjectConfig, label: str, from_ranges: list[str],
              votes: int = VOTES, workers: int = 3) -> dict:
    """Full union + cross-boundary merge pass for one composite range.  Writes nothing."""
    LAST_RAW.clear()
    loaded = load_sources(cfg, label, from_ranges)
    items, recs = loaded["items"], loaded["recs"]
    by_key = {it["key"]: it for it in items}
    side_of = {it["key"]: it["side"] for it in items}
    hints, forced = cross_hints(items, recs)
    print(f"  [union] {label} from {' + '.join(from_ranges)}: {len(items)} source features, "
          f"{len(loaded['unassigned'])} unassigned product PRs, {len(hints)} hard hints ({len(forced)} forced)", flush=True)

    votes_list = propose_merges(label, from_ranges, items, hints, votes=votes, workers=workers)
    pair_votes = tally_pairs(votes_list)
    majority = (votes // 2) + 1 if votes > 1 else 1
    candidates = build_candidates(pair_votes, forced, side_of, majority=majority)
    print(f"  [union] {votes} votes proposed {[len(v) for v in votes_list]} groups -> "
          f"{len(pair_votes)} distinct pairs, {len(candidates)} candidate groups", flush=True)

    decisions, invalid = verify_candidates(label, candidates, by_key, recs, hints, total_votes=votes, workers=workers)
    result = build_result(loaded, votes_list, pair_votes, hints, candidates, decisions, invalid)
    s = result["stats"]
    print(f"  [union] done: {s['source_features']} -> {s['features']} features "
          f"({s['merged_groups']} merged from {s['merged_source_features']} source features, "
          f"{s['rejected_candidates']} rejected)", flush=True)
    return result


# --------------------------------------------------------------------------- markdown report

def to_markdown(result: dict, recs: list[dict] | None = None) -> str:
    s = result["stats"]
    log = result["log"]
    lines = [f"# {result['range']} 跨区间并集合并结果", ""]
    src_desc = " + ".join(
        f"{r['range']}（{r['features']} 保留 + {r['reverted']} 回退 = {r['features'] + r['reverted']} 特性，{r['assigned_prs']} PR）"
        for r in log["from_ranges"]
    )
    lines += [
        f"源区间：{src_desc}。",
        f"合并结果：{s['source_features']} 条源特性 → **{s['features']}** 条特性"
        f"（{s['merged_groups']} 组跨边界合并，共合入 {s['merged_source_features']} 条源特性；"
        f"{s['unmerged_features']} 条保持原样；未归类产品 PR {s['unassigned_prs']} 个，总产品 PR {s['prs']} 个）。",
        "",
    ]
    lines += [f"## 确认合并的跨边界工作线（{len(log['merged'])} 组）", ""]
    if not log["merged"]:
        lines.append("- 无")
    for i, m in enumerate(log["merged"], 1):
        srcs = " + ".join(f"{x['range']}「{x['name']}」({x['pr_count']} PR{'，原已回退' if x.get('reverted') else ''})"
                          for x in m["sources"])
        votes_s = "；".join(f"{e['pair'][0]}↔{e['pair'][1]} {e['votes']}票{'(硬关联)' if e['forced'] else ''}" for e in m["edges"])
        lines += [
            f"### {i}. {m['name']}（{m['pr_count']} 个 PR）",
            f"- 合并自：{srcs}",
            f"- 投票：{votes_s or '-'}",
            f"- 理由：{m['reason']}",
            f"- 新定义：{m['definition']}",
            "",
        ]
    lines += [f"## 核对后未合并的候选（{len(log['rejected'])} 项）", ""]
    if not log["rejected"]:
        lines.append("- 无")
    for r in log["rejected"]:
        votes_s = "；".join(f"{e['pair'][0]}↔{e['pair'][1]} {e['votes']}票" for e in r["edges"])
        who = " / ".join(f"{d['key']}「{d['name']}」({d['pr_count']} PR)" for d in r.get("details") or []) or "、".join(r["members"])
        lines.append(f"- 候选 {r['candidate']}（{who}；{votes_s}）：{r['note']}")
    if log.get("invalid"):
        lines += ["", "## 校验拦截的无效输出", ""]
        lines.extend(f"- {x}" for x in log["invalid"])
    lines += ["", f"## 全部特性清单（{s['features']} 个）", ""]
    sizes = result["sizes"]
    for i, f in enumerate(result["features"], 1):
        sz = sizes[i] if i in sizes else sizes[str(i)]
        tag = f"合并自 {len(f['sources'])} 区间" if len(f["sources"]) > 1 else f["sources"][0]["range"]
        lines.append(f"{i}. **{f['name']}**（{sz} PR，{tag}）— {f['definition']}")
    return "\n".join(lines) + "\n"
