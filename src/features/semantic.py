"""Semantic clustering: the LLM turns candidate clusters into named features.

Flow (docs/design/02b §4, as implemented):

1. render candidate clusters -> LLM groups them into theme-level features
   (whole clusters, plus explicit commit moves) -> coverage is validated
2. optional cross-segment merge when the input had to be split
3. self-check pass: merge duplicates, split over-broad features, rename.
   Merges are gated (candidate duplicate pairs / shared specific directories /
   similar names, never "same area" alone, never above the hard size cap)
4. deterministic clean-up: same-name merge, focused de-duplication, revert/reland
   commits follow the commit they act on, "related" members with no structural
   link to the feature's core go to other
5. oversized or catch-all features are split into sub-themes by a dedicated call
6. materialise: stable IDs, feature records, assignment ledger, index
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import clustering
from .config import MODEL_PRO, ProjectConfig
from .llm import LLMError, chat_json
from .store import read_json, write_json
from .titles import area_key

KINDS = ["new_feature", "improvement", "perf", "refactor", "breaking_change",
         "hardware_specific", "infra_docs_tests"]
SEGMENT_CHARS = 160_000
MAX_FEATURE_COMMITS = 80


@dataclass
class FeatureDraft:
    name: str
    definition: str
    kind: str
    confidence: float
    shas: list[str] = field(default_factory=list)       # full shas
    core: set[str] = field(default_factory=set)         # sha12 that are core
    cluster_ids: list[str] = field(default_factory=list)
    id: str | None = None                                # pre-assigned (inherited / provisional)
    provisional: bool = False


@dataclass
class ClusterResult:
    features: list[FeatureDraft]
    other: dict[str, str]          # sha -> area (for the "other" bucket)
    stats: dict
    cluster_map: dict[str, list[str]] = field(default_factory=dict)   # pre-cluster id -> shas


def target_range(n_commits: int) -> tuple[int, int]:
    """10~30 features per ~700 commits, scaled; see 02b §5 of 03."""
    lo = max(5, round(n_commits / 70))
    hi = max(8, round(n_commits / 25))
    return lo, hi


# --------------------------------------------------------------------------- prompts

_SYSTEM = ("你是 Triton 编译器上游变更的分析助手，擅长把零散的 commit 归纳成少数几个"
           "主题级特性。只输出 JSON。")


def _links_block(links: dict, cmap: dict[str, clustering.Cluster] | None = None, limit: int = 80) -> str:
    """Structural evidence shown to the model: file-sharing edges *between* clusters.
    Ranked by the strongest single edge first (weight >= 1.3 means the two commits share
    several files or a file and an issue -- the most reliable "same work" signal), then by
    the number of edges.  These are clues, not constraints: the pairwise step after the
    grouping asks again about the strongest of them."""
    def rank(item):
        (a, b), e = item
        return (-round(e["max_weight"], 2), -e["edges"], a, b)
    lines: list[str] = []
    for (a, b), e in sorted(links.items(), key=rank)[:limit]:
        hint = ""
        if cmap is not None and not (cmap[a].cohesive and cmap[b].cohesive):
            hint = "（含松散簇）"
        lines.append(f"- 强边：{a}–{b}：{e['edges']} 条边，最强 {e['max_weight']:.2f}{hint}"
                     + (f"，共享 {', '.join(e['files'][:2])}" if e["files"] else ""))
    if not lines:
        return ""
    return ("跨簇强边（两个簇的成员共同改过同一个非测试、非枢纽文件；这是同一主题的重要线索，"
            "但不是充分条件——同一后端里的不同功能也会碰同一个文件）：\n" + "\n".join(lines) + "\n\n")


def _prompt(label: str, n_commits: int, rendered: list[str], lo: int, hi: int,
            project: str, links_text: str = "") -> str:
    repo = "triton-ascend" if project == "triton-ascend" else "Triton 编译器"
    return f"""下面是 {repo} 在区间 {label}（{n_commits} 个 commit）内按结构信号预分组的候选簇。**簇是原子的**：一个簇里的 commit 共同改动过同一个（非测试、非枢纽）文件，这是"同一件事"最硬的证据，必须整簇放进同一个特性或整簇放进 other，不能把一个簇拆到两个地方。

{links_text}任务：
1. 把属于同一主题的簇合并成一个“特性”。特性是主题级的——一个连贯的能力或改造（例如 “Gluon async_copy”“新的 attention backend”“TMA 支持”“某类 perf 系列优化”），而不是一个 PR，也不是某个模块的全部变更。
2. 为每个特性起名：沿用上游术语，英文，简短可读，**只描述一个主题**——不要用 & 或逗号把两个主题拼进一个名称（如果你想在名称里写 “A & B”，这里通常应该是两个特性）。并写一句话定义（中文，不超过 40 字）：它是什么、解决了什么问题。
3. 标出每个特性里构成主体的 commit（core，通常不超过 10 个）。配套的测试、文档、小修不需要标，也不要把整个簇的 commit 都列进 core。
4. 明显零散、不成主题的簇放入 other_clusters。
5. split_clusters：某个簇本身明显混了两个主题，可以申请把它拆开（写明理由，之后有专门的拆分步骤处理）。标了"松散"的簇只是同一目录、同一 area、时期相近的 commit，没有共同改过的文件，比其它簇更可能是几个主题的混合。

约束：
- 目标特性数：{lo}~{hi} 个。超过 {MAX_FEATURE_COMMITS} 个 commit 的特性必须拆开。
- 不要创建兜底特性：名称里不要出现 miscellaneous、small fixes、and test fixes、fixes and optimizations、updates 之类的凑数词；一个特性围绕一个主题，不是某个模块或某个后端的全部变更。
- other 只留给真正无法归属任何主题的 commit（纯文档、CI、例行的依赖/版本号 bump、互不相关的零散小修），目标不超过总数的 15%。
- 成系列的 commit 必须归为一个特性，不要因为每个 commit 很小就散进 other：同一个工具、分析 pass 或硬件能力的连续工作（例如同一个 area 标签下的多个 PR、同一个 sanitizer、同一个 pass 的多轮修复）就是一个特性。
- 一个 commit 只有在属于该特性的同一主题时才归入它，包括它的配套测试、文档和后续修正；仅仅是同一模块或同一后端的其他修复不算，放到 other。
- 每个簇只能出现在一个位置（某个特性的 clusters 列表，或 other_clusters）。簇不能拆开：没有 moves，特性也没有 commits 字段。
- 跨簇强边连接的两个簇，如果确实属于同一主题，必须放进同一个特性（不要一个放特性、一个放 other）。
- kind 取值：{" | ".join(KINDS)}。

输出 JSON：
{{"features": [{{"name": "...", "definition": "...", "kind": "...", "confidence": 0.0到1.0,
                 "clusters": ["c001", ...],
                 "core": ["sha前12位", ...]}}],
 "other_clusters": ["c031", ...],
 "split_clusters": [{{"cluster": "c012", "reason": "..."}}]}}

候选簇：

""" + "\n\n".join(rendered)


def _merge_prompt(label: str, rendered: list[str], lo: int, hi: int) -> str:
    return f"""下面是对区间 {label} 分段聚类后得到的特性草案（分段只是为了塞进上下文）。同一条主线的工作可能被切成了多段。请把属于同一主题的草案合并成最终特性。

约束：
- 目标特性数：{lo}~{hi} 个。只合并真正同一主题的草案；独立主题保持独立。
- 不需要重新分配 commit：每个草案整体归入一个最终特性；不成主题的草案放入 other_clusters。
- 合并后重新起名（英文，沿用上游术语）并写一句话定义（中文）。

输出 JSON：
{{"features": [{{"name": "...", "definition": "...", "kind": "...", "confidence": 0.0到1.0, "clusters": ["d001", ...]}}],
 "other_clusters": ["d007"]}}

草案：

""" + "\n\n".join(rendered)


def _selfcheck_prompt(items: list[str], candidates: list[tuple[int, int, str]] | None = None,
                    sizes: list[int] | None = None, threshold: int = None) -> str:
    cand = ""
    big_list = "\n".join(f"- 下标 {i}（{n} 个 commit）" for i, n in enumerate(sizes or [])
                         if threshold is not None and n > threshold) or "（无）"
    if candidates:
        cand = ("\n疑似重复的候选对（按共同目录/强边自动检出，merge 只能用于这些对；其余即使看起来相似也不要合并）：\n"
                + "\n".join(f"- ({i}, {j})：{shared}" for i, j, shared in candidates) + "\n")
    else:
        cand = "\n没有自动检出疑似重复对：本轮不要执行 merge。\n"
    text = f"""下面是自动聚类得到的特性列表。请审查：哪些特性是重复的（同一主题被拆成两个）？哪些命名不可读（是文件名或 PR 标题的堆砌），或用 & / 逗号拼接了两个主题？

原则：宁可保留两个小特性，也不要把它们合并成一个大杂烩。合并不相关的特性是最严重的错误。合并后超过 {MAX_FEATURE_COMMITS_HARD} 个 commit 的要格外谨慎。
过粗的特性由单独的拆分步骤处理，这里不要 split；只做 merge 和 rename。
只输出需要执行的修改；没有问题就输出 {{"ops": []}}。
{cand}
- merge：把 features 列表中的多个下标合并为一个，并给合并后的名称与定义。名称用英文（沿用上游术语），定义用中文。
- rename：重命名并重写定义。名称必须是英文（沿用上游术语，如 "TMA cache policy"），只描述一个主题，定义中文；不要把英文名称改成中文。

输出 JSON：
{{"ops": [{{"op": "merge", "features": [0, 2], "name": "...", "definition": "..."}},
         {{"op": "rename", "feature": 3, "name": "...", "definition": "..."}}]}}

需要多看一眼的特性（超过 {BIG_FEATURE_REVIEW} 个 commit）：
{big_list}

特性列表：

""" + "\n\n".join(items)
    return text


# --------------------------------------------------------------------------- helpers

def _sha12_map(records: list[dict]) -> dict[str, str]:
    return {r["sha"][:12]: r["sha"] for r in records}


def _render_draft(d: FeatureDraft, recs: dict[str, dict], idx: int | None = None) -> str:
    rs = [recs[s] for s in d.shas if s in recs]
    dates = sorted(r.get("date", "") for r in rs)
    paths = sorted({clustering._dir_key(f["path"]) for r in rs for f in r.get("files", [])})[:6]
    intents = [(recs[s].get("phase1") or {}).get("intent") or recs[s].get("desc", "")
               for s in d.shas[:8] if s in recs]
    head = f"草案 {idx}" if idx is not None else f"草案 {d.cluster_ids[0] if d.cluster_ids else '-'}"
    lines = [f"{head}：{d.name}（{len(d.shas)} 个 commit，"
             f"{dates[0] if dates else '-'} ~ {dates[-1] if dates else '-'}，{d.kind}）",
             f"  定义：{d.definition}", f"  路径：{', '.join(paths) or '-'}"]
    lines += [f"  - {i}" for i in intents if i]
    return "\n".join(lines)


def _validate_grouping(data: dict, cluster_ids: set[str], sha12: dict[str, str]) -> str | None:
    feats = data.get("features") or []
    seen: list[str] = []
    for i, f in enumerate(feats):
        if not f.get("name") or not f.get("definition"):
            return f"feature #{i} missing name/definition"
        if not f.get("clusters"):
            return f"feature #{i} ({f.get('name')}) has no clusters"
        seen += [str(c) for c in f["clusters"]]
    seen += [str(c) for c in (data.get("other_clusters") or [])]
    dup = {c for c in seen if seen.count(c) > 1}
    if dup:
        return f"clusters assigned more than once: {sorted(dup)}"
    missing = cluster_ids - set(seen)
    if missing:
        return f"clusters not assigned: {sorted(missing)[:10]} (total {len(missing)})"
    unknown = set(seen) - cluster_ids
    if unknown:
        return f"unknown clusters: {sorted(unknown)[:10]}"
    for i, f in enumerate(feats):
        if f.get("commits") or f.get("moves"):
            return f"feature #{i}: clusters are atomic, commits/moves are not accepted"
    if data.get("moves"):
        return "clusters are atomic: moves are not accepted"
    return None


LAST_RAW: list[str] = []   # raw model outputs of the most recent clustering call (debugging)

_GRAB_BAG_NAME = re.compile(
    r"misc|various|assorted|杂项|其他|各种|sundry|catch.?all|small fixes"
    r"|and (test|misc\w*) fixes"
    r"|fixes and (optimi[sz]ations|enhancements|improvements|updates|cleanups?|refactors?)"
    r"|(optimi[sz]ations|enhancements|updates|improvements) and fixes"
    r"|hardware[- ]specific lowering|pinned updates"
    r"|\b(backend|frontend|compiler|runtime|module|driver|codegen|correctness|stability)\b"
    r".*\b(fixes|updates|changes|cleanups?)$"
    r"|(backend |module )?(updates|changes|cleanups?)$",
    re.I)


def _demote_grab_bags(data: dict, clusters: dict[str, clustering.Cluster],
                      recs: dict[str, dict]) -> list[str]:
    """A 'feature' that is really a catch-all bucket (miscellaneous small fixes, or
    mostly unrelated singletons) is not a feature: move its clusters to other.
    Deterministic guard against the model parking everything in one bucket."""
    notes: list[str] = []
    feats = data.get("features") or []
    kept: list[dict] = []
    remap: dict[int, int] = {}
    for i, f in enumerate(feats):
        cls = [str(c) for c in f.get("clusters", [])]
        shas = [s for c in cls for s in clusters[c].shas] if cls else []
        # share of *commits* that sit in singleton clusters (R07 F-040: the share of clusters
        # killed 'NVIDIA Rubin enablement' -- 11 commits in one cluster + 3 singletons -- in
        # every run)
        singletons = sum(len(clusters[c].shas) for c in cls if c in clusters and len(clusters[c].shas) == 1)
        dirs = {clustering._dir_key(fl["path"]) for s in shas for fl in recs.get(s, {}).get("files", [])}
        name = str(f.get("name", ""))
        # A *structural* bucket (mostly unrelated singletons from all over the tree) is
        # not a feature: demote it now.  A feature that merely carries a catch-all *name*
        # may still contain real themes, so it is kept and forced into a split at the end.
        # A theme that spreads over the tree (a sanitizer inserting checks into many
        # passes: ConSan / GSan / FpSan) also looks "unrelated" structurally, so a
        # dominant non-common [Area] tag vetoes the bucket verdict (run H lost ConSan).
        is_bucket = (len(shas) > 12 and singletons >= 0.6 * len(shas) and len(dirs) > 12
                     and _area_share(recs, shas) < BUCKET_AREA_SHARE)
        if not is_bucket and _GRAB_BAG_NAME.search(name):
            notes.append(f"feature {name!r} ({len(shas)} commits) has a catch-all name -> "
                         f"will be split into sub-themes at the end")
        if is_bucket and cls:
            data.setdefault("other_clusters", [])
            data["other_clusters"] = list(data.get("other_clusters") or []) + cls
            notes.append(f"feature {name!r} ({len(shas)} commits, {singletons}/{len(shas)} commits in "
                         f"singleton clusters) looks like a catch-all -> moved to other")
            continue
        remap[i] = len(kept)
        kept.append(f)
    moves = []
    for m in data.get("moves") or []:
        to = m.get("to")
        if isinstance(to, int) and to >= 0:
            if to not in remap:
                notes.append(f"move to demoted feature #{to} -> dropped")
                continue
            m = dict(m, to=remap[to])
        moves.append(m)
    data["features"], data["moves"] = kept, moves
    return notes


def _repair_grouping(data: dict, cluster_ids: set[str], sha12: dict[str, str] | None = None) -> list[str]:
    """Tolerate common LLM slips: a cluster listed in two features (first wins), a cluster
    listed nowhere (-> other), unknown cluster ids (dropped), commit-level ``commits`` /
    ``moves`` (dropped: clusters are atomic).  Features left without clusters are removed.
    ``split_clusters`` requests are kept only for known clusters."""
    notes: list[str] = []
    feats = [f for f in (data.get("features") or []) if isinstance(f, dict)]
    seen: set[str] = set()
    kept: list[dict] = []
    for i, f in enumerate(feats):
        cls = [str(c) for c in f.get("clusters", [])]
        unknown = [c for c in cls if c not in cluster_ids]
        if unknown:
            notes.append(f"feature #{i}: dropped unknown clusters {unknown[:3]}")
            cls = [c for c in cls if c in cluster_ids]
        dup = [c for c in cls if c in seen]
        if dup:
            notes.append(f"feature #{i} ({f.get('name')}): clusters already claimed elsewhere {dup[:4]} -> first wins")
            cls = [c for c in cls if c not in seen]
        seen.update(cls)
        if f.get("commits") or f.get("moves"):
            notes.append(f"feature #{i} ({f.get('name')}): commit-level commits/moves dropped (clusters are atomic)")
        f["commits"], f["clusters"] = [], cls
        if not cls:
            notes.append(f"feature #{i} ({f.get('name')}): no clusters left -> removed")
            continue
        kept.append(f)
    if data.get("moves"):
        notes.append(f"{len(data['moves'])} moves dropped (clusters are atomic)")
    other = []
    for c in (data.get("other_clusters") or []):
        c = str(c)
        if c not in cluster_ids:
            continue
        if c in seen:
            notes.append(f"other_clusters: {c} already in a feature -> removed from other")
            continue
        if c not in other:
            other.append(c)
    missing = sorted(cluster_ids - seen - set(other))
    if missing:
        notes.append(f"{len(missing)} unassigned clusters -> other")
        other += missing
    splits = []
    for req in data.get("split_clusters") or []:
        if isinstance(req, dict) and str(req.get("cluster", "")) in cluster_ids:
            splits.append({"cluster": str(req["cluster"]), "reason": str(req.get("reason", ""))[:300]})
    new = {"features": kept, "other_clusters": other, "split_clusters": splits}
    data.clear()
    data.update(new)
    return notes


MAX_FEATURE_COMMITS_SOFT = 35   # larger than this -> ask for a split (retry)
MAX_FEATURE_COMMITS_HARD = 40   # still larger after retry -> dedicated split call
OTHER_RATIO_TARGET = 0.15       # "other" should hold only true miscellany
OTHER_RATIO_MAX = 0.20          # above this the grouping is sent back once with feedback


def _feature_sizes(data: dict, clusters: dict[str, clustering.Cluster] | None) -> list[tuple[str, int]]:
    if not clusters:
        return []
    return [(str(f.get("name")), sum(len(clusters[c].shas) for c in f.get("clusters", []) if c in clusters)
             + len(f.get("commits") or [])) for f in data.get("features") or []]


def _count_problem(data: dict, count_range: tuple[int, int] | None,
                   clusters: dict[str, clustering.Cluster] | None = None,
                   recs: dict[str, dict] | None = None) -> str | None:
    if not count_range:
        return None
    n = len(data.get("features") or [])
    lo, hi = count_range
    if n < lo:
        return f"特性数只有 {n} 个，低于目标 {lo}~{hi}：请把过粗的特性拆开（例如按子主题、按硬件、按 IR/前端/后端分层）"
    if n > hi:
        return f"特性数有 {n} 个，高于目标 {lo}~{hi}：请把零散的小特性合并或移入 other"
    big = [f"{name} ({size})" for name, size in _feature_sizes(data, clusters) if size > MAX_FEATURE_COMMITS_SOFT]
    if big:
        return ("以下特性过粗（超过 %d 个 commit），一个特性应该是一个连贯的主题而不是一个模块的全部变更，"
                "请把它们拆成更具体的子主题：%s" % (MAX_FEATURE_COMMITS_SOFT, "; ".join(big)))
    if clusters:
        total = sum(len(c.shas) for c in clusters.values())
        other_shas = [s for c in data.get("other_clusters") or [] if c in clusters for s in clusters[c].shas]
        n_other = len(other_shas)
        if total and n_other / total > OTHER_RATIO_MAX:
            msg = (f"other 占了 {n_other}/{total}（{n_other / total:.0%}），过高（目标不超过 "
                   f"{OTHER_RATIO_TARGET:.0%}）。成系列的 commit（同一工具、同一 pass、同一硬件能力的连续工作）"
                   "必须归为特性；只有纯文档、CI、例行版本 bump 和互不相关的零散小修才放 other。")
            if recs:
                themed = [s for s in other_shas
                          if (recs.get(s, {}).get("phase1") or {}).get("category")
                          in ("new_feature", "improvement", "perf", "breaking_change")]
                if themed:
                    examples = "; ".join(
                        f"{s[:12]} {((recs[s].get('phase1') or {}).get('intent') or '')[:50]}" for s in themed[:4])
                    msg += (f" other 里有 {len(themed)} 个新功能/改进/perf/破坏性变更类的 commit，"
                            f"它们通常属于某个特性，例如：{examples}")
            return msg
    return None


def _big_features(data: dict, clusters: dict[str, clustering.Cluster] | None) -> list[str]:
    if not clusters:
        return []
    return [f"{f.get('name')} ({sum(len(clusters[c].shas) for c in f.get('clusters', []))})"
            for f in data.get("features") or []
            if sum(len(clusters[c].shas) for c in f.get("clusters", []) if c in clusters) > 50]


def _badness(data: dict, count_range: tuple[int, int] | None,
             clusters: dict[str, clustering.Cluster] | None) -> float:
    """Lower is better: share of commits in other, plus the distance of the feature count
    from its target range.  Used to keep the better of two grouping attempts."""
    score = 0.0
    if clusters:
        total = sum(len(c.shas) for c in clusters.values())
        n_other = sum(len(clusters[c].shas) for c in data.get("other_clusters") or [] if c in clusters)
        score += n_other / total if total else 0.0
    if count_range:
        lo, hi = count_range
        n = len(data.get("features") or [])
        score += 0.01 * (lo - n if n < lo else n - hi if n > hi else 0)
    # commits above the soft size cap: a retry that removed two 45-commit features must
    # beat the first attempt (R05 F-026 -- the first attempt was kept and had to be split)
    if clusters:
        score += 0.01 * sum(max(0, size - MAX_FEATURE_COMMITS_SOFT) for _, size in _feature_sizes(data, clusters))
    return score


def _group_with_retry(messages: list[dict], cluster_ids: set[str], sha12: dict[str, str],
                      max_tokens: int = 48000,
                      count_range: tuple[int, int] | None = None,
                      clusters: dict[str, clustering.Cluster] | None = None,
                      recs_by_sha: dict[str, dict] | None = None) -> tuple[dict, dict]:
    """One grouping call; one retry with the validator's feedback.  When both attempts are
    structurally valid the *better* one is kept (the retry used to be accepted blindly,
    even when it raised the other ratio)."""
    recs_by_sha = recs_by_sha or {}

    def attempt(msgs: list[dict]) -> tuple[dict, object, str | None, list[str]]:
        data, res = chat_json(msgs, model=MODEL_PRO, max_tokens=max_tokens)
        LAST_RAW.append(res.content)
        notes = _repair_grouping(data, cluster_ids, sha12)  # type: ignore[arg-type]
        if clusters:
            notes += _demote_grab_bags(data, clusters, recs_by_sha)
        if notes:
            print("  [repair] " + " | ".join(notes[:6]) + (f" ... (+{len(notes) - 6} more)" if len(notes) > 6 else ""),
                  flush=True)
        err = _validate_grouping(data, cluster_ids, sha12)  # type: ignore[arg-type]
        problem = None
        if err is None:
            problem = _count_problem(data, count_range, clusters, recs_by_sha)
        return data, res, err, notes if err is None else notes + [f"invalid: {err}"] + ([problem] if problem else [])

    data, res, err, notes = attempt(messages)
    usage = {"prompt_tokens": res.usage.get("prompt_tokens", 0),
             "completion_tokens": res.usage.get("completion_tokens", 0),
             "retries": 0, "truncated": res.truncation_retries,
             "demoted_buckets": [x for x in notes if "looks like a catch-all" in x]}
    problem = None
    if err is None:
        problem = _count_problem(data, count_range, clusters, recs_by_sha)
        if problem is None:
            return data, usage
    feedback = err or problem
    fix = messages + [{"role": "assistant", "content": res.content},
                      {"role": "user", "content": f"输出未通过校验：{feedback}。请修正并重新输出完整 JSON。"}]
    data2, res2, err2, notes2 = attempt(fix)
    for k in ("prompt_tokens", "completion_tokens"):
        usage[k] = int(usage.get(k, 0)) + int(res2.usage.get(k, 0))
    usage["retries"], usage["truncated"] = 1, usage["truncated"] + res2.truncation_retries
    if not (err is None and (err2 is not None or _badness(data, count_range, clusters) <= _badness(data2, count_range, clusters))):
        usage["demoted_buckets"] = [x for x in notes2 if "looks like a catch-all" in x]
    if err2 is not None:
        if err is None:
            print(f"  [warn] retry invalid ({err2[:120]}); keeping the first attempt", flush=True)
            if problem:
                print(f"  [warn] {problem}", flush=True)
            return data, usage
        raise LLMError(f"clustering output invalid after retry: {err2}")
    if err is None:
        problem2 = _count_problem(data2, count_range, clusters, recs_by_sha)
        if _badness(data, count_range, clusters) <= _badness(data2, count_range, clusters):
            print("  [warn] retry was not better; keeping the first attempt", flush=True)
            if problem:
                print(f"  [warn] {problem}", flush=True)
            return data, usage
        if problem2:
            print(f"  [warn] {problem2}", flush=True)
        return data2, usage
    cp = _count_problem(data2, count_range, clusters, recs_by_sha)
    if cp:
        print(f"  [warn] {cp}", flush=True)
    return data2, usage


def _fallback_core(shas: list[str], recs: dict[str, dict], frac: float = 1 / 3) -> set[str]:
    """Model gave no core: the largest third of the non-infra commits by diff size
    (at least one).  Marking every non-test commit as core carries no information."""
    cands = [s for s in shas
             if (recs.get(s, {}).get("phase1") or {}).get("category") != "infra_docs_tests"] or list(shas)

    def size(s: str) -> int:
        ds = recs.get(s, {}).get("diff_stat") or {}
        return int(ds.get("additions", 0)) + int(ds.get("deletions", 0))

    cands.sort(key=lambda s: (-size(s), s))
    return {s[:12] for s in cands[:max(1, round(len(cands) * frac))]}


def _to_drafts(data: dict, clusters: dict[str, clustering.Cluster], recs: dict[str, dict],
               sha12: dict[str, str], id_prefix: str = "") -> tuple[list[FeatureDraft], dict[str, str]]:
    """Cluster assignment + moves -> feature drafts and the other-bucket map (sha -> area)."""
    owner: dict[str, int | None] = {}          # cluster_id -> feature index (None = other)
    for i, f in enumerate(data.get("features") or []):
        for c in f.get("clusters", []):
            owner[str(c)] = i
    for c in data.get("other_clusters") or []:
        owner[str(c)] = None
    commit_owner: dict[str, int | None] = {}
    for cid, idx in owner.items():
        for sha in clusters[cid].shas:
            commit_owner[sha] = idx
    for i, f in enumerate(data.get("features") or []):
        for c in f.get("commits") or []:
            full = sha12.get(str(c)[:12])
            if full:
                commit_owner[full] = i
    for m in data.get("moves") or []:
        full = sha12.get(str(m.get("sha"))[:12])
        if full:
            commit_owner[full] = None if m["to"] < 0 else int(m["to"])

    drafts: list[FeatureDraft] = []
    for i, f in enumerate(data.get("features") or []):
        shas = sorted((s for s, o in commit_owner.items() if o == i),
                      key=lambda s: (recs[s].get("committed_at", ""), s))
        core = {s[:12] for s in shas if s[:12] in set(f.get("core") or [])}
        if not core:
            core = _fallback_core(shas, recs)
        kind = f.get("kind") if f.get("kind") in KINDS else "improvement"
        drafts.append(FeatureDraft(
            name=str(f["name"]).strip(), definition=str(f["definition"]).strip(), kind=kind,
            confidence=float(f.get("confidence", 0.7) or 0.7), shas=shas, core=core,
            cluster_ids=[str(c) for c in f.get("clusters", [])] or [f"{id_prefix}{i}"],
        ))
    other = {s: (recs[s].get("area") or "misc") for s, o in commit_owner.items() if o is None}
    return drafts, other


# --------------------------------------------------------------------------- consensus (Step B)

CONSENSUS_GROUPINGS = 3       # R08 Step B: three independent groupings -> 2/3 majority consensus
CONSENSUS_PAIR_MAX = 40       # pairwise verdicts on borderline consensus group pairs (<= 2 calls)
CONSENSUS_PAIR_BATCH = 20
CONSENSUS_MERGE_MAX = 45      # never merge two consensus groups above this size


def _fallback_definition(shas: list[str], recs: dict[str, dict]) -> str:
    """Guaranteed non-empty one-line definition when a draft has none."""
    for s in shas:
        r = recs.get(s) or {}
        p1 = r.get("phase1") or {}
        text = str(p1.get("intent") or r.get("desc") or r.get("title") or "").strip()
        if text:
            return text[:120]
    return "一组相关的代码提交"


def consensus_groups(datas: list[dict], cmap: dict[str, clustering.Cluster],
                     threshold: float = 0.5, max_commits: int = MAX_FEATURE_COMMITS
                     ) -> tuple[list[list[str]], list[tuple[int, int, float]], dict[str, int]]:
    """Deterministic majority consensus over ``datas`` (no free-form merge call):

    - Feature vs other: a cluster stays in features iff at least ``vote_min`` runs put it
      in a feature (for >=3 runs: strict majority ``(n + 1) // 2``; for 2 runs: >=1).
    - Co-membership: weighted average-linkage agglomerative clustering on the cluster
      co-membership matrix, merging while average agreement >= ``threshold`` (0.5 -> >=2/3
      for 3 runs) and combined commit count <= ``max_commits``.  Prevents transitive chaining.
    - Borderline pairs: pairs of resulting groups with ``0 < avg_sim < threshold`` and
      combined commit count <= ``CONSENSUS_MERGE_MAX``, ordered by agreement then commit-pair
      impact (never alphabetically).
    """
    n = len(datas)
    vote_min = (n + 1) // 2 if n >= 3 else 1
    places: list[dict[str, int | None]] = []
    for data in datas:
        owner: dict[str, int | None] = {}
        for i, f in enumerate(data.get("features") or []):
            for c in f.get("clusters", []):
                owner[str(c)] = i
        for c in data.get("other_clusters") or []:
            owner[str(c)] = None
        places.append(owner)
    votes = {c: sum(1 for o in places if o.get(c) is not None) for c in cmap}
    active = sorted(c for c in cmap if votes[c] >= vote_min)
    weight = {c: max(1, len(cmap[c].shas)) for c in active}
    co: dict[tuple[str, str], int] = defaultdict(int)
    for owner in places:
        by_f: dict[int, list[str]] = defaultdict(list)
        for c in active:
            fi = owner.get(c)
            if fi is not None:
                by_f[fi].append(c)
        for members in by_f.values():
            members.sort()
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    co[(members[i], members[j])] += 1

    groups: list[list[str]] = [[c] for c in active]
    gweight: list[int] = [weight[c] for c in active]

    def avg_sim(ga: list[str], wa: int, gb: list[str], wb: int) -> float:
        tot = 0
        for a in ga:
            for b in gb:
                tot += weight[a] * weight[b] * co.get((a, b) if a < b else (b, a), 0)
        return tot / (wa * wb * n) if (wa and wb and n) else 0.0

    while len(groups) > 1:
        best_key: tuple[float, int, str, str] | None = None
        best_pair: tuple[int, int] | None = None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                if gweight[i] + gweight[j] > max_commits:
                    continue
                s = avg_sim(groups[i], gweight[i], groups[j], gweight[j])
                if s < threshold:
                    continue
                key = (-s, -min(gweight[i], gweight[j]), groups[i][0], groups[j][0])
                if best_key is None or key < best_key:
                    best_key, best_pair = key, (i, j)
        if best_pair is None:
            break
        i, j = best_pair
        groups[i] = sorted(groups[i] + groups[j])
        gweight[i] += gweight[j]
        groups.pop(j)
        gweight.pop(j)

    order = sorted(range(len(groups)), key=lambda i: groups[i][0])
    groups = [groups[i] for i in order]
    gweight = [gweight[i] for i in order]

    ambiguous: list[tuple[int, int, float]] = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            if gweight[i] + gweight[j] > CONSENSUS_MERGE_MAX:
                continue
            s = avg_sim(groups[i], gweight[i], groups[j], gweight[j])
            if 0.0 < s < threshold:
                ambiguous.append((i, j, s))
    ambiguous.sort(key=lambda t: (-t[2], -(gweight[t[0]] * gweight[t[1]]), groups[t[0]][0], groups[t[1]][0]))
    return groups, ambiguous, votes


def _consensus_pair_prompt(items: list[tuple[int, int, str]], groups: list[list[str]],
                           cmap: dict[str, clustering.Cluster], recs: dict[str, dict],
                           gnames: list[str]) -> str:
    parts = []
    for i, j, note in items:
        ga, gb = groups[i], groups[j]
        na = sum(len(cmap[c].shas) for c in ga)
        nb = sum(len(cmap[c].shas) for c in gb)
        parts.append(f"对 ({i}, {j})：{note}\n"
                     f"  组 {i}（{gnames[i]}，{len(ga)} 个簇，{na} 个 commit）：\n"
                     + "\n".join("    " + ln for ln in _render_unit(f"g{i:03d}", ga, cmap, recs, [], 6).splitlines()[1:]) + "\n"
                     f"  组 {j}（{gnames[j]}，{len(gb)} 个簇，{nb} 个 commit）：\n"
                     + "\n".join("    " + ln for ln in _render_unit(f"g{j:03d}", gb, cmap, recs, [], 6).splitlines()[1:]))
    return ("下面是若干对共识候选组。多次独立分组对它们有分歧：至少一次把它们放在同一特性里，但没有达到多数同意。"
            "逐对判断：这两组提交是否描述同一个主题（同一个能力或同一个改造），应该在最终结果里合并为一个特性？\n\n"
            "原则：\n"
            "- 多数分组都放在一起的簇已经合并；这里只剩少数派分歧对，请按实际提交主题判断。\n"
            "- 同一系列的连续工作是同一主题：同一个功能的主 PR 和后续修复、同一个工具的多轮改进、同一个硬件能力的多个 PR。\n"
            "- 同一后端或模块下的两个独立能力不是同一主题（例如两个不同的硬件特性、两个不同的编译器 pass）；拿不准时回答 false。\n\n"
            '输出 JSON：{"decisions": [{"pair": [0, 3], "same_theme": true}, ...]}\n\n' + "\n\n".join(parts))


def resolve_consensus_pairs(cfg: ProjectConfig, items: list[tuple[int, int, str]], groups: list[list[str]],
                            cmap: dict[str, clustering.Cluster], recs: dict[str, dict], gnames: list[str]
                            ) -> tuple[list[tuple[int, int]], dict]:
    """Pairwise verdicts for borderline consensus group pairs."""
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    same: list[tuple[int, int]] = []
    valid = {(i, j) for i, j, _ in items}
    for k in range(0, len(items), CONSENSUS_PAIR_BATCH):
        batch = items[k:k + CONSENSUS_PAIR_BATCH]
        data, res = chat_json([{"role": "system", "content": _SYSTEM},
                               {"role": "user", "content": _consensus_pair_prompt(batch, groups, cmap, recs, gnames)}],
                              model=MODEL_PRO, max_tokens=4000)
        LAST_RAW.append(res.content)
        usage["prompt_tokens"] += res.usage.get("prompt_tokens", 0)
        usage["completion_tokens"] += res.usage.get("completion_tokens", 0)
        usage["calls"] += 1 + res.truncation_retries
        for d in (data or {}).get("decisions") or []:  # type: ignore[union-attr]
            pr = d.get("pair") if isinstance(d, dict) else None
            if isinstance(pr, list) and len(pr) == 2 and all(isinstance(x, int) for x in pr) and d.get("same_theme") is True:
                pair = (min(pr[0], pr[1]), max(pr[0], pr[1]))
                if pair in valid and pair not in same:
                    same.append(pair)
    return same, usage


def _merge_consensus_groups(groups: list[list[str]], same: list[tuple[int, int]],
                            cmap: dict[str, clustering.Cluster], max_commits: int = CONSENSUS_MERGE_MAX
                            ) -> list[list[str]]:
    """Merge group pairs approved by the pairwise judge in priority order, capping size."""
    parent = list(range(len(groups)))
    sizes = [sum(len(cmap[c].shas) for c in g) for g in groups]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in same:
        ri, rj = find(i), find(j)
        if ri != rj and sizes[ri] + sizes[rj] <= max_commits:
            if ri > rj:
                ri, rj = rj, ri
            parent[rj] = ri
            sizes[ri] += sizes[rj]
    comp: dict[int, list[str]] = defaultdict(list)
    for idx, g in enumerate(groups):
        comp[find(idx)].extend(g)
    return sorted((sorted(v) for v in comp.values()), key=lambda u: u[0])


def _render_unit(uid: str, cids: list[str], cmap: dict[str, clustering.Cluster], recs: dict[str, dict],
                 hints: list[str], max_commits: int = 8) -> str:
    shas = [s for c in cids for s in cmap[c].shas]
    dates = sorted(recs[s].get("date", "") for s in shas)
    lines = [f"单元 {uid}：{len(cids)} 个簇，{len(shas)} 个 commit，{dates[0] if dates else '-'} ~ {dates[-1] if dates else '-'}"
             + "".join(f"；{h}" for h in hints[:2])]
    shown = 0
    for c in cids:
        if shown >= max_commits:
            lines.append("  ...（其余 commit 略）")
            break
        body = clustering.render_cluster(cmap[c], recs, 6).splitlines()
        lines += ["  " + body[0] if body else ""] + ["    " + x.strip("- ") for x in body[1:]]
        shown += min(len(cmap[c].shas), 6)
    return "\n".join(lines)


def consensus_range(n_commits: int) -> tuple[int, int]:
    """Provisional theme-level target of the consensus groupings (R07: 15~32 for ~700 commits)."""
    return max(5, round(n_commits / 45)), max(8, round(n_commits / 21.5))


def _drafts_from_consensus(datas: list[dict], groups: list[list[str]], cmap: dict[str, clustering.Cluster],
                           recs: dict[str, dict], sha12: dict[str, str]) -> tuple[list[FeatureDraft], list[int]]:
    """Convert consensus cluster groups to FeatureDrafts using the raw groupings' metadata.
    Returns (drafts, stale_indices) where stale_indices have best raw-feature Jaccard < 0.75
    and should have their name/definition refreshed without changing membership."""
    raw_feats: list[tuple[int, int, dict, set[str], set[str]]] = []
    for ri, data in enumerate(datas):
        for fi, f in enumerate(data.get("features") or []):
            fshas = {s for c in f.get("clusters", []) if str(c) in cmap for s in cmap[str(c)].shas}
            fcore = {str(x)[:12] for x in f.get("core", []) if str(x)[:12] in sha12}
            if fshas:
                raw_feats.append((ri, fi, f, fshas, fcore))

    drafts: list[FeatureDraft] = []
    stale: list[int] = []
    for idx, g in enumerate(groups):
        shas = sorted({s for c in g for s in cmap[c].shas}, key=lambda s: (recs[s].get("committed_at", ""), s))
        gset = set(shas)
        g12 = {s[:12] for s in shas}
        best_j, best_f, best_core = -1.0, None, set()
        core_votes: Counter[str] = Counter()
        for ri, fi, f, fshas, fcore in raw_feats:
            inter = len(fshas & gset)
            if not inter:
                continue
            for s12 in fcore & g12:
                core_votes[s12] += 1
            j = inter / len(fshas | gset)
            if j > best_j:
                best_j, best_f, best_core = j, f, fcore & g12
        name = str((best_f or {}).get("name") or "").strip() or f"Feature {idx + 1}"
        defn = str((best_f or {}).get("definition") or "").strip() or _fallback_definition(shas, recs)
        kind = (best_f or {}).get("kind") if (best_f or {}).get("kind") in KINDS else "improvement"
        conf = float((best_f or {}).get("confidence", 0.75) or 0.75)
        maj_core = {s12 for s12, cnt in core_votes.items() if cnt >= 2}
        core = maj_core or best_core or _fallback_core(shas, recs)
        drafts.append(FeatureDraft(name=name, definition=defn, kind=kind, confidence=conf,
                                   shas=shas, core=core, cluster_ids=list(g)))
        if best_j < 0.75:
            stale.append(idx)
    return drafts, stale


def _refresh_draft_names(cfg: ProjectConfig, drafts: list[FeatureDraft], indices: list[int],
                         recs: dict[str, dict]) -> dict:
    """One lightweight call to refresh names/definitions of drafts whose consensus membership
    diverged from the raw feature they inherited from.  Never touches commits or clusters."""
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    if not indices:
        return usage
    blocks = [_render_draft(drafts[i], recs, i) for i in indices]
    prompt = ("下面这些特性的提交集合在多轮共识后发生了调整，原有的英文名称或中文定义可能不再贴合实际内容。"
              "请逐条核对提交列表，输出准确贴合当前提交的英文名称（简短可读，只描述实际存在的主题，禁止凑数词）、"
              "一句话中文定义（不超过 40 字，不能为空）和 kind。\n\n"
              "kind 取值：" + " | ".join(KINDS) + "\n\n"
              '输出 JSON：{"features": [{"index": 0, "name": "...", "definition": "...", "kind": "..."}]}\n\n'
              + "\n\n".join(blocks))
    try:
        data, res = chat_json([{"role": "system", "content": _SYSTEM}, {"role": "user", "content": prompt}],
                              model=MODEL_PRO, max_tokens=4000)
        LAST_RAW.append(res.content)
        usage["prompt_tokens"] += res.usage.get("prompt_tokens", 0)
        usage["completion_tokens"] += res.usage.get("completion_tokens", 0)
        usage["calls"] += 1 + res.truncation_retries
        valid = set(indices)
        for item in (data or {}).get("features") or []:  # type: ignore[union-attr]
            if not isinstance(item, dict):
                continue
            i = item.get("index")
            if isinstance(i, int) and i in valid:
                name = str(item.get("name") or "").strip()
                defn = str(item.get("definition") or "").strip()
                if name:
                    drafts[i].name = name
                if defn:
                    drafts[i].definition = defn
                if item.get("kind") in KINDS:
                    drafts[i].kind = item["kind"]
    except LLMError as exc:
        print(f"  [consensus] name refresh failed ({str(exc)[:100]}); keeping inherited names", flush=True)
    return usage


def _single_grouping(cfg: ProjectConfig, label: str, recs: dict[str, dict], clusters: list[clustering.Cluster],
                     cmap: dict[str, clustering.Cluster], sha12: dict[str, str], links: dict,
                     segments: list[list[str]], usage: dict, stats: dict
                     ) -> tuple[list[FeatureDraft], dict[str, str], list[dict]]:
    """One grouping call per segment (plus a cross-segment merge): the pre-Step-B path."""
    def spend(u: dict) -> None:
        usage["prompt_tokens"] += int(u.get("prompt_tokens", 0))
        usage["completion_tokens"] += int(u.get("completion_tokens", 0))

    lo, hi = target_range(len(recs))
    segment_outputs: list[tuple[list[FeatureDraft], dict[str, str]]] = []
    split_requests: list[dict] = []
    for si, seg in enumerate(segments, 1):
        seg_ids = {t.split("：", 1)[0].split()[-1] for t in seg}
        n_seg = sum(len(cmap[c].shas) for c in seg_ids)
        seg_links = {k: e for k, e in links.items() if k[0] in seg_ids and k[1] in seg_ids}
        data, u = _group_with_retry(
            [{"role": "system", "content": _SYSTEM},
             {"role": "user", "content": _prompt(label, n_seg, seg, *target_range(n_seg), cfg.name,
                                                 _links_block(seg_links, cmap))}],
            seg_ids, sha12, count_range=target_range(n_seg), clusters=cmap, recs_by_sha=recs)
        spend(u)
        usage["retries"] += u["retries"]
        usage["truncated"] += u.get("truncated", 0)
        usage["calls"] += 1 + u["retries"] + u.get("truncated", 0)      # every completion counts
        stats.setdefault("demoted_buckets", []).extend(u.get("demoted_buckets") or [])
        segment_outputs.append(_to_drafts(data, cmap, recs, sha12, id_prefix=f"s{si}-"))
        split_requests += list(data.get("split_clusters") or [])
    drafts: list[FeatureDraft] = [d for ds, _ in segment_outputs for d in ds]
    other: dict[str, str] = {}
    for _, o in segment_outputs:
        other.update(o)

    # 2. cross-segment merge
    if len(segments) > 1:
        pseudo: dict[str, clustering.Cluster] = {}
        for i, d in enumerate(drafts, 1):
            pseudo[f"d{i:03d}"] = clustering.Cluster(cluster_id=f"d{i:03d}", shas=d.shas,
                                                    first_date="", last_date="")
            d.cluster_ids = [f"d{i:03d}"]
        data, u = _group_with_retry(
            [{"role": "system", "content": _SYSTEM},
             {"role": "user", "content": _merge_prompt(label, [_render_draft(d, recs) for d in drafts], lo, hi)}],
            set(pseudo), sha12, count_range=(lo, hi))
        spend(u)
        usage["truncated"] += u.get("truncated", 0)
        usage["calls"] += 1 + u["retries"] + u.get("truncated", 0)
        drafts, other2 = _to_drafts(data, pseudo, recs, sha12)
        other.update(other2)

    return drafts, other, split_requests


def _consensus_grouping(cfg: ProjectConfig, label: str, recs: dict[str, dict], clusters: list[clustering.Cluster],
                        cmap: dict[str, clustering.Cluster], sha12: dict[str, str], links: dict,
                        groupings: int, usage: dict, stats: dict
                        ) -> tuple[list[FeatureDraft], dict[str, str], list[dict]]:
    """Step B (R08): ``groupings`` independent grouping runs -> deterministic majority vote
    (feature vs other) + weighted average-linkage consensus (co-membership) -> bounded
    pairwise adjudication on borderline group pairs -> majority split_clusters.  No free-form
    re-grouping merge call (which re-injected run-to-run variance)."""
    from concurrent.futures import ThreadPoolExecutor

    def spend(u: dict) -> None:
        usage["prompt_tokens"] += int(u.get("prompt_tokens", 0))
        usage["completion_tokens"] += int(u.get("completion_tokens", 0))

    n_seg = len(recs)
    lo, hi = consensus_range(n_seg)
    stats["consensus_target"] = (lo, hi)
    rendered = [clustering.render_cluster(c, recs) for c in clusters]
    messages = [{"role": "system", "content": _SYSTEM},
                {"role": "user", "content": _prompt(label, n_seg, rendered, lo, hi, cfg.name,
                                                    _links_block(links, cmap))}]
    ids = set(cmap)
    with ThreadPoolExecutor(max_workers=min(groupings, 3)) as ex:
        futs = [ex.submit(_group_with_retry, messages, ids, sha12, count_range=(lo, hi),
                          clusters=cmap, recs_by_sha=recs) for _ in range(groupings)]
        results = [f.result() for f in futs]
    datas = []
    for data, u in results:
        spend(u)
        usage["retries"] += u["retries"]
        usage["truncated"] += u.get("truncated", 0)
        usage["calls"] += 1 + u["retries"] + u.get("truncated", 0)
        stats.setdefault("demoted_buckets", []).extend(u.get("demoted_buckets") or [])
        datas.append(data)

    # split_clusters: only clusters flagged as mixed by at least a majority of runs
    split_maj = (groupings + 1) // 2 if groupings >= 3 else groupings
    req_votes: Counter[str] = Counter()
    req_best: dict[str, dict] = {}
    for data in datas:
        seen_in_run: set[str] = set()
        for req in data.get("split_clusters") or []:
            cid = str(req.get("cluster", ""))
            if cid in cmap and cid not in seen_in_run:
                seen_in_run.add(cid)
                req_votes[cid] += 1
                if cid not in req_best or len(str(req.get("reason", ""))) > len(str(req_best[cid].get("reason", ""))):
                    req_best[cid] = req
    split_requests = [req_best[cid] for cid in sorted(req_votes) if req_votes[cid] >= split_maj]
    stats["consensus_split_majority"] = len(split_requests)

    groups, ambiguous, votes = consensus_groups(datas, cmap)
    vote_min = (groupings + 1) // 2 if groupings >= 3 else 1
    stats["consensus_units"] = len(groups)
    stats["consensus_ambiguous_pairs"] = len(ambiguous)
    stats["consensus_clusters_other_in_all_runs"] = sum(1 for v in votes.values() if v == 0)
    stats["consensus_clusters_dropped_by_vote"] = sum(1 for v in votes.values() if v < vote_min)

    # Pairwise adjudication on borderline consensus group pairs (ordered by agreement & impact)
    places = []
    for data in datas:
        owner: dict[str, int | None] = {}
        for i, f in enumerate(data.get("features") or []):
            for c in f.get("clusters", []):
                owner[str(c)] = i
        for c in data.get("other_clusters") or []:
            owner[str(c)] = None
        places.append((owner, [str(f.get("name", "")) for f in data.get("features") or []]))

    pre_drafts, _ = _drafts_from_consensus(datas, groups, cmap, recs, sha12)
    gnames = [d.name for d in pre_drafts]
    items: list[tuple[int, int, str]] = []
    for i, j, sim in ambiguous[:CONSENSUS_PAIR_MAX]:
        notes = []
        for r, (owner, names) in enumerate(places, 1):
            oa = Counter(owner.get(c) for c in groups[i] if owner.get(c) is not None)
            ob = Counter(owner.get(c) for c in groups[j] if owner.get(c) is not None)
            fa = oa.most_common(1)[0][0] if oa else None
            fb = ob.most_common(1)[0][0] if ob else None
            if fa is not None and fa == fb:
                notes.append(f"分组 {r}：同一特性「{names[fa]}」")
            else:
                notes.append(f"分组 {r}：" + " / ".join("other" if v is None else f"「{names[v]}」" for v in (fa, fb)))
        items.append((i, j, f"共识度 {sim:.2f}；" + "；".join(notes)))

    same, u = resolve_consensus_pairs(cfg, items, groups, cmap, recs, gnames) if items else ([], {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0})
    spend(u)
    usage["calls"] += u.get("calls", 0)
    stats["consensus_pairs_judged"] = len(items)
    stats["consensus_pairs_same"] = len(same)
    groups = _merge_consensus_groups(groups, same, cmap)

    drafts, stale = _drafts_from_consensus(datas, groups, cmap, recs, sha12)
    stats["consensus_names_refreshed"] = len(stale)
    if stale:
        u = _refresh_draft_names(cfg, drafts, stale, recs)
        spend(u)
        usage["calls"] += u.get("calls", 0)

    assigned = {s for d in drafts for s in d.shas}
    other = {s: (recs[s].get("area") or "misc") for s in recs if s not in assigned}
    print(f"  [consensus] {groupings} groupings -> {stats['consensus_units']} groups (after {len(same)}/{len(items)} "
          f"borderline merges -> {len(drafts)}); {stats['consensus_clusters_dropped_by_vote']} clusters voted to other "
          f"({stats['consensus_clusters_other_in_all_runs']} in all runs); {len(split_requests)} majority splits; "
          f"refreshed {len(stale)} names; target {lo}~{hi}", flush=True)
    return drafts, other, split_requests


# --------------------------------------------------------------------------- main entry

def cluster_records(cfg: ProjectConfig, label: str, records: list[dict],
                    params: clustering.Params | None = None, selfcheck_rounds: int = 2,
                    groupings: int = CONSENSUS_GROUPINGS) -> ClusterResult:
    """Structure-first clustering (review round 4):

    1. pre-clusters are atomic for the grouping model; a cluster declared mixed is split
       explicitly.  (Communities are *not* kept together: on the benchmark range all
       multi-cluster communities are loose confederations of several themes.)
    2. linked cluster pairs the grouping separated are judged pairwise (bounded, strongest
       evidence first) and joined when they are the same theme
    3. self-check merges / renames only; pairwise de-duplication for the rest
    4. deterministic clean-up: revert/reland follow, core audit, prune / re-home strays,
       structural catch-all tests, stranded-series rescue
    """
    LAST_RAW.clear()
    recs = {r["sha"]: r for r in records}
    sha12 = _sha12_map(records)
    clusters, stats = clustering.precluster(records, params)
    cmap = {c.cluster_id: c for c in clusters}
    cluster_of = {s: c.cluster_id for c in clusters for s in c.shas}
    links = clustering.cluster_links(records, clusters, params)
    stats["target"] = target_range(len(records))
    lo, hi = stats["target"]
    stats["communities_multi"] = sum(1 for g in {c.community for c in clusters}
                                     if sum(1 for x in clusters if x.community == g) >= 2)
    stats["cluster_links"] = len(links)

    rendered = [clustering.render_cluster(c, recs) for c in clusters]
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "retries": 0, "truncated": 0, "calls": 0}

    def spend(u: dict) -> None:
        usage["prompt_tokens"] += int(u.get("prompt_tokens", 0))
        usage["completion_tokens"] += int(u.get("completion_tokens", 0))

    # 1. group (segmented if too long)
    segments: list[list[str]] = [[]]
    for text in rendered:
        cur = segments[-1]
        if cur and sum(len(t) for t in cur) + len(text) > SEGMENT_CHARS:
            segments.append([])
        segments[-1].append(text)
    stats["groupings"] = groupings if groupings >= 2 and len(segments) == 1 else 1
    if stats["groupings"] >= 2:
        drafts, other, split_requests = _consensus_grouping(cfg, label, recs, clusters, cmap, sha12, links,
                                                            groupings, usage, stats)
    else:
        drafts, other, split_requests = _single_grouping(cfg, label, recs, clusters, cmap, sha12, links,
                                                         segments, usage, stats)

    # 2b. linked cluster pairs the grouping separated: pairwise judgment, then join
    judged, u = resolve_linked_pairs(cfg, drafts, other, cmap, links, recs)
    spend(u)
    usage["calls"] += u.get("calls", 0)
    stats.update({k: v for k, v in judged.items() if k != "judged"})
    drafts = [d for d in drafts if d.shas]

    # 2c. clusters the grouping declared mixed
    n_cs, u, names = _apply_split_requests(cfg, split_requests, cmap, drafts, other, recs)
    spend(u)
    usage["calls"] += u.get("calls", n_cs)
    stats["cluster_splits"] = names

    # 3. self-check rounds: merge (gated) and rename only (skipped in consensus mode:
    # unconstrained free-form merges undo the majority consensus stability)
    sc_rounds = 0 if stats["groupings"] >= 2 else selfcheck_rounds
    for _ in range(sc_rounds):
        items = [_render_draft(d, recs, i) for i, d in enumerate(drafts)]
        if not items:
            break
        cands = candidate_duplicates(drafts, recs)
        stats.setdefault("duplicate_candidates", []).append(len(cands))
        ops_data, res = chat_json([{"role": "system", "content": _SYSTEM},
                                   {"role": "user", "content": _selfcheck_prompt(
                                       items, cands, [len(d.shas) for d in drafts], BIG_FEATURE_REVIEW)}],
                                  model=MODEL_PRO, max_tokens=16000)
        LAST_RAW.append(res.content)
        spend(res.usage)
        usage["calls"] += 1 + res.truncation_retries
        ops = (ops_data or {}).get("ops") or []  # type: ignore[union-attr]
        stats["selfcheck_ops"] = stats.get("selfcheck_ops", []) + [len(ops)]
        if not ops:
            break
        drafts, other = _apply_ops(ops, drafts, other, recs, sha12)

    # 3b. same name -> same feature (deterministic)
    drafts = merge_same_name(drafts, recs)
    # 3c. pairwise de-duplication: remaining structural pairs (not judged "different" in 2b),
    # then the most similar pairs
    judged_pairs = judged.get("judged", set())
    stats["link_pairs"] = len(_link_pairs(drafts, cmap, links, judged_pairs))
    for _ in range(2):
        pairs = (_link_pairs(drafts, cmap, links, judged_pairs)
                 + top_similar_pairs(drafts, recs, max_pairs=60))[:80]
        if not pairs:
            break
        merged, du = dedup_pass(cfg, drafts, recs, pairs)
        spend(du)
        usage["calls"] += du["calls"]
        stats.setdefault("dedup_merges", []).append(merged)
        if merged == 0:
            break
        drafts = merge_same_name(drafts, recs)

    # 3d. a revert / reland / reapply commit belongs where the commit it acts on belongs
    revert_conflicts: list[str] = []
    stats["revert_followed"] = follow_reverts(drafts, other, recs, cluster_of, revert_conflicts)
    # 3e. core audit + strays with no structural link to the feature's core
    n_before = sum(len(d.shas) for d in drafts)
    drafts, demoted = prune_unlinked_related(drafts, other, recs, cluster_of)
    stats["pruned_related"] = n_before - sum(len(d.shas) for d in drafts)
    stats["core_demoted"] = demoted
    stats["revert_followed"] += follow_reverts(drafts, other, recs, cluster_of, revert_conflicts)

    # 4. structural tests: infra noise is not a feature; buckets / glued names / oversized -> split
    common3 = _common_dirs(recs, depth=3)
    hubs = clustering.hub_files(records, clustering.Params())
    scattered: list[str] = []            # pre-clusters a *model* split separated (R05 F-029)
    final: list[FeatureDraft] = []
    for d in drafts:
        kind = bucket_kind(d, recs, common3, hubs)
        # "glued": only with a structural gap in the core (R05 ruling on F-022)
        if kind == "infra":
            for s in d.shas:
                other[s] = recs[s].get("area") or "misc"
            stats.setdefault("demoted_infra", []).append(f"{d.name} ({len(d.shas)})")
            print(f"  [infra] {d.name!r} ({len(d.shas)}) is CI/version noise -> other", flush=True)
        elif (len(d.shas) > MAX_FEATURE_COMMITS
              or (len(d.shas) > MAX_FEATURE_COMMITS_HARD and _area_share(recs, d.shas) < BUCKET_AREA_SHARE)
              or kind in ("bucket", "glued")):
            reason = "too big" if len(d.shas) > MAX_FEATURE_COMMITS_HARD and kind not in ("bucket", "glued") else kind
            stats.setdefault("forced_splits", []).append(f"{d.name} ({reason})")
            parts, u, how = split_big(cfg, d, recs, other, cluster_of, atomic=False, scattered=scattered)
            spend(u)
            usage["calls"] += u.get("calls", 1)
            stats.setdefault("splits", []).append({"name": d.name, "size": len(d.shas),
                                                   "parts": len(parts), "how": how, "why": reason})
            final.extend(parts)
        else:
            final.append(d)

    stats["clusters_scattered_by_split"] = sorted(set(scattered))
    # 5. split parts may still carry stray members
    final, demoted = prune_unlinked_related([d for d in final if d.shas], other, recs, cluster_of)
    stats["core_demoted"] += demoted
    stats["revert_followed"] += follow_reverts([d for d in final if d.shas], other, recs, cluster_of, revert_conflicts)
    drafts = [d for d in final if d.shas]
    drafts.sort(key=lambda d: (recs[d.shas[0]].get("committed_at", ""), d.shas[0]))
    # 6. a whole series that dropped into other gets one explicit decision
    report, u = rescue_stranded_series(cfg, drafts, other, recs, cmap, common3, hubs)
    spend(u)
    usage["calls"] += u.get("calls", 0)
    stats["rescued_series"] = report
    stats["revert_followed"] += follow_reverts([d for d in drafts if d.shas], other, recs, cluster_of, revert_conflicts)
    stats["revert_cluster_conflicts"] = sorted(set(revert_conflicts))
    drafts = [d for d in drafts if d.shas]
    drafts.sort(key=lambda d: (recs[d.shas[0]].get("committed_at", ""), d.shas[0]))
    micro, u = assign_small_features(cfg, drafts, other, recs, cmap)
    spend(u)
    usage["calls"] += u.get("calls", 0)
    stats["small_features"] = micro
    drafts = [d for d in drafts if d.shas]
    drafts.sort(key=lambda d: (recs[d.shas[0]].get("committed_at", ""), d.shas[0]))
    stats.update({"features": len(drafts), "other_commits": len(other),
                  "final_other_ratio": round(len(other) / len(records), 3) if records else 0.0, **usage})
    return ClusterResult(features=drafts, other=other, stats=stats,
                         cluster_map={c.cluster_id: c.shas for c in clusters})


def _common_areas(recs: dict[str, dict], frac: float = 0.12) -> set[str]:
    """Area *keys* carried by a large share of commits (AMD, NVIDIA, BACKEND ...):
    sharing them is not evidence of the same theme."""
    n = len(recs)
    if n < 50:
        return set()
    df: dict[str, int] = {}
    for r in recs.values():
        k = area_key(r.get("area"))
        if k:
            df[k] = df.get(k, 0) + 1
    return {k for k, c in df.items() if c >= frac * n}


def _common_dirs(recs: dict[str, dict], frac: float = 0.2, depth: int = 2) -> set[str]:
    """Directories touched by a large share of commits (python/triton, python/test,
    lib/Dialect ...).  Sharing them says nothing about 'same work'."""
    n = len(recs)
    if n < 50:            # heuristic is meaningless on tiny sets (unit tests, small ranges)
        return set()
    df: dict[str, int] = {}
    for r in recs.values():
        for k in {clustering._dir_key(f["path"], depth) for f in r.get("files", [])}:
            df[k] = df.get(k, 0) + 1
    return {k for k, c in df.items() if c >= frac * n}


def _dir_sig(d: FeatureDraft, recs: dict[str, dict], common: set[str], depth: int = 2) -> set[str]:
    return {clustering._dir_key(f["path"], depth) for s in d.shas
            for f in recs.get(s, {}).get("files", [])} - common


def _related(a: FeatureDraft, b: FeatureDraft, recs: dict[str, dict],
             common: set[str] | None = None) -> bool:
    """Coherence check before merging two drafts: they must share at least two
    *specific* depth-3 directories (e.g. ``third_party/nvidia/lib/TritonNVIDIAGPUToLLVM``),
    or one such directory plus one specific [Area].  Vendor-level directories such as
    ``third_party/amd`` are touched by every AMD PR and do not count."""
    common = common if common is not None else _common_dirs(recs, depth=3)
    sa, sb = _dir_sig(a, recs, common, 3), _dir_sig(b, recs, common, 3)
    shared = sa & sb
    if len(shared) >= 2:
        return True
    if shared and ((_areas_of(a, recs) & _areas_of(b, recs)) - _common_areas(recs)):
        return True
    return False


_STOP = {"and", "the", "of", "for", "in", "与", "和", "improvements", "improvement", "support",
         "updates", "update", "fixes", "fix", "enhancements", "enhancement", "handling", "处理",
         "改进", "修复", "支持", "更新", "增强", "changes", "变更"}


def _name_tokens(name: str) -> set[str]:
    return {t for t in re.split(r"[^\w]+", name.lower()) if t and t not in _STOP}


def name_similarity(a: str, b: str) -> float:
    ta, tb = _name_tokens(a), _name_tokens(b)
    return len(ta & tb) / len(ta | tb) if (ta | tb) else 0.0


def candidate_duplicates(drafts: list[FeatureDraft], recs: dict[str, dict]) -> list[tuple[int, int, str]]:
    """Pairs that look like the same theme: similar names, or a real overlap of
    specific (non-common) depth-3 directories.  Sharing an [Area] tag alone is NOT a
    candidate: that paired every NVIDIA draft with every other one (R01 review)."""
    common = _common_dirs(recs, depth=3)
    sigs = [_dir_sig(d, recs, common, 3) for d in drafts]
    out: list[tuple[int, int, str]] = []
    for i in range(len(drafts)):
        for j in range(i + 1, len(drafts)):
            inter = sigs[i] & sigs[j]
            union = sigs[i] | sigs[j]
            jac = len(inter) / len(union) if union else 0.0
            nsim = name_similarity(drafts[i].name, drafts[j].name)
            if (inter and jac >= 0.35) or (len(inter) >= 3 and jac >= 0.15) or nsim >= 0.5:
                why = (f"名称相似 {nsim:.2f}" if nsim >= 0.5
                       else "共同目录 " + ", ".join(sorted(inter)[:4]))
                out.append((i, j, why))
    return out


def _areas_of(d: FeatureDraft, recs: dict[str, dict]) -> set:
    return {area_key(recs.get(s, {}).get("area")) for s in d.shas} - {None}


def _apply_ops(ops: list[dict], drafts: list[FeatureDraft], other: dict[str, str],
               recs: dict[str, dict], sha12: dict[str, str]) -> tuple[list[FeatureDraft], dict[str, str]]:
    """Apply self-check ops.  Indices are resolved to objects *before* any mutation so
    that a merge (which removes entries) cannot invalidate later ops.  Merges are only
    allowed for pairs that are candidate duplicates (similar names or shared specific
    directories); invalid ops are dropped instead of failing the whole run."""
    def _d(i) -> FeatureDraft | None:
        return drafts[i] if isinstance(i, int) and 0 <= i < len(drafts) else None

    merges: list[tuple[list[FeatureDraft], str, str]] = []
    renames: list[tuple[FeatureDraft, str, str]] = []
    splits: list[tuple[FeatureDraft, list[str], str, str, str]] = []
    common = _common_dirs(recs, depth=3)
    allowed_pairs: set[tuple[int, int]] = {(i, j) for i, j, _ in candidate_duplicates(drafts, recs)}
    for op in ops:
        kind = op.get("op")
        if kind == "merge":
            targets = [d for d in (_d(i) for i in op.get("features", [])) if d]
            if len(targets) < 2:
                continue
            base = targets[0]
            idxs = [drafts.index(t) for t in targets]
            coherent = []
            acc = set(base.shas)
            for t, k in zip(targets[1:], idxs[1:]):
                pair = (min(idxs[0], k), max(idxs[0], k))
                if len(acc | set(t.shas)) > MAX_FEATURE_COMMITS_HARD:
                    print(f"  [selfcheck] merge rejected (would exceed {MAX_FEATURE_COMMITS_HARD} "
                          f"commits): {base.name!r} <- {t.name!r}", flush=True)
                    continue
                # "same [Area]" is deliberately NOT a merge reason: AMD/NVIDIA tags sit below
                # the common-area threshold, so it let any two NVIDIA drafts merge (R01).
                if pair in allowed_pairs or _related(base, t, recs, common) or \
                        name_similarity(base.name, t.name) >= 0.5:
                    coherent.append(t)
                    acc |= set(t.shas)
                else:
                    print(f"  [selfcheck] merge rejected (unrelated): {base.name!r} <- {t.name!r}",
                          flush=True)
            targets = [base] + coherent
            if len(targets) >= 2:
                merges.append((targets, str(op.get("name") or base.name),
                               str(op.get("definition") or base.definition)))
        elif kind == "rename":
            d = _d(op.get("feature"))
            if d and op.get("name"):
                renames.append((d, str(op["name"]), str(op.get("definition") or d.definition)))
        elif kind == "split":
            print("  [selfcheck] split op ignored (splits go through split_clusters / split_big)",
                  flush=True)

    for src, moving_list, name, definition, kind in splits:
        moving = set(moving_list)
        src.shas = [s for s in src.shas if s not in moving]
        src.core = {c for c in src.core if sha12.get(c) not in moving}
        drafts.append(FeatureDraft(name=name, definition=definition, kind=kind,
                                   confidence=max(0.0, src.confidence - 0.1),
                                   shas=sorted(moving, key=lambda s: (recs[s].get("committed_at", ""), s)),
                                   core={s[:12] for s in moving}, cluster_ids=list(src.cluster_ids)))
    for d, name, definition in renames:
        d.name, d.definition = name, definition
    for targets, name, definition in merges:
        first = targets[0]
        first.shas = sorted({s for t in targets for s in t.shas},
                            key=lambda s: (recs[s].get("committed_at", ""), s))
        first.core = {s[:12] for t in targets for s in t.shas if s[:12] in t.core}
        first.cluster_ids = [c for t in targets for c in t.cluster_ids]
        first.confidence = min(t.confidence for t in targets)
        first.name, first.definition = name, definition
        for t in targets[1:]:
            drafts.remove(t)
    drafts = [d for d in drafts if d.shas]
    return drafts, other


def merge_same_name(drafts: list[FeatureDraft], recs: dict[str, dict]) -> list[FeatureDraft]:
    """Merge drafts whose names are (near-)identical.  From a reader's point of view
    two features with the same name are one feature; the self-check does not always
    do it, so do it deterministically."""
    groups: dict[str, FeatureDraft] = {}
    out: list[FeatureDraft] = []
    common = _common_dirs(recs, depth=3)
    for d in drafts:
        key = " ".join(sorted(_name_tokens(d.name))) or d.name.lower()
        twin = groups.get(key)
        if twin is None:
            # Near-identical names ("NVIDIA Rubin and Blackwell support" vs "NVIDIA
            # Blackwell/Rubin Hardware Support", similarity 0.75) are one feature; a merely
            # similar name (>= 0.7) also merges when the two share specific directories.
            def _twin(g: FeatureDraft, d: FeatureDraft = d) -> bool:
                ns = name_similarity(g.name, d.name)
                return ns >= 0.8 or (ns >= 0.7 and _related(g, d, recs, common))

            twin = next((g for g in out if _twin(g)), None)
            key = next((k for k, v in groups.items() if v is twin), key) if twin else key
        if twin is not None:
            g = twin
            g.shas = sorted(set(g.shas) | set(d.shas), key=lambda s: (recs[s].get("committed_at", ""), s))
            g.core |= d.core
            g.cluster_ids = list(dict.fromkeys(g.cluster_ids + d.cluster_ids))
            g.confidence = min(g.confidence, d.confidence)
            if len(d.definition) > len(g.definition):
                g.definition = d.definition
            print(f"  [same-name] merged {d.name!r} into {g.name!r}", flush=True)
        else:
            groups[key] = d
            out.append(d)
    return out


def top_similar_pairs(drafts: list[FeatureDraft], recs: dict[str, dict], max_pairs: int = 40
                      ) -> list[tuple[int, int, float, str]]:
    """Most similar feature pairs by a combined score (name tokens, specific dirs, areas)."""
    common_d = _common_dirs(recs)
    common_a = _common_areas(recs)
    sigs = [_dir_sig(d, recs, common_d) for d in drafts]
    areas = [{area_key(recs.get(s, {}).get("area")) for s in d.shas} - {None} - common_a for d in drafts]
    out = []
    for i in range(len(drafts)):
        for j in range(i + 1, len(drafts)):
            nsim = name_similarity(drafts[i].name, drafts[j].name)
            inter, union = sigs[i] & sigs[j], sigs[i] | sigs[j]
            dj = len(inter) / len(union) if union else 0.0
            aj = len(areas[i] & areas[j]) / len(areas[i] | areas[j]) if (areas[i] | areas[j]) else 0.0
            score = 2.0 * nsim + dj + 0.5 * aj
            if score >= 0.5 and (nsim > 0 or inter or (areas[i] & areas[j])):
                out.append((i, j, score, f"名称相似 {nsim:.2f}；共同目录 {', '.join(sorted(inter)[:3]) or '-'}；"
                                        f"共同 area {', '.join(sorted(areas[i] & areas[j])[:2]) or '-'}"))
    out.sort(key=lambda t: -t[2])
    return out[:max_pairs]


def dedup_pass(cfg: ProjectConfig, drafts: list[FeatureDraft], recs: dict[str, dict],
               pairs: list[tuple[int, int, float, str]]) -> tuple[int, dict]:
    """One call: for each candidate pair decide merge / keep.  Returns (merges applied, usage)."""
    items = [f"({i}, {j}) 证据：{why}\n    A: {_render_draft(drafts[i], recs, i)}\n    B: {_render_draft(drafts[j], recs, j)}"
             for i, j, _, why in pairs]
    prompt = ("下面是若干对疑似重复的特性。逐对判断：两者是否描述同一个主题（同一能力或同一改造）？"
              "只有当它们明显是同一件事时才合并；主题相近但可以独立存在的（例如同一模块的两个不同改造）保持分开。\n\n"
              '输出 JSON：{"decisions": [{"pair": [i, j], "merge": true|false}]}\n\n' + "\n\n".join(items))
    data, res = chat_json([{"role": "system", "content": _SYSTEM}, {"role": "user", "content": prompt}],
                          model=MODEL_PRO, max_tokens=8000)
    LAST_RAW.append(res.content)
    decisions = (data or {}).get("decisions") or []  # type: ignore[union-attr]
    to_merge: list[tuple[int, int]] = []
    for dcn in decisions:
        pr = dcn.get("pair") if isinstance(dcn, dict) else None
        if dcn.get("merge") and isinstance(pr, list) and len(pr) == 2 and all(isinstance(x, int) for x in pr):
            to_merge.append((pr[0], pr[1]))
    # apply by object reference, largest index first
    applied = 0
    for i, j in sorted(to_merge, key=lambda t: -max(t)):
        if 0 <= i < len(drafts) and 0 <= j < len(drafts) and i != j:
            a, b = drafts[i], drafts[j]
            a.shas = sorted(set(a.shas) | set(b.shas), key=lambda s: (recs[s].get("committed_at", ""), s))
            a.core |= b.core
            a.cluster_ids = list(dict.fromkeys(a.cluster_ids + b.cluster_ids))
            a.confidence = min(a.confidence, b.confidence)
            print(f"  [dedup] merged {b.name!r} into {a.name!r}", flush=True)
            drafts.remove(b)
            applied += 1
    return applied, {"prompt_tokens": res.usage.get("prompt_tokens", 0),
                     "completion_tokens": res.usage.get("completion_tokens", 0),
                     "calls": 1 + res.truncation_retries}


# --------------------------------------------------------------------------- deterministic clean-up

_REVERT_RE = re.compile(r"^\s*(?:\[[^\]]+\]\s*)*(re-?vert|re-?land|re-?apply|partially\s+re-?vert)\b", re.I)
GRAB_BAG_MIN_SPLIT = 6     # a catch-all smaller than this is demoted instead of split
BIG_FEATURE_REVIEW = 30     # the self-check must give an explicit verdict on every feature above this


def _norm_title(t: str) -> str:
    t = re.sub(r"\s*\(#\d+\)\s*$", "", (t or "").strip())
    t = re.sub(r"^(?:\[[^\]]+\]\s*)+", "", t)
    return re.sub(r"\s+", " ", t).lower()


def revert_index(recs: dict[str, dict]) -> tuple[dict[int, str], dict[str, str]]:
    """Indexes to find the commit a revert acts on: by its PR number and by its description."""
    by_pr: dict[int, str] = {}
    by_desc: dict[str, str] = {}
    for sha, r in recs.items():
        if r.get("pr"):
            by_pr.setdefault(int(r["pr"]), sha)
        k = _norm_title(r.get("desc") or r.get("title") or "")
        if k:
            by_desc.setdefault(k, sha)
    return by_pr, by_desc


def revert_target(rec: dict, by_pr: dict[int, str], by_desc: dict[str, str]) -> str | None:
    """The commit a revert / reland / reapply acts on, or None.  Most upstream reverts quote
    the original title (``Revert "[AMD] foo (#101)"``) instead of citing its PR number."""
    title = rec.get("title") or ""
    if not _REVERT_RE.match(title):
        return None
    refs = [int(x) for x in re.findall(r"#(\d+)", title) if int(x) != rec.get("pr")]
    if refs and refs[0] in by_pr:
        return by_pr[refs[0]]
    for quoted in re.findall(r'"([^"]+)"', title):
        k = _norm_title(quoted)
        if k in by_desc and by_desc[k] != rec.get("sha"):      # never the revert itself
            return by_desc[k]
    return None


def follow_reverts(drafts: list[FeatureDraft], other: dict[str, str], recs: dict[str, dict],
                  cluster_of: dict[str, str] | None = None, conflicts: list[str] | None = None) -> int:
    """A revert / reland / reapply commit belongs where the commit it acts on belongs.
    Pre-clusters stay atomic: the revert's cluster-mates that sit in the same place
    move along (R05 F-029: one revert was pulled out of its cluster)."""
    owner: dict[str, int | None] = {}
    for i, d in enumerate(drafts):
        for sha in d.shas:
            owner[sha] = i
    for sha in other:
        owner.setdefault(sha, None)
    mates: dict[str, list[str]] = defaultdict(list)
    if cluster_of:
        for s, cid in cluster_of.items():
            mates[cid].append(s)
    by_pr, by_desc = revert_index(recs)
    targets = {sha: revert_target(r, by_pr, by_desc) for sha, r in recs.items() if sha in owner}
    # reverts of one pre-cluster that point at different places cannot travel together with
    # their mates: they move alone (run R06-I ping-ponged two such reverts four times)
    conflict: set[str] = set()
    if cluster_of:
        by_c: dict[str, set[str]] = defaultdict(set)
        for sha, orig in targets.items():
            if orig and orig != sha and orig in owner and sha in cluster_of:
                by_c[cluster_of[sha]].add(owner[orig])
        conflict = {sha for sha, orig in targets.items() if orig and orig != sha and orig in owner
                    and sha in cluster_of and len(by_c[cluster_of[sha]]) > 1}
    moved = 0
    for sha, r in recs.items():
        if sha not in owner:
            continue
        orig = targets[sha]
        if not orig or orig == sha or orig not in owner or owner[orig] == owner[sha]:
            continue
        group = [sha] + [x for x in mates[cluster_of[sha]] if x != sha and owner.get(x) == owner[sha]] \
            if cluster_of and sha in cluster_of and sha not in conflict else [sha]
        for x in group:
            src = next((d for d in drafts if x in d.shas), None)
            if src is not None:
                src.shas = [y for y in src.shas if y != x]
                src.core.discard(x[:12])
            other.pop(x, None)
            owner[x] = owner[orig]
        target = owner[orig]
        if target is None:
            for x in group:
                other[x] = recs[x].get("area") or "misc"
            print(f"  [revert] {sha[:12]} (+{len(group) - 1} mates) follows {orig[:12]} -> other", flush=True)
        else:
            t = drafts[target]
            t.shas = sorted(set(t.shas) | set(group), key=lambda x: (recs[x].get("committed_at", ""), x))
            print(f"  [revert] {sha[:12]} (+{len(group) - 1} mates) follows {orig[:12]} -> {t.name!r}", flush=True)
        if sha in conflict and conflicts is not None and cluster_of[sha] not in conflicts:
            conflicts.append(cluster_of[sha])
            print(f"  [revert] {sha[:12]}: its pre-cluster {cluster_of[sha]} holds reverts of different "
                  f"features -> reverts move alone", flush=True)
        moved += 1
    return moved


def _core_sig(core: list[str], recs: dict[str, dict], common_a: set[str]):
    """Signature of a set of commits (a feature's core): depth-3 directories, files and
    specific [Area] keys."""
    cdirs: set[str] = set()
    cfiles: set[str] = set()
    careas: set[str] = set()
    for s in core:
        r = recs[s]
        cdirs |= {clustering._dir_key(f["path"], 3) for f in r.get("files", [])}
        cfiles |= {f["path"] for f in r.get("files", [])}
        careas.add(area_key(r.get("area")))
    careas -= {None}
    careas -= common_a
    return core, cdirs, cfiles, careas


def _link_score(sha: str, sig, recs: dict[str, dict], common: set[str], hubs: set[str]) -> int:
    """Structural evidence that ``sha`` belongs to the feature whose core signature is ``sig``:
    2 per shared specific directory, 3 per shared non-hub file, 1 for a shared specific [Area]."""
    _, cdirs, cfiles, careas = sig
    r = recs[sha]
    dirs_s = {clustering._dir_key(f["path"], 3) for f in r.get("files", [])}
    files_s = {f["path"] for f in r.get("files", [])}
    return (2 * len((dirs_s & cdirs) - common) + 3 * len((files_s & cfiles) - hubs)
            + (1 if {area_key(r.get("area"))} & careas else 0))


def _audit_core(d: FeatureDraft, recs: dict[str, dict], common: set[str], common_a: set[str],
                hubs: set[str]) -> int:
    """A core commit with no structural link to the *other* core commits is a stray the model
    marked core (R03: tt.ptr address-space change inside an AMD LDS feature): demote it."""
    core = [s for s in d.shas if s[:12] in d.core]
    demoted = 0
    if len(core) >= 3:
        for s in core:
            others = _core_sig([x for x in core if x != s], recs, common_a)
            if _link_score(s, others, recs, common, hubs) == 0:
                d.core.discard(s[:12])
                demoted += 1
                print(f"  [core] {d.name!r}: {s[:12]} shares nothing with the other core commits -> related",
                      flush=True)
    return demoted


def unlinked_members(d: FeatureDraft, recs: dict[str, dict], common: set[str],
                     common_a: set[str], hubs: set[str]) -> list[str]:
    """Related members of ``d`` with no structural link to any core commit.  Revert/reland
    commits are exempt (they follow the commit they act on)."""
    core = [s for s in d.shas if s[:12] in d.core]
    if not core or len(core) == len(d.shas):
        return []
    sig = _core_sig(core, recs, common_a)
    return [s for s in d.shas
            if s not in core and not _REVERT_RE.match(recs[s].get("title") or "")
            and _link_score(s, sig, recs, common, hubs) == 0]


def prune_unlinked_related(drafts: list[FeatureDraft], other: dict[str, str],
                           recs: dict[str, dict], cluster_of: dict[str, str] | None = None
                           ) -> tuple[list[FeatureDraft], int]:
    """Strays the model parked on a feature (no structural link to its core) are re-homed
    to the feature whose core they *are* linked to, or sent to other when none is.
    Pre-clusters stay atomic (``cluster_of``: sha -> pre-cluster id): a member whose
    cluster-mate stays in the feature stays too, and a dropped cluster moves as a unit.
    Returns (drafts, number of core commits demoted to related)."""
    common = _common_dirs(recs, depth=3)
    common_a = _common_areas(recs)
    hubs = clustering.hub_files(list(recs.values()), clustering.Params())
    demoted = sum(_audit_core(d, recs, common, common_a, hubs) for d in drafts)
    sigs = [_core_sig([s for s in d.shas if s[:12] in d.core], recs, common_a) for d in drafts]
    order = lambda x: (recs[x].get("committed_at", ""), x)  # noqa: E731
    mates: dict[str, list[str]] = defaultdict(list)
    if cluster_of:
        for s, cid in cluster_of.items():
            mates[cid].append(s)
    out: list[FeatureDraft] = []
    for i, d in enumerate(drafts):
        drop = set(unlinked_members(d, recs, common, common_a, hubs))
        if cluster_of:
            # keep a member whose pre-cluster (mates inside this feature) is otherwise kept
            for s in sorted(drop):
                kept_mates = [x for x in mates[cluster_of[s]] if x != s and x in d.shas and x not in drop]
                if kept_mates:
                    drop.discard(s)
        done: set[str] = set()
        for s in sorted(drop):
            if s in done:
                continue
            group = ([s] + [x for x in mates[cluster_of[s]] if x in drop and x != s]) if cluster_of else [s]
            done.update(group)
            scores = sorted(((_link_score(s, sigs[j], recs, common, hubs), j) for j in range(len(drafts)) if j != i),
                            reverse=True)
            # re-home only on a *file* link (score >= 3) and only when no second feature ties:
            # "the same backend directory" is not a theme (runs G/H/I re-homed the same two
            # commits to three different features)
            best_score, j = scores[0] if scores else (0, -1)
            tied = len(scores) >= 2 and scores[1][0] == best_score
            if best_score >= 3 and not tied:
                drafts[j].shas = sorted(set(drafts[j].shas) | set(group), key=order)
                print(f"  [prune] {d.name!r}: {s[:12]} (+{len(group) - 1} cluster-mates) re-homed -> {drafts[j].name!r}",
                      flush=True)
            else:
                for x in group:
                    other[x] = recs[x].get("area") or "misc"
                print(f"  [prune] {d.name!r}: {s[:12]} (+{len(group) - 1} cluster-mates) not linked to any "
                      f"feature core -> other", flush=True)
        d.shas = [x for x in d.shas if x not in drop]
        d.core -= {x[:12] for x in drop}
        if d.shas:
            out.append(d)
    return out, demoted


# --------------------------------------------------------------------------- structural tests

_INFRA_PATH = re.compile(r"(^\.github/|^docs/|\.md$|\.rst$|^cmake/[^/]*(-info|-version)[^/]*\.json$"
                         r"|(^|/)CMakeLists\.txt$|(^|/)VERSION$|\.ya?ml$)")
_JOINT_NAME = re.compile(r"\s&\s|,\s|\sand\s")   # "A & B", "A, B", "A and B": two themes in one name
JOINT_NAME_MIN = 15                              # ... in a feature this large -> split


_CI_TEST_ONLY = re.compile(r"^(\.github/|docs/|python/test/|test/|unittest/|benchmarks/|cmake/|bin/|"
                           r"python/tutorials/|python/examples/|examples/|third_party/[^/]+/(python/)?tests?/)"
                           r"|^python/triton/(_internal_testing|_test_runner|_compile_warmup\w*)\.py$"
                           r"|(^|/)(Makefile|conftest\.py|CMakeLists\.txt|VERSION|pytest\.ini)$|\.(md|rst|ya?ml|txt|json|ini|toml)$")


def _ci_test_only(rec: dict) -> bool:
    """Every file of the commit is CI, test, docs or build machinery."""
    files = rec.get("files") or []
    return all(_CI_TEST_ONLY.match(f["path"]) for f in files) if files else True


def _infra_only(rec: dict) -> bool:
    files = rec.get("files") or []
    return bool(files) and all(_INFRA_PATH.search(f["path"]) or f["path"].endswith(".txt") for f in files)


BUCKET_AREA_SHARE = 0.4      # this share of one non-common [Area] tag vetoes "bucket"


def _area_share(recs: dict[str, dict], shas: list[str]) -> float:
    """Largest share of commits carrying the same non-common [Area] key."""
    common_a = _common_areas(recs)
    counts: dict[str, int] = defaultdict(int)
    for s in shas:
        k = area_key(recs.get(s, {}).get("area"))
        if k and k not in common_a:
            counts[k] += 1
    return max(counts.values(), default=0) / len(shas) if shas else 0.0


NAMED_BUCKET_MIN = 15        # size from which a catch-all *name* is acted upon (R05 F-025)
NAMED_BUCKET_CORE_DIRS = 4   # ... when the core spans at least this many non-common source dirs
GLUED_NAME_MIN = 15          # "A & B" names: split only with a structural gap in the core (R05 F-022)
INFRA_CATEGORY_SHARE = 0.6   # phase-1 infra_docs_tests share that makes a feature infra noise


def _core_dirs(d: FeatureDraft, recs: dict[str, dict], common: set[str]) -> set[str]:
    """Depth-3 source directories of the core commits (tests, docs and common dirs excluded)."""
    out: set[str] = set()
    for s in d.shas:
        if s[:12] not in d.core:
            continue
        for f in recs[s].get("files", []):
            if clustering._is_test_path(f["path"]):
                continue
            k = clustering._weak_key(f["path"])
            if k and k not in common:
                out.add(k)
    return out


def _core_components(d: FeatureDraft, recs: dict[str, dict], common: set[str], common_a: set[str],
                     hubs: set[str]) -> int:
    """Connected components of the core under 'shares a non-hub file or a specific directory'."""
    core = [s for s in d.shas if s[:12] in d.core]
    if len(core) < 2:
        return len(core)
    parent = {s: s for s in core}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(core):
        for b in core[i + 1:]:
            if _link_score(a, _core_sig([b], recs, common_a), recs, common, hubs) >= 2:
                parent[find(a)] = find(b)
    return len({find(x) for x in core})


def bucket_kind(d: FeatureDraft, recs: dict[str, dict], common: set[str], hubs: set[str]) -> str | None:
    """Structural tests on a feature (R05 approved wording):
    ``infra``  - at least half of the commits touch only CI / docs / version files, or at
                 least ``INFRA_CATEGORY_SHARE`` of them are phase-1 ``infra_docs_tests``:
                 build / test noise, not a feature;
    ``bucket`` - (a) at least 10 commits, under 10% of the pairs share a specific dir or a
                 non-hub file, and no dominant non-common [Area] tag (a sanitizer series
                 spread over the tree is not a bucket); or (b) the name is a catch-all
                 ("... fixes and cleanup"), >= ``NAMED_BUCKET_MIN`` commits, the core spans
                 >= ``NAMED_BUCKET_CORE_DIRS`` non-common source dirs and no dominant
                 non-common [Area] tag;
    ``glued``  - "A & B" / "A, B" / "A and B" name, >= ``GLUED_NAME_MIN`` commits and the
                 core splits into >= 2 components with no shared file / dir between them."""
    shas = d.shas
    if len(shas) >= 4 and (sum(1 for s in shas if _infra_only(recs[s])) >= 0.5 * len(shas)
                           or sum(1 for s in shas if (recs[s].get("phase1") or {}).get("category")
                                  == "infra_docs_tests") >= INFRA_CATEGORY_SHARE * len(shas)):
        return "infra"
    common_a = _common_areas(recs)
    if len(shas) >= 10:
        sigs = [({clustering._weak_key(f["path"]) for f in recs[s].get("files", [])} - {None} - common,
                 {f["path"] for f in recs[s].get("files", [])}) for s in shas]
        linked = total = 0
        for i in range(len(shas)):
            for j in range(i + 1, len(shas)):
                total += 1
                if (sigs[i][0] & sigs[j][0]) or ((sigs[i][1] & sigs[j][1]) - hubs):
                    linked += 1
        if total and linked / total < 0.10 and _area_share(recs, shas) < BUCKET_AREA_SHARE:
            return "bucket"
    if (len(shas) >= NAMED_BUCKET_MIN and _GRAB_BAG_NAME.search(d.name)
            and _area_share(recs, shas) < BUCKET_AREA_SHARE and len(_core_dirs(d, recs, common)) >= NAMED_BUCKET_CORE_DIRS):
        return "bucket"
    if (len(shas) >= GLUED_NAME_MIN and _JOINT_NAME.search(d.name) and d.core
            and _core_components(d, recs, common, common_a, hubs) >= 2):
        return "glued"
    return None


LINK_PAIR_MIN_WEIGHT = 1.3    # one edge this strong = several shared files, or a file and an issue
LINK_PAIR_MIN_EDGES = 4       # ... or at least this many edges between the two clusters ...
LINK_PAIR_MIN_DENSITY = 0.2   # ... that are dense relative to the cluster sizes
LINK_PAIR_MAX = 20            # bound on pairwise judgments per range (one call; in R04's three
                               # benchmark runs the judge found 0 same-theme pairs among 180)
LINK_PAIR_BATCH = 20          # pairs per call


def link_candidates(drafts: list[FeatureDraft], other: dict[str, str], cmap: dict[str, clustering.Cluster],
                    links: dict) -> list[tuple[str, str, dict]]:
    """Linked cluster pairs that ended up in different places (two features, or a feature
    and other), strongest structural evidence first, at most ``LINK_PAIR_MAX``."""
    holders: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(drafts):
        for cid in d.cluster_ids:
            holders[cid].append(i)

    def place(cid: str):
        """(ok, feature index or None for other); not ok when the cluster is split over
        several features."""
        hs = holders.get(cid, [])
        if len(hs) == 1:
            return True, hs[0]
        if not hs and all(s in other for s in cmap[cid].shas):
            return True, None
        return False, None

    out = []
    for (a, b), e in links.items():
        if a not in cmap or b not in cmap:
            continue
        oka, pa = place(a)
        okb, pb = place(b)
        if not (oka and okb) or pa == pb:
            continue
        dense = e["edges"] / (len(cmap[a].shas) * len(cmap[b].shas))
        if e["max_weight"] < LINK_PAIR_MIN_WEIGHT and not (e["edges"] >= LINK_PAIR_MIN_EDGES and dense >= LINK_PAIR_MIN_DENSITY):
            continue
        out.append((a, b, e))
    out.sort(key=lambda x: (-round(x[2]["max_weight"], 2), -x[2]["edges"], x[0], x[1]))
    return out[:LINK_PAIR_MAX]


def _pair_prompt(items: list[tuple[str, str, dict, int | None, int | None]],
                 drafts: list[FeatureDraft], cmap: dict, recs: dict[str, dict]) -> str:
    def where(cid: str, di: int | None) -> str:
        if di is None:
            return "other（未归属）"
        d = drafts[di]
        return f"特性 {d.name!r}（{len(d.shas)} 个 commit）：{d.definition}"

    parts = []
    for a, b, e, ia, ib in items:
        parts.append(
            f"对 ({a}, {b})：强边 {e['edges']} 条（最强 {e['max_weight']:.2f}）"
            + (f"，共享 {', '.join(e['files'][:3])}" if e["files"] else "") + "\n"
            f"  簇 {a}（{len(cmap[a].shas)} 个 commit）→ {where(a, ia)}\n"
            + "\n".join("    " + ln for ln in clustering.render_cluster(cmap[a], recs, 6).splitlines()[1:]) + "\n"
            f"  簇 {b}（{len(cmap[b].shas)} 个 commit）→ {where(b, ib)}\n"
            + "\n".join("    " + ln for ln in clustering.render_cluster(cmap[b], recs, 6).splitlines()[1:]))
    return ("下面是若干对候选簇。每一对的成员都共同改过同一个非测试、非枢纽文件（结构证据），但分组时被放进了不同的"
            "位置。逐对判断：两者是否描述同一个主题（同一个能力或同一个改造），应该放进同一个特性？\n\n"
            "原则：\n"
            "- 结构证据只是必要条件：不同主题的 PR 也会碰同一个文件（同一个后端里的不同功能、同一个 pass 的不同改造、"
            "构建脚本被各种改动顺带修改）。\n"
            "- 同一系列的连续工作是同一主题：同一个功能的主 PR 和后续修复、同一个工具的多轮改进、同一个硬件能力的多个 PR，"
            "即使标题差别很大。\n"
            "- 拿不准时回答 false：宁可保留两个小特性，也不要合并成大杂烩。\n\n"
            '输出 JSON：{"decisions": [{"pair": ["c012", "c034"], "same_theme": true}, ...]}\n\n'
            + "\n\n".join(parts))


def _join_linked(drafts: list[FeatureDraft], other: dict[str, str], cmap: dict[str, clustering.Cluster],
                 same: set[frozenset[str]], recs: dict[str, dict]) -> tuple[int, int]:
    """Union-find over the pairs judged 'same theme'; every component that spans several
    places is moved (whole clusters) into the feature holding most of its commits.
    Returns (components joined, commits moved)."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for pr in same:
        a, b = sorted(pr)
        parent[find(a)] = find(b)
    comp: dict[str, list[str]] = defaultdict(list)
    for x in list(parent):
        comp[find(x)].append(x)
    holder = {cid: i for i, d in enumerate(drafts) for cid in d.cluster_ids}
    order = lambda x: (recs[x].get("committed_at", ""), x)  # noqa: E731
    joins = moved = 0
    for root, cids in sorted(comp.items()):
        in_features = [c for c in cids if c in holder]
        if not in_features or len({holder[c] for c in in_features}) == 1 and len(in_features) == len(cids):
            continue                                 # all in other, or all in one feature already
        sizes: dict[int, int] = defaultdict(int)
        for cid in in_features:
            sizes[holder[cid]] += len(cmap[cid].shas)
        target_di = max(sizes, key=lambda i: (sizes[i], len(drafts[i].shas), -i))
        t = drafts[target_di]
        for cid in sorted(cids):
            shas = cmap[cid].shas
            src_i = holder.get(cid)
            if src_i == target_di:
                continue
            moving = set(shas)
            if src_i is None:
                for s in shas:
                    other.pop(s, None)
            else:
                src = drafts[src_i]
                t.core |= {x[:12] for x in moving if x[:12] in src.core}
                src.core -= {x[:12] for x in moving}
                src.shas = [x for x in src.shas if x not in moving]
                src.cluster_ids = [c for c in src.cluster_ids if c != cid]
            t.shas = sorted(set(t.shas) | moving, key=order)
            t.cluster_ids.append(cid)
            moved += len(shas)
        print(f"  [links] {' + '.join(sorted(cids))} judged the same theme -> joined into {t.name!r}",
              flush=True)
        joins += 1
    return joins, moved


def resolve_linked_pairs(cfg: ProjectConfig, drafts: list[FeatureDraft], other: dict[str, str],
                         cmap: dict[str, clustering.Cluster], links: dict, recs: dict[str, dict]
                         ) -> tuple[dict, dict]:
    """The pairwise step for F-011: every linked cluster pair the grouping separated is
    asked 'same theme?' (strongest evidence first, bounded); 'yes' pairs are joined."""
    stats = {"link_pairs_candidates": 0, "link_pairs_judged": 0, "link_pairs_same": 0,
             "link_joins": 0, "link_moved_commits": 0}
    cands = link_candidates(drafts, other, cmap, links)
    stats["link_pairs_candidates"] = len(cands)
    if not cands:
        return {**stats, "judged": set()}, {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    holder = {cid: i for i, d in enumerate(drafts) for cid in d.cluster_ids}
    in_other = {cid for cid, c in cmap.items() if all(s in other for s in c.shas)}
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    same: set[frozenset[str]] = set()
    judged: set[frozenset[str]] = set()
    for i in range(0, len(cands), LINK_PAIR_BATCH):
        batch = cands[i:i + LINK_PAIR_BATCH]
        data, res = chat_json([{"role": "system", "content": _SYSTEM},
                               {"role": "user", "content": _pair_prompt(
                                   [(a, b, e, holder.get(a), holder.get(b)) for a, b, e in batch],
                                   drafts, cmap, recs)}],
                              model=MODEL_PRO, max_tokens=4000)
        LAST_RAW.append(res.content)
        usage["prompt_tokens"] += res.usage.get("prompt_tokens", 0)
        usage["completion_tokens"] += res.usage.get("completion_tokens", 0)
        usage["calls"] += 1 + res.truncation_retries
        said = set()
        for d in (data or {}).get("decisions") or []:  # type: ignore[union-attr]
            pr = d.get("pair") if isinstance(d, dict) else None
            if isinstance(pr, list) and len(pr) == 2:
                said.add(frozenset(str(x) for x in pr))
                if d.get("same_theme") is True:
                    same.add(frozenset(str(x) for x in pr))
        for a, b, _ in batch:
            judged.add(frozenset((a, b)))
        missing = [frozenset((a, b)) for a, b, _ in batch if frozenset((a, b)) not in said]
        if missing:
            print(f"  [links] {len(missing)} pair(s) without a decision -> treated as different", flush=True)
    stats["link_pairs_judged"] = len(judged)
    stats["link_pairs_same"] = len(same)
    joins, moved = _join_linked(drafts, other, cmap, same, recs)
    stats["link_joins"], stats["link_moved_commits"] = joins, moved
    return {**stats, "judged": judged}, usage


SPLIT_REQUEST_MIN = 6       # a requested cluster split below this size is not worth an LLM call


def _apply_split_requests(cfg: ProjectConfig, requests: list[dict], cmap: dict[str, clustering.Cluster],
                          drafts: list[FeatureDraft], other: dict[str, str], recs: dict[str, dict]
                          ) -> tuple[int, dict, list[str]]:
    """A cluster the grouping declared mixed (``split_clusters`` + reason) is split into
    sub-themes by the dedicated split call; the parts become features of their own (the
    pairwise de-duplication may attach them to relatives)."""
    done, usage, names = 0, {"prompt_tokens": 0, "completion_tokens": 0}, []
    for req in requests:
        cid = str(req.get("cluster", ""))
        c = cmap.get(cid)
        if c is None:
            continue
        di = next((i for i, d in enumerate(drafts) if cid in d.cluster_ids), None)
        if di is None:
            # the mixed cluster sits in other: split it all the same (R05 F-036 -- nanobind,
            # abi3 wheels, TheRock and NVIDIA lowering were dropped silently); parts become
            # features, what the model leaves unassigned stays in other
            moving = [s for s in c.shas if s in other]
            src = FeatureDraft(name=f"other ({cid})", definition="", kind="improvement",
                               confidence=0.6, shas=[], core=set(), cluster_ids=[])
        else:
            src = drafts[di]
            moving = [s for s in c.shas if s in src.shas]
        if len(moving) < 4:
            continue
        if len(moving) < SPLIT_REQUEST_MIN:
            # too small for a split worth an LLM call (the model returns singletons): the commits
            # become single-commit drafts; substantial ones stay features, the rest is merged
            # back or sent to other by dissolve_micro_features
            mset = set(moving)
            src.shas = [x for x in src.shas if x not in mset]
            src.core -= {x[:12] for x in mset}
            src.cluster_ids = [x for x in src.cluster_ids if x != cid]
            for x in moving:
                other.pop(x, None)
                r_ = recs[x]
                p1 = r_.get("phase1") or {}
                drafts.append(FeatureDraft(name=(r_.get("desc") or r_.get("title") or cid)[:80],
                                           definition=(p1.get("intent") or r_.get("desc") or r_["title"])[:120],
                                           kind=p1.get("category") if p1.get("category") in KINDS
                                           else "improvement", confidence=0.6, shas=[x], core={x[:12]}, cluster_ids=[cid]))
            names.append(f"{cid} -> {len(moving)} single-commit candidates")
            print(f"  [cluster-split] {cid} ({len(moving)} commits) is too small to split -> single-commit candidates",
                  flush=True)
            continue
        tmp = FeatureDraft(name=f"{src.name} ({cid})", definition=src.definition, kind=src.kind,
                           confidence=src.confidence, shas=moving,
                           core={s[:12] for s in moving if s[:12] in src.core}, cluster_ids=[cid])
        parts, u, how = split_big(cfg, tmp, recs, other, cluster_of=None, atomic=False)
        usage["prompt_tokens"] += u["prompt_tokens"]
        usage["completion_tokens"] += u["completion_tokens"]
        usage["calls"] = usage.get("calls", 0) + u.get("calls", 1)
        mset = set(moving)
        src.shas = [x for x in src.shas if x not in mset]
        src.core -= {x[:12] for x in mset}
        src.cluster_ids = [x for x in src.cluster_ids if x != cid]
        placed = {x for part in parts for x in part.shas}
        for x in placed:                      # a part takes its commits out of other
            other.pop(x, None)
        for part in parts:
            part.cluster_ids = [cid]
            drafts.append(part)
            names.append(f"{cid} -> {part.name} ({len(part.shas)})")
        done += 1
        print(f"  [cluster-split] {cid} ({len(moving)} commits, reason: {str(req.get('reason', ''))[:80]!r}) "
              f"-> {len(parts)} parts ({how})", flush=True)
    return done, usage, names


def _link_pairs(drafts: list[FeatureDraft], cmap: dict[str, clustering.Cluster],
                links: dict, skip: set[frozenset[str]] | None = None) -> list[tuple[int, int, float, str]]:
    """Feature pairs that contain clusters joined by strong edges but ended up in different
    features: evidence for the pairwise merge-or-keep judgment.  Pairs already judged
    'different theme' in the linked-pair step are not asked again."""
    counts: dict[str, int] = defaultdict(int)
    for d in drafts:
        for cid in d.cluster_ids:
            counts[cid] += 1
    holder = {cid: i for i, d in enumerate(drafts) for cid in d.cluster_ids}
    out = []
    seen: set[tuple[int, int]] = set()
    for (a, b), e in sorted(links.items(), key=lambda kv: (-round(kv[1]["max_weight"], 2), -kv[1]["edges"], kv[0])):
        if skip and frozenset((a, b)) in skip:
            continue
        if counts.get(a, 0) != 1 or counts.get(b, 0) != 1:
            continue
        ia, ib = holder.get(a), holder.get(b)
        if ia is None or ib is None or ia == ib or (min(ia, ib), max(ia, ib)) in seen:
            continue
        seen.add((min(ia, ib), max(ia, ib)))
        out.append((min(ia, ib), max(ia, ib), 3.0 + e["edges"],
                    f"强边 {e['edges']} 条" + (f"（共享 {', '.join(e['files'][:2])}）" if e["files"] else "")))
    return out


# --------------------------------------------------------------------------- stranded series

STRANDED_SERIES_MIN = 8     # commits of one series in other, with no feature covering it
MAX_RESCUES = 6              # bound on rescue calls per range


def _stranded_series(drafts: list[FeatureDraft], other: dict[str, str],
                     recs: dict[str, dict]) -> list[tuple[str, list[str]]]:
    """Series in ``other`` that no feature covers: (a) a distinctive [Area] tag that no
    feature core carries, (b) a specific depth-3 directory that no feature core touches
    (R03: 19 NVIDIA-lowering commits sharing LoadStoreOpToLLVM.cpp sat in other while
    'NVIDIA' itself was a covered tag).  Returns (label, commits)."""
    common_a = _common_areas(recs)
    common_d = _common_dirs(recs, depth=3)
    covered_a: set[str] = set()
    covered_d: set[str] = set()
    for d in drafts:
        for s in d.shas:
            if s[:12] in d.core:
                r = recs[s]
                covered_a.add(area_key(r.get("area")))
                covered_d |= {clustering._weak_key(f["path"]) for f in r.get("files", [])} - {None}
    order = lambda x: (recs[x].get("committed_at", ""), x)  # noqa: E731
    by_area: dict[str, list[str]] = defaultdict(list)
    by_dir: dict[str, list[str]] = defaultdict(list)
    for s in other:
        r = recs[s]
        k = area_key(r.get("area"))
        if k and k not in common_a:
            by_area[k].append(s)
        for dk in {clustering._weak_key(f["path"]) for f in r.get("files", [])} - {None}:
            if dk not in common_d:
                by_dir[dk].append(s)
    out: list[tuple[str, list[str]]] = []
    for k, shas in by_area.items():
        if k not in covered_a and len(shas) >= STRANDED_SERIES_MIN:
            out.append((f"都带着 [{recs[shas[0]].get('area')}] 标签", sorted(set(shas), key=order)))
    for dk, shas in by_dir.items():
        if dk not in covered_d and len(set(shas)) >= STRANDED_SERIES_MIN:
            out.append((f"都改动了目录 {dk}", sorted(set(shas), key=order)))
    return sorted(out, key=lambda t: -len(t[1]))


def _rescue_prompt(series: list[str], why: str, drafts: list[FeatureDraft], recs: dict[str, dict]) -> str:
    cards = []
    for s in series:
        r = recs[s]
        p1 = r.get("phase1") or {}
        ds = r.get("diff_stat") or {}
        cards.append(f"- {s[:12]} +{ds.get('additions', 0)}/-{ds.get('deletions', 0)} "
                     f"[{p1.get('category') or '-'}] {p1.get('intent') or r.get('desc') or r['title']}")
    catalog = [f"- #{i}  {d.name}：{d.definition[:120]}（{len(d.shas)} 个 commit）"
               for i, d in enumerate(drafts)]
    return f"""下面这些 commit 的共同点是：{why}。它们当前都在 other 里，没有被归入任何特性。请判断它们到底是什么。

commit 列表：
{chr(10).join(cards)}

当前特性目录：
{chr(10).join(catalog) or "（空）"}

任务：
- 如果它们构成一个目录里没有的主题（例如某个工具/分析 pass/硬件能力的一条完整工作线），把它建成一个新特性：给出名称（英文，沿用上游术语，只描述一个主题）、一句话定义（中文）、kind，并把属于它的 commit 标为 "new"。
- 属于目录中某个已有特性主题的 commit，标为该特性的下标（如 3）。
- 纯 CI、测试基础设施、例行的版本号 bump 不是特性：这类 commit 标为 "other"。
- 每个 commit 必须且只能出现一次；不要因为 commit 共享一个目录或标签就机械地全部新建，按主题判断。
kind 取值：{" | ".join(KINDS)}。

输出 JSON：
{{"new": {{"name": "...", "definition": "...", "kind": "...", "core": ["sha前12位", ...]}} 或 null,
 "assignments": [{{"sha": "sha前12位", "to": "new" | "other" | <目录下标>}}]}}"""


def _apply_rescue(data, series: list[str], drafts: list[FeatureDraft], other: dict[str, str],
                  recs: dict[str, dict], cmap: dict[str, clustering.Cluster] | None = None) -> str:
    """Apply one rescue answer.  Pre-clusters stay atomic: a commit the model moves out of
    other takes its cluster-mates that still sit in other along (unless the model gave
    them an explicit destination).  Returns a short description for the log."""
    new = data.get("new") or None
    dest: dict[str, str | int] = {}
    series12 = {x[:12]: x for x in series}
    for a in (data or {}).get("assignments") or []:  # type: ignore[union-attr]
        sha = series12.get(str(a.get("sha", ""))[:12])
        to = a.get("to")
        if sha is None:
            continue
        if to == "new" and new and new.get("name"):
            dest[sha] = "new"
        elif isinstance(to, int) and 0 <= to < len(drafts):
            dest[sha] = to
        elif to == "other":
            dest[sha] = "other"               # explicit: final, and no cluster-mate follows it
        # unusable target: stays in other
    if cmap:
        cluster_of = {s: c.cluster_id for c in cmap.values() for s in c.shas}
        # one destination per pre-cluster: explicit destinations that disagree inside a
        # cluster are unified to the most common one (ties: other -- the model declined
        # half of the cluster, and off-theme commits in a feature cost more than other)
        by_c: dict[str, list[str | int]] = defaultdict(list)
        for sha, to in dest.items():
            if sha in cluster_of:
                by_c[cluster_of[sha]].append(to)
        for cid, tos in by_c.items():
            if len(set(tos)) > 1:
                cnt: dict[str | int, int] = defaultdict(int)
                for to in tos:
                    cnt[to] += 1
                best = max(cnt, key=lambda k: (cnt[k], k == "other"))
                for sha in [x for x in dest if cluster_of.get(x) == cid]:
                    dest[sha] = best
                print(f"  [rescue] pre-cluster {cid}: destinations {dict(cnt)} unified -> {best!r}", flush=True)
        placed = {s: i for i, d in enumerate(drafts) for s in d.shas}
        for sha in list(dest):
            cid = cluster_of.get(sha)
            if cid is None:
                continue
            homes = {placed[m] for m in cmap[cid].shas if m in placed}
            if len(homes) == 1 and dest[sha] not in ("other", next(iter(homes))):
                dest[sha] = next(iter(homes))       # the cluster already has a home: atomicity wins
            elif len(homes) > 1 and dest[sha] != "other":
                dest[sha] = "other"                 # the cluster is scattered already: do not add to it
        for sha, to in list(dest.items()):
            if to == "other":
                continue
            cid = cluster_of.get(sha)
            if cid is None:
                continue
            for mate in cmap[cid].shas:
                if mate != sha and mate in other and mate not in dest:
                    dest[mate] = to
    to_new = [s for s, to in dest.items() if to == "new"]
    moves = [(s, to) for s, to in dest.items() if to not in ("new", "other")]
    n_mates = sum(1 for s in dest if s[:12] not in series12 and dest[s] != "other")
    if to_new:
        shas = sorted(to_new, key=lambda x: (recs[x].get("committed_at", ""), x))
        core_in = {str(x)[:12] for x in (new.get("core") or [])} & {x[:12] for x in shas}
        drafts.append(FeatureDraft(name=str(new["name"]),
                                   definition=str(new.get("definition") or "").strip() or _fallback_definition(shas, recs),
                                   kind=new.get("kind") if new.get("kind") in KINDS else "improvement",
                                   confidence=0.7, shas=shas, core=core_in or _fallback_core(shas, recs),
                                   cluster_ids=["rescued"]))
    for sha in to_new:
        other.pop(sha, None)
    order = lambda x: (recs[x].get("committed_at", ""), x)  # noqa: E731
    for sha, j in moves:
        t = drafts[j]
        if sha in t.shas:
            continue
        t.shas = sorted(set(t.shas) | {sha}, key=order)
        other.pop(sha, None)
    return (f"{len(to_new)} -> new feature, {len(moves)} -> existing, "
            f"{sum(1 for x in series if dest.get(x, 'other') == 'other')} stay in other"
            + (f", {n_mates} cluster-mates followed" if n_mates else ""))


def rescue_stranded_series(cfg: ProjectConfig, drafts: list[FeatureDraft], other: dict[str, str],
                           recs: dict[str, dict], cmap: dict[str, clustering.Cluster] | None = None,
                           common: set[str] | None = None, hubs: set[str] | None = None
                           ) -> tuple[dict, dict]:
    """Deterministic guard against a whole series dropping into ``other`` (R02 run E lost
    every [GSan] commit, run F all NVIDIA load/store lowering): for each stranded series ask
    the model once whether it is a new theme, belongs to existing features, or is misc.
    A series the model turns into a "feature" that is pure CI / build noise is sent back to
    other (R02 run F: "CI compile-warmup pytest session").  Returns (report, usage)."""
    report: dict[str, str] = {}
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    asked: set[str] = set()
    for _ in range(MAX_RESCUES):
        found = _stranded_series(drafts, other, recs)       # recomputed: a rescue changes `other`
        if not found:
            break
        # a series the model already left in other is not asked again (it would stay
        # stranded, and asking twice produced different answers in runs G/H/I)
        fresh = [x for x in found if x[0] not in asked]
        if not fresh:
            break
        why, series = fresh[0]
        asked.add(why)
        data, res = chat_json([{"role": "system", "content": _SYSTEM},
                               {"role": "user", "content": _rescue_prompt(series, why, drafts, recs)}],
                              model=MODEL_PRO, max_tokens=6000)
        LAST_RAW.append(res.content)
        usage["prompt_tokens"] += res.usage.get("prompt_tokens", 0)
        usage["completion_tokens"] += res.usage.get("completion_tokens", 0)
        usage["calls"] = usage.get("calls", 0) + 1 + res.truncation_retries
        desc = _apply_rescue(data, series, drafts, other, recs, cmap)
        if common is not None and hubs is not None:
            for d in [x for x in drafts if x.cluster_ids == ["rescued"]]:
                # a series pulled out of other must show real code: half of it CI/test/docs only is no theme
                ci_share = sum(1 for s_ in d.shas if _ci_test_only(recs[s_])) / max(1, len(d.shas))
                if bucket_kind(d, recs, common, hubs) == "infra" or ci_share >= 0.5:
                    for s_ in d.shas:
                        other[s_] = recs[s_].get("area") or "misc"
                    drafts.remove(d)
                    desc += f"; {d.name!r} is CI/test/build only -> back to other"
                    print(f"  [infra] rescued {d.name!r} ({len(d.shas)}) is CI/test/build only -> other", flush=True)
        report[f"{why} ({len(series)})"] = desc
        print(f"  [rescue] series {why} ({len(series)} commits): {desc}", flush=True)
    return report, usage


MICRO_FEATURE_MAX = 2        # a feature of at most this many commits is a micro feature, not a theme
SUBSTANTIAL_DIFF = 200       # fallback only: a commit this big may be a theme of its own


def _substantial(rec: dict) -> bool:
    """A single commit that is a theme of its own (fallback when the assignment call fails)."""
    cat = (rec.get("phase1") or {}).get("category")
    ds = rec.get("diff_stat") or {}
    return cat in ("new_feature", "breaking_change") or int(ds.get("additions", 0)) + int(ds.get("deletions", 0)) >= SUBSTANTIAL_DIFF


def _fallback_small(d: FeatureDraft, drafts: list[FeatureDraft], other: dict[str, str], recs: dict[str, dict],
                    files_of: dict[str, set[str]], max_size: int) -> str:
    """No model decision for a small feature: merge it into the one *formal* feature it shares
    a file with; else keep it when it is a substantial single-PR theme; else other."""
    formal = [e for e in drafts if e is not d and len(e.shas) > max_size]
    by_feat: dict[int, int] = defaultdict(int)
    for j, e in enumerate(formal):
        files_e: set[str] = set().union(*(files_of[x] for x in e.shas))
        n = sum(1 for s in d.shas if files_of[s] & files_e)
        if n:
            by_feat[j] = n
    best = sorted(by_feat.items(), key=lambda kv: (-kv[1], kv[0]))
    if len(best) == 1 or (len(best) >= 2 and best[0][1] > best[1][1]):
        t = formal[best[0][0]]
        t.shas = sorted(set(t.shas) | set(d.shas), key=lambda x: (recs[x].get("committed_at", ""), x))
        t.cluster_ids += d.cluster_ids
        d.shas, d.core = [], set()
        return f"{d.name} -> merged into {t.name!r}"
    if any(_substantial(recs[s]) for s in d.shas):
        return f"{d.name} -> kept (substantial single-PR theme)"
    for s in d.shas:
        other[s] = recs[s].get("area") or "misc"
    d.shas, d.core = [], set()
    return f"{d.name} -> other"


def assign_small_features(cfg: ProjectConfig, drafts: list[FeatureDraft], other: dict[str, str],
                          recs: dict[str, dict], cmap: dict[str, clustering.Cluster] | None = None,
                          max_size: int = MICRO_FEATURE_MAX) -> tuple[list[str], dict]:
    """Small features (<= ``max_size`` commits: parts of requested splits, single-commit
    candidates) get one explicit batch decision (R07 F-041 / F-032): join an existing formal
    feature, form a new theme (with a real definition), or go to other.  Pre-clusters stay
    atomic.  Candidates the model does not place fall back to ``_fallback_small``."""
    small = [d for d in drafts if d.shas and len(d.shas) <= max_size]
    formal = [d for d in drafts if d.shas and len(d.shas) > max_size]
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    names: list[str] = []
    if not small:
        return names, usage
    hubs = clustering.hub_files(list(recs.values()), clustering.Params())
    files_of = {s: {f["path"] for f in recs[s].get("files", [])} - hubs for d in drafts for s in d.shas}
    placed: dict[int, str | int] = {}                  # index into `small` -> "other" | formal idx | "new"
    if formal:
        order = lambda x: (recs[x].get("committed_at", ""), x)  # noqa: E731
        cards = []
        for i, d in enumerate(small):
            for s in sorted(d.shas, key=order):
                r = recs[s]
                p1 = r.get("phase1") or {}
                ds = r.get("diff_stat") or {}
                cards.append(f"- 候选 {i}：{s[:12]} +{ds.get('additions', 0)}/-{ds.get('deletions', 0)} "
                             f"[{p1.get('category') or '-'}] {p1.get('intent') or r.get('desc') or r['title']}")
        catalog = [f"- 特性 {i}：{d.name}：{d.definition[:100]}（{len(d.shas)} 个 commit）" for i, d in enumerate(formal)]
        prompt = ("下面这些是很小的候选（1~2 个 commit，来自对混合簇的拆分或分组时的零散簇）。请为每个候选做决定：\n"
                  "- 归入目录中某个已有特性的主题（给出特性下标）；\n"
                  "- 几个候选合起来构成目录里没有的一个新主题（给出英文名称、一句话中文定义、kind 和候选下标）——"
                  "只有当它确实是独立的主题时才新建，不要把零散小修凑成新主题；\n"
                  "- 真正零散、不成主题的放 other。\n"
                  "- 每个候选必须且只能出现一次。改了几百行以上的独立 PR（例如一次迁移、一个新硬件能力的完整实现）"
                  "可以成为单 commit 的新主题，但必须有定义。\n\n"
                  "候选：\n" + "\n".join(cards) + "\n\n当前特性目录（下标从 0 开始）：\n" + "\n".join(catalog) +
                  "\n\nkind 取值：" + " | ".join(KINDS) + '\n\n输出 JSON：\n{"new_themes": [{"name": "...", "definition": "...", '
                  '"kind": "...", "candidates": [0, 3]}], "assignments": [{"candidate": 1, "to": 2}, {"candidate": 4, "to": "other"}]}')
        try:
            data, res = chat_json([{"role": "system", "content": _SYSTEM}, {"role": "user", "content": prompt}],
                                  model=MODEL_PRO, max_tokens=6000)
            LAST_RAW.append(res.content)
            usage["prompt_tokens"] += res.usage.get("prompt_tokens", 0)
            usage["completion_tokens"] += res.usage.get("completion_tokens", 0)
            usage["calls"] += 1 + res.truncation_retries
            for a in (data or {}).get("assignments") or []:  # type: ignore[union-attr]
                c, to = a.get("candidate"), a.get("to")
                if isinstance(c, int) and 0 <= c < len(small) and c not in placed:
                    if to == "other":
                        placed[c] = "other"
                    elif isinstance(to, int) and 0 <= to < len(formal):
                        placed[c] = to
            for theme in (data or {}).get("new_themes") or []:  # type: ignore[union-attr]
                cands = [c for c in (theme.get("candidates") or []) if isinstance(c, int) and 0 <= c < len(small)]
                cands = [c for c in cands if c not in placed]
                if cands and theme.get("name") and theme.get("definition"):
                    for c in cands:
                        placed[c] = "new"
                    shas = sorted({s for c in cands for s in small[c].shas}, key=order)
                    new = FeatureDraft(name=str(theme["name"]), definition=str(theme["definition"]), kind=theme.get("kind") if theme.get("kind") in KINDS
                                       else "improvement", confidence=0.7, shas=shas,
                                       core={s[:12] for c in cands for s in small[c].core} or _fallback_core(shas, recs),
                                       cluster_ids=[cid for c in cands for cid in small[c].cluster_ids])
                    drafts.append(new)
                    for c in cands:
                        small[c].shas, small[c].core = [], set()
                        names.append(f"candidate {c} -> new theme {new.name!r}")
                    print(f"  [small] new theme {new.name!r} from {len(cands)} candidate(s)", flush=True)
        except LLMError as exc:
            print(f"  [small] assignment call failed ({str(exc)[:100]}); falling back to heuristics", flush=True)
    order = lambda x: (recs[x].get("committed_at", ""), x)  # noqa: E731
    for i, d in enumerate(small):
        if not d.shas:
            continue
        to = placed.get(i)
        if to == "other":
            for s in d.shas:
                other[s] = recs[s].get("area") or "misc"
            d.shas, d.core = [], set()
            names.append(f"{d.name} -> other")
        elif isinstance(to, int):
            t = formal[to]
            t.shas = sorted(set(t.shas) | set(d.shas), key=order)
            t.cluster_ids += d.cluster_ids
            d.shas, d.core = [], set()
            names.append(f"{d.name} -> merged into {t.name!r}")
        else:
            names.append(_fallback_small(d, drafts, other, recs, files_of, max_size))
    if names:
        print(f"  [small] {len(names)} small feature(s): {names[:6]}", flush=True)
    return names, usage


def dissolve_micro_features(drafts: list[FeatureDraft], other: dict[str, str], recs: dict[str, dict],
                            max_size: int = MICRO_FEATURE_MAX) -> tuple[list[FeatureDraft], list[str]]:
    """Deterministic residue of ``assign_small_features`` (no LLM): what is still small is
    merged into the one formal feature it shares a file with, kept when substantial, else
    sent to other."""
    hubs = clustering.hub_files(list(recs.values()), clustering.Params())
    files_of = {s: {f["path"] for f in recs[s].get("files", [])} - hubs for d in drafts for s in d.shas}
    names: list[str] = []
    for d in drafts:
        if d.shas and len(d.shas) <= max_size:
            names.append(_fallback_small(d, drafts, other, recs, files_of, max_size))
    return [d for d in drafts if d.shas], names


# --------------------------------------------------------------------------- oversized drafts

def _split_prompt(d: FeatureDraft, recs: dict[str, dict], lo: int, hi: int, max_each: int) -> str:
    lines = []
    for s in d.shas[:90]:
        r = recs[s]
        p1 = r.get("phase1") or {}
        ds = r.get("diff_stat", {})
        lines.append(f"- {s[:12]} [{r.get('area')}/{p1.get('category')}] +{ds.get('additions', 0)}"
                     f"/-{ds.get('deletions', 0)} {p1.get('intent') or r.get('desc') or r['title']}")
    if len(d.shas) > 90:
        lines.append(f"- ... 另有 {len(d.shas) - 90} 个 commit（请一并分配："
                     f"{', '.join(s[:12] for s in d.shas[90:])}）")
    return f"""下面这个“特性”太粗了（{len(d.shas)} 个 commit），它更像是某个模块的一批变更而不是一个主题。请把它拆成 {lo}~{hi} 个更具体的子主题特性。

当前名称：{d.name}
定义：{d.definition}

commit 列表：
{chr(10).join(lines)}

硬性要求：
- 必须拆成 {lo}~{hi} 个子主题，不允许一个子主题包含全部 commit；每个子主题不超过 {max_each} 个 commit。
- 每个子主题是一个连贯的能力或改造（例如某个新 IR 特性、某一类硬件支持、某个分析 pass 的改造、某组构建/CI 变更），用上游术语命名（英文），各子主题名称必须互不相同，一句话定义（中文）。
- 每个 commit 必须且只能属于一个子主题；纯测试/文档/零散小修可以放到 "other"。
- kind 取值：{" | ".join(KINDS)}。

输出 JSON：
{{"parts": [{{"name": "...", "definition": "...", "kind": "...", "confidence": 0.0到1.0, "shas": ["sha前12位", ...], "core": ["sha前12位", ...]}}],
 "other": ["sha前12位", ...]}}"""


def _fallback_split(d: FeatureDraft, recs: dict[str, dict], max_each: int) -> list[FeatureDraft]:
    """Deterministic split when the model will not cooperate: group commits by
    their most specific directory and pack groups into chunks <= max_each."""
    common = _common_dirs(recs) | {"CMakeLists.txt", "cmake", ".github", "Makefile", "bin"}
    groups: dict[str, list[str]] = {}
    for s in d.shas:
        fs = [f["path"] for f in recs[s].get("files", [])]
        keys = [clustering._dir_key(f, 3) for f in fs]
        specific = [k for k in keys if k.split("/")[0] not in common and k not in common]
        key = specific[0] if specific else (keys[0] if keys else "(none)")
        groups.setdefault(key, []).append(s)
    chunks: list[list[str]] = []
    for key in sorted(groups, key=lambda k: -len(groups[k])):
        if chunks and len(chunks[-1]) + len(groups[key]) <= max_each:
            chunks[-1].extend(groups[key])
        else:
            chunks.append(list(groups[key]))
    out = []
    for k, chunk in enumerate(chunks, 1):
        shas = sorted(chunk, key=lambda s: (recs[s].get("committed_at", ""), s))
        areas = sorted({recs[s].get("area") for s in shas if recs[s].get("area")})
        dirs = sorted({clustering._dir_key(f["path"], 3) for s in shas for f in recs[s].get("files", [])
                       if clustering._dir_key(f["path"], 3).split("/")[0] not in common})
        label = "/".join(areas[:2]) if areas else (dirs[0] if dirs else f"part {k}")
        name = f"{d.name} ({label})"
        out.append(FeatureDraft(name=name, definition=d.definition.strip() or _fallback_definition(shas, recs), kind=d.kind,
                                confidence=round(max(0.0, d.confidence - 0.15), 2),
                                shas=shas, core={s[:12] for s in shas}, cluster_ids=list(d.cluster_ids)))
    return out


def _parts_from_split(data, d: FeatureDraft, sha12: dict[str, str], recs: dict[str, dict],
                      other: dict[str, str]) -> tuple[list[FeatureDraft], list[str]]:
    """Parse one split answer into part drafts.  Returns (parts, leftovers).

    - a sha listed twice inside one part is kept once (duplicated entries inside one
      part were the source of the duplicated commits in the R01 ledger);
    - shas the model explicitly put in ``other`` go to the other bucket instead of
      being stuffed into the largest part;
    - leftovers (in no part and not in other) are returned for the caller to judge.
    """
    used: set[str] = set()
    for x in (data or {}).get("other") or []:  # type: ignore[union-attr]
        s12 = str(x)[:12]
        if s12 in sha12 and s12 not in used:
            used.add(s12)
            other[sha12[s12]] = recs[sha12[s12]].get("area") or "misc"
    parts: list[FeatureDraft] = []
    names: set[str] = set()
    for part in (data or {}).get("parts") or []:  # type: ignore[union-attr]
        shas: list[str] = []
        for x in part.get("shas") or []:
            s12 = str(x)[:12]
            if s12 in sha12 and s12 not in used:
                used.add(s12)
                shas.append(sha12[s12])
        if not shas:
            continue
        name = str(part.get("name") or "").strip() or f"{d.name} (part {len(parts) + 1})"
        if name.lower() in names:
            name = f"{name} ({len(parts) + 1})"
        names.add(name.lower())
        kind = part.get("kind") if part.get("kind") in KINDS else d.kind
        core_in = {str(x)[:12] for x in part.get("core") or []} & {x[:12] for x in shas}
        parts.append(FeatureDraft(name=name,
                                  definition=str(part.get("definition") or d.definition or "").strip() or _fallback_definition(shas, recs),
                                  kind=kind,
                                  confidence=min(d.confidence, float(part.get("confidence", 0.8) or 0.8)),
                                  shas=shas, core=core_in or _fallback_core(shas, recs),
                                  cluster_ids=list(d.cluster_ids)))
    leftovers = [x for x in dict.fromkeys(d.shas) if x[:12] not in used]
    return parts, leftovers


def _make_parts_atomic(parts: list[FeatureDraft], cluster_of: dict[str, str] | None) -> list[FeatureDraft]:
    """Pre-clusters stay atomic across a split: members of one pre-cluster that the split
    scattered over several parts are moved to the part holding most of them (ties: the
    larger part).  A moved commit is *related* in its new part unless it was core there."""
    if not cluster_of:
        return parts
    by_c: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for i, p in enumerate(parts):
        for s in p.shas:
            if s in cluster_of:
                by_c[cluster_of[s]].append((s, i))
    for members in by_c.values():
        if len({i for _, i in members}) <= 1:
            continue
        counts: dict[int, int] = defaultdict(int)
        for _, i in members:
            counts[i] += 1
        target = max(counts, key=lambda i: (counts[i], len(parts[i].shas), -i))
        for s, i in members:
            if i != target:
                parts[i].shas.remove(s)
                parts[i].core.discard(s[:12])
                parts[target].shas.append(s)
    return [p for p in parts if p.shas]


def _scattered_clusters(parts: list[FeatureDraft], other: dict[str, str], d: FeatureDraft,
                        cluster_of: dict[str, str] | None) -> list[str]:
    """Pre-clusters of ``d`` whose commits ended up in more than one place (parts / other)."""
    if not cluster_of:
        return []
    place: dict[str, set[str]] = defaultdict(set)
    for i, p in enumerate(parts):
        for s in p.shas:
            place[cluster_of[s]].add(f"part{i}")
    for s in d.shas:
        if s in other:
            place[cluster_of[s]].add("other")
    return sorted(c for c, places in place.items() if len(places) > 1)


def split_big(cfg: ProjectConfig, d: FeatureDraft, recs: dict[str, dict], other: dict[str, str],
              cluster_of: dict[str, str] | None = None, atomic: bool = True,
              scattered: list[str] | None = None
              ) -> tuple[list[FeatureDraft], dict, str]:
    """Break one oversized (or catch-all) draft into sub-theme drafts.

    Returns (parts, usage, how).  Commits the model sends to ``other`` and commits it
    leaves unassigned are strays, not members of the largest sub-theme: they go to
    ``other``.  More than 15% unassigned makes the answer unacceptable (one retry).
    ``atomic``: pre-clusters are not scattered over the parts.  A model split keeps the
    parts as the model drew them -- a pre-cluster it separates over several parts is
    evidence that the cluster was mixed (R05 F-029: re-gluing injected off-theme commits);
    the deterministic directory fallback keeps clusters whole.  Pre-clusters the model
    scattered are appended to ``scattered`` (for ``metrics.cluster_integrity``)."""
    size = len(d.shas)
    lo = max(2, -(-size // 40))
    hi = lo + 2
    max_each = max(40, -(-size // lo))
    sha12 = {s[:12]: s for s in d.shas}
    messages = [{"role": "system", "content": _SYSTEM},
                {"role": "user", "content": _split_prompt(d, recs, lo, hi, max_each)}]
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    max_leftover = max(3, int(0.15 * size))
    parts: list[FeatureDraft] = []
    for attempt in range(2):
        data, res = chat_json(messages, model=MODEL_PRO, max_tokens=32000)
        LAST_RAW.append(res.content)
        usage["prompt_tokens"] += res.usage.get("prompt_tokens", 0)
        usage["completion_tokens"] += res.usage.get("completion_tokens", 0)
        usage["calls"] += 1 + res.truncation_retries
        parts, leftover = _parts_from_split(data, d, sha12, recs, other)
        limit = max(60, int(max_each * 1.5))
        if len(parts) >= 2 and all(len(p.shas) <= limit for p in parts) and len(leftover) <= max_leftover:
            for s in leftover:      # assigned to nothing: not a member of any sub-theme
                other[s] = recs[s].get("area") or "misc"
            if leftover:
                print(f"  [split] {d.name!r}: {len(leftover)} unassigned commits -> other", flush=True)
            if scattered is not None:
                scattered.extend(_scattered_clusters(parts, other, d, cluster_of))
            return (_make_parts_atomic(parts, cluster_of) if atomic else parts), usage, "model"
        messages = messages + [
            {"role": "assistant", "content": res.content},
            {"role": "user", "content": f"不符合要求：需要 {lo}~{hi} 个子主题、每个不超过 {max_each} 个 commit、"
                                        f"不能一个子主题包含全部 commit、每个 commit 必须归入某个子主题或 other"
                                        f"（还有 {len(leftover)} 个未分配，例如 "
                                        f"{', '.join(s[:12] for s in leftover[:8])}）。请重新拆分。"}]
    print(f"  [split] model split of {d.name!r} ({size}) not acceptable -> directory fallback", flush=True)
    if scattered is not None:
        scattered.extend(_scattered_clusters(parts, other, d, cluster_of))
    return _make_parts_atomic(_fallback_split(d, recs, max_each), cluster_of), usage, "fallback"


# --------------------------------------------------------------------------- materialise
def rematerialize(cfg: ProjectConfig, label: str) -> dict:
    """Re-run ``materialize`` for an already materialised range from the files on disk
    (feature records, index, cluster map, commit records).  No LLM: used to repair range
    metadata after a materialise bug (R05 F-034) without re-clustering."""
    from .store import read_json, read_commit_records
    rdir = cfg.features_dir / "ranges" / label
    idx = read_json(rdir / "index.json", {}) or {}       # its "range" may be the corrupted value:
    feats = [read_json(p, {}) or {} for p in sorted(rdir.glob("f-*.json"))]   # the directory name is the truth
    clustered_at = (feats[0].get("provenance") or {}).get("clustered_at") if feats else None
    drafts = [FeatureDraft(name=f["name"], definition=f.get("summary") or "", kind=f.get("kind") or "improvement",
                           confidence=float(f.get("confidence") or 0.7), shas=[c["sha"] for c in f["commits"]],
                           core={c["sha"][:12] for c in f["commits"] if c.get("role") == "core"},
                           cluster_ids=list((f.get("provenance") or {}).get("clusters") or []), id=f["id"])
              for f in feats]
    records = [r for r in read_commit_records(cfg.commits_dir).values() if r.get("first_seen_range") == label]
    other = {r["sha"]: (r.get("area") or "misc") for r in records if str(r.get("feature_id", "")).startswith("other-")}
    cl = read_json(rdir / "_clusters.json", {}) or {}
    result = ClusterResult(features=drafts, other=other, stats=idx.get("stats") or {}, cluster_map=cl.get("clusters") or {})
    carry = {f["id"]: {**{k: f.get(k) for k in ("impact", "adaptation", "continues")},
                      "model": (f.get("provenance") or {}).get("model")} for f in feats}
    return materialize(cfg, label, idx.get("from_sha") or "", idx.get("to_sha") or "", result, records,
                       frozen=bool(idx.get("frozen")), clustered_at=clustered_at, carry=carry)


def _slug(name: str, max_len: int = 48) -> str:
    import re
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-.")
    return s[:max_len].rstrip("-.") or "feature"


def _rebuild_catalog(cfg: ProjectConfig) -> dict:
    """The feature catalog is a pure index of the materialised ranges: id -> name, the
    ranges a feature appears in, and the first one.  Rebuilt from disk every time so
    superseded runs cannot leave orphans behind (R05 F-034: 17 orphans + ghost ranges)."""
    features: dict[str, dict] = {}
    for rdir in sorted((cfg.features_dir / "ranges").iterdir()):
        idx = read_json(rdir / "index.json", {}) or {}
        if not idx.get("range"):
            continue
        for f in idx.get("features") or []:
            e = features.setdefault(f["id"], {"name": f["name"], "ranges": [], "first_range": idx["range"]})
            e["name"] = f["name"]
            if idx["range"] not in e["ranges"]:
                e["ranges"].append(idx["range"])
    for e in features.values():
        e["ranges"].sort()
        e["first_range"] = e["ranges"][0] if e["ranges"] else e["first_range"]
    return {"project": cfg.name, "features": features}


def materialize(cfg: ProjectConfig, label: str, from_sha: str, to_sha: str,
                result: ClusterResult, records: list[dict], frozen: bool = False,
                clustered_at: str | None = None, carry: dict[str, dict] | None = None) -> dict:
    """Write feature records, assignment ledger, index and catalog for one range."""
    recs = {r["sha"]: r for r in records}
    rdir = cfg.features_dir / "ranges" / label
    rdir.mkdir(parents=True, exist_ok=True)
    for old in rdir.glob("f-*.json"):
        old.unlink()

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    clustered_at = clustered_at or now
    features_out: list[dict] = []
    assignments: dict[str, str] = {}
    seen: set[str] = set()
    for n, d in enumerate(result.features, 1):
        fid = d.id or f"f-{cfg.name}-{label}-{n:04d}"
        # ledger invariant, enforced before anything is written: every commit exactly once
        if len(set(d.shas)) != len(d.shas):
            raise LLMError(f"{d.name!r}: a commit is listed more than once")
        for s in d.shas:
            if s in seen or s in result.other:
                raise LLMError(f"commit {s[:12]} would be assigned twice ({d.name!r})")
            seen.add(s)
        commits = []
        for s in d.shas:
            r = recs[s]
            role = "core" if s[:12] in d.core else "related"
            commits.append({"sha": s, "date": r.get("date"), "title": r.get("title"),
                            "pr": r.get("pr"), "role": role, "area": r.get("area")})
            assignments[s] = fid
            r["feature_id"] = fid
        areas = sorted({c["area"] for c in commits if c["area"]})
        path_counts: dict[str, int] = {}
        for s in d.shas:
            for f in recs[s].get("files", []):
                k = clustering._dir_key(f["path"])
                path_counts[k] = path_counts.get(k, 0) + 1
        dates = sorted(c["date"] for c in commits if c["date"])
        kept = (carry or {}).get(fid) or {}
        rec = {
            "id": fid, "project": cfg.name, "name": d.name, "kind": d.kind,
            "summary": d.definition,
            "range": {"label": label, "from_sha": from_sha, "to_sha": to_sha},
            "first_seen": dates[0] if dates else None, "last_seen": dates[-1] if dates else None,
            "commits": commits,
            "areas": areas,
            "paths": [k for k, _ in sorted(path_counts.items(), key=lambda kv: -kv[1])[:8]],
            "confidence": round(d.confidence, 2),
            "impact": kept.get("impact"), "adaptation": kept.get("adaptation"),
            "continues": kept.get("continues"),
            "provisional": d.provisional,
            "provenance": {"clustered_at": clustered_at, "model": kept.get("model") or MODEL_PRO,
                           "clusters": d.cluster_ids},
        }
        write_json(rdir / f"{fid}.json", rec)
        features_out.append(rec)

    other_by_area: dict[str, int] = {}
    # other ids use the normalised area key (F-021: other-Backend / other-BACKEND / other-BAKCEND
    # were three buckets); the display label is the most common spelling of that key in the range
    spelling: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in recs.values():
        k = area_key(r.get("area"))
        if k:
            spelling[k][r.get("area") or "misc"] += 1
    for s, area in result.other.items():
        if s in seen:
            raise LLMError(f"commit {s[:12]} is both in a feature and in other")
        seen.add(s)
        key = area_key(area) or "misc"
        fid = f"other-{key}"
        assignments[s] = fid
        area_label = max(spelling[key], key=spelling[key].get) if spelling.get(key) else (area or "misc")
        other_by_area[area_label] = other_by_area.get(area_label, 0) + 1
        recs[s]["feature_id"] = fid

    for s in assignments:
        write_json(cfg.commits_dir / f"{s}.json", recs[s])

    total = len(records)
    assert len(assignments) == total, f"ledger mismatch: {len(assignments)} assigned of {total}"
    index = {
        "range": label, "project": cfg.name, "frozen": frozen, "generated_at": now,
        "from_sha": from_sha, "to_sha": to_sha, "total_commits": total,
        "features": [{
            "id": f["id"], "name": f["name"], "kind": f["kind"], "summary": f["summary"],
            "impact_level": (f.get("impact") or {}).get("level") if f.get("impact") else None,
            "effort": (f.get("adaptation") or {}).get("effort") if f.get("adaptation") else None,
            "commit_count": len(f["commits"]), "core_count": sum(1 for c in f["commits"] if c["role"] == "core"),
            "first_seen": f["first_seen"], "last_seen": f["last_seen"], "confidence": f["confidence"],
            "areas": f["areas"],
        } for f in features_out],
        "other_bucket": {"count": len(result.other), "by_area": other_by_area},
        "stats": result.stats,
    }
    write_json(rdir / "index.json", index)
    write_json(rdir / "_clusters.json", {
        "note": "structure-only candidate clusters used as LLM input (clusters are atomic: "
                "metrics.cluster_integrity checks that none was split)",
        "stats": {k: v for k, v in result.stats.items() if not k.endswith("_tokens")},
        "clusters": result.cluster_map,
    })

    # ledger.  A range entry must correspond to a materialised range directory; keys that
    # do not are leftovers of a bug (R05 F-034 wrote 'LLVM' and 'Build' as range names)
    ledger = read_json(cfg.assignments_file, {"project": cfg.name, "assignments": {}, "ranges": {}}) or {}
    ledger.setdefault("assignments", {}).update(assignments)
    known = {d.name for d in (cfg.features_dir / "ranges").iterdir() if (d / "index.json").exists()}
    ghosts = sorted(k for k in (ledger.setdefault("ranges", {}) or {}) if k not in known)
    for k in ghosts:
        del ledger["ranges"][k]
    ledger["ranges"][label] = {"from_sha": from_sha, "to_sha": to_sha, "total": total,
                               "assigned": len(assignments), "other": len(result.other),
                               "features": len(features_out), "frozen": frozen}
    ledger["updated_at"] = now
    write_json(cfg.assignments_file, ledger)
    if ghosts:
        print(f"  [ledger] dropped {len(ghosts)} range key(s) without a range directory: {ghosts}", flush=True)

    # catalog: a pure index of the materialised ranges, rebuilt from disk
    write_json(cfg.catalog_file, _rebuild_catalog(cfg))
    return {"range": label, "features": len(features_out), "other": len(result.other),
            "total": total, "dir": str(rdir), "dropped_range_keys": ghosts}
