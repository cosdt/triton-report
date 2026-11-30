"""Semantic clustering: the LLM turns candidate clusters into named features.

Flow (docs/design/02b §4):

1. render candidate clusters -> LLM groups them into theme-level features
   (whole clusters, plus explicit commit moves) -> coverage is validated
2. optional cross-segment merge when the input had to be split
3. self-check pass: merge duplicates, split over-broad features, rename
4. materialise: stable IDs, feature records, assignment ledger, index
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import clustering
from .config import MODEL_PRO, ProjectConfig
from .llm import LLMError, chat_json
from .store import read_json, write_json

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


def target_range(n_commits: int) -> tuple[int, int]:
    """10~30 features per ~700 commits, scaled; see 02b §5 of 03."""
    lo = max(5, round(n_commits / 70))
    hi = max(8, round(n_commits / 25))
    return lo, hi


# --------------------------------------------------------------------------- prompts

_SYSTEM = ("你是 Triton 编译器上游变更的分析助手，擅长把零散的 commit 归纳成少数几个"
           "主题级特性。只输出 JSON。")


def _prompt(label: str, n_commits: int, rendered: list[str], lo: int, hi: int,
            project: str) -> str:
    repo = "triton-ascend" if project == "triton-ascend" else "Triton 编译器"
    return f"""下面是 {repo} 在区间 {label}（{n_commits} 个 commit）内按结构信号预分组的候选簇。簇只是预分组，边界不可信：同一特性的 commit 可能分散在多个簇，一个簇里也可能混入多个特性。

任务：
1. 把属于同一主题的簇合并成一个“特性”。特性是主题级的——一个连贯的能力或改造（例如 “Gluon async_copy”“新的 attention backend”“TMA 支持”“某类 perf 系列优化”），而不是一个 PR，也不是某个模块的全部变更。
2. 为每个特性起名：沿用上游术语，英文，简短可读。并写一句话定义（中文）：它是什么、解决了什么问题。
3. 标出每个特性里构成主体的 commit（core）。配套的测试、文档、小修不需要标。
4. 明显零散、不成主题的簇放入 other_clusters。

约束：
- 目标特性数：{lo}~{hi} 个。超过 {MAX_FEATURE_COMMITS} 个 commit 的特性必须拆开。
- 不要创建 "miscellaneous"、"small fixes"、"各种杂项" 之类的兜底特性。
- 与某个主题相关的零散 commit（配套测试、文档、小修、同一系列的后续修正）应作为该特性的 related 成员归入特性，而不是放 other；other 只留给真正无法归属任何主题的 commit，目标不超过总数的 30%。
- 每个簇只能出现在一个位置（某个特性的 clusters 列表，或 other_clusters）；每个 commit 必须且只能属于一个特性或 other。
- kind 取值：{" | ".join(KINDS)}。
- 如果某个簇的大部分 commit 属于特性 A、少数属于特性 B：把簇放在 A 的 clusters 里，再用 moves 把少数 commit 移到 B（to 为目标特性在 features 数组中的下标，-1 表示移到 other）。绝不要把同一个簇同时列在两个特性下。

输出 JSON：
{{"features": [{{"name": "...", "definition": "...", "kind": "...", "confidence": 0.0到1.0,
                 "clusters": ["c001", ...],          // 整簇归入
                 "commits": ["sha前12位", ...],       // 可选：只取某个已归入别处的簇中的少数 commit
                 "core": ["sha前12位", ...]}}],
 "other_clusters": ["c031", ...],
 "moves": [{{"sha": "sha前12位", "to": 0}}]}}

注意：一个簇只能整簇出现在一个特性的 clusters 里。若某簇大部分属于 A、少数属于 B：簇放 A，少数 commit 的 sha 写进 B 的 commits。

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


def _selfcheck_prompt(items: list[str], candidates: list[tuple[int, int, str]] | None = None) -> str:
    cand = ""
    if candidates:
        cand = ("\n疑似重复的候选对（按共同目录自动检出，merge 只能用于这些对；其余即使看起来相似也不要合并）：\n"
                + "\n".join(f"- ({i}, {j})：共同目录 {shared}" for i, j, shared in candidates) + "\n")
    else:
        cand = "\n没有自动检出疑似重复对：本轮不要执行 merge。\n"
    text = """下面是自动聚类得到的特性列表。请审查：哪些特性是重复的（同一主题被拆成两个）？哪些过粗（一个特性里混了多个不相干主题，或超过 60 个 commit）？哪些命名不可读（是文件名或 PR 标题的堆砌）？

原则：宁可保留两个小特性，也不要把它们合并成一个大杂烩。合并不相关的特性是最严重的错误。合并后超过 60 个 commit 的要格外谨慎，通常应该改用 split。
只输出需要执行的修改；没有问题就输出 {"ops": []}。
{cand}
- merge：把 features 列表中的多个下标合并为一个，并给合并后的名称与定义。名称用英文（沿用上游术语），定义用中文。
- split：把 feature 中的一个子集 commit 拆成新特性，commits 用 sha 前 12 位。名称英文，定义中文。
- rename：重命名并重写定义。名称必须是英文（沿用上游术语，如 "TMA cache policy"），定义中文；不要把英文名称改成中文。

输出 JSON：
{"ops": [{"op": "merge", "features": [0, 2], "name": "...", "definition": "..."},
         {"op": "split", "feature": 1, "commits": ["sha12", ...], "name": "...", "definition": "...", "kind": "..."},
         {"op": "rename", "feature": 3, "name": "...", "definition": "..."}]}

特性列表：

""" + "\n\n".join(items)
    return text.replace("{cand}", cand)


# --------------------------------------------------------------------------- helpers

def _sha12_map(records: list[dict]) -> dict[str, str]:
    return {r["sha"][:12]: r["sha"] for r in records}


def _render_draft(d: FeatureDraft, recs: dict[str, dict]) -> str:
    rs = [recs[s] for s in d.shas if s in recs]
    dates = sorted(r.get("date", "") for r in rs)
    paths = sorted({clustering._dir_key(f["path"]) for r in rs for f in r.get("files", [])})[:6]
    intents = [(recs[s].get("phase1") or {}).get("intent") or recs[s].get("desc", "")
               for s in d.shas[:8] if s in recs]
    lines = [f"草案 {d.cluster_ids[0] if d.cluster_ids else '-'}：{d.name}（{len(d.shas)} 个 commit，"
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
    taken: set[str] = set()
    for i, f in enumerate(feats):
        for c in f.get("commits") or []:
            s12 = str(c)[:12]
            if s12 not in sha12:
                return f"feature #{i} commits references unknown sha {c}"
            if s12 in taken:
                return f"commit {s12} taken by more than one feature"
            taken.add(s12)
    for m in data.get("moves") or []:
        if str(m.get("sha"))[:12] not in sha12:
            return f"move references unknown sha {m.get('sha')}"
        to = m.get("to")
        if not isinstance(to, int) or not (-1 <= to < len(feats)):
            return f"move has invalid target {to!r}"
    return None


LAST_RAW: list[str] = []   # raw model outputs of the most recent clustering call (debugging)

_GRAB_BAG_NAME = re.compile(r"misc|various|assorted|杂项|其他|各种|sundry|catch.?all|small fixes",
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
        singletons = sum(1 for c in cls if c in clusters and len(clusters[c].shas) == 1)
        dirs = {clustering._dir_key(fl["path"]) for s in shas for fl in recs.get(s, {}).get("files", [])}
        name = str(f.get("name", ""))
        is_bucket = bool(_GRAB_BAG_NAME.search(name)) or (
            len(shas) > 40 and singletons >= 0.6 * len(cls) and len(dirs) > 12)
        if is_bucket and cls:
            data.setdefault("other_clusters", [])
            data["other_clusters"] = list(data.get("other_clusters") or []) + cls
            notes.append(f"feature {name!r} ({len(shas)} commits, {singletons}/{len(cls)} singleton "
                         f"clusters) looks like a catch-all -> moved to other")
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
    """Tolerate common LLM slips: a cluster listed in two features (first wins),
    a cluster listed nowhere (-> other), unknown cluster ids (dropped).  Features
    left without clusters are removed and their index-bearing moves remapped."""
    notes: list[str] = []
    feats = [f for f in (data.get("features") or []) if isinstance(f, dict)]
    seen: set[str] = set()
    taken_commits: set[str] = set()
    kept: list[dict] = []
    remap: dict[int, int] = {}
    for i, f in enumerate(feats):
        cls = [str(c) for c in f.get("clusters", [])]
        unknown = [c for c in cls if c not in cluster_ids]
        if unknown:
            notes.append(f"feature #{i}: dropped unknown clusters {unknown[:3]}")
            cls = [c for c in cls if c in cluster_ids]
        dup = [c for c in cls if c in seen]
        if dup:
            notes.append(f"feature #{i} ({f.get('name')}): clusters already claimed elsewhere "
                         f"{dup[:4]} -> first occurrence wins")
            cls = [c for c in cls if c not in seen]
        seen.update(cls)
        commits = []
        for c in f.get("commits") or []:
            s12 = str(c)[:12]
            if sha12 is not None and s12 not in sha12:
                notes.append(f"feature #{i}: dropped unknown commit {s12}")
                continue
            if s12 in taken_commits:
                notes.append(f"feature #{i} ({f.get('name')}): commit {s12} already taken -> first wins")
                continue
            taken_commits.add(s12)
            commits.append(s12)
        f["commits"] = commits
        f["clusters"] = cls
        if not cls and not commits:
            notes.append(f"feature #{i} ({f.get('name')}): no clusters left -> removed")
            continue
        remap[i] = len(kept)
        kept.append(f)
    other = []
    for c in (data.get("other_clusters") or []):
        c = str(c)
        if c not in cluster_ids:
            continue
        if c in seen:            # claimed by a feature as well -> feature wins
            notes.append(f"other_clusters: {c} already in a feature -> removed from other")
            continue
        if c not in other:
            other.append(c)
    missing = sorted(cluster_ids - seen - set(other))
    if missing:
        notes.append(f"{len(missing)} unassigned clusters -> other")
        other += missing
    moves = []
    for m in data.get("moves") or []:
        to = m.get("to")
        if isinstance(to, int) and to >= 0:
            if to not in remap:
                notes.append(f"move of {m.get('sha')} to removed feature #{to} -> dropped")
                continue
            m = dict(m, to=remap[to])
        moves.append(m)
    new = {"features": kept, "other_clusters": other, "moves": moves}
    data.clear()
    data.update(new)
    return notes


MAX_FEATURE_COMMITS_SOFT = 55   # larger than this -> ask for a split (retry)
MAX_FEATURE_COMMITS_HARD = 60   # still larger after retry -> dedicated split call


def _feature_sizes(data: dict, clusters: dict[str, clustering.Cluster] | None) -> list[tuple[str, int]]:
    if not clusters:
        return []
    return [(str(f.get("name")), sum(len(clusters[c].shas) for c in f.get("clusters", []) if c in clusters)
             + len(f.get("commits") or [])) for f in data.get("features") or []]


def _count_problem(data: dict, count_range: tuple[int, int] | None,
                   clusters: dict[str, clustering.Cluster] | None = None) -> str | None:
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
        n_other = sum(len(clusters[c].shas) for c in data.get("other_clusters") or [] if c in clusters)
        if total and n_other / total > 0.35:
            return (f"other 占了 {n_other}/{total}（{n_other / total:.0%}），过高。与某个特性相关的零散 commit"
                    "（配套测试、文档、小修）应作为 related 成员归入该特性；other 只留给真正无法归属的 commit，目标不超过 30%。")
    return None


def _big_features(data: dict, clusters: dict[str, clustering.Cluster] | None) -> list[str]:
    if not clusters:
        return []
    return [f"{f.get('name')} ({sum(len(clusters[c].shas) for c in f.get('clusters', []))})"
            for f in data.get("features") or []
            if sum(len(clusters[c].shas) for c in f.get("clusters", []) if c in clusters) > 50]


def _group_with_retry(messages: list[dict], cluster_ids: set[str], sha12: dict[str, str],
                      max_tokens: int = 16000,
                      count_range: tuple[int, int] | None = None,
                      clusters: dict[str, clustering.Cluster] | None = None,
                      recs_by_sha: dict[str, dict] | None = None) -> tuple[dict, dict]:
    recs_by_sha = recs_by_sha or {}
    data, res = chat_json(messages, model=MODEL_PRO, max_tokens=max_tokens)
    LAST_RAW.clear()
    LAST_RAW.append(res.content)
    notes = _repair_grouping(data, cluster_ids, sha12)  # type: ignore[arg-type]
    if clusters:
        notes += _demote_grab_bags(data, clusters, recs_by_sha)
    if notes:
        print("  [repair] " + " | ".join(notes[:6]) + (f" ... (+{len(notes) - 6} more)" if len(notes) > 6 else ""),
              flush=True)
    err = _validate_grouping(data, cluster_ids, sha12)  # type: ignore[arg-type]
    if err is None:
        err = _count_problem(data, count_range, clusters)
        if err is None:
            big = [b for b in _big_features(data, clusters)]
            if big:
                print(f"  [warn] large features (>50 commits): {big}", flush=True)
            return data, {"prompt_tokens": res.usage.get("prompt_tokens", 0),
                          "completion_tokens": res.usage.get("completion_tokens", 0), "retries": 0}
    fix = messages + [{"role": "assistant", "content": res.content},
                      {"role": "user", "content": f"输出未通过校验：{err}。请修正并重新输出完整 JSON。"}]
    data, res = chat_json(fix, model=MODEL_PRO, max_tokens=max_tokens)
    LAST_RAW.append(res.content)
    notes = _repair_grouping(data, cluster_ids, sha12)  # type: ignore[arg-type]
    if clusters:
        notes += _demote_grab_bags(data, clusters, recs_by_sha)
    if notes:
        print("  [repair] " + " | ".join(notes[:6]) + (f" ... (+{len(notes) - 6} more)" if len(notes) > 6 else ""),
              flush=True)
    err = _validate_grouping(data, cluster_ids, sha12)  # type: ignore[arg-type]
    if err is not None:
        raise LLMError(f"clustering output invalid after retry: {err}")
    cp = _count_problem(data, count_range, clusters)
    if cp:
        print(f"  [warn] {cp}", flush=True)
    return data, {"prompt_tokens": res.usage.get("prompt_tokens", 0),
                  "completion_tokens": res.usage.get("completion_tokens", 0), "retries": 1}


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
            core = {s[:12] for s in shas
                    if (recs[s].get("phase1") or {}).get("category") != "infra_docs_tests"}
        kind = f.get("kind") if f.get("kind") in KINDS else "improvement"
        drafts.append(FeatureDraft(
            name=str(f["name"]).strip(), definition=str(f["definition"]).strip(), kind=kind,
            confidence=float(f.get("confidence", 0.7) or 0.7), shas=shas, core=core,
            cluster_ids=[str(c) for c in f.get("clusters", [])] or [f"{id_prefix}{i}"],
        ))
    other = {s: (recs[s].get("area") or "misc") for s, o in commit_owner.items() if o is None}
    return drafts, other


# --------------------------------------------------------------------------- main entry

def cluster_records(cfg: ProjectConfig, label: str, records: list[dict],
                    params: clustering.Params | None = None, selfcheck_rounds: int = 2
                    ) -> ClusterResult:
    recs = {r["sha"]: r for r in records}
    sha12 = _sha12_map(records)
    clusters, stats = clustering.precluster(records, params)
    cmap = {c.cluster_id: c for c in clusters}
    stats["target"] = target_range(len(records))
    lo, hi = stats["target"]

    rendered = [clustering.render_cluster(c, recs) for c in clusters]
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "retries": 0, "calls": 0}

    # 1. group (segmented if too long)
    segments: list[list[str]] = [[]]
    for text in rendered:
        cur = segments[-1]
        if cur and sum(len(t) for t in cur) + len(text) > SEGMENT_CHARS:
            segments.append([])
        segments[-1].append(text)
    segment_outputs: list[tuple[list[FeatureDraft], dict[str, str]]] = []
    for si, seg in enumerate(segments, 1):
        seg_ids = {t.split("：", 1)[0].split()[-1] for t in seg}
        n_seg = sum(len(cmap[c].shas) for c in seg_ids)
        data, u = _group_with_retry(
            [{"role": "system", "content": _SYSTEM},
             {"role": "user", "content": _prompt(label, n_seg, seg, *target_range(n_seg), cfg.name)}],
            seg_ids, sha12, count_range=target_range(n_seg), clusters=cmap, recs_by_sha=recs)
        usage["prompt_tokens"] += u["prompt_tokens"]; usage["completion_tokens"] += u["completion_tokens"]
        usage["retries"] += u["retries"]; usage["calls"] += 1
        segment_outputs.append(_to_drafts(data, cmap, recs, sha12, id_prefix=f"s{si}-"))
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
        usage["prompt_tokens"] += u["prompt_tokens"]; usage["completion_tokens"] += u["completion_tokens"]
        usage["calls"] += 1
        drafts, other2 = _to_drafts(data, pseudo, recs, sha12)
        other.update(other2)

    # 3. self-check rounds
    for _ in range(selfcheck_rounds):
        items = [_render_draft(d, recs) for d in drafts]
        if not items:
            break
        cands = candidate_duplicates(drafts, recs)
        stats.setdefault("duplicate_candidates", []).append(len(cands))
        ops_data, res = chat_json([{"role": "system", "content": _SYSTEM},
                                   {"role": "user", "content": _selfcheck_prompt(items, cands)}],
                                  model=MODEL_PRO, max_tokens=8000)
        LAST_RAW.append(res.content)
        usage["prompt_tokens"] += res.usage.get("prompt_tokens", 0)
        usage["completion_tokens"] += res.usage.get("completion_tokens", 0)
        usage["calls"] += 1
        ops = (ops_data or {}).get("ops") or []  # type: ignore[union-attr]
        stats.setdefault("selfcheck_ops", []).append(len(ops))
        if not ops:
            break
        drafts, other = _apply_ops(ops, drafts, other, recs, sha12)

    # 3b. same name -> same feature (deterministic; the model sometimes leaves twins)
    drafts = merge_same_name(drafts, recs)
    # 3c. focused dedup: ask only "merge or keep" for the most similar pairs
    for _ in range(2):
        pairs = top_similar_pairs(drafts, recs)
        if not pairs:
            break
        merged = dedup_pass(cfg, drafts, recs, pairs)
        usage["calls"] += 1
        stats.setdefault("dedup_merges", []).append(merged)
        if merged == 0:
            break
        drafts = merge_same_name(drafts, recs)

    # 4. dedicated split for features that are still too big
    final: list[FeatureDraft] = []
    for d in drafts:
        if len(d.shas) > MAX_FEATURE_COMMITS_HARD:
            parts, u, how = split_big(cfg, d, recs)
            usage["prompt_tokens"] += u["prompt_tokens"]
            usage["completion_tokens"] += u["completion_tokens"]
            usage["calls"] += 1
            stats.setdefault("splits", []).append({"name": d.name, "size": len(d.shas),
                                                   "parts": len(parts), "how": how})
            final.extend(parts)
        else:
            final.append(d)
    drafts = [d for d in final if d.shas]
    drafts.sort(key=lambda d: (recs[d.shas[0]].get("committed_at", ""), d.shas[0]))
    stats.update({"features": len(drafts), "other_commits": len(other), **usage})
    return ClusterResult(features=drafts, other=other, stats=stats)


def _common_areas(recs: dict[str, dict], frac: float = 0.12) -> set[str]:
    """[Area] tags carried by a large share of commits (AMD, NVIDIA, BACKEND ...):
    sharing them is not evidence of the same theme."""
    n = len(recs)
    if n < 50:
        return set()
    df: dict[str, int] = {}
    for r in recs.values():
        a = r.get("area")
        if a:
            df[a] = df.get(a, 0) + 1
    return {a for a, c in df.items() if c >= frac * n}


def _common_dirs(recs: dict[str, dict], frac: float = 0.2) -> set[str]:
    """Directories touched by a large share of commits (python/triton, python/test,
    lib/Dialect ...).  Sharing them says nothing about 'same work'."""
    n = len(recs)
    if n < 50:            # heuristic is meaningless on tiny sets (unit tests, small ranges)
        return set()
    df: dict[str, int] = {}
    for r in recs.values():
        for k in {clustering._dir_key(f["path"]) for f in r.get("files", [])}:
            df[k] = df.get(k, 0) + 1
    return {k for k, c in df.items() if c >= frac * n}


def _dir_sig(d: FeatureDraft, recs: dict[str, dict], common: set[str]) -> set[str]:
    return {clustering._dir_key(f["path"]) for s in d.shas for f in recs.get(s, {}).get("files", [])} - common


def _related(a: FeatureDraft, b: FeatureDraft, recs: dict[str, dict], common: set[str] | None = None) -> bool:
    """Coherence check before merging two drafts: they must share at least two
    *specific* directories (common ones excluded) or one directory plus one [Area]."""
    common = common if common is not None else _common_dirs(recs)
    sa, sb = _dir_sig(a, recs, common), _dir_sig(b, recs, common)
    shared = sa & sb
    if len(shared) >= 2:
        return True
    if shared and (_areas_of(a, recs) & _areas_of(b, recs)):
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
    """Pairs that look like the same theme: similar names, or high overlap of
    specific (non-hub) directories."""
    common = _common_dirs(recs)
    sigs = [_dir_sig(d, recs, common) for d in drafts]
    out: list[tuple[int, int, str]] = []
    for i in range(len(drafts)):
        for j in range(i + 1, len(drafts)):
            inter = sigs[i] & sigs[j]
            union = sigs[i] | sigs[j]
            jac = len(inter) / len(union) if union else 0.0
            nsim = name_similarity(drafts[i].name, drafts[j].name)
            areas_i = {recs.get(s, {}).get("area") for s in drafts[i].shas} - {None}
            areas_j = {recs.get(s, {}).get("area") for s in drafts[j].shas} - {None}
            any_i = {clustering._dir_key(f["path"]) for s in drafts[i].shas for f in recs.get(s, {}).get("files", [])}
            any_j = {clustering._dir_key(f["path"]) for s in drafts[j].shas for f in recs.get(s, {}).get("files", [])}
            specific_areas = (areas_i & areas_j) - _common_areas(recs)
            same_area_dirs = bool(specific_areas) and bool(any_i & any_j)
            if (inter and jac >= 0.35) or len(inter) >= 3 or nsim >= 0.5 or same_area_dirs:
                if nsim >= 0.5:
                    why = f"名称相似 {nsim:.2f}"
                elif same_area_dirs:
                    why = (f"同 area {','.join(sorted(specific_areas)[:2])}，共同目录 "
                           f"{', '.join(sorted(any_i & any_j)[:3])}")
                else:
                    why = "共同目录 " + ", ".join(sorted(inter)[:4])
                out.append((i, j, why))
    return out


def _areas_of(d: FeatureDraft, recs: dict[str, dict]) -> set:
    return {recs.get(s, {}).get("area") for s in d.shas} - {None}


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
    common = _common_dirs(recs)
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
            for t, k in zip(targets[1:], idxs[1:]):
                pair = (min(idxs[0], k), max(idxs[0], k))
                same_area = bool((_areas_of(base, recs) & _areas_of(t, recs)) - _common_areas(recs))
                if pair in allowed_pairs or _related(base, t, recs, common) or same_area or \
                        name_similarity(base.name, t.name) >= 0.5:
                    coherent.append(t)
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
            src = _d(op.get("feature"))
            if src and op.get("name"):
                shas = [sha12[s[:12]] for s in op.get("commits", []) if s[:12] in sha12]
                shas = [s for s in shas if s in src.shas]
                if 0 < len(shas) < len(src.shas):
                    splits.append((src, shas, str(op["name"]), str(op.get("definition") or ""),
                                   op.get("kind") if op.get("kind") in KINDS else src.kind))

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
    for d in drafts:
        key = " ".join(sorted(_name_tokens(d.name))) or d.name.lower()
        twin = groups.get(key)
        if twin is None:   # near-identical names ("NVIDIA Rubin and Blackwell support" vs "NVIDIA Blackwell/Rubin Hardware Support")
            twin = next((g for g in out if name_similarity(g.name, d.name) >= 0.8), None)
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
    areas = [{recs.get(s, {}).get("area") for s in d.shas} - {None} - common_a for d in drafts]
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
               pairs: list[tuple[int, int, float, str]]) -> int:
    """One call: for each candidate pair decide merge / keep.  Returns merges applied."""
    items = [f"({i}, {j}) 证据：{why}\n    A: {_render_draft(drafts[i], recs)}\n    B: {_render_draft(drafts[j], recs)}"
             for i, j, _, why in pairs]
    prompt = ("下面是若干对疑似重复的特性。逐对判断：两者是否描述同一个主题（同一能力或同一改造）？"
              "只有当它们明显是同一件事时才合并；主题相近但可以独立存在的（例如同一模块的两个不同改造）保持分开。\n\n"
              '输出 JSON：{"decisions": [{"pair": [i, j], "merge": true|false}]}\n\n' + "\n\n".join(items))
    data, res = chat_json([{"role": "system", "content": _SYSTEM}, {"role": "user", "content": prompt}],
                          model=MODEL_PRO, max_tokens=4000)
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
    return applied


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
        out.append(FeatureDraft(name=name, definition=d.definition, kind=d.kind,
                                confidence=round(max(0.0, d.confidence - 0.15), 2),
                                shas=shas, core={s[:12] for s in shas}, cluster_ids=list(d.cluster_ids)))
    return out


def split_big(cfg: ProjectConfig, d: FeatureDraft, recs: dict[str, dict]
              ) -> tuple[list[FeatureDraft], dict, str]:
    """Break one oversized draft into sub-theme drafts.  Returns (parts, usage, how)."""
    size = len(d.shas)
    lo = max(2, -(-size // 40))
    hi = lo + 2
    max_each = max(40, -(-size // lo))
    sha12 = {s[:12]: s for s in d.shas}
    messages = [{"role": "system", "content": _SYSTEM},
                {"role": "user", "content": _split_prompt(d, recs, lo, hi, max_each)}]
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    parts: list[FeatureDraft] = []
    for attempt in range(2):
        data, res = chat_json(messages, model=MODEL_PRO, max_tokens=12000)
        LAST_RAW.append(res.content)
        usage["prompt_tokens"] += res.usage.get("prompt_tokens", 0)
        usage["completion_tokens"] += res.usage.get("completion_tokens", 0)
        used: set[str] = set()
        parts = []
        names: set[str] = set()
        for part in (data or {}).get("parts") or []:  # type: ignore[union-attr]
            shas = [sha12[str(x)[:12]] for x in part.get("shas", [])
                    if str(x)[:12] in sha12 and str(x)[:12] not in used]
            if not shas:
                continue
            used.update(x[:12] for x in shas)
            name = str(part.get("name") or "").strip() or f"{d.name} (part {len(parts) + 1})"
            if name.lower() in names:
                name = f"{name} ({len(parts) + 1})"
            names.add(name.lower())
            kind = part.get("kind") if part.get("kind") in KINDS else d.kind
            core_in = {str(x)[:12] for x in part.get("core") or []} & {x[:12] for x in shas}
            parts.append(FeatureDraft(name=name, definition=str(part.get("definition") or d.definition),
                                      kind=kind,
                                      confidence=min(d.confidence, float(part.get("confidence", 0.8) or 0.8)),
                                      shas=shas, core=core_in or {x[:12] for x in shas},
                                      cluster_ids=list(d.cluster_ids)))
        leftover = [x for x in d.shas if x[:12] not in used]
        if leftover and parts:   # nothing may vanish: leftovers join the largest part
            biggest = max(parts, key=lambda p: len(p.shas))
            biggest.shas = sorted(biggest.shas + leftover,
                                  key=lambda x: (recs[x].get("committed_at", ""), x))
        limit = max(60, int(max_each * 1.5))
        if len(parts) >= 2 and all(len(p.shas) <= limit for p in parts):
            return parts, usage, "model"
        messages = messages + [
            {"role": "assistant", "content": res.content},
            {"role": "user", "content": f"不符合要求：需要 {lo}~{hi} 个子主题、每个不超过 {max_each} 个 commit、"
                                        f"不能一个子主题包含全部 commit。请重新拆分。"}]
    print(f"  [split] model split of {d.name!r} ({size}) not acceptable -> directory fallback", flush=True)
    return _fallback_split(d, recs, max_each), usage, "fallback"


# --------------------------------------------------------------------------- materialise
def _slug(name: str, max_len: int = 48) -> str:
    import re
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-.")
    return s[:max_len].rstrip("-.") or "feature"


def materialize(cfg: ProjectConfig, label: str, from_sha: str, to_sha: str,
                result: ClusterResult, records: list[dict], frozen: bool = False) -> dict:
    """Write feature records, assignment ledger, index and catalog for one range."""
    recs = {r["sha"]: r for r in records}
    rdir = cfg.features_dir / "ranges" / label
    rdir.mkdir(parents=True, exist_ok=True)
    for old in rdir.glob("f-*.json"):
        old.unlink()

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    features_out: list[dict] = []
    assignments: dict[str, str] = {}
    for n, d in enumerate(result.features, 1):
        fid = d.id or f"f-{cfg.name}-{label}-{n:04d}"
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
        rec = {
            "id": fid, "project": cfg.name, "name": d.name, "kind": d.kind,
            "summary": d.definition,
            "range": {"label": label, "from_sha": from_sha, "to_sha": to_sha},
            "first_seen": dates[0] if dates else None, "last_seen": dates[-1] if dates else None,
            "commits": commits,
            "areas": areas,
            "paths": [k for k, _ in sorted(path_counts.items(), key=lambda kv: -kv[1])[:8]],
            "confidence": round(d.confidence, 2),
            "impact": None, "adaptation": None,
            "continues": None,
            "provisional": d.provisional,
            "provenance": {"clustered_at": now, "model": MODEL_PRO, "clusters": d.cluster_ids},
        }
        write_json(rdir / f"{fid}.json", rec)
        features_out.append(rec)

    other_by_area: dict[str, int] = {}
    for s, area in result.other.items():
        fid = f"other-{area or 'misc'}"
        assignments[s] = fid
        other_by_area[area or "misc"] = other_by_area.get(area or "misc", 0) + 1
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
        "note": "structure-only candidate clusters used as LLM input",
        "stats": {k: v for k, v in result.stats.items() if not k.endswith("_tokens")},
    })

    # ledger
    ledger = read_json(cfg.assignments_file, {"project": cfg.name, "assignments": {}, "ranges": {}}) or {}
    ledger.setdefault("assignments", {}).update(assignments)
    ledger["ranges"][label] = {"from_sha": from_sha, "to_sha": to_sha, "total": total,
                               "assigned": len(assignments), "other": len(result.other),
                               "features": len(features_out), "frozen": frozen}
    ledger["updated_at"] = now
    write_json(cfg.assignments_file, ledger)

    # catalog
    catalog = read_json(cfg.catalog_file, {"project": cfg.name, "features": {}}) or {}
    for f in features_out:
        entry = catalog["features"].setdefault(f["id"], {"name": f["name"], "ranges": []})
        entry["name"], entry["first_range"] = f["name"], label
        if label not in entry["ranges"]:
            entry["ranges"].append(label)
    write_json(cfg.catalog_file, catalog)
    return {"range": label, "features": len(features_out), "other": len(result.other),
            "total": total, "dir": str(rdir)}
