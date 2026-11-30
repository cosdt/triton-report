"""Semantic clustering: the LLM turns candidate clusters into named features.

Flow (docs/design/02b §4):

1. render candidate clusters -> LLM groups them into theme-level features
   (whole clusters, plus explicit commit moves) -> coverage is validated
2. optional cross-segment merge when the input had to be split
3. self-check pass: merge duplicates, split over-broad features, rename
4. materialise: stable IDs, feature records, assignment ledger, index
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import clustering
from .config import MODEL_PRO, ProjectConfig
from .llm import LLMError, chat_json
from .store import read_json, write_json

KINDS = ["new_feature", "improvement", "perf", "refactor", "breaking_change",
         "hardware_specific", "infra_docs_tests"]
SEGMENT_CHARS = 70_000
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
- 每个 commit 必须且只能属于一个特性或 other。
- kind 取值：{" | ".join(KINDS)}。
- 如果某个簇的大部分 commit 属于特性 A、少数属于特性 B，用 moves 把少数 commit 移过去（to 为目标特性在 features 数组中的下标，-1 表示移到 other）。

输出 JSON：
{{"features": [{{"name": "...", "definition": "...", "kind": "...", "confidence": 0.0到1.0, "clusters": ["c001", ...], "core": ["sha前12位", ...]}}],
 "other_clusters": ["c031", ...],
 "moves": [{{"sha": "sha前12位", "to": 0}}]}}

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


def _selfcheck_prompt(items: list[str]) -> str:
    return """下面是自动聚类得到的特性列表。请审查：哪些特性是重复的（同一主题被拆成两个）？哪些过粗（一个特性里混了多个不相干主题，或超过 80 个 commit）？哪些命名不可读（是文件名或 PR 标题的堆砌）？

只输出需要执行的修改；没有问题就输出 {"ops": []}。
- merge：把 features 列表中的多个下标合并为一个，并给合并后的名称与定义。
- split：把 feature 中的一个子集 commit 拆成新特性，commits 用 sha 前 12 位。
- rename：重命名并重写定义。

输出 JSON：
{"ops": [{"op": "merge", "features": [0, 2], "name": "...", "definition": "..."},
         {"op": "split", "feature": 1, "commits": ["sha12", ...], "name": "...", "definition": "...", "kind": "..."},
         {"op": "rename", "feature": 3, "name": "...", "definition": "..."}]}

特性列表：

""" + "\n\n".join(items)


# --------------------------------------------------------------------------- helpers

def _sha12_map(records: list[dict]) -> dict[str, str]:
    return {r["sha"][:12]: r["sha"] for r in records}


def _render_draft(d: FeatureDraft, recs: dict[str, dict]) -> str:
    rs = [recs[s] for s in d.shas if s in recs]
    dates = sorted(r.get("date", "") for r in rs)
    paths = sorted({cl._dir_key(f["path"]) for r in rs for f in r.get("files", [])})[:6]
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
    for m in data.get("moves") or []:
        if str(m.get("sha"))[:12] not in sha12:
            return f"move references unknown sha {m.get('sha')}"
        to = m.get("to")
        if not isinstance(to, int) or not (-1 <= to < len(feats)):
            return f"move has invalid target {to!r}"
    return None


def _group_with_retry(messages: list[dict], cluster_ids: set[str], sha12: dict[str, str],
                      max_tokens: int = 16000) -> tuple[dict, dict]:
    data, res = chat_json(messages, model=MODEL_PRO, max_tokens=max_tokens)
    err = _validate_grouping(data, cluster_ids, sha12)  # type: ignore[arg-type]
    if err is None:
        return data, {"prompt_tokens": res.usage.get("prompt_tokens", 0),
                      "completion_tokens": res.usage.get("completion_tokens", 0), "retries": 0}
    fix = messages + [{"role": "assistant", "content": res.content},
                      {"role": "user", "content": f"输出未通过校验：{err}。请修正并重新输出完整 JSON。"}]
    data, res = chat_json(fix, model=MODEL_PRO, max_tokens=max_tokens)
    err = _validate_grouping(data, cluster_ids, sha12)  # type: ignore[arg-type]
    if err is not None:
        raise LLMError(f"clustering output invalid after retry: {err}")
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
            seg_ids, sha12)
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
            set(pseudo), sha12)
        usage["prompt_tokens"] += u["prompt_tokens"]; usage["completion_tokens"] += u["completion_tokens"]
        usage["calls"] += 1
        drafts, other2 = _to_drafts(data, pseudo, recs, sha12)
        other.update(other2)

    # 3. self-check rounds
    for _ in range(selfcheck_rounds):
        items = [_render_draft(d, recs) for d in drafts]
        if not items:
            break
        ops_data, res = chat_json([{"role": "system", "content": _SYSTEM},
                                   {"role": "user", "content": _selfcheck_prompt(items)}],
                                  model=MODEL_PRO, max_tokens=8000)
        usage["prompt_tokens"] += res.usage.get("prompt_tokens", 0)
        usage["completion_tokens"] += res.usage.get("completion_tokens", 0)
        usage["calls"] += 1
        ops = (ops_data or {}).get("ops") or []  # type: ignore[union-attr]
        stats.setdefault("selfcheck_ops", []).append(len(ops))
        if not ops:
            break
        drafts, other = _apply_ops(ops, drafts, other, recs, sha12)

    drafts = [d for d in drafts if d.shas]
    drafts.sort(key=lambda d: recs[d.shas[0]].get("committed_at", ""))
    stats.update({"features": len(drafts), "other_commits": len(other), **usage})
    return ClusterResult(features=drafts, other=other, stats=stats)


def _apply_ops(ops: list[dict], drafts: list[FeatureDraft], other: dict[str, str],
               recs: dict[str, dict], sha12: dict[str, str]) -> tuple[list[FeatureDraft], dict[str, str]]:
    """Apply self-check ops.  Indices are resolved to objects *before* any mutation so
    that a merge (which removes entries) cannot invalidate later ops.  Invalid ops are
    dropped instead of failing the whole run."""
    def _d(i) -> FeatureDraft | None:
        return drafts[i] if isinstance(i, int) and 0 <= i < len(drafts) else None

    merges: list[tuple[list[FeatureDraft], str, str]] = []
    renames: list[tuple[FeatureDraft, str, str]] = []
    splits: list[tuple[FeatureDraft, list[str], str, str, str]] = []
    for op in ops:
        kind = op.get("op")
        if kind == "merge":
            targets = [d for d in (_d(i) for i in op.get("features", [])) if d]
            if len(targets) >= 2:
                merges.append((targets, str(op.get("name") or targets[0].name),
                               str(op.get("definition") or targets[0].definition)))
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
