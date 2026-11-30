"""Incremental mode: assign each day's new commits to existing features.

Docs/design/02b §5-6.  Daily assignment is the long-term operating mode
(upstream changes must be classified as they land); consolidation is a full
re-clustering of the open range that inherits feature IDs by overlap so that
links and MCP references stay stable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import semantic
from .config import MODEL_PRO, ProjectConfig
from .llm import LLMError, chat_json
from .store import read_json, write_json

_SYSTEM = ("你是 Triton 上游变更的分类助手。给定当前特性目录和今天新合入的 commit，判断每个 "
           "commit 属于哪个特性。宁可归入已有特性，不要轻易新建。只输出 JSON。")


@dataclass
class DayResult:
    date: str
    to_feature: dict[str, str] = field(default_factory=dict)        # sha -> feature id | "new" | "other"
    roles: dict[str, str] = field(default_factory=dict)             # sha12 -> core|related
    new_features: list[dict] = field(default_factory=list)          # {name, definition, kind, shas}


# --------------------------------------------------------------------------- prompts

def _catalog_block(features: list[dict], recs: dict[str, dict]) -> str:
    lines = []
    for k, f in enumerate(features):
        commits = f.get("commits", [])
        examples = [(recs.get(c["sha"], {}).get("phase1") or {}).get("intent") or c.get("title", "")
                    for c in commits[:3]]
        paths = ", ".join(f.get("paths", [])[:3])
        lines.append(f"- #{k}  {f['id']}  名称：{f['name']}  定义：{(f.get('summary') or '')[:160]}  "
                     f"路径：{paths}  （{len(commits)} 个 commit）示例：{' | '.join(e[:80] for e in examples if e)}")
    return "\n".join(lines) or "（目录为空）"


def _resolve_id(to: str, features: list[dict]) -> str:
    """Accept '#k', 'k', a shorthand like 'P016' / '0012', or the full id."""
    to = str(to).strip()
    known = [f["id"] for f in features]
    if to in known:
        return to
    if to.startswith("#") and to[1:].isdigit() and int(to[1:]) < len(known):
        return known[int(to[1:])]
    if to.isdigit() and int(to) < len(known):
        return known[int(to)]
    suffix_matches = [k for k in known if k.endswith("-" + to) or k.split("-")[-1] == to]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    return to


def _cards(records: list[dict]) -> str:
    lines = []
    for r in records:
        p1 = r.get("phase1") or {}
        ds = r.get("diff_stat", {})
        lines.append(f"- {r['sha'][:12]} [{r.get('area')}/{p1.get('category')}] "
                     f"+{ds.get('additions', 0)}/-{ds.get('deletions', 0)} "
                     f"{p1.get('intent') or r.get('desc') or r['title']}")
    return "\n".join(lines)


def _prompt(date: str, catalog: str, cards: str) -> str:
    return f"""# 当前特性目录
{catalog}

# {date} 新合入的 commit
{cards}

任务：对上面每个 commit 做三选一——
- 归入已有特性：to 填该特性的句柄（如 #3）或 id（如 f-triton-v3.9.0..HEAD-0003）；
- 新建特性：to 填 "new"，并在 new_features 里给出名称（英文，沿用上游术语）、一句话定义（中文）、kind 和包含的 commit；
- 其他：to 填 "other"（零散小修、测试、文档，不成主题）。
约束：每个 commit 必须且只能出现一次。绝大多数 commit 都应该能归入已有特性（同一个主题的后续修正、配套测试、文档都算归入已有）；只有当 commit 明确开启了一个目录里没有的新主题时才新建，同一天内属于同一新主题的 commit 合并为一个新特性，一天新建通常不超过 1~2 个。
kind 取值：{" | ".join(semantic.KINDS)}。

输出 JSON：
{{"assignments": [{{"sha": "<sha前12位>", "to": "<特性id 或 new 或 other>", "role": "core|related"}}],
 "new_features": [{{"name": "...", "definition": "...", "kind": "...", "shas": ["<sha前12位>", ...]}}]}}"""


# --------------------------------------------------------------------------- assignment

def _validate(data: dict, records: list[dict], known_ids: set[str], features: list[dict]) -> str | None:
    sha12 = {r["sha"][:12] for r in records}
    seen: list[str] = []
    assignments = data.get("assignments") or []
    for a in assignments:
        s = str(a.get("sha", ""))[:12]
        if s not in sha12:
            return f"unknown sha {s}"
        seen.append(s)
        to = _resolve_id(a.get("to", ""), features)
        a["to"] = to
        if to not in ("new", "other") and to not in known_ids:
            return f"unknown feature id {to}"
        if a.get("role") not in ("core", "related"):
            return f"bad role for {s}"
    if set(seen) != sha12 or len(seen) != len(sha12):
        return f"every commit must appear exactly once (missing: {sorted(sha12 - set(seen))[:5]})"
    new_shas = {str(s)[:12] for nf in data.get("new_features") or [] for s in nf.get("shas", [])}
    new_assigned = {str(a["sha"])[:12] for a in assignments if a.get("to") == "new"}
    if new_shas != new_assigned:
        return "new_features.shas must equal the commits assigned to 'new'"
    for nf in data.get("new_features") or []:
        if not nf.get("name") or not nf.get("definition"):
            return "new feature missing name/definition"
    return None


def assign_day(cfg: ProjectConfig, features: list[dict], records: list[dict]) -> DayResult:
    recs = {r["sha"]: r for r in records}
    known_ids = {f["id"] for f in features}
    messages = [{"role": "system", "content": _SYSTEM},
                {"role": "user", "content": _prompt(records[0]["date"], _catalog_block(features, recs),
                                                    _cards(records))}]
    data, res = chat_json(messages, model=MODEL_PRO, max_tokens=6000)
    err = _validate(data, records, known_ids, features)  # type: ignore[arg-type]
    n_new = sum(1 for a in (data.get("assignments") or []) if a.get("to") == "new")  # type: ignore[union-attr]
    if err is None and len(features) >= 5 and n_new >= 3:
        err = (f"这一天新建了 {n_new} 个 commit 的特性，过多。请先逐条对照目录，把与已有主题相关的 commit 归入已有特性；"
               "只有明确开启目录中不存在的新主题时才新建。")
    if err is not None:
        fix = messages + [{"role": "assistant", "content": res.content},
                          {"role": "user", "content": f"输出未通过校验或约束：{err}。请修正并重新输出完整 JSON。"}]
        data, _ = chat_json(fix, model=MODEL_PRO, max_tokens=6000)
        err = _validate(data, records, known_ids, features)  # type: ignore[arg-type]
        if err is not None:
            raise LLMError(f"daily assignment invalid after retry: {err}")
    out = DayResult(date=records[0]["date"])
    for a in data.get("assignments") or []:  # type: ignore[union-attr]
        s = str(a["sha"])[:12]
        full = next(r["sha"] for r in records if r["sha"].startswith(s))
        out.to_feature[full] = str(a["to"])
        out.roles[s] = str(a.get("role", "related"))
    out.new_features = [dict(nf) for nf in data.get("new_features") or []]  # type: ignore[union-attr]
    return out


def apply_day(cfg: ProjectConfig, label: str, features: list[dict], day: DayResult,
              recs: dict[str, dict], counter: list[int]) -> dict[str, str]:
    """Mutate the feature records in place.  Returns sha -> feature id (or other-{area})."""
    by_id = {f["id"]: f for f in features}
    assigned: dict[str, str] = {}
    new_fid: dict[int, str] = {}
    for sha, to in day.to_feature.items():
        r = recs[sha]
        role = day.roles.get(sha[:12], "related")
        area = r.get("area") or "misc"
        if to == "other":
            assigned[sha] = f"other-{area}"
            continue
        if to == "new":
            nf = next((n for n in day.new_features if sha[:12] in [str(s)[:12] for s in n.get("shas", [])]), None)
            if nf is None:
                assigned[sha] = f"other-{area}"
                continue
            key = id(nf)
            if key not in new_fid:
                counter[0] += 1
                fid = f"f-{cfg.name}-{label}-P{counter[0]:03d}"
                new_fid[key] = fid
                features.append({
                    "id": fid, "project": cfg.name, "name": nf["name"],
                    "kind": nf.get("kind") if nf.get("kind") in semantic.KINDS else "improvement",
                    "summary": nf["definition"], "range": {"label": label},
                    "first_seen": r.get("date"), "last_seen": r.get("date"), "commits": [],
                    "areas": [], "paths": [], "confidence": 0.6, "impact": None, "adaptation": None,
                    "continues": None, "provisional": True,
                })
                by_id[fid] = features[-1]
            to = new_fid[key]
        f = by_id.get(to)
        if f is None:
            assigned[sha] = f"other-{area}"
            continue
        f["commits"].append({"sha": sha, "date": r.get("date"), "title": r.get("title"),
                             "pr": r.get("pr"), "role": role, "area": r.get("area")})
        f["last_seen"] = max(f.get("last_seen") or r.get("date"), r.get("date"))
        if area != "misc" and area not in f["areas"]:
            f["areas"].append(area)
        for fl in r.get("files", []):
            d = fl["path"].rsplit("/", 1)[0]
            if d not in f["paths"] and len(f["paths"]) < 8:
                f["paths"].append(d)
        assigned[sha] = to
    return assigned


# --------------------------------------------------------------------------- features <-> drafts

def drafts_from_features(features: list[dict]) -> list[semantic.FeatureDraft]:
    return [semantic.FeatureDraft(
        id=f["id"], name=f["name"], definition=f.get("summary") or "",
        kind=f.get("kind", "improvement"), confidence=f.get("confidence", 0.7),
        shas=[c["sha"] for c in f["commits"]],
        core={c["sha"][:12] for c in f["commits"] if c.get("role") == "core"},
        provisional=bool(f.get("provisional"))) for f in features]


def inherit_ids(old: list[semantic.FeatureDraft], new: list[semantic.FeatureDraft]) -> dict:
    """Give new drafts the IDs of overlapping old features (docs/design/01 §7).

    A new draft inherits an old feature's id when their commit sets overlap
    with Jaccard >= 0.5, when they share >= 60% of the smaller core set, or when
    the old feature is almost entirely absorbed (>= 80% of its commits are inside
    the new one) — the consolidation-merge case, where the biggest absorbed
    feature keeps its id."""
    used: set[str] = set()
    report = {"inherited": 0, "new": 0, "deprecated": 0}
    for d in new:
        ds, best, best_score = set(d.shas), None, 0.0
        for o in old:
            if o.id in used or not o.id:
                continue
            os_ = set(o.shas)
            inter = len(ds & os_)
            jac = inter / len(ds | os_) if (ds | os_) else 0.0
            cores = [len(d.core), len(o.core)]
            core_overlap = len(d.core & o.core) / max(1, min(cores)) if cores else 0.0
            absorbed = inter / len(os_) if os_ else 0.0
            score = max(jac, core_overlap if core_overlap >= 0.6 else 0.0,
                        absorbed if absorbed >= 0.8 else 0.0)
            if score >= 0.5 and score > best_score:
                best, best_score = o, score
        if best is not None:
            d.id, d.provisional = best.id, bool(best.provisional)
            used.add(best.id)
            report["inherited"] += 1
        else:
            d.id = None
            report["new"] += 1
    report["deprecated"] = sum(1 for o in old if o.id and o.id not in used)
    return report


def _next_number(label: str, project: str, ids: list[str]) -> int:
    nums = [int(m.group(1)) for i in ids
            if (m := re.match(rf"f-{re.escape(project)}-{re.escape(label)}-(\d{{4}})$", i))]
    return (max(nums) if nums else 0) + 1


# --------------------------------------------------------------------------- replay / consolidate

def replay(cfg: ProjectConfig, label: str, from_sha: str, to_sha: str, records: list[dict],
           seed_features: list[dict] | None = None, consolidate: bool = True,
           selfcheck_rounds: int = 1) -> dict:
    """Replay the open range day by day — validation of the incremental mode."""
    recs = {r["sha"]: r for r in records}
    features: list[dict] = []
    for f in seed_features or []:
        g = dict(f)
        g["commits"] = [dict(c) for c in f.get("commits", [])]
        features.append(g)
    counter = [0]
    by_date: dict[str, list[dict]] = {}
    for r in records:
        by_date.setdefault(r["date"], []).append(r)
    other: dict[str, str] = {}
    stats = {"days": 0, "commits": 0, "to_existing": 0, "to_new": 0, "to_other": 0,
             "provisional_created": 0, "per_day": []}
    processed: list[dict] = []
    for date in sorted(by_date):
        day_recs = sorted(by_date[date], key=lambda r: r["committed_at"])
        known = {f["id"] for f in features}
        before = len(features)
        day = assign_day(cfg, features, day_recs)
        assigned = apply_day(cfg, label, features, day, recs, counter)
        for sha, fid in assigned.items():
            if fid.startswith("other-"):
                other[sha] = recs[sha].get("area") or "misc"
                stats["to_other"] += 1
            elif fid in known:
                stats["to_existing"] += 1
            else:
                stats["to_new"] += 1
        stats["provisional_created"] += len(features) - before
        stats["days"] += 1
        stats["commits"] += len(day_recs)
        stats["per_day"].append({"date": date, "n": len(day_recs),
                                 "existing": sum(1 for v in assigned.values() if v in known),
                                 "new": len(features) - before, "features": len(features)})
        print(f"  {date} {len(day_recs):>2} commits -> existing {stats['per_day'][-1]['existing']:>2} "
              f"new {len(features) - before} (features so far {len(features)})", flush=True)
        processed.extend(day_recs)
        result = semantic.ClusterResult(features=drafts_from_features(features), other=other, stats={})
        semantic.materialize(cfg, label, from_sha, to_sha, result, processed, frozen=False)
    if consolidate:
        stats["consolidation"] = consolidate_range(cfg, label, from_sha, to_sha, records, features,
                                                   selfcheck_rounds)
        stats["features_after_consolidation"] = len(
            [f for f in read_json(cfg.features_dir / "ranges" / label / "index.json")["features"]])
    stats["features_before_consolidation"] = len(features)
    return stats


def consolidate_range(cfg: ProjectConfig, label: str, from_sha: str, to_sha: str,
                      records: list[dict], current_features: list[dict],
                      selfcheck_rounds: int = 1) -> dict:
    """Full re-clustering of the open range; IDs inherited by overlap, new ones numbered on."""
    result = semantic.cluster_records(cfg, label, records, selfcheck_rounds=selfcheck_rounds)
    report = inherit_ids(drafts_from_features(current_features), result.features)
    n = _next_number(label, cfg.name, [f["id"] for f in current_features])
    for d in result.features:
        if d.id is None:
            d.id = f"f-{cfg.name}-{label}-{n:04d}"
            n += 1
    result.stats["consolidation"] = report
    out = semantic.materialize(cfg, label, from_sha, to_sha, result, records, frozen=False)
    report["materialized"] = out
    return report
