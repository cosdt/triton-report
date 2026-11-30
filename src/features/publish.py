"""publish: dashboard aggregates (data/views/{project}/{range}.json).

Reads a range's index.json + feature records + commit records and writes the
KPI / timeline / distribution blocks the overview page needs (docs/design/05
§3.1).  Everything is static JSON; the frontend projects time ranges itself.
"""
from __future__ import annotations

from collections import Counter

from .config import ProjectConfig, VIEWS_DIR
from .store import now_iso, read_json

IMPACT_ORDER = ["high", "medium", "low", "none"]


def build_view(cfg: ProjectConfig, label: str) -> dict:
    rdir = cfg.features_dir / "ranges" / label
    index = read_json(rdir / "index.json")
    if not index:
        raise SystemExit(f"no index.json for {cfg.name} {label}; run `cluster` first")
    feats = [read_json(rdir / f"{e['id']}.json") for e in index["features"]]
    feats = [f for f in feats if f]

    impact = Counter((f.get("impact") or {}).get("level") or "unanalyzed" for f in feats)
    effort = Counter((f.get("adaptation") or {}).get("effort") or "-" for f in feats)
    kinds = Counter(f.get("kind") for f in feats)
    areas = Counter()
    for f in feats:
        areas.update(f.get("areas") or [])
    timeline = [{
        "id": f["id"], "name": f["name"], "kind": f["kind"],
        "impact_level": (f.get("impact") or {}).get("level"),
        "first_seen": f["first_seen"], "last_seen": f["last_seen"],
        "commit_count": len(f["commits"]),
    } for f in feats if f.get("first_seen")]
    timeline.sort(key=lambda t: (t["first_seen"], t["id"]))
    total = index.get("total_commits", 0)
    other = index.get("other_bucket", {}).get("count", 0)
    view = {
        "project": cfg.name, "range": label, "frozen": index.get("frozen", False),
        "generated_at": now_iso(),
        "from_sha": index.get("from_sha"), "to_sha": index.get("to_sha"),
        "kpi": {
            "features": len(feats),
            "total_commits": total,
            "feature_commits": sum(len(f["commits"]) for f in feats),
            "other_commits": other,
            "other_ratio": round(other / total, 3) if total else 0.0,
            "impact": {k: impact.get(k, 0) for k in IMPACT_ORDER + ["unanalyzed"] if impact.get(k)},
            "effort": {k: effort.get(k, 0) for k in ("S", "M", "L") if effort.get(k)},
            "kinds": dict(kinds),
            "single_commit_features": sum(1 for f in feats if len(f["commits"]) == 1),
            "mean_confidence": round(sum(f.get("confidence", 0) for f in feats) / len(feats), 3)
            if feats else 0.0,
        },
        "timeline": timeline,
        "hot_areas": areas.most_common(12),
        "stats": index.get("stats", {}),
    }
    if cfg.name == "triton":
        view["context_note"] = "triton-ascend main 当前对应上游 3.6.0"
    return view


def publish_range(cfg: ProjectConfig, label: str) -> dict:
    view = build_view(cfg, label)
    out = VIEWS_DIR / cfg.name / f"{label}.json"
    from .store import write_json
    write_json(out, view)
    return {"written": str(out), "kpi": view["kpi"]}
