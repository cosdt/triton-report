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
    # commits that landed in the "other" bucket of this range (for review in the UI)
    from .store import read_commit_records
    other_commits = []
    for r in read_commit_records(cfg.commits_dir).values():
        fid = str(r.get("feature_id") or "")
        if fid.startswith("other-") and r.get("first_seen_range") == label:
            other_commits.append({"sha": r["sha"], "title": r.get("title"), "area": r.get("area"),
                                  "date": r.get("date"),
                                  "category": (r.get("phase1") or {}).get("category")})
    other_commits.sort(key=lambda c: (c.get("date") or "", c["sha"]))
    dates = [t["first_seen"] for t in timeline] + [t["last_seen"] for t in timeline]
    dates = [d for d in dates if d]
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
        "from_date": min(dates) if dates else None,
        "to_date": max(dates) if dates else None,
        "other_commits": other_commits,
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
    manifest = publish_manifest()
    return {"written": str(out), "kpi": view["kpi"], "manifest": sorted(manifest["projects"])}


def publish_manifest() -> dict:
    """data/views/manifest.json — which project/range views exist, for the dashboard's
    switchers.  Default range per project: the latest closed (non-HEAD) range by
    end date, else the latest range."""
    projects: dict[str, dict] = {}
    for path in sorted(VIEWS_DIR.glob("*/*.json")):
        view = read_json(path)
        if not view:
            continue
        label = view["range"]
        entry = {"label": label, "frozen": bool(view.get("frozen")),
                 "open": label.endswith("HEAD"), "features": view["kpi"]["features"],
                 "total_commits": view["kpi"]["total_commits"], "other_commits": view["kpi"]["other_commits"],
                 "from_date": view.get("from_date"), "to_date": view.get("to_date"),
                 "generated_at": view.get("generated_at")}
        proj = projects.setdefault(view["project"], {"ranges": []})
        proj["ranges"] = [r for r in proj["ranges"] if r["label"] != label] + [entry]
    manifest = {"generated_at": now_iso(), "projects": projects}
    for name, proj in projects.items():
        ranges = sorted(proj["ranges"], key=lambda r: (r.get("to_date") or "", r["label"]))
        closed = [r for r in ranges if not r["open"]]
        proj["ranges"] = ranges
        proj["default_range"] = (closed[-1] if closed else ranges[-1])["label"] if ranges else None
        proj["label"] = "Triton (upstream)" if name == "triton" else "triton-ascend"
        proj["has_impact"] = name == "triton"
    from .store import write_json
    write_json(VIEWS_DIR / "manifest.json", manifest)
    return manifest
