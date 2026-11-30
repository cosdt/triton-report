"""report: human-readable evaluation of a clustered range (markdown).

Usage: python -m src.features.cli report --range v3.8.0..v3.9.0 [--full]
Writes ``data/projects/{p}/features/ranges/{label}/_report.md`` and prints it.
"""
from __future__ import annotations

from collections import Counter

from .config import ProjectConfig
from .store import read_json


def build_report(cfg: ProjectConfig, label: str, full: bool = False) -> str:
    rdir = cfg.features_dir / "ranges" / label
    index = read_json(rdir / "index.json")
    if not index:
        raise SystemExit(f"no index.json for {label}")
    feats = [read_json(rdir / f"{e['id']}.json") for e in index["features"]]
    feats = [f for f in feats if f]
    s = index.get("stats", {})
    other = index.get("other_bucket", {})
    lines = [f"# 聚类评估：{cfg.name} {label}", "",
             f"- commit 总数 {index.get('total_commits')}；特性 {len(feats)} 个；"
             f"其他变更 {other.get('count', 0)}（{other.get('count', 0) / max(1, index.get('total_commits', 1)):.0%}）",
             f"- 图：{s.get('communities')} 个社区 → {s.get('clusters')} 个候选簇（{s.get('edges')} 条边，"
             f"{s.get('hub_files')} 个枢纽文件被排除）；自检操作数 {s.get('selfcheck_ops')}",
             f"- 目标密度 {s.get('target')}；单 commit 特性 {sum(1 for f in feats if len(f['commits']) == 1)} 个；"
             f"平均置信度 {sum(f.get('confidence', 0) for f in feats) / max(1, len(feats)):.2f}",
             f"- 其他变更按区域：{', '.join(f'{k} {v}' for k, v in sorted(other.get('by_area', {}).items(), key=lambda kv: -kv[1])[:10])}",
             "", "| # | 特性 | kind | commits (core) | 影响 | 工作量 | 置信 | 区间 |", "|---|---|---|---|---|---|---|---|"]
    for i, f in enumerate(feats, 1):
        imp = (f.get("impact") or {}).get("level") or "-"
        eff = (f.get("adaptation") or {}).get("effort") or "-"
        core = sum(1 for c in f["commits"] if c["role"] == "core")
        lines.append(f"| {i} | {f['name']}{' *(provisional)*' if f.get('provisional') else ''} | {f['kind']} | "
                     f"{len(f['commits'])} ({core}) | {imp} | {eff} | {f.get('confidence', 0):.2f} | "
                     f"{f.get('first_seen')} ~ {f.get('last_seen')} |")
    lines += ["", "## 每个特性的摘要与代表性 commit", ""]
    for i, f in enumerate(feats, 1):
        lines.append(f"### {i}. {f['name']}  ({f['kind']}, {len(f['commits'])} commits, "
                     f"areas: {', '.join(f.get('areas', [])[:5]) or '-'})")
        lines.append(f"定义：{f.get('summary')}")
        if (f.get("impact") or {}).get("rationale"):
            lines.append(f"影响：{(f['impact'] or {}).get('level')} — {(f['impact'] or {}).get('rationale')}")
        lines.append("路径：" + ", ".join(f.get("paths", [])[:6]))
        commits = [c for c in f["commits"] if c["role"] == "core"] if not full else f["commits"]
        for c in commits[:6 if not full else 50]:
            lines.append(f"- [{'core' if c['role'] == 'core' else 'rel'}] {c['sha'][:10]} {c['title'][:100]}")
        more = len(f["commits"]) - (6 if not full else 50)
        if more > 0:
            lines.append(f"- ... 另有 {more} 个 commit")
        lines.append("")
    md = "\n".join(lines)
    (rdir / "_report.md").write_text(md, encoding="utf-8")
    return md
