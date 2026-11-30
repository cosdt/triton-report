"""Structure-first pre-clustering (zero LLM).

Commits are nodes; an edge exists when two commits look like the same piece
of work: they change the same files (dominant signal), the same directories,
carry the same ``[Area]`` tag, reference the same issue, or land close in
time.  Communities found on this graph are *candidate clusters* — a compact
way to hand a few hundred commits to the LLM.  Cluster boundaries are not
trusted; the LLM merges, splits and names them (see semantic.py).

Weights and thresholds are the initial values from docs/design/02b §3.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date

import networkx as nx


@dataclass
class Params:
    k_files: float = 2.0        # sharing this many files saturates the file term
    w_files: float = 1.0
    w_dirs: float = 0.3
    w_area: float = 0.2
    w_time: float = 0.3
    w_issue: float = 0.8
    tau_days: float = 14.0
    threshold: float = 0.6      # minimum edge weight
    max_cluster: int = 40       # split bigger communities before handing to the LLM
    resolution: float = 1.0     # Louvain resolution
    seed: int = 42


@dataclass
class Cluster:
    cluster_id: str
    shas: list[str]
    first_date: str
    last_date: str
    areas: list[str] = field(default_factory=list)
    types: list[str] = field(default_factory=list)
    top_paths: list[tuple[str, int]] = field(default_factory=list)
    split_from: str | None = None


def _dir_key(path: str, depth: int = 2) -> str:
    parts = path.split("/")
    return "/".join(parts[:depth]) if len(parts) > depth else parts[0]


def _file_set(rec: dict) -> set[str]:
    return {f["path"] for f in rec.get("files", []) if not f["path"].endswith((".md", ".rst"))}


def _dir_set(rec: dict) -> set[str]:
    return {_dir_key(f["path"]) for f in rec.get("files", [])}


def _issues(rec: dict) -> set[int]:
    meta = rec.get("pr_meta") or {}
    return set(meta.get("linked_issues") or [])


def _day(rec: dict) -> int:
    try:
        return date.fromisoformat(rec.get("date", "1970-01-01")).toordinal()
    except ValueError:
        return 0


def build_edges(records: list[dict], p: Params) -> list[tuple[str, str, float]]:
    """Weighted edges between commits that share at least one file or issue."""
    files = {r["sha"]: _file_set(r) for r in records}
    dirs = {r["sha"]: _dir_set(r) for r in records}
    issues = {r["sha"]: _issues(r) for r in records}
    area = {r["sha"]: r.get("area") for r in records}
    day = {r["sha"]: _day(r) for r in records}

    by_file: dict[str, list[str]] = defaultdict(list)
    for sha, fs in files.items():
        for f in fs:
            by_file[f].append(sha)
    by_issue: dict[int, list[str]] = defaultdict(list)
    for sha, iss in issues.items():
        for i in iss:
            by_issue[i].append(sha)

    candidates: set[tuple[str, str]] = set()
    for shas in by_file.values():
        for i in range(len(shas)):
            for j in range(i + 1, len(shas)):
                a, b = shas[i], shas[j]
                candidates.add((a, b) if a < b else (b, a))
    for shas in by_issue.values():
        for i in range(len(shas)):
            for j in range(i + 1, len(shas)):
                a, b = shas[i], shas[j]
                candidates.add((a, b) if a < b else (b, a))

    edges: list[tuple[str, str, float]] = []
    for a, b in candidates:
        shared = len(files[a] & files[b])
        file_term = min(1.0, shared / p.k_files) if shared else 0.0
        da, db = dirs[a], dirs[b]
        dir_term = (len(da & db) / len(da | db)) if (da and db) else 0.0
        area_term = 1.0 if (area[a] and area[a] == area[b]) else 0.0
        dt = abs(day[a] - day[b])
        time_term = 0.0 if dt > 6 * p.tau_days else pow(2.718281828, -dt / p.tau_days)
        issue_term = 1.0 if (issues[a] & issues[b]) else 0.0
        w = (p.w_files * file_term + p.w_dirs * dir_term + p.w_area * area_term
             + p.w_time * time_term + p.w_issue * issue_term)
        if w >= p.threshold:
            edges.append((a, b, round(w, 4)))
    return edges


def _split_by_dir(shas: list[str], recs: dict[str, dict], max_size: int) -> list[list[str]]:
    """Greedy packing of a too-big community into chunks that keep directories together."""
    groups: dict[str, list[str]] = defaultdict(list)
    for sha in shas:
        fs = [f["path"] for f in recs[sha].get("files", [])]
        key = _dir_key(fs[0], 3) if fs else "(none)"
        groups[key].append(sha)
    chunks: list[list[str]] = []
    current: list[str] = []
    for key in sorted(groups, key=lambda k: -len(groups[k])):
        g = groups[key]
        if current and len(current) + len(g) > max_size:
            chunks.append(current)
            current = []
        current.extend(g)
        while len(current) > max_size:
            chunks.append(current[:max_size])
            current = current[max_size:]
    if current:
        chunks.append(current)
    return chunks


def precluster(records: list[dict], p: Params | None = None) -> tuple[list[Cluster], dict]:
    """Return candidate clusters (oldest first) and graph statistics."""
    p = p or Params()
    recs = {r["sha"]: r for r in records}
    edges = build_edges(records, p)
    g = nx.Graph()
    g.add_nodes_from(recs)
    for a, b, w in edges:
        g.add_edge(a, b, weight=w)
    communities = [list(c) for c in nx.community.louvain_communities(
        g, weight="weight", resolution=p.resolution, seed=p.seed)]
    communities.sort(key=lambda c: min(_day(recs[s]) for s in c))

    flat: list[list[str]] = []
    n_split = 0
    for comm in communities:
        if len(comm) > p.max_cluster:
            for chunk in _split_by_dir(comm, recs, p.max_cluster):
                flat.append(sorted(chunk, key=lambda s: recs[s].get("committed_at", "")))
            n_split += 1
        else:
            flat.append(sorted(comm, key=lambda s: recs[s].get("committed_at", "")))

    clusters: list[Cluster] = []
    for i, shas in enumerate(flat, 1):
        rs = [recs[s] for s in shas]
        path_counts: dict[str, int] = defaultdict(int)
        for r in rs:
            for f in r.get("files", []):
                path_counts[_dir_key(f["path"], 2)] += 1
        areas = sorted({r.get("area") for r in rs if r.get("area")})
        types = sorted({r.get("type") for r in rs if r.get("type")})
        dates = sorted(r.get("date", "") for r in rs)
        clusters.append(Cluster(
            cluster_id=f"c{i:03d}", shas=shas, first_date=dates[0], last_date=dates[-1],
            areas=areas, types=types,
            top_paths=sorted(path_counts.items(), key=lambda kv: -kv[1])[:5],
        ))
    stats = {
        "commits": len(records), "edges": len(edges),
        "communities": len(communities), "clusters": len(clusters),
        "split_communities": n_split,
        "singletons": sum(1 for c in clusters if len(c.shas) == 1),
        "isolated_nodes": sum(1 for n in g.nodes if g.degree(n) == 0),
        "largest": max((len(c.shas) for c in clusters), default=0),
    }
    return clusters, stats


def render_cluster(c: Cluster, recs: dict[str, dict], max_commits: int = 12) -> str:
    """Compact text summary of one candidate cluster for the LLM."""
    paths = ", ".join(f"{k}({n})" for k, n in c.top_paths) or "(none)"
    lines = [
        f"簇 {c.cluster_id}：{len(c.shas)} 个 commit，{c.first_date} ~ {c.last_date}，"
        f"areas {c.areas or '-'}，types {c.types or '-'}",
        f"  路径：{paths}",
    ]
    for sha in c.shas[:max_commits]:
        r = recs[sha]
        ds = r.get("diff_stat", {})
        intent = (r.get("phase1") or {}).get("intent") or r.get("desc") or r["title"]
        cat = (r.get("phase1") or {}).get("category") or "-"
        lines.append(f"  - {sha[:12]} +{ds.get('additions', 0)}/-{ds.get('deletions', 0)} "
                     f"[{cat}] {intent}")
    if len(c.shas) > max_commits:
        rest = c.shas[max_commits:]
        lines.append(f"  ... 另有 {len(rest)} 个 commit: " + ", ".join(s[:12] for s in rest))
    return "\n".join(lines)
