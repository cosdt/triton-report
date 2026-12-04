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

import fnmatch
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date

import networkx as nx

from .titles import area_key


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
    max_cluster: int = 20       # split bigger communities before handing to the LLM
    resolution: float = 1.0     # Louvain resolution
    seed: int = 42
    # Files changed by more than this many commits are "hubs" (test_core.py,
    # language/core.py, a backend's compiler.py ...): they carry no signal about
    # "same piece of work" and would glue everything into giant communities.
    hub_df_max: int | None = None   # default: max(8, 2.5% of commits)
    exclude_tests: bool = True      # test/doc paths never create edges
    exclude_registry: bool = True   # registration points (python/src/*.cc, ...) never create edges
    # Second-chance edges for commits that ended up with no edge at all (backend
    # lowering PRs that touch nothing but hub files): same depth-3 directory, same
    # [Area] tag, within `weak_window_days`.  Weight equals the threshold.
    weak_weight: float = 0.6
    weak_window_days: int = 60

_TEST_PREFIXES = ("python/test/", "test/", "unittest/", "python/tutorials/", "docs/",
                  "benchmarks/", ".github/")

# Files every other PR seems to touch because that is where things get registered
# (C++ bindings entry points, dialect registration, TableGen op definitions, build
# lists).  Sharing them says nothing about "same piece of work".
_REGISTRY_PATTERNS = (
    "python/src/*.cc", "python/src/*.h", "bin/RegisterTritonDialects.h",
    "include/triton/Dialect/*/IR/*.td",
    "**/CMakeLists.txt", "CMakeLists.txt",
)


def _is_registry(path: str) -> bool:
    return any(fnmatch.fnmatch(path, pat) for pat in _REGISTRY_PATTERNS)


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


def _is_test_path(path: str) -> bool:
    return path.startswith(_TEST_PREFIXES) or path.endswith((".md", ".rst"))


def _issues(rec: dict) -> set[int]:
    meta = rec.get("pr_meta") or {}
    return set(meta.get("linked_issues") or [])


def _day(rec: dict) -> int:
    try:
        return date.fromisoformat(rec.get("date", "1970-01-01")).toordinal()
    except ValueError:
        return 0


def hub_files(records: list[dict], p: Params) -> set[str]:
    """Files changed by too many commits to say anything about 'same work'."""
    df: dict[str, int] = defaultdict(int)
    for r in records:
        for f in _file_set(r):
            df[f] += 1
    hub_max = p.hub_df_max if p.hub_df_max is not None else max(8, round(0.025 * len(records)))
    return {f for f, n in df.items() if n > hub_max}


def build_edges(records: list[dict], p: Params, with_stats: bool = False):
    """Weighted edges between commits that share at least one file or issue.

    Strong edges come from shared (non-hub, non-test, non-registry) files or a shared
    issue.  Commits left without any edge then get second-chance *weak* edges
    (see ``_weak_edges``).  With ``with_stats`` also returns the number of weak edges."""
    files = {r["sha"]: _file_set(r) for r in records}
    dirs = {r["sha"]: _dir_set(r) for r in records}
    issues = {r["sha"]: _issues(r) for r in records}
    area = {r["sha"]: area_key(r.get("area")) for r in records}
    day = {r["sha"]: _day(r) for r in records}

    hubs = hub_files(records, p)

    by_file: dict[str, list[str]] = defaultdict(list)
    for sha, fs in files.items():
        for f in fs:
            if f in hubs or (p.exclude_tests and _is_test_path(f)) \
                    or (p.exclude_registry and _is_registry(f)):
                continue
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
        shared = len((files[a] & files[b]) - hubs)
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

    n_weak = 0
    if p.weak_weight > 0:
        linked = {s for a, b, _ in edges for s in (a, b)}
        weak = _weak_edges(records, p, files, area, day, linked)
        n_weak = len(weak)
        edges.extend(weak)
    return (edges, n_weak) if with_stats else edges


def _weak_key(path: str) -> str | None:
    """Directory key for weak edges: depth 3, or the parent directory for 3-segment
    paths.  Shallower paths (top-level files) carry no directory signal."""
    parts = path.split("/")
    if len(parts) >= 4:
        return "/".join(parts[:3])
    if len(parts) == 3:
        return "/".join(parts[:2])
    return None


def _weak_edges(records: list[dict], p: Params, files: dict[str, set[str]],
                area: dict, day: dict, linked: set[str]) -> list[tuple[str, str, float]]:
    """Second-chance edges for commits with no strong edge.

    Backend-lowering PRs often touch nothing but hub files (a backend's
    ``LoadStoreOpToLLVM.cpp``, ``compiler.py``), so hub exclusion leaves them isolated.
    Two unlinked commits that touch the same depth-3 directory, carry the same
    [Area] tag and landed within ``weak_window_days`` get an edge at the threshold
    weight: enough to pre-group a time-local series, too weak to glue a whole backend."""
    by_dir: dict[str, list[str]] = defaultdict(list)
    for r in records:
        s = r["sha"]
        if s in linked:
            continue
        for f in files[s]:
            if _is_test_path(f) or (p.exclude_registry and _is_registry(f)):
                continue
            k = _weak_key(f)
            if k:
                by_dir[k].append(s)
    out: list[tuple[str, str, float]] = []
    seen: set[tuple[str, str]] = set()
    for members in by_dir.values():
        shas = sorted(set(members))
        for i in range(len(shas)):
            for j in range(i + 1, len(shas)):
                a, b = shas[i], shas[j]
                if area[a] != area[b] or abs(day[a] - day[b]) > p.weak_window_days:
                    continue
                if (a, b) not in seen:
                    seen.add((a, b))
                    out.append((a, b, round(p.weak_weight, 4)))
    return out


def _split_community(g: nx.Graph, members: list[str], p: Params, recs: dict[str, dict]) -> list[list[str]]:
    """Break an oversized community into pieces <= max_cluster.

    First try harder: re-run Louvain on the sub-graph with increasing resolution
    (giant communities are usually loose confederations held together by a few
    medium-frequency files).  Fall back to directory packing for whatever is
    still too big."""
    sub = g.subgraph(members)
    res = p.resolution
    for _ in range(4):
        res *= 2
        comms = [list(c) for c in nx.community.louvain_communities(
            sub, weight="weight", resolution=res, seed=p.seed)]
        if all(len(c) <= p.max_cluster for c in comms) and len(comms) > 1:
            return [sorted(c, key=lambda s: recs[s].get("committed_at", "")) for c in comms]
    out: list[list[str]] = []
    for c in comms:
        if len(c) > p.max_cluster:
            out.extend(_split_by_dir(c, recs, p.max_cluster))
        else:
            out.append(sorted(c, key=lambda s: recs[s].get("committed_at", "")))
    return out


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
    edges, n_weak = build_edges(records, p, with_stats=True)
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
            for chunk in _split_community(g, comm, p, recs):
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
        "commits": len(records), "edges": len(edges), "weak_edges": n_weak,
        "hub_files": len(hub_files(records, p)),
        "communities": len(communities), "clusters": len(clusters),
        "split_communities": n_split,
        "singletons": sum(1 for c in clusters if len(c.shas) == 1),
        "isolated_nodes": sum(1 for n in g.nodes if g.degree(n) == 0),
        "largest": max((len(c.shas) for c in clusters), default=0),
    }
    return clusters, stats


def render_cluster(c: Cluster, recs: dict[str, dict], max_commits: int = 12) -> str:
    """Compact text summary of one candidate cluster for the LLM (singletons: one line)."""
    if len(c.shas) == 1:
        r = recs[c.shas[0]]
        ds = r.get("diff_stat", {})
        p1 = r.get("phase1") or {}
        return (f"簇 {c.cluster_id}：1 个 commit（孤立） {c.shas[0][:12]} [{r.get('area')}/"
                f"{p1.get('category', '-')}] +{ds.get('additions', 0)}/-{ds.get('deletions', 0)} "
                f"{p1.get('intent') or r.get('desc') or r['title']}")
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
