"""Structure-first pre-clustering (zero LLM).

Commits are nodes; an edge exists when two commits look like the same piece
of work: they change the same files (dominant signal), the same directories,
carry the same ``[Area]`` tag, reference the same issue, or land close in
time.  Communities found on this graph are the *candidate clusters* — and
since review round 4 they are atomic units for the LLM, which merges them
into theme-level features, asks for a split of the rare mixed cluster, and
judges linked pairs pairwise (see semantic.py).  The result is reproducible:
the same commits always give the same clusters (integer node ids, sorted edges).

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
    # Generic infrastructure files (Utility.cpp, TargetInfo.cpp, Ops.cpp, Dialect.cpp ...)
    # are touched in passing by many different themes; they become hubs already at this
    # document frequency (R05 F-035: df 8..16 utility files glued unrelated PRs).
    generic_df_max: int = 4
    big_commit_files: int = 35   # commits touching at least this many files bridge themes ...
    big_commit_min_shared: int = 3   # ... so they need this many shared files to form an edge
    exclude_tests: bool = True      # test/doc paths never create edges
    exclude_registry: bool = True   # registration points (python/src/*.cc, ...) never create edges
    # Second-chance edges for commits that ended up with no edge at all (backend
    # lowering PRs that touch nothing but hub files): same depth-3 directory, same
    # [Area] tag, within `weak_window_days`.  Weight equals the threshold.
    weak_weight: float = 0.6
    weak_window_days: int = 60
    # cross-cluster structural evidence shown to the model / used for pairwise checks
    link_min_edges: int = 2
    link_min_weight: float = 1.0

# Directory segments (not only prefixes: third_party/*/test/, python/*/tests/ count too)
_TEST_SEGMENTS = {"test", "tests", "unittest", "unit", "benchmarks", "tutorials", "examples", "docs"}

# Generic infrastructure by exact basename: shared by many themes, so sharing them says
# nothing about "same piece of work" (unlike ConSanNVIDIA.cpp or AccelerateMatmul.cpp)
_GENERIC_BASENAMES = {"Utility.cpp", "Utility.h", "TargetInfo.cpp", "TargetInfo.h", "TargetInfoBase.h",
                      "TargetFeatures.cpp", "TargetFeatures.h", "Ops.cpp", "Dialect.cpp", "Dialect.h",
                      "PipeliningUtility.cpp", "PipeliningUtility.h"}

# Files every other PR seems to touch because that is where things get registered
# (C++ bindings entry points, dialect registration, TableGen op definitions, build
# lists).  Sharing them says nothing about "same piece of work".
_REGISTRY_PATTERNS = (
    "python/src/*.cc", "python/src/*.h", "bin/RegisterTritonDialects.h",
    "include/triton/Dialect/*/IR/*.td",
    "**/CMakeLists.txt", "CMakeLists.txt",
    # build / test configuration that unrelated PRs touch in passing (R04: Makefile +
    # conftest.py glued a BC-breaking frontend change and a CI warmup series into one cluster)
    "Makefile", "**/Makefile", "pytest.ini", "pyproject.toml", "setup.py", "setup.cfg",
    "**/conftest.py", "MANIFEST.in", ".pre-commit-config.yaml", "tox.ini",
    # backend bindings / op definitions / pass registration (R05 F-035: triton_amd.cc glued
    # the nanobind migration, abi3 wheels, TheRock and LLVM CLI changes into one cluster)
    "third_party/*/python/*.cc", "third_party/*/*triton_*.cc",
    "include/triton/Dialect/*/IR/*.td", "third_party/*/include/Dialect/*/IR/*.td",
    "**/Passes.td", "python/triton/_internal_testing.py",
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
    community: int = -1         # Louvain community before the size cut; -1 when unknown
    cohesive: bool = True       # False: held together only by weak (same dir + area + time) edges


def _dir_key(path: str, depth: int = 2) -> str:
    parts = path.split("/")
    return "/".join(parts[:depth]) if len(parts) > depth else parts[0]


def _file_set(rec: dict) -> set[str]:
    return {f["path"] for f in rec.get("files", []) if not f["path"].endswith((".md", ".rst"))}


def _dir_set(rec: dict) -> set[str]:
    return {_dir_key(f["path"]) for f in rec.get("files", [])}


def _is_test_path(path: str) -> bool:
    parts = path.split("/")
    return (path.startswith(".github/") or path.endswith((".md", ".rst"))
            or bool(_TEST_SEGMENTS.intersection(parts[:-1])))


def _issues(rec: dict) -> set[int]:
    meta = rec.get("pr_meta") or {}
    return set(meta.get("linked_issues") or [])


def _day(rec: dict) -> int:
    try:
        return date.fromisoformat(rec.get("date", "1970-01-01")).toordinal()
    except ValueError:
        return 0


def hub_files(records: list[dict], p: Params) -> set[str]:
    """Files changed by too many commits to say anything about 'same work': more than
    ``hub_df_max`` commits for ordinary files, more than ``generic_df_max`` for generic
    infrastructure files."""
    df: dict[str, int] = defaultdict(int)
    for r in records:
        for f in _file_set(r):
            df[f] += 1
    hub_max = p.hub_df_max if p.hub_df_max is not None else max(8, round(0.025 * len(records)))
    return {f for f, n in df.items()
            if n > (p.generic_df_max if f.split("/")[-1] in _GENERIC_BASENAMES else hub_max)}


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

    # sorted: set iteration order depends on the process hash seed, and Louvain's result
    # depends on the edge insertion order -- the pre-clusters must be the same in every run
    edges: list[tuple[str, str, float]] = []
    n_files = {sha: len(fs) for sha, fs in files.items()}
    for a, b in sorted(candidates):
        shared = len((files[a] & files[b]) - hubs)
        # a huge commit (C++20 migration, a CI warmup change: 40+ files) touches everything;
        # it must share several files with a commit to be "the same work" (R07 F-035 follow-up)
        if (n_files[a] >= p.big_commit_files or n_files[b] >= p.big_commit_files) \
                and shared < p.big_commit_min_shared and not (issues[a] & issues[b]):
            continue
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
        edges.extend(sorted(weak))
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


def _split_community(g: nx.Graph, members: list[int], p: Params, order: dict[int, str],
                     files_of: dict[int, list[str]]) -> list[list[int]]:
    """Break an oversized community into pieces <= max_cluster.

    First try harder: re-run Louvain on the sub-graph with increasing resolution
    (giant communities are usually loose confederations held together by a few
    medium-frequency files).  Fall back to directory packing for whatever is
    still too big.  Nodes are integer ids (see ``precluster``)."""
    sub = g.subgraph(members)
    res = p.resolution
    for _ in range(4):
        res *= 2
        comms = [sorted(c) for c in nx.community.louvain_communities(
            sub, weight="weight", resolution=res, seed=p.seed)]
        if all(len(c) <= p.max_cluster for c in comms) and len(comms) > 1:
            return [sorted(c, key=order.get) for c in comms]
    out: list[list[int]] = []
    for c in comms:
        if len(c) > p.max_cluster:
            out.extend(_split_by_dir(c, files_of, order, p.max_cluster))
        else:
            out.append(sorted(c, key=order.get))
    return out


def _split_by_dir(nodes: list[int], files_of: dict[int, list[str]], order: dict[int, str],
                  max_size: int) -> list[list[int]]:
    """Greedy packing of a too-big community into chunks that keep directories together."""
    groups: dict[str, list[int]] = defaultdict(list)
    for n in nodes:
        fs = files_of[n]
        key = _dir_key(fs[0], 3) if fs else "(none)"
        groups[key].append(n)
    chunks: list[list[int]] = []
    current: list[int] = []
    for key in sorted(groups, key=lambda k: (-len(groups[k]), k)):
        g = sorted(groups[key], key=order.get)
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
    # Louvain iterates over sets of nodes; for string nodes that order depends on the
    # process hash seed and the optimisation lands in a different local optimum every
    # time.  Integer node ids (sorted shas) make the whole pre-clustering reproducible.
    ids = sorted(recs)
    idx = {s: i for i, s in enumerate(ids)}
    g = nx.Graph()
    g.add_nodes_from(range(len(ids)))
    for a, b, w in edges:
        g.add_edge(idx[a], idx[b], weight=w)
    communities = [sorted(c) for c in nx.community.louvain_communities(
        g, weight="weight", resolution=p.resolution, seed=p.seed)]
    communities.sort(key=lambda c: min(_day(recs[ids[i]]) for i in c))

    order = {i: recs[s].get("committed_at", "") for s, i in idx.items()}
    files_of = {i: [f["path"] for f in recs[s].get("files", [])] for s, i in idx.items()}
    if p.weak_weight > 0:
        strong = {tuple(sorted((a, b))) for a, b, _ in build_edges(records, Params(**{**p.__dict__, "weak_weight": 0.0}))}
    else:
        strong = {tuple(sorted((a, b))) for a, b, _ in edges}

    def to_shas(chunk: list[int]) -> list[str]:
        return [ids[i] for i in chunk]

    flat: list[tuple[int, list[str]]] = []      # (community index, members)
    n_split = 0
    for gi, comm in enumerate(communities):
        if len(comm) > p.max_cluster:
            for chunk in _split_community(g, comm, p, order, files_of):
                flat.append((gi, to_shas(chunk)))
            n_split += 1
        else:
            flat.append((gi, to_shas(comm)))

    clusters: list[Cluster] = []
    for i, (gi, shas) in enumerate(flat, 1):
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
            community=gi,
            cohesive=len(shas) < 2 or any((x, y) in strong for i, x in enumerate(shas) for y in shas[i + 1:]),
        ))
    stats = {
        "commits": len(records), "edges": len(edges), "weak_edges": n_weak,
        "hub_files": len(hub_files(records, p)),
        "communities": len(communities), "clusters": len(clusters),
        "split_communities": n_split,
        "singletons": sum(1 for c in clusters if len(c.shas) == 1),
        "isolated_nodes": sum(1 for n in g.nodes if g.degree(n) == 0),
        "nodes": g.number_of_nodes(),
        "loose_clusters": sum(1 for c in clusters if not c.cohesive),
        "largest": max((len(c.shas) for c in clusters), default=0),
    }
    return clusters, stats


def cluster_links(records: list[dict], clusters: list[Cluster], p: Params | None = None
                   ) -> dict[tuple[str, str], dict]:
    """Strong-edge evidence *between* pre-clusters: for every pair of clusters that has
    at least ``link_min_edges`` file/issue-sharing edges between their members (or one
    edge with weight >= ``link_min_weight``), how many edges, the max weight and up to
    three shared files.  Shown to the grouping model as clues and used to pick the pairs
    for the pairwise same-theme judgment (``semantic.resolve_linked_pairs``)."""
    p = p or Params(weak_weight=0.0)
    edges = build_edges(records, p)
    recs = {r["sha"]: r for r in records}
    cid = {s: c.cluster_id for c in clusters for s in c.shas}
    acc: dict[tuple[str, str], dict] = {}
    for a, b, w in edges:
        ca, cb = cid[a], cid[b]
        if ca == cb:
            continue
        key = (ca, cb) if ca < cb else (cb, ca)
        e = acc.setdefault(key, {"edges": 0, "max_weight": 0.0, "files": []})
        e["edges"] += 1
        e["max_weight"] = max(e["max_weight"], w)
        shared = sorted({f["path"] for f in recs[a].get("files", [])} & {f["path"] for f in recs[b].get("files", [])})[:2]
        for f in shared:
            if f not in e["files"] and len(e["files"]) < 3:
                e["files"].append(f)
    return {k: v for k, v in acc.items() if v["edges"] >= p.link_min_edges or v["max_weight"] >= p.link_min_weight}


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
        f"areas {c.areas or '-'}，types {c.types or '-'}" + ("" if c.cohesive else "，松散（成员没有共同改过的文件，只是同目录、同 area、时期相近）"),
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
