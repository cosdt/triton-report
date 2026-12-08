"""ingest: releases, anchors and commit records for one project.

Outputs (see docs/design/01-data-model.md):

* ``data/projects/{p}/upstream/releases.json``  — releases with main-line anchors
* ``data/projects/{p}/upstream/commits/{sha}.json`` — one record per commit
* ``data/projects/{p}/upstream/commits-by-date/{date}.json`` — per-day index
"""
from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path

from . import githubapi, gitutil
from .config import ProjectConfig
from .store import now_iso, read_commit_records, read_json, write_json
from .titles import ParsedTitle, infer_area_from_paths, parse_title

# A release branch that diverged from main more than this many days before the
# tag was published is treated as not following main (cherry-pick line).
ANCHOR_MAX_LAG_DAYS = 120
_PATCH_TAG = re.compile(r"^v?\d+\.(\d+)\.(\d+)(?:\.post\d+)?$")


def _is_patch_tag(tag: str) -> bool:
    m = _PATCH_TAG.match(tag or "")
    if not m:
        return ".post" in (tag or "")
    return int(m.group(2)) > 0 or ".post" in tag


def _resolve_tag_sha(cfg: ProjectConfig, tag: str) -> str | None:
    """Resolve a release tag to a commit sha.

    The GitHub API is authoritative: local clones often carry tags from several
    remotes with clashing names (triton and triton-ascend both tag vX.Y.Z), so the
    local ``v3.9.0`` may belong to the other repository.  The commit is fetched
    into the clone when missing so that merge-base / rev-list work on it."""
    sha: str | None = None
    try:
        ref = githubapi.get_json(f"/repos/{cfg.repo}/git/ref/tags/{tag}")
        assert isinstance(ref, dict)
        obj = ref["object"]
        if obj.get("type") == "tag":  # annotated tag -> deref
            obj = githubapi.get_json(f"/repos/{cfg.repo}/git/tags/{obj['sha']}")  # type: ignore[assignment]
        sha = obj.get("sha")  # type: ignore[union-attr]
    except Exception:
        sha = None
    if not sha:
        return gitutil.rev_parse(cfg.clone, tag)
    if not gitutil.rev_parse(cfg.clone, sha):
        gitutil.run_git(cfg.clone, "fetch", "--quiet", cfg.remote, sha, check=False)
        if not gitutil.rev_parse(cfg.clone, sha):
            return None
    return sha


def compute_anchor(cfg: ProjectConfig, tag_sha: str, published_at: str) -> dict:
    """Where on the monitored main line does this release sit?"""
    mb = gitutil.merge_base(cfg.clone, cfg.main_ref, tag_sha)
    if mb:
        anchor_date = gitutil.commit_date(cfg.clone, mb)[:10]
        try:
            from datetime import date
            lag = (date.fromisoformat(published_at) - date.fromisoformat(anchor_date)).days
        except ValueError:
            lag = 0
        if lag <= ANCHOR_MAX_LAG_DAYS:
            return {"anchor_sha": mb, "anchor_date": anchor_date, "anchor_method": "merge_base"}
    last = gitutil.last_commit_before(cfg.clone, cfg.main_ref, f"{published_at}T23:59:59")
    if last:
        return {"anchor_sha": last, "anchor_date": gitutil.commit_date(cfg.clone, last)[:10],
                "anchor_method": "tag_date_fallback"}
    return {"anchor_sha": None, "anchor_date": None, "anchor_method": "unresolved"}


def sync_releases(cfg: ProjectConfig, fetch: bool = True) -> list[dict]:
    """Refresh releases.json from the GitHub API and local clone."""
    remote_rels = githubapi.list_releases(cfg.repo) if fetch else []
    existing = {r["tag"]: r for r in (read_json(cfg.releases_file, {}) or {}).get("releases", [])}
    releases: list[dict] = []
    for rel in remote_rels:
        tag = rel["tag"]
        tag_sha = _resolve_tag_sha(cfg, tag)
        entry = {
            "tag": tag, "name": rel["name"], "published_at": rel["published_at"],
            "prerelease": rel["prerelease"], "draft": rel["draft"], "html_url": rel["html_url"],
            "tag_sha": tag_sha,
            "is_patch": _is_patch_tag(tag),
        }
        if tag_sha:
            prev = existing.get(tag, {})
            if prev.get("tag_sha") == tag_sha and prev.get("anchor_sha"):
                entry.update({k: prev[k] for k in ("anchor_sha", "anchor_date", "anchor_method")})
            else:
                entry.update(compute_anchor(cfg, tag_sha, rel["published_at"]))
        else:
            entry.update({"anchor_sha": None, "anchor_date": None, "anchor_method": "no_tag_sha"})
        releases.append(entry)
    write_json(cfg.releases_file, {
        "project": cfg.name, "repo": cfg.repo, "main_ref": cfg.main_ref,
        "generated_at": now_iso(), "releases": releases,
    })
    return releases


def default_boundaries(releases: list[dict]) -> list[dict]:
    """Releases usable as default range boundaries: published, non-patch, anchored."""
    return [r for r in releases
            if r.get("anchor_sha") and not r.get("draft") and not r.get("prerelease")
            and not r.get("is_patch")]


def resolve_range(cfg: ProjectConfig, spec: str) -> tuple[str, str, str]:
    """Resolve a range spec to (from_sha, to_sha, label).

    spec forms: ``vA..vB`` (anchors on main), ``vA..HEAD`` / ``vA..open``,
    ``<sha>..<sha>``, or ``open`` (latest default boundary .. HEAD).
    """
    releases = read_json(cfg.releases_file, {}) or {}
    by_tag = {r["tag"]: r for r in releases.get("releases", [])}

    def _one(tok: str) -> str:
        tok = tok.strip()
        if tok in ("HEAD", "open", ""):
            return gitutil.main_tip(cfg.clone, cfg.main_ref)
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", tok):
            sha = gitutil.last_commit_before(cfg.clone, cfg.main_ref, f"{tok}T23:59:59")
            if not sha:
                raise SystemExit(f"no commit on {cfg.main_ref} before {tok}")
            return sha
        if tok in by_tag and by_tag[tok].get("anchor_sha"):
            return by_tag[tok]["anchor_sha"]
        sha = gitutil.rev_parse(cfg.clone, tok)
        if sha:
            return sha
        raise SystemExit(f"cannot resolve range endpoint {tok!r} for {cfg.name}")

    spec = spec.strip()
    if spec in ("open", "HEAD"):
        bounds = default_boundaries(releases.get("releases", []))
        if not bounds:
            raise SystemExit("no anchored releases yet; run `releases` first")
        latest = bounds[0]
        return latest["anchor_sha"], gitutil.main_tip(cfg.clone, cfg.main_ref), f"{latest['tag']}..HEAD"
    if ".." not in spec:
        raise SystemExit(f"bad range {spec!r}; expected A..B")
    a, b = spec.split("..", 1)
    from_sha, to_sha = _one(a), _one(b)
    label = f"{a}..{'HEAD' if b in ('HEAD', 'open', '') else b}"
    return from_sha, to_sha, label


def build_commit_record(cfg: ProjectConfig, meta: gitutil.CommitMeta, label: str) -> dict:
    parsed: ParsedTitle = parse_title(cfg.name, meta.title)
    paths = [f.path for f in meta.files]
    area = parsed["area"] or infer_area_from_paths(paths)
    return {
        "sha": meta.sha,
        "title": meta.title,
        "desc": parsed["desc"],
        "area": area,
        "areas": parsed["areas"],
        "type": parsed["type"],
        "pr": parsed["pr"],
        "backport_pr": parsed["backport_pr"],
        "author": {"name": meta.author_name, "email": meta.author_email},
        "committed_at": meta.committed_at,
        "date": meta.date,
        "files": [asdict(f) for f in meta.files],
        "diff_stat": {
            "files": len(meta.files),
            "additions": sum(f.additions for f in meta.files),
            "deletions": sum(f.deletions for f in meta.files),
        },
        "body_excerpt": meta.body[:1200],
        "pr_meta": None,
        "pr_meta_error": None,
        "phase1": None,
        "feature_id": None,
        "first_seen_range": label,
    }


def fill_pr_meta(cfg: ProjectConfig, recs: list[dict]) -> dict:
    """Fill ``pr_meta`` of ``recs`` from GitHub: one GraphQL query per 40 pull requests.
    Records without a PR number are left alone.  A number that is not a pull request
    gets ``is_pr: false``; a failed query is recorded per record in ``pr_meta_error``."""
    stats = {"fetched": 0, "not_pr": 0, "failed": 0}
    by_number: dict[int, list[dict]] = {}
    for rec in recs:
        if rec.get("pr"):
            by_number.setdefault(int(rec["pr"]), []).append(rec)
    numbers = sorted(by_number)
    for i in range(0, len(numbers), githubapi.PR_BATCH):
        batch = numbers[i:i + githubapi.PR_BATCH]
        try:
            metas = githubapi.get_pr_meta_batch(cfg.repo, batch)
        except Exception as exc:  # network / quota: keep going, record the failure
            for n in batch:
                for rec in by_number[n]:
                    rec["pr_meta_error"] = str(exc)[:200]
                    stats["failed"] += 1
            print(f"  pr metadata batch {i // githubapi.PR_BATCH + 1} failed: {str(exc)[:120]}", flush=True)
            continue
        for n in batch:
            meta = metas.get(n) or githubapi.parse_pr(None, cfg.repo)
            for rec in by_number[n]:
                rec["pr_meta"] = meta
                rec["pr_meta_error"] = None
                stats["fetched" if meta.get("is_pr") else "not_pr"] += 1
        print(f"  pr metadata {min(i + githubapi.PR_BATCH, len(numbers))}/{len(numbers)}", flush=True)
    for rec in recs:
        if rec.get("pr"):
            write_json(cfg.commits_dir / f"{rec['sha']}.json", rec)
    return stats


def ingest_range(cfg: ProjectConfig, from_sha: str, to_sha: str, label: str,
                 fetch_pr_meta: bool = True, force: bool = False) -> dict:
    metas = gitutil.iter_commits(cfg.clone, from_sha, to_sha)
    stats = {"total": len(metas), "written": 0, "skipped": 0, "pr_meta_ok": 0, "pr_meta_failed": 0,
             "pr_meta_not_pr": 0}
    fresh: list[dict] = []
    for i, meta in enumerate(metas, 1):
        path = cfg.commits_dir / f"{meta.sha}.json"
        if path.exists() and not force:
            stats["skipped"] += 1
            continue
        rec = build_commit_record(cfg, meta, label)
        write_json(path, rec)
        stats["written"] += 1
        if fetch_pr_meta and rec["pr"]:
            fresh.append(rec)
        if i % 50 == 0:
            print(f"  ingested {i}/{len(metas)}", flush=True)
    if fresh:
        st = fill_pr_meta(cfg, fresh)
        stats["pr_meta_ok"], stats["pr_meta_failed"] = st["fetched"], st["failed"]
        stats["pr_meta_not_pr"] = st["not_pr"]
    refresh_date_index(cfg)
    stats["range"] = label
    return stats


def refresh_pr_meta(cfg: ProjectConfig, force: bool = False) -> dict:
    """Re-fetch the PR metadata of stored records that predate the GitHub link relation
    (``pr_meta.link_source`` is not ``"github"``): full description, closing issues.
    Every other field of the records is left untouched."""
    records = read_commit_records(cfg.commits_dir)
    todo = [r for r in records.values()
            if r.get("pr") and (force or (r.get("pr_meta") or {}).get("link_source") != "github")]
    stats = fill_pr_meta(cfg, todo)
    return {"records": len(records), "refreshed": len(todo), **stats}


def refresh_date_index(cfg: ProjectConfig) -> None:
    """Regenerate commits-by-date/{date}..json from all commit records."""
    records = read_commit_records(cfg.commits_dir)
    by_date: dict[str, list[dict]] = {}
    for rec in records.values():
        by_date.setdefault(rec.get("date", "unknown"), []).append({
            "sha": rec["sha"], "title": rec.get("title"), "area": rec.get("area"),
            "feature_id": rec.get("feature_id"),
        })
    index_dir = cfg.upstream_dir / "commits-by-date"
    if index_dir.exists():
        for old in index_dir.glob("*.json"):
            old.unlink()
    for date, items in by_date.items():
        items.sort(key=lambda x: x["sha"])
        write_json(index_dir / f"{date}.json", {"date": date, "count": len(items), "commits": items})
