"""Minimal GitHub client (releases, PR metadata) with token auth.

Token resolution: ``GITHUB_TOKEN`` / ``GH_TOKEN`` env, else ``gh auth token``.
Everything goes through api.github.com, which is reachable from this network
even when git-over-HTTPS to github.com is not.

PR metadata comes from one GraphQL query per ``PR_BATCH`` pull requests: the full
description, the labels and the issues GitHub itself links to the PR.  The old
REST call returned 40 pull requests for 40 requests and guessed the issue links
with a regular expression, which missed links written as URLs, counted another
repository's issue as ours (20 PRs) and could not tell a PR stack from an issue.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request

API = "https://api.github.com"
_UA = "triton-report-feature-pipeline"

PR_BATCH = 40          # pull requests per GraphQL query
BODY_CHARS = 8000      # description kept per PR (the card stage reads this)


class GitHubError(RuntimeError):
    pass


def token() -> str:
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if tok:
        return tok.strip()
    proc = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True)
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    raise GitHubError("no GitHub token: set GITHUB_TOKEN or run `gh auth login`")


def get_json(path: str, params: dict | None = None, retries: int = 3) -> object:
    url = API + path
    if params:
        url += "?" + "&".join(f"{k}={v}" for k, v in params.items())
    req = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {token()}",
        "Accept": "application/vnd.github+json",
        "User-Agent": _UA,
        "X-GitHub-Api-Version": "2022-11-28",
    })
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:300]
            if exc.code == 404:
                raise GitHubError(f"404 for {url}") from exc
            if exc.code in (403, 429):
                # rate limit or secondary rate limit: back off
                time.sleep(30 * (attempt + 1))
                last_err = GitHubError(f"HTTP {exc.code} for {url}: {body}")
                continue
            last_err = GitHubError(f"HTTP {exc.code} for {url}: {body}")
            time.sleep(2 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            time.sleep(2 * (attempt + 1))
    raise GitHubError(f"giving up on {url}: {last_err}")


def list_releases(repo: str) -> list[dict]:
    """All published releases (newest first), trimmed to the fields we use."""
    out: list[dict] = []
    page = 1
    while True:
        batch = get_json(f"/repos/{repo}/releases", {"per_page": 100, "page": page})
        assert isinstance(batch, list)
        if not batch:
            break
        for rel in batch:
            out.append({
                "tag": rel.get("tag_name"),
                "name": rel.get("name") or "",
                "published_at": (rel.get("published_at") or "")[:10],
                "prerelease": bool(rel.get("prerelease")),
                "draft": bool(rel.get("draft")),
                "html_url": rel.get("html_url"),
            })
        if len(batch) < 100:
            break
        page += 1
    return out


def gql(query: str, retries: int = 4):
    """POST one GraphQL query (same token and back-off as ``get_json``)."""
    req = urllib.request.Request(
        API + "/graphql", data=json.dumps({"query": query}).encode("utf-8"),
        headers={"Authorization": f"Bearer {token()}", "Content-Type": "application/json",
                 "User-Agent": _UA}, method="POST")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:300]
            last_err = GitHubError(f"HTTP {exc.code} for graphql: {body}")
            if exc.code not in (403, 429, 500, 502, 503, 504):
                raise last_err from exc
            time.sleep(15 * (attempt + 1))        # rate limit or a transient server error
        except (urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            time.sleep(5 * (attempt + 1))
    raise GitHubError(f"giving up on graphql: {last_err}")


_PR_FIELDS = ("number title body baseRefName mergeCommit { oid } "
              "labels(first: 30) { nodes { name } } "
              "closingIssuesReferences(first: 20) { nodes { number repository { nameWithOwner } } }")


def pr_query(repo: str, numbers: list[int]) -> str:
    """One GraphQL query asking for ``numbers`` pull requests of ``repo``."""
    owner, name = repo.split("/", 1)
    return ('query { repository(owner: "%s", name: "%s") { ' % (owner, name)
            + " ".join(f"p{n}: pullRequest(number: {n}) {{ {_PR_FIELDS} }}" for n in numbers)
            + " } }")


def parse_pr(p: dict | None, repo: str) -> dict:
    """One GraphQL pull request node -> the ``pr_meta`` block of a commit record.

    ``linked_issues`` lists every #N the description mentions (other pull requests of a
    stack, issues, ...).  ``closing_issues`` lists the issues GitHub links to this PR --
    written with Fixes / Closes / Resolves or linked by hand -- which is the precise
    "this PR solves that issue" relation; ``closing_external`` holds such links to other
    repositories."""
    if not p:
        return {"is_pr": False, "labels": [], "body": "", "body_excerpt": "", "linked_issues": [],
                "closing_issues": [], "closing_external": [], "link_source": "github"}
    body = p.get("body") or ""
    number = int(p.get("number") or 0)
    closing: list[int] = []
    external: list[str] = []
    for node in ((p.get("closingIssuesReferences") or {}).get("nodes") or []):
        n = node.get("number")
        if n is None:
            continue
        owner_repo = (node.get("repository") or {}).get("nameWithOwner")
        if owner_repo and owner_repo.lower() != repo.lower():
            external.append(f"{owner_repo}#{n}")
        else:
            closing.append(int(n))
    return {
        "is_pr": True,
        "title": p.get("title") or "",
        "base": p.get("baseRefName") or "",
        "merge_commit_sha": (p.get("mergeCommit") or {}).get("oid") or "",
        "labels": [lbl.get("name", "") for lbl in ((p.get("labels") or {}).get("nodes") or [])],
        "body": body[:BODY_CHARS],
        "body_excerpt": body[:1500],
        "linked_issues": sorted({int(m) for m in re.findall(r"#(\d+)", body) if int(m) != number})[:40],
        "closing_issues": sorted(set(closing)),
        "closing_external": sorted(set(external)),
        "link_source": "github",
    }


def get_pr_meta_batch(repo: str, numbers: list[int]) -> dict[int, dict]:
    """PR metadata for many pull requests, ``PR_BATCH`` per GraphQL query."""
    out: dict[int, dict] = {}
    for i in range(0, len(numbers), PR_BATCH):
        batch = list(numbers[i:i + PR_BATCH])
        data = gql(pr_query(repo, batch))
        for attempt in range(3):                # a RATE_LIMITED answer is a partial one: ask again
            errors = data.get("errors") or []
            if not any(e.get("type") == "RATE_LIMITED" for e in errors):
                break
            time.sleep(30 * (attempt + 1))
            data = gql(pr_query(repo, batch))
        repo_node = (data.get("data") or {}).get("repository") or {}
        if not repo_node and batch:
            raise GitHubError(f"graphql returned no repository for {repo}: {str(data.get('errors'))[:200]}")
        for n in batch:
            out[n] = parse_pr(repo_node.get(f"p{n}"), repo)
        time.sleep(0.5)
    return out

