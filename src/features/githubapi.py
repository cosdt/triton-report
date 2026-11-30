"""Minimal GitHub REST client (releases, PR metadata) with token auth.

Token resolution: ``GITHUB_TOKEN`` / ``GH_TOKEN`` env, else ``gh auth token``.
Everything goes through api.github.com, which is reachable from this network
even when git-over-HTTPS to github.com is not.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request

API = "https://api.github.com"
_UA = "triton-report-feature-pipeline"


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


def get_pr_meta(repo: str, number: int) -> dict:
    """PR body excerpt, labels and issue numbers referenced from the body.

    Uses the issues endpoint (works for PR numbers too) because that is where
    ``labels`` live.  ``linked_issues`` is a cheap heuristic: every #N mentioned
    in the body that is not the PR itself.
    """
    issue = get_json(f"/repos/{repo}/issues/{number}")
    assert isinstance(issue, dict)
    if "pull_request" not in issue:
        return {"is_pr": False, "labels": [], "body_excerpt": "", "linked_issues": []}
    body = issue.get("body") or ""
    import re
    refs = sorted({int(m) for m in re.findall(r"#(\d+)", body) if int(m) != number})
    return {
        "is_pr": True,
        "labels": [lbl.get("name", "") for lbl in issue.get("labels", [])],
        "body_excerpt": body[:1500],
        "linked_issues": refs[:20],
    }
