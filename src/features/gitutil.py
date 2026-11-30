"""Thin helpers around git for reading history from a local clone."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

SEP = "\x1e"  # record separator used in git log formats


class GitError(RuntimeError):
    pass


def run_git(clone: Path, *args: str, check: bool = True) -> str:
    cmd = ["git", "-C", str(clone), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise GitError(f"{' '.join(cmd)} failed: {proc.stderr.strip()[:400]}")
    return proc.stdout


def rev_parse(clone: Path, ref: str) -> str | None:
    out = run_git(clone, "rev-parse", "-q", "--verify", f"{ref}^{{commit}}", check=False)
    return out.strip() or None


def merge_base(clone: Path, a: str, b: str) -> str | None:
    out = run_git(clone, "merge-base", a, b, check=False)
    return out.strip() or None


def commit_date(clone: Path, sha: str) -> str:
    """Committer date, ISO-8601."""
    return run_git(clone, "show", "-s", "--format=%cI", sha).strip()


def main_tip(clone: Path, main_ref: str) -> str:
    sha = rev_parse(clone, main_ref)
    if not sha:
        raise GitError(f"cannot resolve {main_ref} in {clone}; run git fetch first")
    return sha


def last_commit_before(clone: Path, main_ref: str, iso_date: str) -> str | None:
    """Last commit on the first-parent line of main_ref whose commit date <= iso_date."""
    out = run_git(clone, "rev-list", "--first-parent", "-1", f"--before={iso_date}",
                  main_ref, check=False)
    return out.strip() or None


def rename_target(path: str) -> str:
    """Normalise git's rename notation (``a/{old => new}/b``, ``old => new``) to the new path."""
    if len(path) >= 2 and path[0] == path[-1] == '"':
        path = path[1:-1]
    if " => " not in path:
        return path
    pre, brace, rest = path.partition("{")
    if not brace:
        return path.rsplit(" => ", 1)[1]
    inner, _, post = rest.partition("}")
    return pre + inner.rsplit(" => ", 1)[1] + post


@dataclass
class FileChange:
    path: str
    status: str            # A / M / D / R
    additions: int
    deletions: int


@dataclass
class CommitMeta:
    sha: str
    title: str
    body: str
    author_name: str
    author_email: str
    committed_at: str      # ISO
    date: str              # YYYY-MM-DD (committer date)
    files: list[FileChange]


def iter_commits(clone: Path, from_sha: str, to_sha: str) -> list[CommitMeta]:
    """First-parent commits in (from_sha, to_sha], oldest first, with per-file stats."""
    rng = f"{from_sha}..{to_sha}"
    status_out = run_git(clone, "log", "--first-parent", "--format=%x1e%H%x09%cI%x09%an%x09%ae%x09%s",
                         "--name-status", rng)
    numstat_out = run_git(clone, "log", "--first-parent", "--format=%x1e%H", "--numstat", rng)
    body_out = run_git(clone, "log", "--first-parent", "--format=%x1e%H%n%b", rng)

    order: list[str] = []
    records: dict[str, dict] = {}

    # Pass 1: header + name-status (newest first).
    for line in status_out.split("\n"):
        if line.startswith(SEP):
            sha, cdate, an, ae, subject = line[1:].split("\t", 4)
            records[sha] = {"committed_at": cdate, "author_name": an, "author_email": ae,
                            "title": subject, "files": {}, "body": ""}
            order.append(sha)
            continue
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) >= 2 and records:
            current = records[order[-1]]
            status = parts[0][0]
            current["files"][parts[-1]] = {"status": status, "additions": 0, "deletions": 0}

    # Pass 2: numstat, merged by sha.
    current = None
    for line in numstat_out.split("\n"):
        if line.startswith(SEP):
            current = line[1:].strip()
            continue
        if current is None or not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) != 3 or current not in records:
            continue
        add, dele, path = parts
        target = rename_target(path)
        entry = records[current]["files"].get(target)
        if entry is None:
            entry = {"status": "R" if " => " in path else "M", "additions": 0, "deletions": 0}
            records[current]["files"][target] = entry
        entry["additions"] = int(add) if add.isdigit() else 0
        entry["deletions"] = int(dele) if dele.isdigit() else 0

    # Pass 3: bodies (may span lines).
    for chunk in body_out.split(SEP):
        chunk = chunk.lstrip("\n")
        if not chunk.strip():
            continue
        sha, _, body = chunk.partition("\n")
        if sha.strip() in records:
            records[sha.strip()]["body"] = body.rstrip("\n")

    result = []
    for sha in reversed(order):  # oldest first
        rec = records[sha]
        files = [FileChange(path=p, status=v["status"], additions=v["additions"],
                            deletions=v["deletions"]) for p, v in rec["files"].items()]
        result.append(CommitMeta(
            sha=sha, title=rec["title"], body=rec["body"], author_name=rec["author_name"],
            author_email=rec["author_email"], committed_at=rec["committed_at"],
            date=rec["committed_at"][:10], files=files,
        ))
    return result


def commit_diff(clone: Path, sha: str, max_files: int = 12, max_lines_per_file: int = 120) -> str:
    """A bounded diff excerpt for LLM context: per-file hunks, truncated."""
    out = run_git(clone, "show", "--format=", "--unified=3", "--no-color", sha, check=False)
    files = out.split("\ndiff --git ")[1:]
    chunks = []
    for chunk in files[:max_files]:
        lines = chunk.split("\n")
        body = "\n".join(lines[:max_lines_per_file])
        if len(lines) > max_lines_per_file:
            body += f"\n... ({len(lines) - max_lines_per_file} more lines)"
        chunks.append("diff --git " + body)
    text = "\n".join(chunks)
    if len(files) > max_files:
        text += f"\n... ({len(files) - max_files} more files)"
    return text
