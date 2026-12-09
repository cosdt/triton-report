"""JSON file storage helpers (atomic writes, stable formatting)."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def write_json(path: Path, obj: Any, indent: int | None = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, ensure_ascii=False, indent=indent, sort_keys=False) + "\n"
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def read_commit_records(commits_dir: Path) -> dict[str, dict]:
    """All commit records keyed by sha."""
    out: dict[str, dict] = {}
    if not commits_dir.exists():
        return out
    for p in commits_dir.glob("*.json"):
        rec = read_json(p)
        if rec and "sha" in rec:
            out[rec["sha"]] = rec
    return out


def now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------- range membership

def range_member_shas(features_dir, label: str) -> list[str]:
    """The commits of a materialised range, as written into its ``index.json``; empty when the
    range has no index yet (or was written before membership was recorded).  A commit may sit
    in several ranges (``v3.6.0..v3.8.0`` and ``v3.6.0..v3.7.0``), so membership is held by the
    range, not by the commit record."""
    index = read_json(Path(features_dir) / "ranges" / label / "index.json") or {}
    shas = index.get("commit_shas")
    return list(shas) if isinstance(shas, list) else []


def range_records(commits_dir, features_dir, label: str) -> list[dict]:
    """Every commit record of a range -- with or without a card, oldest first.  A materialised
    range names its members in its ``index.json``; a range that was not materialised yet falls
    back to the commits it ingested itself (``first_seen_range``)."""
    recs = read_commit_records(commits_dir)
    shas = range_member_shas(features_dir, label)
    if shas:
        return sorted((recs[s] for s in shas if s in recs), key=lambda r: (r.get("committed_at", ""), r["sha"]))
    return sorted((r for r in recs.values() if r.get("first_seen_range") == label),
                  key=lambda r: (r.get("committed_at", ""), r["sha"]))
