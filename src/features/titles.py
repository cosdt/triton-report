"""Parse upstream commit titles into area / type / PR fields.

Two title dialects are supported:

* triton:          ``[AMD][BACKEND] Add async_copy to Gluon (#8622)``
* triton-ascend:   ``[dtype](feat) hifloat8 support (#3452)`` (optionally a
                   second ``(#NNNN)`` for the backport PR)

Titles that do not match keep the full title as ``desc`` and get
``area=None``; the caller decides how to treat them (path inference).
"""
from __future__ import annotations

import re
from typing import TypedDict

_TRITON_RE = re.compile(r"^((?:\[[^\]]+\])+)\s*(.+?)\s*\(#(\d+)\)\s*$")
_ASCEND_RE = re.compile(
    r"^\[([^\]]+)\]\((\w+)\)\s*(.+?)\s*((?:\(#\d+\)\s*)+)$"
)
_PR_RE = re.compile(r"\(#(\d+)\)")


class ParsedTitle(TypedDict):
    area: str | None
    areas: list[str]
    type: str | None
    desc: str
    pr: int | None
    backport_pr: int | None


def parse_title(project: str, title: str) -> ParsedTitle:
    title = title.strip()
    if project == "triton-ascend":
        m = _ASCEND_RE.match(title)
        if m:
            prs = [int(x) for x in _PR_RE.findall(m.group(4))]
            return ParsedTitle(
                area=m.group(1), areas=[m.group(1)], type=m.group(2).lower(),
                desc=m.group(3), pr=prs[0], backport_pr=prs[1] if len(prs) > 1 else None,
            )
        return ParsedTitle(area=None, areas=[], type=None, desc=title, pr=None, backport_pr=None)

    m = _TRITON_RE.match(title)
    if m:
        areas = re.findall(r"\[([^\]]+)\]", m.group(1))
        desc = m.group(2)
        # Titles like "[AMD] [BACKEND] Add ..." repeat the tag after a space.
        extra = re.match(r"^((?:\[[^\]]+\]\s*)+)(.*)$", desc)
        if extra:
            areas += re.findall(r"\[([^\]]+)\]", extra.group(1))
            desc = extra.group(2).strip()
        return ParsedTitle(
            area=areas[0], areas=areas, type=None, desc=desc, pr=int(m.group(3)),
            backport_pr=None,
        )
    # Fall back: any trailing (#N) without bracketed area.
    m2 = re.match(r"^(.*?)\s*\(#(\d+)\)\s*$", title)
    if m2:
        return ParsedTitle(area=None, areas=[], type=None, desc=m2.group(1), pr=int(m2.group(2)),
                           backport_pr=None)
    return ParsedTitle(area=None, areas=[], type=None, desc=title, pr=None, backport_pr=None)


def infer_area_from_paths(paths: list[str]) -> str | None:
    """Best-effort area for commits without a bracket prefix (old triton-ascend history)."""
    counts: dict[str, int] = {}
    for p in paths:
        parts = p.split("/")
        if len(parts) >= 3 and parts[0] == "third_party" and parts[1] == "ascend":
            key = "Ascend/" + parts[2]
        elif len(parts) >= 2:
            key = parts[0] + "/" + parts[1]
        else:
            key = parts[0]
        counts[key] = counts.get(key, 0) + 1
    return max(counts, key=counts.get) if counts else None


# Known misspellings of area tags seen upstream (comparison key -> canonical key).
_AREA_ALIASES = {"bakcend": "backend", "fronend": "frontend", "frnotend": "frontend"}


def area_key(area: str | None) -> str | None:
    """Comparison key for an ``[Area]`` tag: case-, space- and punctuation-insensitive.

    Upstream spells the same tag as ``BACKEND`` / ``Backend`` / ``BAKCEND`` and
    ``BC Breaking`` / ``BC-Breaking``; graph and merge logic must compare keys, not raw tags."""
    if not area:
        return None
    key = re.sub(r"[^a-z0-9]", "", area.lower())
    return _AREA_ALIASES.get(key, key)
