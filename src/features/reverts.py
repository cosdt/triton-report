"""Which changes of a range were reverted before the range ended, read off the commit titles
and PR bodies.  This is evidence for the analysis stage, which decides whether a feature is an
attempt the release does not keep; a revert in the history is a fact, whether a feature is gone
because of it is a judgement.

A commit is a revert when its title is GitHub's ``Revert "<title>" (#N)`` or its PR body says
so (``Reverts triton-lang/triton#11854``, ``Revert #11458, #11502, and #11513``); it is a
reland when its title starts with ``Reland`` / ``[RELAND]``, names ``Reland #8586``, or its body
says ``Relands #11854``.  Targets are PR numbers; a title-only revert names the reverted commit
by its title.
"""
from __future__ import annotations

import re

_LIST = r"((?:triton-lang/triton)?#\d+(?:\s*(?:,\s*and|,|and|&)\s*(?:triton-lang/triton)?#\d+)*)"
_REVERT_TITLE = re.compile(r'^Revert\s+"(.*)"\s+\(#\d+\)\s*$')
_REVERT_PRS = re.compile(r"\b[Rr]everts?\s+" + _LIST)
_REVERT_SHA = re.compile(r"[Tt]his reverts commit ([0-9a-f]{7,40})")
_RELAND_PRS = re.compile(r"\b[Rr]elands?\s+" + _LIST)
_RELAND_TITLE = re.compile(r"^\s*(?:\[RELAND\]|\[Reland\]|\[reland\]|Reland\b|reland\b)\s*")
_RELAND_NUMBER = re.compile(r"\b[Rr]eland\s+#(\d+)")
_PR_SUFFIX = re.compile(r"\s*\(#\d+\)\s*$")


def _body(rec: dict) -> str:
    pm = rec.get("pr_meta") or {}
    return " ".join(f"{pm.get('body_excerpt') or ''} {rec.get('body_excerpt') or ''}".split())[:600]


def _numbers(text: str, pattern: re.Pattern) -> set:
    return {int(n) for span in pattern.findall(text) for n in re.findall(r"#(\d+)", span)}


def stem(title: str) -> str:
    """A commit title without its trailing PR number -- what a revert's title quotes."""
    return _PR_SUFFIX.sub("", title).strip()


def events(records: list[dict]) -> list[dict]:
    """The revert and reland commits among ``records``, in date order:
    ``{"kind": "revert" | "reland", "pr", "sha", "date", "targets": {PR numbers}}``."""
    by_stem: dict[str, set[int]] = {}
    for r in records:
        by_stem.setdefault(stem(str(r.get("title") or "")), set()).add(r.get("pr"))
    by_sha = {r["sha"]: r.get("pr") for r in records}
    out = []
    for r in records:
        title, body = str(r.get("title") or ""), _body(r)
        m = _REVERT_TITLE.match(title)
        targets = _numbers(body, _REVERT_PRS)
        targets |= {by_sha[s] for s in _REVERT_SHA.findall(body) if s in by_sha}
        if m:
            targets |= by_stem.get(stem(m.group(1)), set())
        if m or targets:
            out.append({"kind": "revert", "pr": r.get("pr"), "sha": r["sha"], "date": r.get("date"), "targets": targets - {r.get("pr")}})
            continue
        relanded = _numbers(body, _RELAND_PRS) | {int(n) for n in _RELAND_NUMBER.findall(title)}
        if _RELAND_TITLE.match(title) and not _RELAND_NUMBER.search(title):
            unprefixed = _RELAND_TITLE.sub("", title)
            targets |= by_stem.get(stem(unprefixed), set())          # "[RELAND] <original title> (#N)"
        if relanded or (_RELAND_TITLE.match(title) and targets):
            out.append({"kind": "reland", "pr": r.get("pr"), "sha": r["sha"], "date": r.get("date"),
                        "targets": (relanded | targets) - {r.get("pr")}})
    return sorted(out, key=lambda e: (e["date"] or "", e["sha"]))


def member_states(members: list[dict], ev: list[dict]) -> list[dict]:
    """For each member of a feature, oldest first, what the reverts of the range did to it:
    ``{"pr", "sha", "date", "title", "reverted_by": [PR], "relanded_by": [PR], "state"}`` with
    ``state`` one of ``present`` / ``reverted`` / ``relanded`` at the end of the range.  A
    member that is itself a revert or a reland gets ``role`` instead and is not a change."""
    actors = {e["sha"]: e["kind"] for e in ev}
    states = []
    for m in sorted(members, key=lambda m: (m.get("date") or "", m["sha"])):
        base = {"pr": m.get("pr"), "sha": m["sha"], "date": m.get("date"), "title": m.get("title")}
        if m["sha"] in actors:
            states.append(base | {"role": actors[m["sha"]]})
            continue
        state, reverted_by, relanded_by = "present", [], []
        for e in ev:
            if e["date"] and m.get("date") and e["date"] < m["date"]:
                continue
            if m.get("pr") in e["targets"]:
                if e["kind"] == "revert":
                    state, reverted_by = "reverted", reverted_by + [e["pr"]]
                else:
                    state, relanded_by = "relanded", relanded_by + [e["pr"]]
        states.append(base | {"reverted_by": reverted_by, "relanded_by": relanded_by, "state": state})
    return states


def all_reverted(states: list[dict]) -> bool:
    """Every change of the feature was reverted and not landed again -- what the script can
    see; the model has the last word."""
    changes = [s for s in states if "state" in s]
    return bool(changes) and all(s["state"] == "reverted" for s in changes)


def evidence(states: list[dict]) -> str:
    """The reverts that touched this feature, for the analysis prompt."""
    lines = []
    for s in states:
        if s.get("role"):
            lines.append(f"- #{s['pr']}（{s['date']}）本身是一次{s['role']}：{s['title']}")
        elif s["reverted_by"]:
            back = f"，之后由 {'、'.join(f'#{p}' for p in s['relanded_by'])} 重新落地" if s["relanded_by"] else ""
            lines.append(f"- #{s['pr']}（{s['date']}）{s['title']}：被 {'、'.join(f'#{p}' for p in s['reverted_by'])} 回退{back}")
        elif s["relanded_by"]:                      # its revert lies before the range: nothing was taken away here
            lines.append(f"- #{s['pr']}（{s['date']}）{s['title']}：由 {'、'.join(f'#{p}' for p in s['relanded_by'])} 重新落地"
                         "（它先前的回退不在本区间内）")
    return "\n".join(lines) if lines else "这个特性的成员在区间内没有被回退的记录。"
