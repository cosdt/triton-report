"""Export one analysed range to an Excel workbook (``.xlsx``) with two sheets:

1. ``Commit 全量明细``  every commit of the range (明确特性 / 小特性与单点变更 / 已回退尝试 /
                       非产品代码), one row per commit, with card summary, changes, diffstat,
                       files, feature membership and Ascend adaptation verdict/labels (upstream modules)/patch hits.
2. ``明确特性汇总``      one row per feature (kept + reverted), with what, steps, Ascend verdict,
                       affected Ascend components, changed upstream interfaces, adaptation steps,
                       tests and risks.

Written next to ``index.json`` as ``export.xlsx`` so the static dashboard can offer one-click
download without issuing hundreds of per-commit HTTP requests in the browser.
"""
from __future__ import annotations

import re
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from . import analysis, cards
from .config import ProjectConfig
from .store import read_commit_records, read_json
from .vocab import CATEGORIES, KINDS, REASONS

_ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_LEVEL_ZH = {"high": "高", "medium": "中", "low": "低"}
_LEVEL_RANK = {"high": 0, "medium": 1, "low": 2}
_FONT_NAME = "Microsoft YaHei"
_MAX_FILES_LISTED = 12


def _clean(value) -> str:
    return _ILLEGAL.sub("", str(value or "")).strip()


def _set_text(cell, value: str) -> None:
    """Write plain text safely so commit titles starting with ``=`` are never treated as formulas."""
    text = _clean(value)
    cell.value = text
    if text.startswith("="):
        cell.data_type = "s"


def _cat_label(code: str | None) -> str:
    return CATEGORIES[code][0] if code in CATEGORIES else ""


def _codes(reasons) -> list[str]:
    """The reason codes of a record: a list, or the single code an analysis before the labels
    became a list left behind."""
    return reasons if isinstance(reasons, list) else ([reasons] if reasons else [])


def _reason_label(reasons) -> str:
    return "、".join(REASONS[c][0] for c in _codes(reasons) if c in REASONS)


def _patch_only(reasons) -> bool:
    """需要适配 for the patch reason alone: Ascend's code stays as it is."""
    return _codes(reasons) == ["patch"]


def _is_substantive(verdict: str | None, reasons) -> str:
    if not verdict:
        return ""
    return "是" if (verdict == "需要适配" and not _patch_only(reasons)) else "否"


def _verdict_rank(verdict: str | None, reasons) -> int:
    if verdict == "需要适配":
        return 1 if _patch_only(reasons) else 0
    if verdict == "不需要":
        return 2
    if verdict == "与昇腾无关":
        return 3
    return 4


def _fmt_patch_hits(hits: list[dict] | None) -> str:
    if not hits:
        return ""
    return "\n".join(f"{h['path']} ({', '.join(h.get('patches') or [])})" for h in hits if h.get("path"))


def _fmt_diffstat(rec: dict) -> str:
    files = rec.get("files") or []
    ds = rec.get("diff_stat") or {}
    add = ds.get("additions", sum(f.get("additions", 0) for f in files))
    dele = ds.get("deletions", sum(f.get("deletions", 0) for f in files))
    return f"{len(files)} 文件 (+{add} / -{dele})"


def _fmt_files(rec: dict) -> str:
    paths = [f["path"] for f in (rec.get("files") or []) if f.get("path")]
    if len(paths) <= _MAX_FILES_LISTED:
        return "\n".join(paths)
    return "\n".join(paths[:_MAX_FILES_LISTED]) + f"\n… 等共 {len(paths)} 个文件"


def _fmt_steps(steps: list[str] | None) -> str:
    return "\n".join(f"{i}. {_clean(s)}" for i, s in enumerate(steps or [], 1) if _clean(s))


def _fmt_adapt_steps(steps: list[dict] | None) -> str:
    lines = []
    for i, s in enumerate(steps or [], 1):
        if not isinstance(s, dict) or not s.get("title"):
            continue
        files = ", ".join(s.get("files") or [])
        detail = _clean(s.get("detail"))
        kind = (f"[{KINDS[s['kind']]}" + (f" · {REASONS[s['module']][0]}" if s.get("module") in REASONS else "") + "]") if s.get("kind") in KINDS else ""
        line = f"{i}. {kind + ' ' if kind else ''}{_clean(s['title'])}"
        if detail:
            line += f"：{detail}"
        if files:
            line += f" [{files}]"
        lines.append(line)
    return "\n".join(lines)


# --------------------------------------------------------------------------- row builders

COMMIT_HEADERS = [
    ("版本区间", 16), ("提交日期", 12), ("PR 号", 10), ("Commit SHA", 14), ("PR 标题", 42),
    ("归属类型", 16), ("所属特性", 28), ("特性类别", 12), ("层", 20), ("破坏性变更", 11),
    ("PR 概要", 42), ("具体改动", 44), ("代码改动量", 18), ("改动文件", 36),
    ("昇腾结论", 12), ("适配原因", 24), ("是否实质适配", 12), ("影响等级 / 工作量", 15),
    ("昇腾判断理由", 46), ("命中的 Ascend Patch", 36), ("所属特性 ID", 28),
]

FEATURE_HEADERS = [
    ("版本区间", 16), ("特性 ID", 28), ("特性名称", 30), ("状态", 9), ("特性类别", 12),
    ("层", 22), ("PR 数", 9), ("起止日期", 22), ("做了什么", 44), ("分了几步", 48),
    ("昇腾结论", 12), ("适配原因", 24), ("是否实质适配", 12), ("影响等级", 10), ("工作量", 9),
    ("昇腾判断理由", 46), ("涉及昇腾组件", 30), ("被改变的上游接口", 32), ("命中的 Ascend Patch", 36),
    ("适配步骤", 46), ("测试建议", 32), ("风险", 32),
]


def _build_rows(cfg: ProjectConfig, label: str, index: dict, feats: list[dict],
                recs: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    table = cards.layers_for(cfg.name)
    kept_feats = [f for f in feats if not f.get("reverted")]
    rev_feats = [f for f in feats if f.get("reverted")]

    def _feat_sort_key(f: dict):
        imp = f.get("impact") or {}
        return (_verdict_rank(f.get("verdict"), imp.get("reasons")),
                _LEVEL_RANK.get(imp.get("level"), 9), -len(f.get("commits") or []), f["id"])

    kept_feats.sort(key=_feat_sort_key)
    rev_feats.sort(key=lambda f: f["id"])

    # Sheet 2: feature summary rows (kept first, reverted last)
    feature_rows = []
    for f in kept_feats + rev_feats:
        reverted = f.get("reverted") is True
        imp = f.get("impact") or {}
        ad = f.get("adaptation") or {}
        verdict = "已回退" if reverted else (f.get("verdict") or "")
        reasons = [] if reverted else imp.get("reasons")
        span = f"{f.get('first_seen') or ''} ~ {f.get('last_seen') or ''}" if f.get("first_seen") else ""
        feature_rows.append({
            "values": [
                label, f["id"], f["name"], "已回退" if reverted else "保留", _cat_label(f.get("category")),
                "、".join(f.get("layers") or []), len(f.get("commits") or []), span,
                f.get("what") or "", _fmt_steps(f.get("steps")),
                verdict, _reason_label(reasons), "" if reverted else _is_substantive(verdict, reasons),
                "" if reverted else _LEVEL_ZH.get(imp.get("level"), ""),
                "" if reverted else (ad.get("effort") or ""),
                (f.get("revert_note") or "") if reverted else (f.get("verdict_reason") or ""),
                "" if reverted else "\n".join(imp.get("affected_components") or []),
                "" if reverted else "\n".join(imp.get("upstream_interfaces") or []),
                "" if reverted else _fmt_patch_hits(imp.get("patch_hits")),
                "" if reverted else _fmt_adapt_steps(ad.get("steps")),
                "" if reverted else "\n".join(ad.get("tests") or []),
                "" if reverted else "\n".join(ad.get("risks") or []),
            ],
            "verdict": verdict,
        })

    # Sheet 1: full commit rows (kept features -> unassigned product PRs -> reverted features -> non-product)
    commit_rows = []

    def _add_feature_commits(f: dict, group_kind: str) -> None:
        reverted = f.get("reverted") is True
        imp = f.get("impact") or {}
        ad = f.get("adaptation") or {}
        verdict = "已回退" if reverted else (f.get("verdict") or "")
        reasons = [] if reverted else imp.get("reasons")
        lvl_eff = ""
        if not reverted and (imp.get("level") or ad.get("effort")):
            parts = [x for x in (_LEVEL_ZH.get(imp.get("level")), ad.get("effort")) if x]
            lvl_eff = " / ".join(parts)
        patch_str = "" if reverted else _fmt_patch_hits(imp.get("patch_hits"))
        vreason = (f.get("revert_note") or "") if reverted else (f.get("verdict_reason") or "")
        for c in sorted(f.get("commits") or [], key=lambda x: (x.get("date") or "", x["sha"])):
            rec = recs.get(c["sha"]) or {}
            card = rec.get("card")
            has_card = cards.valid_card(card)
            layers_str = cards.layer_names(rec, table) if has_card else "非产品代码"
            breaking = c.get("breaking") if "breaking" in c else analysis.labels(rec)["breaking"]
            commit_rows.append({
                "values": [
                    label, c.get("date") or rec.get("date") or "", f"#{c['pr']}" if c.get("pr") else "",
                    c["sha"][:12], c.get("title") or rec.get("title") or "",
                    group_kind, f["name"], _cat_label(f.get("category")), layers_str.replace(", ", "、"),
                    "是" if breaking else "否",
                    card["summary"] if has_card else "", _fmt_steps(card.get("changes")) if has_card else "",
                    _fmt_diffstat(rec), _fmt_files(rec),
                    verdict, _reason_label(reasons), "" if reverted else _is_substantive(verdict, reasons),
                    lvl_eff, vreason, patch_str, f["id"],
                ],
                "pr": c.get("pr"), "sha": c["sha"], "verdict": verdict, "breaking": bool(breaking),
            })

    for f in kept_feats:
        _add_feature_commits(f, "明确特性")

    other_prs = (index.get("other_bucket") or {}).get("prs") or []
    prod_other = [p for p in other_prs if (p["product"] if "product" in p else p.get("layer") != "非产品代码")]
    nonprod_other = [p for p in other_prs if not (p["product"] if "product" in p else p.get("layer") != "非产品代码")]
    prod_other.sort(key=lambda p: (
        _verdict_rank(p.get("verdict"), p.get("reasons")),
        0 if p.get("breaking") else 1,
        "" if not p.get("date") else "".join(chr(0x10FFFF - ord(ch)) for ch in p["date"]),
        -(p.get("pr") or 0),
    ))
    for p in prod_other:
        rec = recs.get(p["sha"]) or {}
        card = rec.get("card")
        has_card = cards.valid_card(card)
        layers = p.get("layers") or ([p["layer"]] if p.get("layer") else [])
        verdict = p.get("verdict") or ""
        reasons = p.get("reasons")
        commit_rows.append({
            "values": [
                label, p.get("date") or rec.get("date") or "", f"#{p['pr']}" if p.get("pr") else "",
                p["sha"][:12], p.get("title") or rec.get("title") or "",
                "小特性与单点变更", "", _cat_label(p.get("category")), "、".join(layers),
                "是" if p.get("breaking") else "否",
                p.get("summary") or (card["summary"] if has_card else ""),
                _fmt_steps(card.get("changes")) if has_card else "",
                _fmt_diffstat(rec), _fmt_files(rec),
                verdict, _reason_label(reasons), _is_substantive(verdict, reasons), "",
                p.get("verdict_reason") or "", _fmt_patch_hits(p.get("patch_hits")), "",
            ],
            "pr": p.get("pr"), "sha": p["sha"], "verdict": verdict, "breaking": bool(p.get("breaking")),
        })

    for f in rev_feats:
        _add_feature_commits(f, "已回退尝试")

    for p in sorted(nonprod_other, key=lambda x: (x.get("date") or "", x.get("sha") or ""), reverse=True):
        rec = recs.get(p["sha"]) or {}
        commit_rows.append({
            "values": [
                label, p.get("date") or rec.get("date") or "", f"#{p['pr']}" if p.get("pr") else "",
                p["sha"][:12], p.get("title") or rec.get("title") or "",
                "非产品代码", "", "", "非产品代码", "是" if p.get("breaking") else "否",
                "", "", _fmt_diffstat(rec), _fmt_files(rec),
                "", "", "", "", "", "", "",
            ],
            "pr": p.get("pr"), "sha": p["sha"], "verdict": "", "breaking": bool(p.get("breaking")),
        })

    return commit_rows, feature_rows


# --------------------------------------------------------------------------- workbook writer

_HEADER_FILL = PatternFill("solid", fgColor="1F2937")
_HEADER_FONT = Font(name=_FONT_NAME, size=10, bold=True, color="FFFFFF")
_BODY_FONT = Font(name=_FONT_NAME, size=10, color="1F2933")
_LINK_FONT = Font(name=_FONT_NAME, size=10, color="2563EB", underline="single")
_BORDER = Border(bottom=Side(style="thin", color="E5E7EB"), right=Side(style="thin", color="F1F5F9"))
_VERDICT_STYLE = {
    "需要适配": (PatternFill("solid", fgColor="FFF1EA"), Font(name=_FONT_NAME, size=10, bold=True, color="9A3412")),
    "不需要": (PatternFill("solid", fgColor="EFF6FF"), Font(name=_FONT_NAME, size=10, bold=True, color="1E40AF")),
    "与昇腾无关": (PatternFill("solid", fgColor="F3F4F6"), Font(name=_FONT_NAME, size=10, color="4B5563")),
    "已回退": (PatternFill("solid", fgColor="F1F5F9"), Font(name=_FONT_NAME, size=10, color="64748B")),
}
_BREAKING_STYLE = (PatternFill("solid", fgColor="FEF2F2"), Font(name=_FONT_NAME, size=10, bold=True, color="991B1B"))


def _write_sheet(ws, headers: list[tuple[str, int]], rows: list[dict], repo: str,
                 verdict_col: int, link_cols: tuple[int, int] | None = None,
                 breaking_col: int | None = None, int_cols: set[int] | None = None) -> None:
    ws.views.sheetView[0].showGridLines = True
    ws.freeze_panes = "A2"
    ws.row_dimensions[1].height = 26
    for col, (title, width) in enumerate(headers, 1):
        c = ws.cell(1, col, title)
        c.fill = _HEADER_FILL
        c.font = _HEADER_FONT
        c.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        ws.column_dimensions[get_column_letter(col)].width = width

    wrap_align = Alignment(horizontal="left", vertical="top", wrap_text=True)
    num_align = Alignment(horizontal="right", vertical="top")
    int_cols = int_cols or set()

    for r_idx, row in enumerate(rows, 2):
        max_lines = 1
        for col, val in enumerate(row["values"], 1):
            cell = ws.cell(r_idx, col)
            if col in int_cols and isinstance(val, int):
                cell.value = val
                cell.alignment = num_align
            else:
                _set_text(cell, val)
                cell.alignment = wrap_align
                if isinstance(cell.value, str) and cell.value:
                    lines = cell.value.count("\n") + 1
                    width = headers[col - 1][1]
                    wrapped = sum(max(1, (len(ln) * 1.45) // max(width - 2, 8) + 1) for ln in cell.value.split("\n"))
                    max_lines = max(max_lines, min(10, int(max(lines, wrapped))))
            cell.font = _BODY_FONT
            cell.border = _BORDER
        if link_cols:
            pr_col, sha_col = link_cols
            if row.get("pr"):
                c = ws.cell(r_idx, pr_col)
                c.hyperlink = f"https://github.com/{repo}/pull/{row['pr']}"
                c.font = _LINK_FONT
            if row.get("sha"):
                c = ws.cell(r_idx, sha_col)
                c.hyperlink = f"https://github.com/{repo}/commit/{row['sha']}"
                c.font = _LINK_FONT
        v = row.get("verdict")
        if v in _VERDICT_STYLE:
            fill, font = _VERDICT_STYLE[v]
            c = ws.cell(r_idx, verdict_col)
            c.fill = fill
            c.font = font
        if breaking_col and row.get("breaking"):
            c = ws.cell(r_idx, breaking_col)
            c.fill, c.font = _BREAKING_STYLE
        ws.row_dimensions[r_idx].height = min(145, max(20, max_lines * 15 + 6))

    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{max(1, len(rows) + 1)}"


def export_range(cfg: ProjectConfig, label: str, out_path: Path | None = None) -> dict:
    """Write ``export.xlsx`` for one materialised range.  Returns summary counts and path."""
    rdir = cfg.features_dir / "ranges" / label
    index = read_json(rdir / "index.json")
    if not index:
        raise SystemExit(f"nothing materialised in {rdir}; run materialize first")
    feats = [read_json(p) for p in sorted(rdir.glob("f-*.json"))]
    feats = [f for f in feats if f]
    recs = read_commit_records(cfg.commits_dir)
    commit_rows, feature_rows = _build_rows(cfg, label, index, feats, recs)
    expected = index.get("total_commits")
    if expected is not None and len(commit_rows) != expected:
        raise RuntimeError(f"{label}: exported {len(commit_rows)} commits, expected {expected}")

    wb = Workbook()
    ascend = index.get("ascend") or {}
    wb.properties.title = f"{cfg.name} {label} 特性与昇腾适配分析"
    wb.properties.description = (
        f"Range {label}; Ascend main {(ascend.get('commit') or '?')[:12]} ({ascend.get('commit_date') or '?'}), "
        f"baseline {ascend.get('baseline') or '?'}, map {ascend.get('map_version') or '?'}"
    )
    ws_commits = wb.active
    ws_commits.title = "Commit 全量明细"
    _write_sheet(ws_commits, COMMIT_HEADERS, commit_rows, cfg.repo,
                 verdict_col=15, link_cols=(3, 4), breaking_col=10)

    ws_feats = wb.create_sheet("明确特性汇总")
    _write_sheet(ws_feats, FEATURE_HEADERS, feature_rows, cfg.repo,
                 verdict_col=11, int_cols={7})

    target = Path(out_path) if out_path else rdir / "export.xlsx"
    target.parent.mkdir(parents=True, exist_ok=True)
    wb.save(target)
    return {"path": str(target), "range": label, "commits": len(commit_rows),
            "features": len(feature_rows), "bytes": target.stat().st_size}
