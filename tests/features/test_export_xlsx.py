"""Unit tests for Excel (.xlsx) range export; no network, no LLM."""
import sys
from pathlib import Path

from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features import export_xlsx, insight, materialize  # noqa: E402
from src.features.llm import LLMResult  # noqa: E402
from src.features.store import read_commit_records, read_json, write_json  # noqa: E402
from test_insight import ANSWER, CODE, _rec_sha  # noqa: E402
from test_materialize import LABEL, REVIEW, _setup  # noqa: E402

TWO_MODULES = ANSWER | {"adaptation": {"effort": "M", "steps": [CODE, CODE | {"title": "同步 driver", "module": "driver"}], "tests": ["t1"], "risks": ["r1"]}}


def test_export_range_writes_two_sheets_with_all_commits_and_features(tmp_path, monkeypatch):
    cfg = _setup(tmp_path, monkeypatch)
    # Put a leading "=" and an illegal control char in commit titles to ensure safe text export
    recs = read_commit_records(cfg.commits_dir)
    r101 = recs[_rec_sha(101)]
    r101["title"] = "=SUM(A1:A2) tricky\x07title (#101)"
    write_json(cfg.commits_dir / f"{r101['sha']}.json", r101)
    r105 = recs[_rec_sha(105)]
    r105["files"] = [{"path": "python/triton/language/core.py", "status": "M", "additions": 10, "deletions": 2}]
    write_json(cfg.commits_dir / f"{r105['sha']}.json", r105)

    materialize.materialize(cfg, LABEL, REVIEW)

    def fake(messages, model, **kw):
        user = messages[-1]["content"]
        if "未归入任何大型主线特性" in user:
            return {"judgments": [{"id": 1, "category": "api", "verdict": "需要适配", "work": "patch", "verdict_reason": "改了 core.py，要 rebase"}]}, LLMResult("{}", model)
        if "名称：乙" in user:
            return ANSWER | {"reverted": True, "revert_note": "#104 引入后回退"}, LLMResult("{}", model)
        return TWO_MODULES, LLMResult("{}", model)          # 甲 follows two modules

    monkeypatch.setattr(insight, "chat_json", fake)
    insight.run_analysis(cfg, LABEL, workers=1)

    xlsx = cfg.features_dir / "ranges" / LABEL / "export.xlsx"
    assert xlsx.exists()
    out = export_xlsx.export_range(cfg, LABEL)
    assert out["commits"] == 6 and out["features"] == 2 and out["bytes"] > 1000

    wb = load_workbook(xlsx)
    assert wb.sheetnames == ["Commit 全量明细", "明确特性汇总"]

    ws_c = wb["Commit 全量明细"]
    assert [ws_c.cell(1, i).value for i in range(1, 22)] == [h for h, _ in export_xlsx.COMMIT_HEADERS]
    assert ws_c.max_row == 7  # header + 6 commits
    rows = [[ws_c.cell(r, c).value for c in range(1, 22)] for r in range(2, 8)]
    by_pr = {row[2]: row for row in rows}
    # All 4归属类型 are present and exact
    assert [by_pr[p][5] for p in ("#101", "#105", "#104", "#106")] == ["明确特性", "小特性与单点变更", "已回退尝试", "非产品代码"]
    # Formula injection and control char safety on #101
    row101_idx = next(r for r in range(2, 8) if ws_c.cell(r, 3).value == "#101")
    assert ws_c.cell(row101_idx, 5).value == "=SUM(A1:A2) trickytitle (#101)"
    assert ws_c.cell(row101_idx, 5).data_type == "s"
    assert ws_c.cell(row101_idx, 3).hyperlink.target == "https://github.com/o/t/pull/101"
    assert ws_c.cell(row101_idx, 4).hyperlink.target.endswith(f"/commit/{_rec_sha(101)}")
    # Feature #101 inherits verdict / substantive / level-effort
    assert by_pr["#101"][14] == "需要适配" and by_pr["#101"][15] == "TTIR 定义与 pass、Driver / Launcher" and by_pr["#101"][16] == "是" and by_pr["#101"][17] == "高 / M"
    # Unassigned product PR #105 carries its own verdict, breaking flag, and patch hits
    assert by_pr["#105"][7] == "接口变更" and by_pr["#105"][9] == "是" and by_pr["#105"][14] == "需要适配"
    assert by_pr["#105"][15] == "纯 patch 变更" and by_pr["#105"][16] == "否"            # only the patch applied again
    assert "python/triton/language/core.py (ascend.patch)" in by_pr["#105"][19]
    # Reverted feature commit #104 carries 已回退 and revert note
    assert by_pr["#104"][14] == "已回退" and by_pr["#104"][18] == "#104 引入后回退"
    # Non-product commit #106 has blank Ascend columns
    assert by_pr["#106"][8] == "非产品代码" and by_pr["#106"][14] in (None, "")

    ws_f = wb["明确特性汇总"]
    assert [ws_f.cell(1, i).value for i in range(1, 23)] == [h for h, _ in export_xlsx.FEATURE_HEADERS]
    assert ws_f.max_row == 3  # header + 1 kept + 1 reverted
    f_kept = [ws_f.cell(2, c).value for c in range(1, 23)]
    f_rev = [ws_f.cell(3, c).value for c in range(1, 23)]
    assert f_kept[2] == "甲" and f_kept[3] == "保留" and f_kept[6] == 3 and f_kept[10] == "需要适配" and f_kept[12] == "是"
    assert f_kept[11] == "TTIR 定义与 pass、Driver / Launcher"
    assert "1. [改昇腾代码 · TTIR 定义与 pass] 补 lowering" in f_kept[19] and "2. [改昇腾代码 · Driver / Launcher] 同步 driver" in f_kept[19]
    assert f_rev[2] == "乙" and f_rev[3] == "已回退" and f_rev[10] == "已回退" and f_rev[15] == "#104 引入后回退"
