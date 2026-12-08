"""Unit tests for the assignment stage (cards + stored feature list -> one feature or none); no network, no LLM."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features import assignment, config  # noqa: E402
from src.features.llm import LLMResult  # noqa: E402
from src.features.store import write_json  # noqa: E402

LABEL = "v1.0.0..v2.0.0"
CATALOG = [{"name": "甲", "definition": "这是第一个特性的定义，说明它包含什么。", "pr": [101]},
           {"name": "乙", "definition": "这是第二个特性的定义，说明它包含什么。", "pr": [102]}]


def _rec(i: int, title=None, tags=(), linked=(), closing=(), day=None) -> dict:
    return {"sha": f"{i:08x}" + "0" * 32, "pr": 100 + i, "title": title or f"[X] commit {i} (#{100 + i})",
            "areas": list(tags), "committed_at": f"2026-09-{day or i % 28 + 1:02d}T00:00:00Z", "first_seen_range": LABEL,
            "card": {"summary": f"第 {i} 个 PR 的概要，说了做了什么", "changes": ["改了 a"], "layers": ["amd"], "version": 2},
            "pr_meta": {"linked_issues": list(linked), "closing_issues": list(closing)}}


def test_linked_pairs_and_units():
    recs = [
        _rec(1, "[CONSAN] Track compiler-owned scratch", ["CONSAN"]),
        _rec(2, 'Revert "[CONSAN] Track compiler-owned scratch" (#102)', [], linked=[101]),      # follows its original
        _rec(3, "[MEMBAR] Handle cross call", ["MEMBAR"], linked=[104]),                          # same area
        _rec(4, "[Membar] Other side", ["Membar"]),
        _rec(5, "[AMD] Unrelated mention", ["AMD"], linked=[101]),                                # no shared tag
        _rec(6, "[NVIDIA] Fixes #9", ["NVIDIA"], closing=[9]),
        _rec(7, "[BACKEND] Also fixes #9", ["BACKEND"], closing=[9]),                             # same closed issue
    ]
    pairs = assignment.linked_pairs(recs)
    assert (101, 102) in pairs and (103, 104) in pairs and (106, 107) in pairs
    assert all(105 not in p for p in pairs)                                                 # tags differ: not linked
    units = assignment.link_units(recs)
    assert [sorted(r["pr"] for r in u) for u in units] == [[101, 102], [103, 104], [105], [106, 107]]
    # a stack of five is too large to force together
    stack = [_rec(i, f"[S] part {i}", ["S"], linked=[100 + j for j in range(8, 13) if j != i]) for i in range(8, 13)]
    assert all(len(u) == 1 for u in assignment.link_units(stack))
    # a unit of several PRs is shown as one item
    lines = assignment.unit_lines(4, recs[2:4], {"amd": "AMD 后端：x"})
    assert lines[0] == "[4] 这 2 个 PR 是同一件事（回滚与原 PR，或互相引用），一起判断：" and "    #103" in lines[1]
    one = assignment.unit_lines(9, recs[:1], {"amd": "AMD 后端：x"})
    assert one[0] == "[9] #101 [CONSAN] Track compiler-owned scratch" and "    概要:" in one[1] and "    层: AMD 后端" in one[-1]


def test_parse_assignments_tolerates_wording_and_drops_unknown_numbers():
    data = {"assignments": [{"id": 12, "feature": 2, "reason": "是 ConSan 的一步"},
                            {"id": "13", "feature": None, "reason": "无关小修"},
                            {"id": 14, "feature": "none"}, {"id": 15, "feature": "null"}, {"id": 16, "feature": "其他"},
                            {"id": 17, "feature": "1"}, {"id": 18, "feature": "乙"}, {"id": 19, "feature": 99},
                            {"id": 20, "feature": "没有的特性"}, {"id": 12, "feature": 1}, {"id": "x", "feature": 1}]}
    got = assignment.parse_assignments(data, set(range(12, 21)), CATALOG)
    assert got[12] == {"feature": 2, "reason": "是 ConSan 的一步"}          # the first answer for an id wins
    assert got[13]["feature"] is None and got[14]["feature"] is None and got[15]["feature"] is None and got[16]["feature"] is None
    assert got[17]["feature"] == 1 and got[18]["feature"] == 2            # quoted number, name
    assert 19 not in got and 20 not in got                                  # unknown feature: asked again
    prompt = assignment.assignment_prompt(LABEL, CATALOG, [(12, [_rec(1)])], {"amd": "AMD 后端：x"})
    assert "1. 甲：这是第一个特性的定义" in prompt and "不属于任何特性的，feature 填 null" in prompt and "[12] #101" in prompt


def test_run_assignment_majority_ties_and_silence(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    cfg = config.ProjectConfig(name="t", repo="o/t", clone=tmp_path, remote="upstream",
                               main_branch="main", has_ascend_analysis=True)
    recs = [_rec(i) for i in range(1, 10)]                                  # PRs 101..109, no links
    for r in recs:
        write_json(cfg.commits_dir / f"{r['sha']}.json", r)
    asked: dict[int, int] = {}
    tie_calls, calls = [], []

    def fake_chat(messages, model, **kw):
        user = messages[-1]["content"]
        if "几次判断不一致" in user:                                        # the last judgment, candidates only
            tie_calls.append(user)
            uid = int(user.split("候选：")[0].split("[")[1].split("]")[0])
            return {"assignments": [{"id": uid, "feature": 2, "reason": "再判断归乙"}]}, LLMResult("{}", model)
        calls.append(user)
        out = []
        for line in user.split("\n"):
            if not line.startswith("[") or "]" not in line.split(" ")[0]:
                continue
            uid = int(line.split("]")[0][1:])
            pr = int(line.split("#")[1].split(" ")[0])
            if pr == 109:
                continue                                                    # the model never answers this one
            if pr == 105:                                                   # 1, 2, then none: no majority
                asked[pr] = asked.get(pr, 0) + 1
                feat = {1: 1, 2: 2}.get(asked[pr])
            else:
                feat = 1 if pr % 2 else 2
            out.append({"id": uid, "feature": feat, "reason": "r"})
        return {"assignments": out}, LLMResult("{}", model)

    monkeypatch.setattr(assignment, "chat_json", fake_chat)
    result = assignment.run_assignment(cfg, LABEL, CATALOG, workers=1)
    units = {u[0]: uid for uid, u in enumerate(result["units"], 1)}
    assert len(calls) == 6 and len(tie_calls) == 1                          # 3 votes + one re-ask for the silent unit each
    assert result["final"][units[101]] == {"feature": 1, "votes": [1, 1, 1], "agreement": "3/3"}
    assert result["final"][units[102]]["feature"] == 2 and result["final"][units[102]]["agreement"] == "3/3"
    tie = result["final"][units[105]]
    assert tie["feature"] == 2 and tie["agreement"] == "裁定" and tie["votes"] == [1, 2, None]
    silent = result["final"][units[109]]
    assert silent == {"feature": None, "votes": [], "agreement": "无票"} and result["unresolved"] == []
    assert "候选：1、2、null（不属于任何特性）" in tie_calls[0]
    st = result["stats"]
    assert st["units"] == 9 and st["prs"] == 9 and st["assigned_prs"] == 8 and st["unassigned_prs"] == 1
    assert st["agreement"] == {"3/3": 7, "无票": 1, "裁定": 1}              # 105 was judged again
    text = assignment.to_markdown(result, assignment.catalog_mod.range_cards(cfg, LABEL))
    assert "## 1. 甲（3 个 PR）" in text and "## 2. 乙（5 个 PR）" in text and "## 不属于任何特性（1 个）" in text


def test_load_catalog_reads_the_file_of_the_catalog_command(tmp_path):
    import json
    path = tmp_path / "feature_list.json"
    assert "no features" in _refuses(path)
    path.write_text(json.dumps({"features": CATALOG}, ensure_ascii=False), encoding="utf-8")
    assert assignment.load_catalog(path) == CATALOG


def _refuses(path):
    try:
        assignment.load_catalog(path)
    except SystemExit as exc:
        return str(exc)
    raise AssertionError("an empty catalog must be refused")


def test_stats_count_the_votes_of_a_tied_unit():
    # ``assignment_stats`` is recomputed from ``final``: a tied unit carries "裁定" as its agreement
    units = [[1], [2]]
    result = {"range": LABEL, "features": CATALOG, "units": units,
              "final": {1: {"feature": 1, "votes": [1, 1, 1], "agreement": "3/3"},
                        2: {"feature": None, "votes": [1, 2, None], "agreement": "裁定"}},
              "unresolved": []}
    assert assignment.assignment_stats(result)["agreement"] == {"3/3": 1, "裁定": 1}
