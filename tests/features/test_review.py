"""Unit tests for the review stage (features + members -> removals, splits, missed members); no network, no LLM."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features import config, review  # noqa: E402
from src.features.llm import LLMResult  # noqa: E402

LABEL = "v1.0.0..v2.0.0"
D = "这是这一件的定义，说明它包含什么。"


def _rec(pr: int) -> dict:
    return {"sha": f"{pr:08x}" + "0" * 32, "pr": pr, "title": f"[X] commit {pr} (#{pr})", "areas": ["X"],
            "date": f"2026-09-{pr % 28 + 1:02d}", "committed_at": f"2026-09-{pr % 28 + 1:02d}T00:00:00Z",
            "card": {"summary": f"第 {pr} 个 PR 的概要，说了做了什么", "changes": ["改了 a"], "layers": ["ir"], "version": 2}}


CATALOG = [{"name": "甲", "definition": D}, {"name": "乙", "definition": D}, {"name": "丙", "definition": D}]
# feature 1 holds PRs 201..207 (big: a call of its own), feature 2 holds 208..212, feature 3 holds 213..214; 215 unassigned
UNITS = [[p] for p in range(201, 216)]
ASSIGNMENT = {"units": UNITS,
              "final": {i: {"feature": 1 if p <= 207 else 2 if p <= 212 else 3 if p <= 214 else None,
                            "agreement": "2/3" if p == 203 else "3/3"} for i, p in enumerate(range(201, 216), 1)}}
RECS = [_rec(p) for p in range(201, 216)]


def test_state_batches_and_prompt():
    st = review._state(CATALOG, ASSIGNMENT, RECS)
    assert [len(f["units"]) for f in st["feats"]] == [7, 5, 2] and st["unassigned"] == [215]
    assert st["agreement"][203] == "2/3" and st["order"]
    batches = review.plan_review_batches(st["feats"], st)
    assert [[i for i, _ in b] for b in batches] == [[1], [2, 3]]        # the big one alone, the small ones together
    prompt = review.review_prompt(LABEL, batches[0], st, {"ir": "IR 定义：x"})
    assert "=== 特性 1：甲（7 个 PR）" in prompt and "- 203 [X] commit 203 (#203)（投票不一致，请重点核对）" in prompt
    assert "    概要: 第 204 个 PR 的概要" in prompt and '"split": [{"name"' in prompt
    # a unit of two is shown as one member
    st2 = review._state(CATALOG, {"units": [[201, 202]] + UNITS[2:],
                                  "final": {1: {"feature": 1, "agreement": "3/3"},                 # unit 1 is the pair
                                            **{i: ASSIGNMENT["final"][i + 1] for i in range(2, 15)}}}, RECS)
    lines = review._member_lines(201, st2, {"ir": "IR 定义：x"})
    assert lines[0] == "- 201（与 202 一起判）" and "    #201 [X] commit 201 (#201)" in lines[1]


def test_parsers_and_split_validation():
    got = review.parse_reviews({"reviews": [{"feature": "1", "remove": [203, "#204", "x"], "split": "bad", "verdict": "一件事"},
                                            {"feature": 9, "remove": []}, {"feature": 1, "remove": [999]}]}, {1, 2, 9})
    assert got[1]["remove"] == [203, 204] and got[1]["split"] == [] and 9 in got      # a feature outside the batch is ignored
    assert review.parse_moves({"moves": [{"id": 215, "feature": "3"}, {"id": 1, "feature": 2}, {"id": 216, "feature": 1},
                                         {"id": 214, "feature": 0}]}, {214, 215}, 3) == {215: 3}
    units = [208, 209, 210, 211, 212]
    good = [{"name": "乙一", "definition": D, "prs": [208, 209]}, {"name": "乙二", "definition": D, "prs": [210, 211, 212]}]
    assert [p["units"] for p in review._valid_split(good, units)] == [[208, 209], [210, 211, 212]]
    assert review._valid_split(good[:1], units) is None                               # one part is not a split
    assert review._valid_split([good[0], {"name": "乙二", "definition": "短", "prs": [210]}], units) is None
    assert review._valid_split([good[0], {"name": "乙二", "definition": D, "prs": [999]}], units) is None   # a part without members
    assert review._valid_split([good[0], {"name": "乙一", "definition": D, "prs": [208]}], units) is None  # same member twice


def test_run_review_removes_splits_and_pulls_back_misses(monkeypatch):
    calls = []

    def fake_chat(messages, model, **kw):
        user = messages[-1]["content"]
        calls.append(user)
        if "请逐个复核" in user:
            if "=== 特性 1：" in user:
                ans = {"reviews": [{"feature": 1, "remove": [203, 999], "split": [], "verdict": "一件事"}]}
            else:
                ans = {"reviews": [{"feature": 2, "remove": [],
                                    "split": [{"name": "乙一", "definition": D, "prs": [208, 209]},
                                              {"name": "乙二", "definition": D, "prs": [210, 211]}], "verdict": "两件事：前半后半"},
                                   {"feature": 3, "remove": [], "split": [], "verdict": "一件事"}]}
            assert ("投票不一致，请重点核对" in user) == ("=== 特性 1：" in user)     # the 2/3 member is flagged
            return ans, LLMResult("{}", model)
        assert "被漏掉了" in user                                   # the misses, three votes
        n = sum(1 for c in calls if "被漏掉了" in c)
        moves = [{"id": 215, "feature": 4}] if n <= 2 else []        # 215 → 丙 in two of three
        if n == 1:
            moves.append({"id": 203, "feature": 1})                  # one vote only: stays unassigned
        return {"moves": moves}, LLMResult("{}", model)

    monkeypatch.setattr(review, "chat_json", fake_chat)
    result = review.run_review(config.TRITON, LABEL, CATALOG, ASSIGNMENT, RECS, workers=1)
    assert len(calls) == 5                                           # two review calls, three votes on the misses
    assert [f["name"] for f in result["features"]] == ["甲", "乙一", "乙二", "丙"]
    assert [f["pr"] for f in result["features"]] == [[201, 202, 204, 205, 206], [208, 209], [210, 211], [213, 214, 215]]   # at most five
    assert result["sizes"] == {1: 6, 2: 2, 3: 2, 4: 3}
    final = {result["units"][int(u) - 1][0]: f for u, f in result["final"].items()}
    assert final[203]["feature"] is None and final[203]["status"] == "复核移出"
    assert final[212]["feature"] is None and final[212]["status"] == "复核移出"    # left out by the split
    assert final[215]["feature"] == 4 and final[215]["status"] == "复核补入"
    assert final[208]["feature"] == 2 and final[204]["feature"] == 1
    log = result["log"]
    assert log["removed"] == [{"pr": 203, "feature": 1, "name": "甲"}]
    assert log["split"] == [{"feature": 2, "name": "乙", "into": ["乙一", "乙二"]}] and log["dropped"] == []
    assert log["moved_in"] == [{"pr": 215, "feature": 4, "name": "丙", "votes": "2/3"}]
    assert log["verdicts"] == {"甲": "一件事", "乙": "两件事：前半后半", "丙": "一件事"}
    assert result["stats"] == {"features": 4, "prs": 15, "assigned_prs": 13, "unassigned_prs": 2,
                               "removed": 1, "split": 1, "dropped": 0, "moved_in": 1}
    text = review.to_markdown(json_roundtrip(result), RECS)
    assert "移出成员 1 个，拆分特性 1 个，整条去掉 0 个，补入成员 1 个" in text
    assert "- 拆分：乙 → 乙一；乙二" in text and "- 补入：#215" in text and "### 2. 乙一（2 个 PR）" in text
    assert "- 乙：两件事：前半后半" in text and "## 不属于任何特性（2 个）" in text
    assert review._is_one_thing("一句话") and review._is_one_thing("一件事。") and not review._is_one_thing("两件事")


def json_roundtrip(result):
    import json
    return json.loads(json.dumps(result))          # keys become strings, as when read back from disk


def test_apply_reviews_drops_a_feature_emptied_by_removals():
    st = review._state(CATALOG, ASSIGNMENT, RECS)
    feats, unassigned, log = review.apply_reviews(st, {3: {"remove": [213, 214], "split": [], "verdict": "不是一件事"}})
    assert [f["name"] for f in feats] == ["甲", "乙"] and unassigned == [213, 214, 215]
    assert log["dropped"] == [{"feature": 3, "name": "丙"}]
    # an invalid split keeps the feature as it is and is logged
    feats, unassigned, log = review.apply_reviews(st, {2: {"remove": [], "split": [{"name": "乙一", "definition": D, "prs": [208]}],
                                                         "verdict": "两件事"}})
    assert [f["name"] for f in feats] == ["甲", "乙", "丙"] and log["invalid_split"] == ["乙"]
