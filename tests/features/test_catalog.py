"""Unit tests for the feature list stage (cards -> proposed features -> merged list); no network, no LLM."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features import catalog, config  # noqa: E402
from src.features.llm import LLMError, LLMResult  # noqa: E402
from src.features.store import write_json  # noqa: E402

LABEL = "v1.0.0..v2.0.0"


def _rec(i: int, tags=(), rng=LABEL) -> dict:
    return {"sha": f"{i:08x}" + "0" * 32, "pr": 100 + i, "title": f"[X] commit {i} (#{100 + i})",
            "areas": list(tags), "committed_at": f"2026-09-{i % 28 + 1:02d}T00:00:00Z", "first_seen_range": rng,
            "card": {"summary": f"第 {i} 个 PR 的概要，说了做了什么", "changes": ["改了 a"], "layers": ["amd", "passes"],
                     "version": 2}}


def test_lines_and_side_tables():
    a, b = _rec(1, ["AMD", "gfx1250", "AMD"]), _rec(2, ["Backend", "amd"])
    assert catalog.title_tags(a) == ["AMD", "GFX1250"] and catalog.title_tags(b) == ["BACKEND", "AMD"]
    assert catalog.title_tags(_rec(7, ["BC-Breaking", "BAKCEND", "bc breaking"])) == ["BC BREAKING", "BACKEND"]   # one spelling
    assert catalog.feature_line(a) == "#101 [AMD|GFX1250] 第 1 个 PR 的概要，说了做了什么（AMD 后端, 编译 pass）"
    assert catalog.feature_line(b) == "#102 [BACKEND|AMD] 第 2 个 PR 的概要，说了做了什么（AMD 后端, 编译 pass）"
    assert catalog.feature_line(_rec(3)) == "#103 [-] 第 3 个 PR 的概要，说了做了什么（AMD 后端, 编译 pass）"
    tags, layers = catalog.side_tables([a, b])
    assert tags == "AMD 2" and layers == "AMD 后端 2"     # each PR counts a tag once; single tags are not shown
    assert catalog.side_tables([_rec(5, ["Only"])])[0] == ""
    prompt = catalog.proposal_prompt(LABEL, ["#1 [-] 概要（层）"], "AMD 2", "AMD 后端 2")
    assert "找出特性" in prompt and "不属于任何特性的改动不归类" in prompt        # things are picked out; nothing is swept into a bucket
    assert all(x in prompt for x in ("一句话说得清它做成了什么", "成员是做这件事的几步", "只有一个答案"))   # the three tests
    assert "不要为了凑数增减" in prompt and "other" not in prompt.split("PR 列表：")[0] and "不超过" not in prompt


def test_range_cards_needs_a_usable_card_in_the_range(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    cfg = config.ProjectConfig(name="t", repo="o/t", clone=tmp_path, remote="upstream",
                               main_branch="main", has_ascend_analysis=True)
    recs = [_rec(2), _rec(1), _rec(3, rng="v2.0.0..HEAD")]
    broken = _rec(4)
    broken["card"]["summary"] = "占位"
    for r in recs + [broken]:
        write_json(cfg.commits_dir / f"{r['sha']}.json", r)
    assert [r["pr"] for r in catalog.range_cards(cfg, LABEL)] == [101, 102]     # oldest first; no usable card, no feature


def test_parse_proposal_drops_unknown_numbers_and_keeps_the_first_place():
    known = {101, 102, 103, 104}
    data = {"features": [{"name": "甲线", "definition": "包含甲", "prs": [101, 102, 102, 555, "#103"]},
                         {"名称": "乙线", "定义": "包含乙", "prs": [103, 104]},
                         {"name": "", "prs": [104]},
                         {"name": "丙", "prs": [777]}],
            "other": [555]}
    out = catalog.parse_proposal(data, known)
    assert [f["name"] for f in out["features"]] == ["甲线", "乙线"]
    assert out["features"][0]["prs"] == [101, 102, 103]                 # "#103" is read as a number
    assert out["features"][1]["prs"] == [104] and out["other"] == []    # 103 was taken by 甲; 555 is unknown
    assert any("already in an earlier feature" in n for n in out["notes"])
    assert sum("without a name" in n for n in out["notes"]) == 2
    assert catalog.parse_proposal(None, known) == {"features": [], "other": [], "notes": []}
    assert catalog.parse_proposal([1, 2], known)["features"] == []


def test_catalog_errors_and_parse_catalog():
    one = [{"name": "甲线", "definition": "这是一个足够长的定义文本", "pr": [101, 102]}]
    assert catalog.catalog_errors(one) == []
    assert catalog.catalog_errors([]) == ["清单是空的"]
    many = [{"name": f"特性{i}", "definition": "这是一个足够长的定义文本", "pr": [1]} for i in range(catalog.MAX_FEATURES + 1)]
    assert any("超过上限" in e for e in catalog.catalog_errors(many))
    assert catalog.catalog_errors(one * 2) == ["特性名重复：甲线"]
    assert any("太短" in e for e in catalog.catalog_errors([{"name": "甲线", "definition": "短", "pr": [1]}]))
    long_text = "这是一个足够长的定义文本"
    assert any("凑在了一起" in e for e in catalog.catalog_errors([{"name": "其他改动", "definition": long_text, "pr": [1]}]))
    assert not any("凑在了一起" in e for e in catalog.catalog_errors(             # a specific thing may be fixed and optimised
        [{"name": "Blackwell MMAv5/FP4 MMA 修复与优化", "definition": long_text, "pr": [1]}]))
    parsed = catalog.parse_catalog({"features": [{"名称": "甲线", "定义": "定义", "pr": ["#101", 555, 102, 103, 104, 105]}]},
                                   {101, 102, 103, 104, 105})
    assert parsed == [{"name": "甲线", "definition": "定义", "pr": [101, 102, 103, 104, 105]}]    # at most five representatives


def test_run_catalog_shuffles_merges_and_reasks(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    cfg = config.ProjectConfig(name="t", repo="o/t", clone=tmp_path, remote="upstream",
                               main_branch="main", has_ascend_analysis=True)
    recs = [_rec(i, ["AMD"] if i % 2 else ["NVIDIA"]) for i in range(1, 13)]
    for r in recs:
        write_json(cfg.commits_dir / f"{r['sha']}.json", r)
    calls, merge_calls = [], []

    def fake_chat(messages, model, **kw):
        user = messages[-1]["content"]
        calls.append(user)
        first = next(m["content"] for m in messages if m["role"] == "user")
        if "请把它们合成一份最终的特性清单" in first:
            merge_calls.append(user)
            assert "第1份（2 个特性" in first and "## 奇数（6 个 PR）" in first and "#101 [AMD]" in first
            assert "不按子话题拆" in first                                       # the merge keeps the granularity
            feats = ([{"name": f"特性{i}", "definition": "这是一个足够长的定义文本", "pr": [101]}
                      for i in range(catalog.MAX_FEATURES + 1)]
                     if len(merge_calls) == 1 else                                   # more than MAX_FEATURES: asked again
                     [{"name": "奇数", "definition": "编号是奇数的那些改动", "pr": [101, 103]},
                      {"name": "偶数", "definition": "编号是偶数的那些改动", "pr": [102, 104]}])
            return {"features": feats}, LLMResult("{}", model)
        assert "标题标签次数" in user and "NVIDIA 6" in user and "AMD 6" in user and "AMD 后端 12" in user
        lines = user.split("PR 列表：\n")[1].split("\n\n")[0].splitlines()
        odd = sorted(int(x.split(" ")[0][1:]) for x in lines if int(x.split(" ")[0][1:]) % 2)
        even = sorted(int(x.split(" ")[0][1:]) for x in lines if not int(x.split(" ")[0][1:]) % 2)
        return {"features": [{"name": "奇数", "definition": "编号是奇数的那些改动", "prs": odd},
                             {"name": "偶数", "definition": "编号是偶数的那些改动", "prs": even}], "other": []}, LLMResult("{}", model)

    monkeypatch.setattr(catalog, "chat_json", fake_chat)
    result = catalog.run_catalog(cfg, LABEL, workers=3)
    assert len(calls) == 5 and len(merge_calls) == 2                              # three passes, the merge, one re-ask
    assert result["cards"] == 12 and result["proposal_stats"][0]["in_features"] == 12
    assert all(p["features"][0]["prs"] == [101, 103, 105, 107, 109, 111] for p in result["proposals"])
    proposals_seen = [c for c in calls if "PR 列表：\n" in c]
    orders = {tuple(x.split(" ")[0] for x in c.split("PR 列表：\n")[1].split("\n\n")[0].splitlines()) for c in proposals_seen}
    assert len(orders) == 3 and all(len(o) == 12 and set(o) == {f"#{100 + i}" for i in range(1, 13)} for o in orders)
    assert [f["name"] for f in result["features"]] == ["奇数", "偶数"]
    assert catalog.match_proposals(result["features"], result["proposals"]) == [[("奇数", 6, 2)] * 3, [("偶数", 6, 2)] * 3]
    text = catalog.to_markdown(result, catalog.range_cards(cfg, LABEL))
    assert "# v1.0.0..v2.0.0 特性清单" in text and "### 1. 奇数" in text and "- #101 [X] commit 1 (#101)" in text
    assert "第1份「奇数」（6 个 PR，含代表 2/2）" in text
    assert "## 第 1 份原始提议：2 个特性，归入特性 12 个，未归类 0 个" in text


def test_merge_gives_up_after_the_second_invalid_answer():
    recs = [_rec(i) for i in range(1, 4)]
    calls = []

    def empty(messages, model, **kw):
        calls.append(1)
        return {"features": []}, LLMResult("{}", model)
    original = catalog.chat_json
    try:
        catalog.chat_json = empty
        try:
            catalog.merge_proposals(config.TRITON, LABEL, [{"features": [], "other": []}], recs)
        except LLMError as exc:
            assert "still invalid" in str(exc)
        else:
            raise AssertionError("an empty list must not pass")
    finally:
        catalog.chat_json = original
    assert len(calls) == 2
