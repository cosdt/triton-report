"""Unit tests for stage 5b (what a feature did, in which steps, what it means for Ascend); no network, no LLM."""
import json
import re
import subprocess
import sys

import pytest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features import ascend_context, insight, materialize, reverts  # noqa: E402
from src.features.config import get_project  # noqa: E402
from src.features.llm import LLMError, LLMResult  # noqa: E402
from src.features.store import read_commit_records, read_json, write_json  # noqa: E402
from test_materialize import LABEL, REVIEW, _setup  # noqa: E402

ANSWER = {"what": "做成了具体的一件事", "steps": ["第一步，#101 定义", "第二步，#102 lowering"],
          "one_thing": "是", "category": "new", "verdict": "需要适配", "verdict_reason": "因为改了 core.py",
          "level": "high",
          "impact": {"rationale": "r", "reason": "interface", "affected_components": ["third_party/ascend/language"], "upstream_interfaces": ["tl.dot"],
                     "patch_conflict_risk": "medium", "context_note": ""},
          "adaptation": {"effort": "M", "steps": [{"title": "补 lowering", "files": ["a.py"], "detail": "d"}, {"files": []}],
                         "tests": ["t1"], "risks": ["r1"]}}


def _name(user: str) -> str:
    return re.search(r"名称：(.+)\n定义：", user).group(1)


def test_coerce_keeps_a_clear_answer_and_rejects_an_unclear_one():
    out = insight.coerce(ANSWER)
    assert out["what"] == "做成了具体的一件事" and out["steps"] == ANSWER["steps"] and out["one_thing"] == "是"
    assert out["verdict"] == "需要适配" and out["verdict_reason"] == "因为改了 core.py"
    assert out["impact"] == {"level": "high", "rationale": "r", "reason": "interface", "affected_components": ["third_party/ascend/language"],
                             "upstream_interfaces": ["tl.dot"], "patch_conflict_risk": "medium", "context_note": ""}
    assert out["adaptation"] == {"effort": "M", "steps": [{"title": "补 lowering", "files": ["a.py"], "detail": "d"}],
                                 "tests": ["t1"], "risks": ["r1"]}          # a step without a title is dropped
    # the level follows the verdict; an unknown risk or effort falls back
    low = insight.coerce(ANSWER | {"verdict": "不需要", "level": "high", "adaptation": {"effort": "XL"}})
    assert low["impact"]["level"] == "low" and low["adaptation"]["effort"] == "S"
    none = insight.coerce(ANSWER | {"verdict": "与昇腾无关", "level": "high"})
    assert none["impact"] is None and none["adaptation"] is None
    assert insight.coerce(ANSWER | {"impact": {"patch_conflict_risk": "huge", "reason": "maybe"}}, require_reason=False)["impact"]["patch_conflict_risk"] == "low"
    assert insight.coerce(ANSWER | {"impact": {"reason": "maybe"}}, require_reason=False)["impact"]["reason"] is None   # not stored, and asked for
    with pytest.raises(ValueError, match="reason 不是五选一"):
        insight.coerce(ANSWER | {"impact": {"reason": "maybe"}})
    assert insight.coerce(ANSWER | {"category": "nope"})["category"] is None and insight.coerce(ANSWER)["category"] == "new"
    gone = insight.coerce(ANSWER | {"reverted": True, "revert_note": "#1 引入，#2 回退", "verdict": "也许"})
    assert gone["category"] == "new" and gone["reverted"] is True and gone["revert_note"] == "#1 引入，#2 回退"
    assert "verdict" not in gone and "impact" not in gone                         # an attempt the release undid has no verdict to give
    assert insight.coerce(ANSWER | {"reverted": "yes"})["reverted"] is False and insight.coerce(ANSWER)["revert_note"] == ""
    # "maybe" is not one of the three answers; nor is a missing what or steps
    for bad in (ANSWER | {"verdict": "可能"}, ANSWER | {"verdict": "部分需要适配"}, ANSWER | {"verdict": ""},
                ANSWER | {"what": "短"}, ANSWER | {"steps": []}, {}, None):
        try:
            insight.coerce(bad)
        except ValueError as exc:
            assert str(exc)
        else:
            raise AssertionError(f"{bad!r} must be refused")
    # a component the model made up is dropped; the rest of the answer stays
    kept = insight.coerce(ANSWER, exists=lambda c: "language" in c)
    assert kept["impact"]["affected_components"] == ["third_party/ascend/language"]
    assert kept["verdict"] == "需要适配"
    # long text is cut after a clause, not in the middle of a word
    cut = insight._one("甲乙丙丁。" * 60, 100)
    assert len(cut) == 101 and cut.endswith("。…") and cut.count("甲乙丙丁。") == 20
    assert insight._one("a" * 50 + "，" + "b" * 60, 100) == "a" * 50 + "，…" and insight._one("短句", 100) == "短句"
    # a project that is not analysed against Ascend answers part one only
    plain = insight.coerce(ANSWER, ascend=False)
    assert plain == {"what": "做成了具体的一件事", "steps": ANSWER["steps"], "one_thing": "是",
                     "category": "new", "reverted": False, "revert_note": ""}
    assert insight.coerce({"what": "做成了具体的一件事", "steps": ["一步"]}, ascend=False)["one_thing"] == "是"   # silent = yes


def test_prompt_shows_the_members_in_order_and_the_ascend_context(tmp_path, monkeypatch):
    cfg = _setup(tmp_path, monkeypatch)
    materialize.materialize(cfg, LABEL, REVIEW)
    rdir = cfg.features_dir / "ranges" / LABEL
    rec = read_json(rdir / "f-t-v1.0.0..v2.0.0-0001.json")
    from src.features.store import read_commit_records
    recs = read_commit_records(cfg.commits_dir)
    recs[_rec_sha(102)]["phase1"]["breaking"] = True
    block = insight.feature_block(rec, recs, {})
    lines = block.split("\n")
    assert [ln.split(" ")[0] for ln in lines if ln.startswith("#")] == ["#101", "#102", "#103"]       # oldest first
    assert "（破坏性变更）" in lines[4] and "破坏性变更" not in lines[0]      # the second card, on its title line
    assert "   改动1: 改了 a" in block
    assert insight.member_paths(rec, recs) == ["lib/Analysis/a.cpp"]
    context = ascend_context.context_block(["python/triton/language/core.py"])
    text = insight.prompt(cfg, rec, block, context)
    assert "区间 v1.0.0..v2.0.0 的一个特性" in text and "一、这个特性做了什么、分了几步" in text and "二、对昇腾意味着什么" in text
    assert "# 昇腾上下文\n" + context in text and "名称：甲" in text and block in text
    assert all(k in text for k in ("需要适配 | 不需要 | 与昇腾无关", "one_thing", "steps", "patch_conflict_risk", "判不准时问自己",
                                   "一律算需要适配"))
    assert "triton-ascend 的 main 当前对应上游 3.6.0" in context and "python/triton/language/core.py ← ascend.patch" in context
    plain = cfg.__class__(**{**cfg.__dict__, "has_ascend_analysis": False, "name": "ta"})
    text = insight.prompt(plain, rec, block)
    assert "verdict" not in text and "昇腾上下文" not in text and '"what"' in text
    # unassigned product-code PRs are listed with their cards, per-PR patch hits and symbol evidence
    items = [{"sha": _rec_sha(105)}, {"sha": "missing"}]
    shared = ascend_context.context_block(["python/triton/language/core.py"], include_patches=False)
    assert "被 Ascend patch 直接修改的只有" not in shared
    hits_map = {_rec_sha(105): [{"path": "python/triton/language/core.py", "patches": ["ascend.patch"]}]}
    syms_map = {_rec_sha(105): "   昇腾源码符号对照：无匹配"}
    text = insight.unassigned_prompt(cfg, items, recs, {}, shared, hits_map, syms_map)
    assert "[1] #105 [BE] commit 105 (#105)（破坏性变更）" in text and "[2] #None " in text and shared in text
    assert "命中的 Ascend patch 文件：python/triton/language/core.py（ascend.patch）" in text and "昇腾源码符号对照：无匹配" in text
    assert "category（七选一" in text and "verdict（三选一" in text
    plain_text = insight.unassigned_prompt(plain, items, recs, {})
    assert "category（七选一" in plain_text and "verdict" not in plain_text
    assert insight.parse_judgments({"judgments": [{"id": "2", "category": "fix", "verdict": "不需要", "reason": "op", "verdict_reason": "ok"},
                                                 {"id": 1, "category": "fix", "verdict": "也许"}, {"id": 9, "category": "fix", "verdict": "不需要"},
                                                 {"id": 2, "category": "new", "verdict": "需要适配"}]}, 2) == {
        2: {"category": "fix", "verdict": "不需要", "verdict_reason": "ok", "reason": None}}
    assert insight.parse_judgments({"judgments": [{"id": 1, "category": "api", "verdict": "需要适配", "reason": "op", "verdict_reason": "新增 op"}]}, 1) == {
        1: {"category": "api", "verdict": "需要适配", "verdict_reason": "新增 op", "reason": "op"}}
    assert insight.parse_judgments({"judgments": [{"id": 1, "category": "perf"}, {"id": 2, "category": "nope"}]}, 2, ascend=False) == {
        1: {"category": "perf"}}


def test_a_changed_patched_file_needs_adaptation_whatever_the_model_said():
    hits = [{"path": "python/triton/compiler/compiler.py", "patches": ["triton-ascend-3.6.0.patch"]}]
    irrelevant = insight.settle_patch(insight.coerce(ANSWER | {"verdict": "与昇腾无关"}), hits)
    assert irrelevant["verdict"] == "需要适配" and irrelevant["impact"]["reason"] == "patch" and irrelevant["impact"]["level"] == "medium"
    assert irrelevant["verdict_reason"] == "改动了被 Ascend patch 直接修改的上游文件：python/triton/compiler/compiler.py（triton-ascend-3.6.0.patch）。合入时要 rebase patch。"
    assert irrelevant["impact"]["patch_hits"] == hits and irrelevant["adaptation"]["steps"][0]["title"] == "rebase Ascend patch"
    # the model's own, more specific reason is kept next to the fact
    not_needed = insight.settle_patch(insight.coerce(ANSWER | {"verdict": "不需要"}), hits)
    assert not_needed["verdict"] == "需要适配" and not_needed["impact"]["reason"] == "interface" and not_needed["impact"]["level"] == "medium"
    assert not_needed["verdict_reason"].endswith("rebase patch。") and "因为改了 core.py" in not_needed["impact"]["rationale"]
    # a "patch" reason with no patched file changed is not a reason
    mislabelled = insight.settle_patch(insight.coerce(ANSWER | {"impact": ANSWER["impact"] | {"reason": "patch"}}), [])
    assert mislabelled["verdict"] == "需要适配" and mislabelled["impact"]["reason"] is None and "patch_hits" not in mislabelled["impact"]
    assert insight.settle_patch(insight.coerce(ANSWER), hits)["impact"]["reason"] == "interface"     # the model's reason stands
    no_comp = insight.settle_patch(insight.coerce(ANSWER | {"impact": ANSWER["impact"] | {"affected_components": []}}), hits)
    assert no_comp["impact"]["affected_components"] == [insight.PATCH_DIR]                           # patch hit always names the patch dir
    # the same rule for one PR outside every feature
    assert insight.patch_verdict(None, "没有得到明确的结论", hits) == ("需要适配", insight._patch_reason(hits), "patch")
    assert insight.patch_verdict("需要适配", "r", hits)[2] == "patch" and insight.patch_verdict("不需要", "r", []) == ("不需要", "r", None)
    assert insight.patch_verdict("需要适配", "r", hits, "op")[2] == "op" and insight.patch_verdict("需要适配", "r", [], "patch")[2] is None
    assert insight.patch_verdict("需要适配", "r", [], "interface")[2] == "interface"
    # the rule is named first, the model's own judgement is kept after it
    assert insight.patch_verdict("不需要", "合入即可", hits) == ("需要适配", insight._patch_reason(hits) + " 模型只看改动本身时判的是「不需要」：合入即可", "patch")


def _rec_sha(pr: int) -> str:
    return f"{pr:08x}" + "0" * 32


def test_run_analysis_answers_skips_and_reports(tmp_path, monkeypatch):
    cfg = _setup(tmp_path, monkeypatch)
    materialize.materialize(cfg, LABEL, REVIEW)
    rdir = cfg.features_dir / "ranges" / LABEL
    calls, asked, fail_b = [], {}, True

    def fake(messages, model, **kw):
        user = messages[-1]["content"]
        calls.append(user)
        if "未归入任何大型主线特性" in user:                                # unassigned product PRs
            return {"judgments": [{"id": 1, "category": "api", "verdict": "需要适配", "reason": "interface", "verdict_reason": "删掉了 tl.foo"}]}, LLMResult("{}", model)
        if "上一次的回答有问题" not in user:                            # the re-ask is a follow-up turn of the same call
            asked["name"] = _name(user)
        name = asked["name"]
        if name == "乙" and fail_b:
            raise LLMError("HTTP 500")
        if name == "甲" and "上一次的回答有问题" not in user:
            return ANSWER | {"verdict": "可能"}, LLMResult("{}", model)          # unclear: asked once more
        return ANSWER, LLMResult("{}", model)

    monkeypatch.setattr(insight, "chat_json", fake)
    try:
        insight.run_analysis(cfg, LABEL, workers=1)
    except LLMError as exc:
        assert "f-t-v1.0.0..v2.0.0-0002 乙: HTTP 500" in str(exc)
    else:
        raise AssertionError("the feature without an answer must be reported")
    a = read_json(rdir / "f-t-v1.0.0..v2.0.0-0001.json")            # 甲 was written although 乙 failed
    assert a["what"] == "做成了具体的一件事" and a["verdict"] == "需要适配" and a["adaptation"]["effort"] == "M"
    assert a["provenance"]["context"] == ascend_context.context_version() and a["provenance"]["analysis_model"]
    assert a["provenance"]["analysis_version"] == materialize.ANALYSIS_VERSION
    assert read_json(rdir / "f-t-v1.0.0..v2.0.0-0002.json")["what"] is None
    index = read_json(rdir / "index.json")
    assert index["features"][0]["what"] == "做成了具体的一件事" and index["features"][0]["adapt_level"] == "high"
    assert index["features"][0]["category"] == "new" and index["features"][0]["adapt_reason"] == "interface"
    assert set(index["vocab"]) == {"category", "reason", "reason_order", "category_order"} and index["reverted"] == []
    assert index["features"][0]["effort"] == "M" and index["features"][1]["verdict"] is None
    flagged = [p for p in index["other_bucket"]["prs"] if p["breaking"]]
    assert flagged[0]["category"] == "api" and flagged[0]["verdict"] == "需要适配" and flagged[0]["reason"] == "interface"
    assert flagged[0]["verdict_reason"] == "删掉了 tl.foo" and flagged[0]["summary"].startswith("第 105 个 PR")
    non_prod = [p for p in index["other_bucket"]["prs"] if not p["product"]]
    assert len(non_prod) == 1 and non_prod[0]["verdict"] is None and non_prod[0]["category"] is None
    assert sum(1 for c in calls if "上一次的回答有问题" in c) == 1          # re-asked once
    assert sum(1 for c in calls if "名称：甲" in c) == 1 and sum(1 for c in calls if "名称：乙" in c) == 1

    fail_b = False
    calls.clear()
    stats = insight.run_analysis(cfg, LABEL, workers=1)              # 甲 and unassigned #105 are already judged: neither is asked again
    assert stats["analyzed"] == 1 and stats["skipped"] == 1 and stats["failed"] == [] and stats["unassigned_judged"] == 0
    assert len(calls) == 1 and "名称：乙" in calls[0]
    assert read_json(rdir / "f-t-v1.0.0..v2.0.0-0002.json")["verdict"] == "需要适配"
    assert insight.run_analysis(cfg, LABEL, workers=1, force=True)["analyzed"] == 2
    # both feature text and unassigned PR judgments survive a rebuild of the range
    out = materialize.materialize(cfg, LABEL, REVIEW)
    assert out["carried"] == 2 and read_json(rdir / "f-t-v1.0.0..v2.0.0-0001.json")["verdict"] == "需要适配"
    rebuilt_other = read_json(rdir / "index.json")["other_bucket"]["prs"]
    assert next(p for p in rebuilt_other if p["pr"] == 105)["category"] == "api"
    assert next(p for p in rebuilt_other if p["pr"] == 105)["verdict"] == "需要适配"

def test_analysis_stops_when_the_ascend_facts_no_longer_hold(tmp_path, monkeypatch):
    """The verdicts rest on the facts of data/ascend/map.json; when the Ascend code has moved
    past one of them the analysis says so instead of judging against a stale fact."""
    cfg = _setup(tmp_path, monkeypatch)
    materialize.materialize(cfg, LABEL, REVIEW)
    map_ = ascend_context.ensure_map()
    write_json(tmp_path / "ascend" / "map.json", map_ | {"checks": [
        {"text": "make_ttir 在 backend/compiler.py", "pattern": r"def make_ttir\b", "under": "third_party/ascend/backend", "include": ["*.py"], "expect": 1}]})
    monkeypatch.setattr(insight, "chat_json", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no call must be made")))
    with pytest.raises(SystemExit, match="既定事实与 triton-ascend main"):
        insight.run_analysis(cfg, LABEL)



def test_the_prompt_asks_the_category_and_whether_the_release_kept_the_feature(tmp_path, monkeypatch):
    cfg = _setup(tmp_path, monkeypatch)
    materialize.materialize(cfg, LABEL, REVIEW)
    rec = read_json(cfg.features_dir / "ranges" / LABEL / "f-t-v1.0.0..v2.0.0-0001.json")
    text = insight.prompt(cfg, rec, "cards", "# 昇腾上下文", reverts_text="- #101（2026-01-01）x：被 #9 回退")
    assert all(k in text for k in ("category：", "new 新功能（", "build 构建与依赖（", "reverted：", "区间内的回退记录",
                                   "- #101（2026-01-01）x：被 #9 回退", "有调用点的接口", "reason（", "op = ", "deps = "))
    assert "昇腾代码里没有出现的名字，昇腾调不到" in text          # the call-site rule, with the evidence it rests on
    plain = cfg.__class__(**{**cfg.__dict__, "has_ascend_analysis": False, "name": "ta"})
    other = insight.prompt(plain, rec, "cards", "", reverts_text="这个特性的成员在区间内没有被回退的记录。")
    assert "category" in other and "reverted" in other and "verdict" not in other


def _git(*args: str, cwd) -> str:
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout.strip()


def test_the_names_a_change_touched_are_shown_against_the_ascend_sources(tmp_path, monkeypatch):
    """2026-12-08: two features were called 需要适配 because Ascend includes the header of a
    function whose signature changed -- a function Ascend never calls.  The diff's identifiers
    are now compared with the Ascend sources and the result is put in front of the model."""
    _setup(tmp_path, monkeypatch)
    clone = ascend_context.root()
    (clone / "third_party/ascend/lib/BlockAuto").mkdir(parents=True)
    (clone / "third_party/ascend/lib/BlockAuto/Analysis.cpp").write_text("auto c = axes.getConstancy(x);\n", encoding="utf-8")
    (clone / "third_party/ascend/unittest").mkdir()
    (clone / "third_party/ascend/unittest/t.cc").write_text("inTestOnly\n", encoding="utf-8")
    (clone / "third_party/ascend/docs.md").write_text("notCode\n", encoding="utf-8")
    assert ascend_context.symbols() == {
        "axes": [1, ["lib/BlockAuto/Analysis.cpp"]],
        "getConstancy": [1, ["lib/BlockAuto/Analysis.cpp"]],
        "auto": [1, ["lib/BlockAuto/Analysis.cpp"]],
    }      # tests and prose are not call sites; rare symbols carry their paths
    up = tmp_path / "upstream"
    _git("init", "-q", "-b", "main", str(up), cwd=tmp_path)
    (up / "lib").mkdir()
    (up / "python/test/unit").mkdir(parents=True)
    (up / "lib/x.cpp").write_text("int base = 0;\n", encoding="utf-8")
    (up / "python/test/unit/t.py").write_text("a = 1\n", encoding="utf-8")
    _git("add", "-A", cwd=up)
    _git("-c", "user.email=t@x", "-c", "user.name=t", "commit", "-q", "-m", "base", cwd=up)
    (up / "lib/x.cpp").write_text("int base = 0;\nauto v = info->getConstantValue();\nuseAxisInfo(v);\n", encoding="utf-8")
    (up / "python/test/unit/t.py").write_text("inTestOnlyChange = 1\n", encoding="utf-8")
    _git("add", "-A", cwd=up)
    _git("-c", "user.email=t@x", "-c", "user.name=t", "commit", "-q", "-m", "change", cwd=up)
    sha = _git("rev-parse", "HEAD", cwd=up)
    cfg = get_project("triton").__class__(**{**get_project("triton").__dict__, "clone": up})
    changed = insight.changed_symbols(cfg, [sha])
    assert changed["getConstantValue"] == 1 and changed["useAxisInfo"] == 1
    assert "inTestOnlyChange" not in changed and "base" not in changed and "int" not in changed   # tests and plain words are left out
    text = insight.symbol_evidence(changed, ascend_context.symbols())
    assert "昇腾代码里没有出现的" in text and "getConstantValue" in text and "useAxisInfo" in text
    assert "昇腾代码里出现过的" not in text and "没有出现任何一个" in text           # nothing Ascend uses was touched
    both = insight.symbol_evidence(changed | Counter({"getConstancy": 3, "axes": 9}), ascend_context.symbols())
    assert "昇腾代码里出现过的" in both and "getConstancy(lib/BlockAuto/Analysis.cpp)" in both and "axes(lib/BlockAuto/Analysis.cpp)" in both
    wide = insight.symbol_evidence(Counter({"many_hits": 2}), {"many_hits": [7, []]})
    assert "many_hits(7个文件)" in wide
    assert "没有可对照的标识符" in insight.symbol_evidence(Counter(), {})
    assert insight.symbol_evidence(Counter(), ascend_context.symbols()) == (
        "改动涉及的符号与昇腾代码的对照：这个特性的 diff 里没有可对照的标识符，接口层面的变化不会让昇腾编译失败。")


def test_false_patch_reason_with_no_patched_file_triggers_a_reask(tmp_path, monkeypatch):
    cfg = _setup(tmp_path, monkeypatch)
    materialize.materialize(cfg, LABEL, REVIEW)
    rec = read_json(cfg.features_dir / "ranges" / LABEL / "f-t-v1.0.0..v2.0.0-0001.json")
    recs = read_commit_records(cfg.commits_dir)
    calls = []

    def fake(messages, model, **kw):
        calls.append(messages[-1]["content"])
        if len(calls) == 1:
            return ANSWER | {"impact": ANSWER["impact"] | {"reason": "patch"}}, LLMResult("{}", model)
        return ANSWER | {"verdict": "与昇腾无关", "level": "none", "impact": None, "adaptation": None}, LLMResult("{}", model)

    monkeypatch.setattr(insight, "chat_json", fake)
    out = insight.analyze_feature(cfg, rec, recs, [])
    assert len(calls) == 2 and "没有改动任何被 Ascend patch 修改的上游文件" in calls[1]
    assert out["verdict"] == "与昇腾无关"


def test_an_attempt_the_release_reverted_is_listed_apart_and_given_no_verdict(tmp_path, monkeypatch):
    cfg = _setup(tmp_path, monkeypatch)
    materialize.materialize(cfg, LABEL, REVIEW)
    rdir = cfg.features_dir / "ranges" / LABEL
    recs = read_commit_records(cfg.commits_dir)
    # the revert evidence is read off the range's records: #101 was reverted by a later PR of the range
    rev = recs[_rec_sha(103)]
    rev["title"] = 'Revert "甲 first step"'
    rev["pr_meta"] = {"body_excerpt": "Reverts triton-lang/triton#101"}
    write_json(cfg.commits_dir / f"{rev['sha']}.json", rev)
    # first answered as a normal feature, then re-analysed as reverted: stale verdict/impact must not survive
    monkeypatch.setattr(insight, "chat_json", lambda messages, model, **kw: (ANSWER, LLMResult("{}", model)))
    insight.run_analysis(cfg, LABEL, workers=1)
    monkeypatch.setattr(insight, "chat_json", lambda messages, model, **kw: (ANSWER | {"reverted": True, "revert_note": "#101 引入，#103 回退"}, LLMResult("{}", model)))
    stats = insight.run_analysis(cfg, LABEL, workers=1, force=True)
    index = read_json(rdir / "index.json")
    assert stats["reverted"] == 2 and [f["id"] for f in index["features"]] == [] and len(index["reverted"]) == 2
    assert index["stats"]["features"] == 0 and index["stats"]["reverted"] == 2
    gone = read_json(rdir / "f-t-v1.0.0..v2.0.0-0001.json")
    assert gone["reverted"] is True and gone["verdict"] is None and gone["impact"] is None and gone["what"] == "做成了具体的一件事"
    assert index["reverted"][0]["revert_note"] == "#101 引入，#103 回退" and index["reverted"][0]["verdict"] is None
    # the prompt showed the evidence the judgement rests on
    assert "被 #103 回退" in reverts.evidence(reverts.member_states([recs[_rec_sha(101)]], reverts.events(insight.range_records(cfg, LABEL))))
    # answered like this, it is not asked again; a rebuild of the range keeps it apart
    assert insight.run_analysis(cfg, LABEL, workers=1)["analyzed"] == 0
    out = materialize.materialize(cfg, LABEL, REVIEW)
    assert out["carried"] == 2 and out["features"] == 0 and out["reverted"] == 2
    assert read_json(rdir / "index.json")["reverted"][0]["id"] == gone["id"]


def test_unassigned_batch_reasks_invalid_and_enforces_patched_files(tmp_path, monkeypatch):
    cfg = _setup(tmp_path, monkeypatch)
    # Give unassigned #105 a patched file; add a second non-breaking unassigned product PR #107 with no patched file
    recs = read_commit_records(cfg.commits_dir)
    r105 = recs[_rec_sha(105)]
    r105["files"] = [{"path": "python/triton/language/core.py", "status": "M", "additions": 2, "deletions": 1}]
    write_json(cfg.commits_dir / f"{r105['sha']}.json", r105)
    r107 = dict(r105, sha=_rec_sha(107), pr=107, title="[AMD] Small fix (#107)",
                files=[{"path": "third_party/amd/a.cpp", "status": "M", "additions": 1, "deletions": 1}],
                phase1={"version": 5, "changes_product_code": True, "breaking": False})
    write_json(cfg.commits_dir / f"{r107['sha']}.json", r107)
    materialize.materialize(cfg, LABEL, REVIEW)
    index = read_json(cfg.features_dir / "ranges" / LABEL / "index.json")
    assert index["other_bucket"]["product_count"] == 2 and index["other_bucket"]["non_product_count"] == 1
    calls = []

    def fake(messages, model, **kw):
        calls.append(messages[-1]["content"])
        if len(calls) == 1:
            # #105 is called irrelevant (patch rule must override); #107 gets bogus reason=patch (must be re-asked!)
            return {"judgments": [
                {"id": 1, "category": "fix", "verdict": "与昇腾无关", "reason": None, "verdict_reason": "只改测试"},
                {"id": 2, "category": "fix", "verdict": "需要适配", "reason": "patch", "verdict_reason": "猜的"},
            ]}, LLMResult("{}", model)
        return {"judgments": [{"id": 1, "category": "fix", "verdict": "与昇腾无关", "reason": None, "verdict_reason": "纯 AMD"}]}, LLMResult("{}", model)

    monkeypatch.setattr(insight, "chat_json", fake)
    ok, missed = insight.judge_unassigned(cfg, index["other_bucket"], workers=1)
    assert ok == 2 and missed == 0 and len(calls) == 2
    by_pr = {p["pr"]: p for p in index["other_bucket"]["prs"]}
    assert by_pr[105]["verdict"] == "需要适配" and by_pr[105]["reason"] == "patch" and by_pr[105]["patch_hits"][0]["path"] == "python/triton/language/core.py"
    assert by_pr[107]["verdict"] == "与昇腾无关" and by_pr[107]["reason"] is None and by_pr[107]["category"] == "fix"
    assert by_pr[106]["verdict"] is None and by_pr[106]["product"] is False
