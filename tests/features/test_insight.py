"""Unit tests for stage 5b (what a feature did, in which steps, what it means for Ascend); no network, no LLM."""
import json
import re
import sys

import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features import ascend_context, insight, materialize  # noqa: E402
from src.features.llm import LLMError, LLMResult  # noqa: E402
from src.features.store import read_json, write_json  # noqa: E402
from test_materialize import LABEL, REVIEW, _setup  # noqa: E402

ANSWER = {"what": "做成了具体的一件事", "steps": ["第一步，#101 定义", "第二步，#102 lowering"],
          "one_thing": "是", "verdict": "需要适配", "verdict_reason": "因为改了 core.py",
          "level": "high",
          "impact": {"rationale": "r", "kind": "interface", "affected_components": ["third_party/ascend/language"], "upstream_interfaces": ["tl.dot"],
                     "patch_conflict_risk": "medium", "context_note": ""},
          "adaptation": {"effort": "M", "steps": [{"title": "补 lowering", "files": ["a.py"], "detail": "d"}, {"files": []}],
                         "tests": ["t1"], "risks": ["r1"]}}


def _name(user: str) -> str:
    return re.search(r"名称：(.+)\n定义：", user).group(1)


def test_coerce_keeps_a_clear_answer_and_rejects_an_unclear_one():
    out = insight.coerce(ANSWER)
    assert out["what"] == "做成了具体的一件事" and out["steps"] == ANSWER["steps"] and out["one_thing"] == "是"
    assert out["verdict"] == "需要适配" and out["verdict_reason"] == "因为改了 core.py"
    assert out["impact"] == {"level": "high", "rationale": "r", "kind": "interface", "affected_components": ["third_party/ascend/language"],
                             "upstream_interfaces": ["tl.dot"], "patch_conflict_risk": "medium", "context_note": ""}
    assert out["adaptation"] == {"effort": "M", "steps": [{"title": "补 lowering", "files": ["a.py"], "detail": "d"}],
                                 "tests": ["t1"], "risks": ["r1"]}          # a step without a title is dropped
    # the level follows the verdict; an unknown risk or effort falls back
    low = insight.coerce(ANSWER | {"verdict": "不需要", "level": "high", "adaptation": {"effort": "XL"}})
    assert low["impact"]["level"] == "low" and low["adaptation"]["effort"] == "S"
    none = insight.coerce(ANSWER | {"verdict": "与昇腾无关", "level": "high"})
    assert none["impact"] is None and none["adaptation"] is None
    assert insight.coerce(ANSWER | {"impact": {"patch_conflict_risk": "huge", "kind": "maybe"}})["impact"]["patch_conflict_risk"] == "low"
    assert insight.coerce(ANSWER | {"impact": {"kind": "maybe"}})["impact"]["kind"] is None     # an unknown kind is not stored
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
    assert plain == {"what": "做成了具体的一件事", "steps": ANSWER["steps"], "one_thing": "是"}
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
    # the flagged PRs are listed with their cards and judged one by one
    items = [{"sha": _rec_sha(105)}, {"sha": "missing"}]
    text = insight.flag_prompt(items, recs, {}, context)
    assert "[1] #105 [BE] commit 105 (#105)（破坏性变更）" in text and "[2] #None " in text and context in text
    assert insight.parse_judgments({"judgments": [{"id": "2", "verdict": "不需要", "verdict_reason": "ok"},
                                                 {"id": 1, "verdict": "也许"}, {"id": 9, "verdict": "不需要"},
                                                 {"id": 2, "verdict": "需要适配"}]}, 2) == {2: {"verdict": "不需要", "verdict_reason": "ok"}}


def test_a_changed_patched_file_needs_adaptation_whatever_the_model_said():
    hits = [{"path": "python/triton/compiler/compiler.py", "patches": ["triton-ascend-3.6.0.patch"]}]
    irrelevant = insight.settle_patch(insight.coerce(ANSWER | {"verdict": "与昇腾无关"}), hits)
    assert irrelevant["verdict"] == "需要适配" and irrelevant["impact"]["kind"] == "patch" and irrelevant["impact"]["level"] == "medium"
    assert irrelevant["verdict_reason"] == "改动了被 Ascend patch 直接修改的上游文件：python/triton/compiler/compiler.py（triton-ascend-3.6.0.patch）。合入时要 rebase patch。"
    assert irrelevant["impact"]["patch_hits"] == hits and irrelevant["adaptation"]["steps"][0]["title"] == "rebase Ascend patch"
    # the model's own, more specific reason is kept next to the fact
    not_needed = insight.settle_patch(insight.coerce(ANSWER | {"verdict": "不需要"}), hits)
    assert not_needed["verdict"] == "需要适配" and not_needed["impact"]["kind"] == "interface" and not_needed["impact"]["level"] == "medium"
    assert not_needed["verdict_reason"].endswith("rebase patch。") and "因为改了 core.py" in not_needed["impact"]["rationale"]
    # a "patch" kind with no patched file changed is not a reason
    mislabelled = insight.settle_patch(insight.coerce(ANSWER | {"impact": ANSWER["impact"] | {"kind": "patch"}}), [])
    assert mislabelled["verdict"] == "需要适配" and mislabelled["impact"]["kind"] is None and "patch_hits" not in mislabelled["impact"]
    assert insight.settle_patch(insight.coerce(ANSWER), hits)["impact"]["kind"] == "interface"       # the model's kind stands
    # the same rule for one PR outside every feature
    assert insight.patch_verdict(None, "没有得到明确的结论", hits) == ("需要适配", insight._patch_reason(hits), "patch")
    assert insight.patch_verdict("需要适配", "r", hits)[2] == "patch" and insight.patch_verdict("不需要", "r", []) == ("不需要", "r", None)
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
        if "请逐个判断" in user:                                       # the flagged PRs
            return {"judgments": [{"id": 1, "verdict": "需要适配", "verdict_reason": "删掉了 tl.foo"}]}, LLMResult("{}", model)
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
    assert index["features"][0]["what"] == "做成了具体的一件事" and index["features"][0]["impact_level"] == "high"
    assert index["features"][0]["effort"] == "M" and index["features"][1]["verdict"] is None
    flagged = [p for p in index["other_bucket"]["prs"] if p["breaking"]]
    assert flagged[0]["verdict"] == "需要适配" and flagged[0]["verdict_reason"] == "删掉了 tl.foo"
    assert sum(1 for c in calls if "上一次的回答有问题" in c) == 1          # re-asked once
    assert sum(1 for c in calls if "名称：甲" in c) == 1 and sum(1 for c in calls if "名称：乙" in c) == 1

    fail_b = False
    calls.clear()
    stats = insight.run_analysis(cfg, LABEL, workers=1)              # 甲 is answered, the flagged PR is judged: neither is asked again
    assert stats["analyzed"] == 1 and stats["skipped"] == 1 and stats["failed"] == [] and stats["flagged"] == 0
    assert len(calls) == 1 and "名称：乙" in calls[0]
    assert read_json(rdir / "f-t-v1.0.0..v2.0.0-0002.json")["verdict"] == "需要适配"
    assert insight.run_analysis(cfg, LABEL, workers=1, force=True)["analyzed"] == 2
    # the text survives a rebuild of the range
    out = materialize.materialize(cfg, LABEL, REVIEW)
    assert out["carried"] == 2 and read_json(rdir / "f-t-v1.0.0..v2.0.0-0001.json")["verdict"] == "需要适配"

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

