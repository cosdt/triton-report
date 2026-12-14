"""Unit tests for building a composite range by union + one cross-boundary merge pass (no network, no LLM)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features import ascend_context, config, llm, materialize, union  # noqa: E402
from src.features.store import read_json, write_json  # noqa: E402

RA = "v1.0.0..v2.0.0"
RB = "v2.0.0..v3.0.0"
RM = "v1.0.0..v3.0.0"


def _rec(pr: int, day: int, title: str | None = None, rng: str = RA, card: bool = True,
         paths=("lib/Analysis/a.cpp",), linked=None, body: str = "") -> dict:
    r = {
        "sha": f"{pr:08x}" + "0" * 32,
        "pr": pr,
        "title": title or f"[BE] commit {pr} (#{pr})",
        "areas": ["BE"],
        "desc": f"commit {pr}",
        "date": f"2026-09-{day:02d}",
        "committed_at": f"2026-09-{day:02d}T00:00:00Z",
        "body_excerpt": body,
        "pr_meta": {"linked_issues": linked or [], "closing_issues": [], "body_excerpt": body},
        "files": [{"path": p, "status": "M", "additions": 3, "deletions": 1} for p in paths],
        "first_seen_range": rng,
        "feature_id": None,
        "phase1": {"version": 5, "changes_product_code": card, "breaking": False},
    }
    if card:
        r["card"] = {"summary": f"PR #{pr} 改动了组件 {pr}", "changes": ["改了逻辑"], "layers": ["passes"], "version": 2}
    return r


def _stamp_analyzed(cfg: config.ProjectConfig, label: str, fid: str, *, reverted: bool = False) -> None:
    path = cfg.features_dir / "ranges" / label / f"{fid}.json"
    rec = read_json(path)
    rec.update({
        "what": f"{rec['name']} 的分析总结",
        "steps": ["第一步"],
        "one_thing": "是",
        "category": "new",
        "reverted": reverted,
        "revert_note": "已回退" if reverted else "",
        "verdict": None if reverted else "不需要",
        "verdict_reason": None if reverted else "昇腾无需改代码",
        "impact": None if reverted else {"level": "low", "reasons": [], "rationale": "r",
                                         "affected_components": [], "upstream_interfaces": [],
                                         "patch_conflict_risk": "low", "context_note": ""},
        "adaptation": None if reverted else {"effort": "S", "steps": [], "tests": [], "risks": []},
    })
    rec["provenance"].update({
        "analyzed_at": "2026-12-14T00:00:00Z",
        "analysis_model": "m",
        "context": ascend_context.context_version(),
        "analysis_version": materialize.ANALYSIS_VERSION,
    })
    write_json(path, rec)
    idx_path = cfg.features_dir / "ranges" / label / "index.json"
    idx = read_json(idx_path)
    entries = idx["features"] + idx.get("reverted", [])
    entries = [materialize.index_entry(rec) if e["id"] == fid else e for e in entries]
    idx["features"], idx["reverted"] = materialize.split_reverted(entries)
    write_json(idx_path, idx)


def _stamp_other(cfg: config.ProjectConfig, label: str, pr: int, verdict: str = "不需要") -> None:
    idx_path = cfg.features_dir / "ranges" / label / "index.json"
    idx = read_json(idx_path)
    ctx = ascend_context.context_version()
    for p in idx["other_bucket"]["prs"]:
        if p.get("pr") == pr:
            p.update({"category": "fix", "verdict": verdict, "reasons": [], "verdict_reason": "单点修复",
                      "patch_hits": [], "verdict_version": materialize.OTHER_ANALYSIS_VERSION, "context": ctx})
    write_json(idx_path, idx)


def _setup_two_ranges(tmp_path, monkeypatch) -> config.ProjectConfig:
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(ascend_context, "ASCEND_DATA_DIR", tmp_path / "ascend")
    monkeypatch.setattr(ascend_context, "ASCEND_CLONE", tmp_path / "clone")
    monkeypatch.setattr(ascend_context, "ROOT", tmp_path / "clone")
    monkeypatch.setattr(ascend_context, "_META", None)
    monkeypatch.setattr(ascend_context, "_SYMBOLS", None)
    (tmp_path / "clone" / "python" / "triton").mkdir(parents=True)
    (tmp_path / "clone" / "python" / "triton" / "__init__.py").write_text("__version__ = '3.6.0'\n", encoding="utf-8")
    write_json(tmp_path / "ascend" / "map.json", ascend_context.DEFAULT_MAP | {"checks": []})
    write_json(tmp_path / "ascend" / "patch_catalog.json", {"patch_files": []})
    cfg = config.ProjectConfig(name="t", repo="o/t", clone=tmp_path, remote="upstream", main_branch="main",
                               has_ascend_analysis=True)
    write_json(cfg.releases_file, {"releases": [
        {"tag": "v1.0.0", "anchor_sha": "1" * 40},
        {"tag": "v2.0.0", "anchor_sha": "2" * 40},
        {"tag": "v3.0.0", "anchor_sha": "3" * 40},
    ]})
    recs = [
        # Range A: A01 (101,102) AxisInfo; A02 (103) standalone; A03 (104,105) reverted Partitioned; A04 (106) touched by revert in B;
        #          107 unassigned product; 108 non-product test
        _rec(101, 1, "[BE] AxisInfo div (#101)", rng=RA),
        _rec(102, 2, "[BE] AxisInfo fix (#102)", rng=RA),
        _rec(103, 3, "[BE] 同名特性 (#103)", rng=RA),
        _rec(104, 4, "[AMD] Introduce PartitionedShared (#104)", rng=RA),
        _rec(105, 5, 'Revert "[AMD] Introduce PartitionedShared" (#105)', rng=RA),
        _rec(106, 6, "[BE] Experimental thing (#106)", rng=RA),
        _rec(107, 7, "[BE] Small fix A (#107)", rng=RA),
        _rec(108, 8, "[TEST] test A (#108)", rng=RA, card=False, paths=("python/test/unit/t.py",)),
        # Range B: B01 (201,202) AxisInfo cont.; B02 (203) same name as A02 (different work); B03 (204) Reapply Partitioned;
        #          B04 (205) reverts #106 from A; 206 unassigned product
        _rec(201, 11, "[BE] AxisInfo reshape (#201)", rng=RB, linked=[101]),
        _rec(202, 12, "[BE] AxisInfo global (#202)", rng=RB),
        _rec(203, 13, "[BE] 同名特性 (#203)", rng=RB),
        _rec(204, 14, 'Reapply "[AMD] Introduce PartitionedShared" (#105) (#204)', rng=RB),
        _rec(205, 15, 'Revert "[BE] Experimental thing" (#205)', rng=RB),
        _rec(206, 16, "[BE] Small fix B (#206)", rng=RB),
    ]
    for r in recs:
        write_json(cfg.commits_dir / f"{r['sha']}.json", r)

    revA = {
        "range": RA,
        "features": [
            {"name": "AxisInfo 分析增强", "definition": "改进 AxisInfo 整除性推导与修复。"},
            {"name": "同名特性", "definition": "区间 A 里的同名特性，独立工作。"},
            {"name": "PartitionedShared 引入与回退", "definition": "引入 PartitionedShared 后在同版本回退。"},
            {"name": "实验特性", "definition": "区间 A 新增的实验特性。"},
        ],
        "units": [[101], [102], [103], [104, 105], [106], [107]],
        "final": {
            "1": {"feature": 1, "status": "3/3"}, "2": {"feature": 1, "status": "2/3"},
            "3": {"feature": 2, "status": "3/3"}, "4": {"feature": 3, "status": "3/3"},
            "5": {"feature": 4, "status": "3/3"}, "6": {"feature": None, "status": "不归属"},
        },
        "stats": {},
    }
    revB = {
        "range": RB,
        "features": [
            {"name": "AxisInfoAnalysis 改进", "definition": "继续改进 AxisInfo，新增 ReshapeOp 支持。"},
            {"name": "同名特性", "definition": "区间 B 里的同名特性，另一件事。"},
            {"name": "AMD 分区共享内存编码", "definition": "重新落地 PartitionedShared 并打通 lowering。"},
            {"name": "回退实验特性", "definition": "在区间 B 回退实验特性。"},
        ],
        "units": [[201], [202], [203], [204], [205], [206]],
        "final": {
            "1": {"feature": 1, "status": "3/3"}, "2": {"feature": 1, "status": "复核补入"},
            "3": {"feature": 2, "status": "3/3"}, "4": {"feature": 3, "status": "3/3"},
            "5": {"feature": 4, "status": "3/3"}, "6": {"feature": None, "status": "不归属"},
        },
        "stats": {},
    }
    materialize.materialize(cfg, RA, revA)
    materialize.materialize(cfg, RB, revB)
    for n in range(1, 5):
        _stamp_analyzed(cfg, RA, f"f-t-{RA}-{n:04d}", reverted=(n == 3))
        _stamp_analyzed(cfg, RB, f"f-t-{RB}-{n:04d}")
    _stamp_other(cfg, RA, 107)
    _stamp_other(cfg, RB, 206)
    return cfg


def test_parse_merges_and_candidate_grouping():
    valid = {"A01", "A02", "A03", "B01", "B02", "B03"}
    side = {"A01": 0, "A02": 0, "A03": 0, "B01": 1, "B02": 1, "B03": 1}
    parsed = union.parse_merges({"merges": [
        {"members": ["A01", "A02"], "reason": "same side only -> rejected"},
        {"members": ["A01", "B01"], "reason": "cross boundary"},
        {"members": ["a01", "b02"], "reason": "A01 already used -> rejected"},
        {"members": ["A02", "B02", "ZZ9"], "reason": "unknown dropped"},
    ]}, valid, side)
    assert [g["members"] for g in parsed] == [["A01", "B01"], ["A02", "B02"]]

    # Majority forms core groups; a lone 1-vote edge between two distinct core groups must NOT bridge them
    votes_list = [
        [{"members": ["A01", "B01"]}, {"members": ["A02", "B02"]}],
        [{"members": ["A01", "B01"]}, {"members": ["A02", "B02"]}],
        [{"members": ["A01", "B01", "A02", "B02"]}, {"members": ["A03", "B03"]}],
    ]
    pv = union.tally_pairs(votes_list)
    cands = union.build_candidates(pv, forced_pairs=set(), side_of=side, majority=2)
    assert [c["members"] for c in cands] == [["A01", "B01"], ["A02", "B02"], ["A03", "B03"]]

    # A 1-vote neighbour outside core groups attaches to its core group without colliding
    votes_list2 = [
        [{"members": ["A01", "B01"]}],
        [{"members": ["A01", "B01"]}],
        [{"members": ["A01", "A02", "B01"]}],
    ]
    cands2 = union.build_candidates(union.tally_pairs(votes_list2), forced_pairs=set(), side_of=side, majority=2)
    assert [c["members"] for c in cands2] == [["A01", "A02", "B01"]]


def test_parse_decisions_enforces_cross_range_and_disjoint():
    batch = [{"id": 1, "members": ["A01", "A02", "B01"]}]
    side = {"A01": 0, "A02": 0, "B01": 1}
    got, bad = union.parse_decisions({"decisions": [{"candidate": 1, "groups": [
        {"members": ["A01", "A02"], "name": "同侧非法", "definition": "同一侧不能单独合并的测试定义。"},
        {"members": ["A01", "B01"], "name": "合法合并", "definition": "跨区间连续推进的完整工作线，不包含其他。"},
        {"members": ["A02", "B01"], "name": "重叠非法", "definition": "B01 已经被前一个组占用了，这里重复了。"},
    ], "note": "ok"}]}, batch, side)
    assert len(got[1]["groups"]) == 1 and got[1]["groups"][0]["members"] == ["A01", "B01"]
    assert len(bad) == 2

    # Long definitions stay complete up to MAX_DEFINITION and cut on a sentence boundary past it
    long_def = "第一句说清楚跨版本做成了什么事。" + ("补充细节内容" * 100) + "最后一句收尾。"
    assert len(long_def) > union.MAX_DEFINITION
    trimmed = union._definition(long_def)
    assert len(trimmed) <= union.MAX_DEFINITION and not trimmed.endswith("补充细")
    two_sentences = "第一句够长" + ("一" * 350) + "。第二句超出上限" + ("二" * 300) + "。"
    assert union._definition(two_sentences).endswith("。") and len(union._definition(two_sentences)) <= union.MAX_DEFINITION


def test_union_and_materialize_end_to_end_with_revert_guard(tmp_path, monkeypatch):
    cfg = _setup_two_ranges(tmp_path, monkeypatch)
    loaded = union.load_sources(cfg, RM, [RA, RB])
    assert len(loaded["items"]) == 8 and len(loaded["unassigned"]) == 2
    assert len(loaded["commit_shas"]) == 14

    # Hard hints catch: AxisInfo PR ref (#101<->#201), same_name (同名特性), reapply (#204->#104/#105), revert (#205->#106)
    hints, forced = union.cross_hints(loaded["items"], loaded["recs"])
    kinds = {h["kind"] for h in hints}
    assert {"ref", "same_name", "reapply", "revert"} <= kinds
    assert len(forced) == 3                                      # same_name + reapply + revert (all forced)

    # Mock LLM: 3 proposal votes agree on AxisInfo (A01+B01) and PartitionedShared (A04+B03, since A04 is reverted A3 moved to end);
    # verify confirms those two merges and rejects 同名特性 (A02+B02) & 实验特性 (A03+B04 left unmerged to test revert guard!).
    key_of = {(it["range"], it["name"]): it["key"] for it in loaded["items"]}
    k_axis_a, k_axis_b = key_of[(RA, "AxisInfo 分析增强")], key_of[(RB, "AxisInfoAnalysis 改进")]
    k_part_a, k_part_b = key_of[(RA, "PartitionedShared 引入与回退")], key_of[(RB, "AMD 分区共享内存编码")]
    k_same_a, k_same_b = key_of[(RA, "同名特性")], key_of[(RB, "同名特性")]

    def fake_chat_json(messages, model, compact, **kw):
        text = messages[-1]["content"]
        if "初筛出的" not in text:                               # Step 1: propose
            data = {"merges": [
                {"members": [k_axis_a, k_axis_b], "reason": "AxisInfo 跨版本持续演进"},
                {"members": [k_part_a, k_part_b], "reason": "前版本回退后在后版本重新落地"},
            ]}
            return data, llm.LLMResult(content=json.dumps(data, ensure_ascii=False), model=model)
        # Step 2: verify — confirm AxisInfo and PartitionedShared, reject same-name and experimental revert pair
        decisions = []
        import re
        for m in re.finditer(r"=== 候选组 (\d+)（([^）]+)）", text):
            cid, members = int(m.group(1)), m.group(2).split("、")
            if set(members) == {k_axis_a, k_axis_b}:
                decisions.append({"candidate": cid, "groups": [{
                    "members": [k_axis_a, k_axis_b], "name": "AxisInfo 分析跨版本增强",
                    "definition": "跨两个版本持续增强 AxisInfo 整除性推导并新增 ReshapeOp 支持，不包含其他分析。",
                    "reason": "同一分析 pass 连续演进"}], "note": "确认合并"})
            elif set(members) == {k_part_a, k_part_b}:
                decisions.append({"candidate": cid, "groups": [{
                    "members": [k_part_a, k_part_b], "name": "AMD PartitionedSharedEncodingAttr 支持",
                    "definition": "引入 PartitionedSharedEncodingAttr（初次尝试回退后重新落地）并打通 lowering，不包含其他编码。",
                    "reason": "回退后重新落地"}], "note": "确认合并"})
            else:
                decisions.append({"candidate": cid, "groups": [], "note": "实际 PR 是不同的事，保持独立"})
        data = {"decisions": decisions}
        return data, llm.LLMResult(content=json.dumps(data, ensure_ascii=False), model=model)

    monkeypatch.setattr(union, "chat_json", fake_chat_json)
    result = union.run_union(cfg, RM, [RA, RB], votes=3, workers=1)
    assert result["stats"]["source_features"] == 8 and result["stats"]["features"] == 6
    assert result["stats"]["merged_groups"] == 2 and result["stats"]["merged_source_features"] == 4
    assert result["stats"]["assigned_prs"] == 11 and result["stats"]["unassigned_prs"] == 2
    names = [f["name"] for f in result["features"]]
    assert f"同名特性（{RA}）" in names and f"同名特性（{RB}）" in names   # unmerged identical names disambiguated
    md = union.to_markdown(result)
    assert "AxisInfo 分析跨版本增强" in md and "核对后未合并的候选" in md

    # Materialise into a brand-new composite range RM (no prior index.json on disk!)
    out = materialize.materialize(cfg, RM, json.loads(json.dumps(result)))
    assert out["total_commits"] == 14 and out["feature_commits"] == 11 and out["other_commits"] == 3
    rdir = cfg.features_dir / "ranges" / RM
    idx = read_json(rdir / "index.json")
    assert idx["from_ranges"] == [RA, RB] and len(idx["commit_shas"]) == 14
    # Unassigned product PRs carried over from RA and RB
    other_by_pr = {p["pr"]: p for p in idx["other_bucket"]["prs"]}
    assert other_by_pr[107]["verdict"] == "不需要" and other_by_pr[206]["verdict"] == "不需要"

    # Check carry-over rules on every feature record:
    by_name = {}
    for p in rdir.glob("f-*.json"):
        rec = read_json(p)
        by_name[rec["name"]] = rec
    # 1. Merged features: NOT carried over (must be freshly analysed), preserve per-PR votes and record both sources
    axis = by_name["AxisInfo 分析跨版本增强"]
    assert axis["what"] is None and len(axis["sources"]) == 2
    assert [(c["pr"], c["votes"]) for c in axis["commits"]] == [(101, "3/3"), (102, "2/3"), (201, "3/3"), (202, "复核补入")]
    assert axis["provenance"]["pipeline"] == "union > cross-boundary merge"
    part = by_name["AMD PartitionedSharedEncodingAttr 支持"]
    assert part["what"] is None and part["reverted"] is None and [c["pr"] for c in part["commits"]] == [104, 105, 204]
    # 2. Untouched single-range features (even disambiguated 同名特性): carried over from source range
    same_a = by_name[f"同名特性（{RA}）"]
    assert same_a["what"] == "同名特性 的分析总结" and same_a["provenance"]["carried_from"].startswith(f"{RA}/")
    same_b = by_name[f"同名特性（{RB}）"]
    assert same_b["what"] == "同名特性 的分析总结" and same_b["provenance"]["carried_from"].startswith(f"{RB}/")
    # 3. Revert safety guard: 实验特性 (#106 in RA) was reverted by #205 in RB -> MUST NOT carry over stale RA analysis!
    exp_a = by_name["实验特性"]
    assert exp_a["what"] is None and "carried_from" not in exp_a["provenance"]
    # Meanwhile B's own 回退实验特性 has no external revert targeting #205 -> carried over
    assert by_name["回退实验特性"]["what"] == "回退实验特性 的分析总结"
    assert out["carried"] == 3


def test_load_sources_refuses_bad_inputs(tmp_path, monkeypatch):
    cfg = _setup_two_ranges(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="at least two"):
        union.load_sources(cfg, RM, [RA])
    with pytest.raises(SystemExit, match="duplicate"):
        union.load_sources(cfg, RM, [RA, RA])
    with pytest.raises(SystemExit, match="not materialised"):
        union.load_sources(cfg, RM, [RA, "v9.0.0..v10.0.0"])
    # Existing target index with mismatched commit_shas must be refused
    write_json(cfg.features_dir / "ranges" / RM / "index.json", {"range": RM, "commit_shas": ["deadbeef"]})
    with pytest.raises(SystemExit, match="do not match union"):
        union.load_sources(cfg, RM, [RA, RB])


def test_mark_stale_updates_index_and_ranges_manifest(tmp_path, monkeypatch):
    cfg = _setup_two_ranges(tmp_path, monkeypatch)
    out = materialize.mark_stale(cfg, RA, "旧数据未刷新")
    assert out == {"range": RA, "stale_note": "旧数据未刷新"}
    assert read_json(cfg.features_dir / "ranges" / RA / "index.json")["stale_note"] == "旧数据未刷新"
    by_label = {r["label"]: r for r in read_json(cfg.ranges_file)["ranges"]}
    assert by_label[RA]["stale_note"] == "旧数据未刷新"
    assert "stale_note" not in by_label[RB]

    cleared = materialize.mark_stale(cfg, RA, None)
    assert cleared == {"range": RA, "stale_note": None}
    assert "stale_note" not in read_json(cfg.features_dir / "ranges" / RA / "index.json")
    by_label = {r["label"]: r for r in read_json(cfg.ranges_file)["ranges"]}
    assert "stale_note" not in by_label[RA]
