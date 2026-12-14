"""Unit tests for stage 5a (reviewed result -> feature records, index, ledger); no network, no LLM."""
import json
import sys

import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features import ascend_context, config, materialize  # noqa: E402
from src.features.store import read_json, write_json  # noqa: E402

LABEL = "v1.0.0..v2.0.0"
OTHER_RANGE = "v2.0.0..HEAD"


def _rec(pr: int, day: int, paths=("lib/Analysis/a.cpp",), card=True, breaking=False, rng=LABEL) -> dict:
    r = {"sha": f"{pr:08x}" + "0" * 32, "pr": pr, "title": f"[BE] commit {pr} (#{pr})", "areas": ["BE", "BC Breaking"],
         "desc": f"commit {pr}", "date": f"2026-09-{day:02d}", "committed_at": f"2026-09-{day:02d}T00:00:00Z",
         "files": [{"path": p, "status": "M", "additions": 3, "deletions": 1} for p in paths],
         "first_seen_range": rng, "feature_id": None,
         "phase1": {"version": 4, "changes_product_code": True, "type": "improvement", "breaking": breaking}}
    if card:
        r["card"] = {"summary": f"第 {pr} 个 PR 的概要，说了做了什么", "changes": ["改了 a"], "layers": ["passes", "ir"], "version": 2}
    return r


# feature 1 (甲) = the pair 101+102 and 103; feature 2 (乙) = 104; 丙 is left without members; 105, 106 unassigned
REVIEW = {
    "range": LABEL,
    "features": [{"name": "甲", "definition": "甲的定义：做成了什么，边界在哪。"},
                 {"name": "乙", "definition": "乙的定义：做成了什么，边界在哪。"},
                 {"name": "丙", "definition": "丙的定义：做成了什么，边界在哪。"}],
    "units": [[101, 102], [103], [104], [105]],
    "final": {"1": {"feature": 1, "status": "3/3"}, "2": {"feature": 1, "status": "2/3"},
              "3": {"feature": 2, "status": "复核补入"}, "4": {"feature": None, "status": "不归属"}},
    "stats": {"features": 3, "prs": 5, "assigned_prs": 4, "unassigned_prs": 1},
}


def _setup(tmp_path, monkeypatch) -> config.ProjectConfig:
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(ascend_context, "ASCEND_DATA_DIR", tmp_path / "ascend")
    monkeypatch.setattr(ascend_context, "ASCEND_CLONE", tmp_path / "clone")
    monkeypatch.setattr(ascend_context, "ROOT", tmp_path / "clone")        # a fake Ascend checkout in place of the snapshot
    monkeypatch.setattr(ascend_context, "_META", None)
    monkeypatch.setattr(ascend_context, "_SYMBOLS", None)
    (tmp_path / "clone" / "python" / "triton").mkdir(parents=True)
    (tmp_path / "clone" / "python" / "triton" / "__init__.py").write_text("__version__ = '3.6.0'\n", encoding="utf-8")
    write_json(tmp_path / "ascend" / "map.json", ascend_context.DEFAULT_MAP | {"checks": []})   # the facts are not checked against a fake checkout
    write_json(tmp_path / "ascend" / "patch_catalog.json",
               {"patch_files": [{"name": "ascend.patch", "target_files": [{"path": "python/triton/language/core.py"}]}]})
    cfg = config.ProjectConfig(name="t", repo="o/t", clone=tmp_path, remote="upstream", main_branch="main",
                               has_ascend_analysis=True)
    write_json(cfg.releases_file, {"releases": [{"tag": "v1.0.0", "anchor_sha": "1" * 40},
                                                {"tag": "v2.0.0", "anchor_sha": "2" * 40},
                                                {"tag": "v3.0.0", "anchor_sha": "3" * 40}]})
    recs = [_rec(101, 1), _rec(102, 2), _rec(103, 3), _rec(104, 4), _rec(105, 5, breaking=True),
            _rec(106, 6, card=False, paths=("python/test/unit/test_a.py",)),
            _rec(201, 7, rng=OTHER_RANGE)]
    for r in recs:
        write_json(cfg.commits_dir / f"{r['sha']}.json", r)
    return cfg


def _records(cfg) -> dict:
    from src.features.store import read_commit_records
    return read_commit_records(cfg.commits_dir)


def test_materialize_writes_features_index_and_ledger(tmp_path, monkeypatch):
    cfg = _setup(tmp_path, monkeypatch)
    rdir = cfg.features_dir / "ranges" / LABEL
    write_json(rdir / "f-t-v1.0.0..v2.0.0-0009.json", {"name": "旧特性", "what": "旧的分析"})      # stale: replaced
    (rdir / "_clusters.json").write_text("{}", encoding="utf-8")                                 # the retired pipeline's files
    (rdir / "_report.md").write_text("# old", encoding="utf-8")
    ghost = _rec(90, 1, rng="v0.9.0..v1.0.0")
    write_json(cfg.commits_dir / f"{ghost['sha']}.json", ghost)
    write_json(cfg.assignments_file, {"project": "t", "assignments": {ghost["sha"]: "f-gone"},
                                      "ranges": {"v0.9.0..v1.0.0": {"total": 1}}})                 # a range whose directory is gone

    out = materialize.materialize(cfg, LABEL, json.loads(json.dumps(REVIEW)))          # as read back from disk
    assert out["features"] == 2 and out["feature_commits"] == 4 and out["other_commits"] == 2
    assert out["total_commits"] == 6 and out["frozen"] is True and out["carried"] == 0
    assert sorted(p.name for p in rdir.glob("f-*.json")) == ["f-t-v1.0.0..v2.0.0-0001.json", "f-t-v1.0.0..v2.0.0-0002.json"]
    assert not (rdir / "_clusters.json").exists() and not (rdir / "_report.md").exists()
    assert not (rdir / "f-t-v1.0.0..v2.0.0-0003.json").exists()   # 丙 has no members and is not written
    a = read_json(rdir / "f-t-v1.0.0..v2.0.0-0001.json")
    assert a["name"] == "甲" and a["definition"] == REVIEW["features"][0]["definition"]
    assert a["range"] == {"from": "v1.0.0", "to": "v2.0.0", "from_sha": "1" * 40, "to_sha": "2" * 40}
    assert [(c["pr"], c["votes"], c["breaking"]) for c in a["commits"]] == [(101, "3/3", False), (102, "3/3", False), (103, "2/3", False)]
    b = read_json(rdir / "f-t-v1.0.0..v2.0.0-0002.json")
    assert [(c["pr"], c["breaking"]) for c in b["commits"]] == [(104, False)]       # 104 is not breaking in the fixture
    assert a["first_seen"] == "2026-09-01" and a["last_seen"] == "2026-09-03"
    assert a["layers"] == ["编译 pass", "IR 定义"] and a["areas"] == ["BE", "BC BREAKING"] and a["paths"] == ["lib/Analysis"]
    assert a["confidence"] == 0.89                                     # mean of 1.0, 1.0, 0.67
    assert {k: a[k] for k in materialize.ANALYSIS_FIELDS} == {k: None for k in materialize.ANALYSIS_FIELDS}   # not analysed yet
    assert a["provenance"]["members_hash"] == materialize.members_hash(r["sha"] for r in _records(cfg).values() if r["pr"] in (101, 102, 103))
    assert a["provenance"]["pipeline"] == "cards > feature list > assignment > review"

    index = read_json(rdir / "index.json")
    assert index["frozen"] is True and index["range"] == LABEL and index["total_commits"] == 6
    assert [(f["id"], f["name"], f["commit_count"]) for f in index["features"]] == [
        ("f-t-v1.0.0..v2.0.0-0001", "甲", 3), ("f-t-v1.0.0..v2.0.0-0002", "乙", 1)]
    assert set(index["features"][0]) == set(materialize.INDEX_FIELDS) | {"commit_count", "adapt_level", "adapt_reasons", "effort", "reverted"}
    assert index["reverted"] == [] and index["vocab"]["category"]["new"]["label"] == "新功能"
    assert materialize.split_reverted([{"id": "a"}, {"id": "b", "reverted": True}]) == ([{"id": "a"}], [{"id": "b", "reverted": True}])
    other = index["other_bucket"]
    assert other["count"] == 2 and other["by_layer"] == {"编译 pass": 1, "非产品代码": 1}
    assert other["by_area"] == {"BE": 2} and other["flagged"] == 1
    assert [(p["pr"], p["breaking"], p["verdict"]) for p in other["prs"]] == [(105, True, None), (106, False, None)]
    assert index["stats"]["review"] == REVIEW["stats"]

    recs = _records(cfg)
    by_pr = {r["pr"]: r for r in recs.values()}
    assert by_pr[101]["feature_id"] == "f-t-v1.0.0..v2.0.0-0001" and by_pr[104]["feature_id"] == "f-t-v1.0.0..v2.0.0-0002"
    assert by_pr[105]["feature_id"] == "other" and by_pr[106]["feature_id"] == materialize.OTHER
    assert by_pr[201]["feature_id"] is None                          # another range is not touched
    ledger = read_json(cfg.assignments_file)
    assert ledger["ranges"][LABEL] == {"from_sha": "1" * 40, "to_sha": "2" * 40, "total": 6, "assigned": 4,
                                       "other": 2, "features": 2, "frozen": True}
    assert sum(1 for v in ledger["assignments"].values() if v == "other") == 2
    assert ghost["sha"] not in ledger["assignments"] and "v0.9.0..v1.0.0" not in ledger["ranges"]   # the ghost range left
    ranges = read_json(cfg.ranges_file)["ranges"]            # what the dashboard lists
    assert [(r["label"], r["features"], r["format"], r["frozen"]) for r in ranges] == [("v1.0.0..v2.0.0", 2, 2, True)]
    assert ranges[0]["from_date"] == "2026-09-01" and ranges[0]["to_date"] == "2026-09-04"


def test_analysis_text_is_carried_only_for_the_same_feature(tmp_path, monkeypatch):
    cfg = _setup(tmp_path, monkeypatch)
    materialize.materialize(cfg, LABEL, REVIEW)
    rdir = cfg.features_dir / "ranges" / LABEL
    answer = {"what": "做成了一件事", "steps": ["第一步 #101"], "category": "new", "verdict": "需要适配", "verdict_reason": "因为"}
    first = read_json(rdir / "f-t-v1.0.0..v2.0.0-0001.json")
    first.update(answer)
    first["provenance"].update({"analyzed_at": "t0", "analysis_model": "m", "analysis_version": materialize.ANALYSIS_VERSION,
                                "context": "map old / baseline 3.5.0 / patches abc"})
    write_json(rdir / "f-t-v1.0.0..v2.0.0-0001.json", first)
    second = read_json(rdir / "f-t-v1.0.0..v2.0.0-0002.json")
    second.update(answer)
    second["provenance"].update({"analyzed_at": "t0", "analysis_model": "m", "analysis_version": materialize.ANALYSIS_VERSION,
                                 "context": ascend_context.context_version()})
    write_json(rdir / "f-t-v1.0.0..v2.0.0-0002.json", second)

    out = materialize.materialize(cfg, LABEL, REVIEW)                # same members: 乙's text is kept, 甲's was made for another context
    assert out["carried"] == 1
    a = read_json(rdir / "f-t-v1.0.0..v2.0.0-0001.json")
    assert a["what"] is None and "analyzed_at" not in a["provenance"]
    b = read_json(rdir / "f-t-v1.0.0..v2.0.0-0002.json")
    assert b["what"] == "做成了一件事" and b["provenance"]["analyzed_at"] == "t0" and b["provenance"]["analysis_model"] == "m"
    assert read_json(rdir / "index.json")["features"][1]["what"] == "做成了一件事"

    first["provenance"]["context"] = ascend_context.context_version()          # analysed again against the current context
    write_json(rdir / "f-t-v1.0.0..v2.0.0-0001.json", first)
    assert materialize.materialize(cfg, LABEL, REVIEW)["carried"] == 2
    moved = json.loads(json.dumps(REVIEW))                           # 103 leaves 甲: what was written for its members no longer fits
    moved["final"]["2"] = {"feature": None, "status": "复核移出"}
    write_json(rdir / "f-t-v1.0.0..v2.0.0-0001.json", first)
    out = materialize.materialize(cfg, LABEL, moved)
    assert out["carried"] == 1 and out["other_commits"] == 3
    assert read_json(rdir / "f-t-v1.0.0..v2.0.0-0001.json")["what"] is None
    assert read_json(rdir / "f-t-v1.0.0..v2.0.0-0002.json")["what"] == "做成了一件事"
    # an answer made by an older prompt is not reused either
    second["provenance"]["analysis_version"] = 0
    write_json(rdir / "f-t-v1.0.0..v2.0.0-0002.json", second)
    assert materialize.materialize(cfg, LABEL, moved)["carried"] == 0
    assert read_json(rdir / "f-t-v1.0.0..v2.0.0-0002.json")["what"] is None


def test_materialize_refuses_inconsistent_input(tmp_path, monkeypatch):
    cfg = _setup(tmp_path, monkeypatch)
    review_path = cfg.features_dir / "review.json"
    write_json(review_path, json.loads(json.dumps(REVIEW)))         # unit keys are strings once read back from disk
    assert materialize.load_reviewed(review_path)["final"][2]["feature"] == 1
    (cfg.features_dir / "partial.json").write_text('{"features": []}', encoding="utf-8")
    try:
        materialize.load_reviewed(cfg.features_dir / "partial.json")
    except SystemExit as exc:
        assert "review result" in str(exc)
    else:
        raise AssertionError("a file without units and final is not a review result")

    other = json.loads(json.dumps(REVIEW))
    other["range"] = "v9.0.0..v10.0.0"
    try:
        materialize.materialize(cfg, LABEL, other)
    except SystemExit as exc:
        assert "v9.0.0..v10.0.0" in str(exc)
    else:
        raise AssertionError("a review of another range must be refused")
    unknown = json.loads(json.dumps(REVIEW))
    unknown["units"][3] = [999]                                     # a feature names a PR that is not a record of the range
    unknown["final"]["4"] = {"feature": 2, "status": "复核补入"}
    dup = json.loads(json.dumps(REVIEW))
    dup["units"] = [[101, 102], [103, 104], [104], [105]]            # 104 in a unit of 甲 and in a unit of 乙
    for review, needle in ((unknown, "#999"), (dup, "two features")):
        try:
            materialize.materialize(cfg, LABEL, review)
        except SystemExit as exc:
            assert needle in str(exc)
        else:
            raise AssertionError(f"expected {needle!r} to be refused")


def test_open_range_is_not_frozen(tmp_path, monkeypatch):
    import subprocess
    cfg = _setup(tmp_path, monkeypatch)
    for args in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "x", "--author=t <t@x>"],
                 ["update-ref", "refs/remotes/upstream/main", "HEAD"]):
        subprocess.run(["git", "-C", str(cfg.clone), *args], check=True, capture_output=True)
    review = json.loads(json.dumps(REVIEW))
    review["range"] = OTHER_RANGE
    review["features"], review["units"], review["final"] = review["features"][:2], [[201]], {"1": {"feature": 1, "status": "3/3"}}
    out = materialize.materialize(cfg, OTHER_RANGE, review)
    assert out["frozen"] is False
    index = read_json(cfg.features_dir / "ranges" / OTHER_RANGE / "index.json")
    assert index["frozen"] is False and len(index["to_sha"]) == 40
    assert read_json(cfg.features_dir / "ranges" / OTHER_RANGE / "f-t-v2.0.0..HEAD-0001.json")["range"]["to"] == "HEAD"
    assert [r["format"] for r in read_json(cfg.ranges_file)["ranges"]] == [2]
    # an index of the retired pipeline is still listed, as old data
    write_json(cfg.features_dir / "ranges" / "v0.0.0..v0.1.0" / "index.json",
               {"range": "v0.0.0..v0.1.0", "frozen": True, "features": [{"name": "旧", "first_seen": "2026-01-01", "last_seen": "2026-01-02"}],
                "other_bucket": {"count": 1, "by_area": {}}})
    old = {r["label"]: r for r in materialize.rebuild_ranges(cfg)["ranges"]}["v0.0.0..v0.1.0"]
    assert (old["format"], old["features"], old["from_date"], old["to_date"]) == (1, 1, "2026-01-01", "2026-01-02")


def test_a_commit_can_belong_to_two_ranges(tmp_path, monkeypatch):
    """2026-12-09: ``v3.6.0..v3.8.0`` shares its commits with the two single-version ranges.  A
    materialised range names its members in ``index.json``; the record's ``first_seen_range``
    stays with the range that ingested it, and so does its ``feature_id``."""
    cfg = _setup(tmp_path, monkeypatch)
    merged = "v1.0.0..v3.0.0"                                     # a longer range over commits another range ingested
    # commits 101..106 say they were ingested by the single range LABEL (v1.0.0..v2.0.0)
    materialize.materialize(cfg, LABEL, REVIEW)
    review = json.loads(json.dumps(REVIEW))                      # the merged range cuts them up differently
    review["range"] = merged
    review["units"] = [[101, 102], [103], [104], [105, 106]]     # 106 joins the unassigned unit
    review["final"] = {"1": {"feature": 1, "status": "3/3"}, "2": {"feature": 2, "status": "2/3"},
                       "3": {"feature": 1, "status": "复核补入"}, "4": {"feature": None, "status": "不归属"}}
    # a range with no index has no members: it refuses rather than guessing
    with pytest.raises(SystemExit, match="no commit records"):
        materialize.materialize(cfg, merged, review)
    # seed its membership, the way an ingest of the merged range leaves it
    rdir = cfg.features_dir / "ranges" / merged
    rdir.mkdir(parents=True, exist_ok=True)
    write_json(rdir / "index.json", {"range": merged, "commit_shas": sorted(r["sha"] for r in _records(cfg).values() if r["pr"] <= 106)})
    out = materialize.materialize(cfg, merged, review)
    assert out["features"] == 2 and out["total_commits"] == 6
    assert len(read_json(rdir / "index.json")["commit_shas"]) == 6
    assert [c["pr"] for c in read_json(rdir / "f-t-v1.0.0..v3.0.0-0001.json")["commits"]] == [101, 102, 104]
    recs = _records(cfg)
    sha104 = next(r["sha"] for r in recs.values() if r["pr"] == 104)
    assert recs[sha104]["first_seen_range"] == LABEL                 # nobody rewrote where the commits came from
    assert recs[sha104]["feature_id"] == "f-t-v1.0.0..v2.0.0-0002"   # nor the ingesting range's answer
    ledger = read_json(cfg.assignments_file)
    assert ledger["assignments"][sha104] == "f-t-v1.0.0..v2.0.0-0002" and "v1.0.0..v3.0.0" in ledger["ranges"]
    # the stages read membership off the range, not off the record
    from src.features import catalog
    # every card holder of the merged range, assigned or not
    assert [r["pr"] for r in catalog.range_cards(cfg, merged)] == [101, 102, 103, 104, 105]
    assert len(materialize.range_records(cfg, merged)) == 6
    assert [r["pr"] for r in catalog.range_cards(cfg, LABEL)] == [101, 102, 103, 104, 105]   # the single range is unchanged
    # the ledger was written on the very first materialise too (an empty dict is falsy)
    assert set(ledger["ranges"]) >= {LABEL, merged}
