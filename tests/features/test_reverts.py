"""Unit tests for the revert evidence of a range; no network, no LLM."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features import reverts  # noqa: E402


def _c(pr, title, day="2026-01-10", body=""):
    return {"sha": f"{pr:040d}", "pr": pr, "title": title, "date": day, "pr_meta": {"body_excerpt": body}}


def test_reverts_and_relands_are_read_off_titles_and_bodies():
    records = [
        _c(1, "[Backend] Add the pass (#1)", "2026-01-01"),
        _c(2, 'Revert "[Backend] Add the pass" (#2)', "2026-01-02"),                   # GitHub's form: quotes the title
        _c(3, "[BACKEND] Reland the pass (#3)", "2026-01-03", "Relands #1, reverted by #2"),
        _c(4, "[Backend] Another pass (#4)", "2026-01-04"),
        _c(5, "[AMD] Reland #4 the other way (#5)", "2026-01-05", "some text"),         # the PR number in the title
        _c(6, "[Backend] Break up vectors (#6)", "2026-01-06"),
        _c(7, "[Backend] Another workaround (#7)", "2026-01-06"),
        _c(8, "[Backend] Keep this one (#8)", "2026-01-06"),
        _c(9, "[BAKCEND] Revert vectorization workarounds (#9)", "2026-01-07", "Revert #6, #7, and nothing else to remove them"),
        _c(10, "[Backend] Mentioning a revert (#10)", "2026-01-08", "This does not revert the pass of #1."),   # prose: not a revert
        _c(11, "[Backend] This reverts a commit (#11)", "2026-01-09", f"This reverts commit {40 * 'a'}"),
        _c(12, "[Backend] By sha (#12)", "2026-01-05"),
        _c(13, 'Revert "[Backend] By sha (#12)" (#13)', "2026-01-10"),   # the quoted title itself ends with the original's number
    ]
    records[11]["sha"] = 40 * "a"
    ev = reverts.events(records)
    assert [(e["pr"], e["kind"], sorted(e["targets"])) for e in ev] == [
        (2, "revert", [1]), (3, "reland", [1]), (5, "reland", [4]), (9, "revert", [6, 7]), (11, "revert", [12]), (13, "revert", [12])]
    states = reverts.member_states([records[0]], ev)
    assert states == [{"pr": 1, "sha": records[0]["sha"], "date": "2026-01-01", "title": records[0]["title"],
                       "reverted_by": [2], "relanded_by": [3], "state": "relanded"}]
    assert reverts.all_reverted(reverts.member_states([records[5], records[6], records[7]], ev)) is False     # #8 stays
    gone = reverts.member_states([records[5], records[6]], ev)
    assert reverts.all_reverted(gone) and [s["state"] for s in gone] == ["reverted", "reverted"]
    # a feature that contains the revert commit itself: the revert is not a change, it is what removed one
    pair = reverts.member_states([records[0], records[1]], ev)
    assert [s.get("role", s.get("state")) for s in pair] == ["relanded", "revert"] and not reverts.all_reverted(pair)
    assert reverts.all_reverted([]) is False
    text = reverts.evidence(pair)
    assert "- #1（2026-01-01）[Backend] Add the pass (#1)：被 #2 回退，之后由 #3 重新落地" in text
    assert "- #2（2026-01-02）本身是一次revert" in text
    assert reverts.evidence(reverts.member_states([records[7]], ev)) == "这个特性的成员在区间内没有被回退的记录。"
    assert "由 #5 重新落地（它先前的回退不在本区间内）" in reverts.evidence(reverts.member_states([records[3]], ev))


def test_a_land_that_came_before_the_range_is_not_a_revert_of_it():
    """A reland whose original is not in the range is a change like any other; a revert of a
    change older than the range does not reach back into an earlier feature."""
    records = [_c(20, "[x] Reland something old (#20)", "2026-02-01", "Relands #9"), _c(21, "[x] Fine (#21)", "2026-02-02")]
    ev = reverts.events(records)
    assert [(e["pr"], e["kind"], sorted(e["targets"])) for e in ev] == [(20, "reland", [9])]
    assert reverts.member_states(records, ev)[0]["role"] == "reland"            # it is shown for what it is
    assert reverts.member_states(records, ev)[1]["state"] == "present"
