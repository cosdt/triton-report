"""Unit tests for the PR metadata fetch (GitHub GraphQL) and the card stage (no network, no LLM)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features import cards, config, githubapi, ingest  # noqa: E402
from src.features.gitutil import GitError  # noqa: E402
from src.features.llm import LLMError, LLMResult  # noqa: E402
from src.features.store import read_commit_records, write_json  # noqa: E402


# --------------------------------------------------------------------------- GitHub PR metadata

def _node(number, body, closing=(), repo="o/t"):
    return {"number": number, "title": f"t{number}", "body": body, "baseRefName": "main",
            "mergeCommit": {"oid": "a" * 40},
            "labels": {"nodes": [{"name": "llvm"}]},
            "closingIssuesReferences": {"nodes": [{"number": n, "repository": {"nameWithOwner": r}}
                                                   for n, r in closing]}}


def test_pr_meta_batch_parses_links_and_batches_queries(monkeypatch):
    seen = []

    def fake_gql(query):
        seen.append(query)
        repo = {"p1": _node(1, "Fixes https://github.com/o/t/issues/9 and #7. Part of #3", closing=[(9, "o/t")]),
                "p2": _node(2, "no links here"),
                "p3": _node(3, "workaround for the LLVM bug", closing=[(206825, "llvm/llvm-project"), (5, "O/T")])}
        return {"data": {"repository": repo}}
    monkeypatch.setattr(githubapi, "gql", fake_gql)
    monkeypatch.setattr(githubapi, "PR_BATCH", 2)
    monkeypatch.setattr(githubapi.time, "sleep", lambda s: None)
    out = githubapi.get_pr_meta_batch("o/t", [1, 2, 3, 4])
    assert len(seen) == 2 and "p1: pullRequest(number: 1)" in seen[0] and "p3" in seen[1]
    assert out[1]["closing_issues"] == [9] and out[1]["closing_external"] == []
    assert out[1]["linked_issues"] == [3, 7]             # the #N the description mentions (the URL form is not a mention)
    assert out[1]["body"] == "Fixes https://github.com/o/t/issues/9 and #7. Part of #3"
    assert out[1]["link_source"] == "github" and out[1]["base"] == "main" and out[1]["labels"] == ["llvm"]
    assert out[3]["closing_issues"] == [5] and out[3]["closing_external"] == ["llvm/llvm-project#206825"]
    assert out[4]["is_pr"] is False and out[4]["link_source"] == "github"    # not a pull request
    # the structural graph reads the mentions, as before


def test_fill_and_refresh_pr_meta_touch_only_stale_records(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    cfg = config.ProjectConfig(name="t", repo="o/t", clone=tmp_path, remote="upstream",
                               main_branch="main", has_ascend_analysis=True)
    stale = {"sha": "a" * 40, "pr": 1, "title": "x", "phase1": {"intent": "keep me"},
             "pr_meta": {"is_pr": True, "labels": [], "body_excerpt": "old", "linked_issues": [5]}}
    fresh = {"sha": "b" * 40, "pr": 2, "title": "y", "pr_meta": {"link_source": "github", "body": "ok"}}
    nopr = {"sha": "c" * 40, "pr": None, "title": "z", "pr_meta_error": "old"}
    for r in (stale, fresh, nopr):
        write_json(cfg.commits_dir / f"{r['sha']}.json", r)
    asked = []

    def fake_batch(repo, numbers):
        asked.append(list(numbers))
        return {1: githubapi.parse_pr(_node(1, "new body"), "o/t")}
    monkeypatch.setattr(githubapi, "get_pr_meta_batch", fake_batch)
    stats = ingest.refresh_pr_meta(cfg)
    assert stats == {"records": 3, "refreshed": 1, "fetched": 1, "not_pr": 0, "failed": 0}
    assert asked == [[1]]                                   # the GitHub-fed record and the one without PR are left alone
    recs = read_commit_records(cfg.commits_dir)
    assert recs["a" * 40]["pr_meta"]["body"] == "new body" and recs["a" * 40]["phase1"] == {"intent": "keep me"}
    assert recs["b" * 40]["pr_meta"]["body"] == "ok" and recs["c" * 40]["pr_meta_error"] == "old"
    assert ingest.refresh_pr_meta(cfg)["refreshed"] == 0    # nothing stale any more

    def failing(repo, numbers):
        raise githubapi.GitHubError("quota")
    monkeypatch.setattr(githubapi, "get_pr_meta_batch", failing)
    stats = ingest.fill_pr_meta(cfg, [recs["b" * 40]])
    assert stats["failed"] == 1
    assert read_commit_records(cfg.commits_dir)["b" * 40]["pr_meta_error"] == "quota"


# --------------------------------------------------------------------------- card stage

_SAMPLE_DIFF = """commit 000
diff --git a/lib/Dialect/Triton/IR/Ops.cpp b/lib/Dialect/Triton/IR/Ops.cpp
index 1..2 100644
--- a/lib/Dialect/Triton/IR/Ops.cpp
+++ b/lib/Dialect/Triton/IR/Ops.cpp
@@ -3,0 +4,2 @@ void foo() {
+  }
+  // a comment
+  x = 1;
+LogicalResult FooOp::verify() { return success(); }
@@ -9,0 +12,1 @@ void bar() {
-  old();
diff --git a/python/triton/language/core.py b/python/triton/language/core.py
--- a/python/triton/language/core.py
+++ b/python/triton/language/core.py
@@ -1,0 +2,3 @@
+@builtin
+def atomic_load(pointer, mask=None):
+    "doc"
diff --git a/python/test/unit/language/test_core.py b/python/test/unit/language/test_core.py
+++ b/python/test/unit/language/test_core.py
@@ -1,0 +2,1 @@
+def test_x():
"""


def test_diff_excerpt_keeps_declarations_first_and_skips_noise(monkeypatch):
    calls = []

    def fake_git(clone, *args, check=True):
        calls.append(args)
        return _SAMPLE_DIFF
    monkeypatch.setattr(cards.gitutil, "run_git", fake_git)
    files = ["lib/Dialect/Triton/IR/Ops.cpp", "python/triton/language/core.py", "python/test/unit/language/test_core.py"]
    out = cards.diff_excerpt(Path("."), "a" * 40, files)
    assert calls[0][:5] == ("show", "--format=", "--unified=0", "--no-color", "a" * 40)
    assert "python/test/unit/language/test_core.py" not in out and "test_x" not in out   # tests are not product files
    lines = out.splitlines()
    assert lines[0] == "## lib/Dialect/Triton/IR/Ops.cpp"
    assert lines[1] == "  + LogicalResult FooOp::verify() { return success(); }"          # the declaration first
    assert "+ x = 1;" in out and "- old();" in out and "+   }" not in out and "comment" not in out
    assert "## python/triton/language/core.py" in out and "+ def atomic_load(pointer, mask=None):" in out
    assert cards.diff_excerpt(Path("."), "a" * 40, ["python/test/unit/language/test_core.py"]) == ""
    monkeypatch.setattr(cards.gitutil, "run_git", lambda *a, **k: (_ for _ in ()).throw(GitError("no repo")))
    assert cards.diff_excerpt(Path("."), "a" * 40, files) == ""


def test_diff_excerpt_respects_the_line_budget(monkeypatch):
    body = "\n".join(f"+ x{i} = {i};" for i in range(80))
    diff = "diff --git a/lib/a.cpp b/lib/a.cpp\n+++ b/lib/a.cpp\n" + body
    monkeypatch.setattr(cards.gitutil, "run_git", lambda *a, **k: diff)
    out = cards.diff_excerpt(Path("."), "a" * 40, ["lib/a.cpp"], max_lines=20, per_file=12)
    assert out.count("\n") == 12                                   # header + 12 lines: the per-file cap binds first
    out = cards.diff_excerpt(Path("."), "a" * 40, ["lib/a.cpp"], max_lines=20, per_file=50)
    assert out.count("\n") == 20                                   # header + 20 lines: the budget binds


def test_card_input_shows_title_description_files_and_diff(monkeypatch):
    monkeypatch.setattr(cards, "diff_excerpt", lambda clone, sha, paths: "## lib/a.cpp\n  + def foo():")
    body = "line one\nline two " * 200
    rec = {"sha": "a" * 40, "pr": 7, "title": "T", "date": "2026-09-01",
           "diff_stat": {"additions": 3, "deletions": 1, "files": 2},
           "files": [{"path": "python/test/unit/x.py"}, {"path": "lib/a.cpp"}],
           "pr_meta": {"body": body, "labels": []}}
    out = cards.card_input(rec, Path("."))
    assert out.startswith("### PR #7 (aaaaaaaaaaaa)\ntitle: T\n")
    assert "size: +3/-1 in 2 files" in out
    assert "files: lib/a.cpp, python/test/unit/x.py" in out       # product files first
    assert "description: " + " ".join(body.split()) in out          # newlines collapsed, nothing cut below the cap
    rec["pr_meta"]["body"] = ("word " * 3000)
    line = [x for x in cards.card_input(rec, Path(".")).splitlines() if x.startswith("description: ")][0]
    assert len(line) == len("description: ") + cards.BODY_CHARS    # capped at BODY_CHARS
    assert out.endswith("diff (changed lines in the product files; declarations first, excerpts only):\n## lib/a.cpp\n  + def foo():")


def test_prompt_and_parse_card():
    prompt = cards._prompt(["### PR #1", "### PR #2"], cards.LAYERS)
    for field in ("summary", "changes", "layers"):
        assert f"- {field}：" in prompt
    assert "component" not in prompt and "hardware" not in prompt and "keywords" not in prompt
    assert "other = 其他" in prompt and "passes = 编译 pass" in prompt and "### PR #1" in prompt
    card = cards.parse_card({"pr": 1, "summary": " 新增  tt.approx_divf  。 ",
                             "layers": ["ir", "nonsense", "language", "passes", "runtime"],
                             "changes": ["a", "", "b", "c", "d"]})
    assert card["summary"] == "新增 tt.approx_divf 。"
    assert card["layers"] == ["ir", "language", "passes"]        # unknown values dropped, at most three
    assert card["changes"] == ["a", "b", "c"] and card["version"] == cards.CARD_VERSION
    assert cards.parse_card({"layers": ["nvidia"]}, {"ir": "IR"})["layers"] == []     # not in the project's table
    assert cards.valid_card(card)
    assert not cards.valid_card({"summary": "占位", "changes": ["x"], "layers": ["other"]})       # the model's non-answer
    assert not cards.valid_card({"summary": "占位符。", "changes": ["x"], "layers": ["other"]})
    assert not cards.valid_card({"summary": "修复 flip。", "changes": ["x"], "layers": ["ir"]})       # too short to say anything
    assert not cards.valid_card({"summary": "让 tl.clamp 支持整数类型。", "changes": ["占位"], "layers": ["ir"]})
    assert cards.parse_card({"summary": "s", "changes": ["占位", "x"], "layers": ["ir"]})["changes"] == ["x"]
    assert not cards.valid_card({"summary": "s", "changes": ["x"], "layers": []})
    assert not cards.valid_card({"summary": "s", "changes": [], "layers": ["ir"]})
    assert not cards.valid_card({"summary": "", "changes": ["x"], "layers": ["ir"]})


def _rec(sha, pr, paths, cat="improvement"):
    code = cat != "infra"
    return {"sha": sha, "pr": pr, "title": f"[X] commit {pr}", "desc": f"commit {pr}", "area": "X", "type": None,
            "date": "2026-09-01", "committed_at": "2026-09-01T00:00:00Z",
            "files": [{"path": p, "status": "M", "additions": 1, "deletions": 0} for p in paths],
            "diff_stat": {"files": len(paths), "additions": len(paths), "deletions": 0},
            "pr_meta": {"linked_issues": []},
            "phase1": {"intent": f"intent {pr}", "changes_product_code": code,
                       "type": None if not code else cat, "breaking": False, "version": 4}}


_S = "新增 tt.approx_divf 操作。"        # a summary that says something (the validity rule needs >= 10 characters)


def test_build_cards_maps_answers_by_pr_and_reports_the_missing(monkeypatch):
    monkeypatch.setattr(cards, "diff_excerpt", lambda *a, **k: "")
    sha_only = _rec("c" * 40, None, ["lib/c.cc"])
    recs = [_rec("a" * 40, 11, ["lib/a.cpp"]), _rec("b" * 40, 12, ["lib/b.cpp"]), sha_only]
    answers = {"cards": [{"pr": 11, "summary": _S, "changes": ["x"], "layers": ["ir"]},
                         {"pr": 12, "summary": "", "changes": ["x"], "layers": ["ir"]},        # invalid
                         {"sha": sha_only["sha"][:12], "summary": _S, "changes": ["x"], "layers": ["passes"]}]}
    monkeypatch.setattr(cards, "chat_json", lambda messages, model, **kw: (answers, LLMResult("{}", model)))
    out, missing = cards.build_cards(config.TRITON, recs)
    assert set(out) == {"a" * 40, "c" * 40} and missing == ["b" * 40]
    answers["cards"][0]["pr"] = "11"                             # a quoted PR number still maps to its record
    out, missing = cards.build_cards(config.TRITON, recs)
    assert "a" * 40 in out and "b" * 40 not in out


def test_run_cards_writes_cards_skips_noise_and_retries_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(cards, "diff_excerpt", lambda *a, **k: "")
    cfg = config.ProjectConfig(name="t", repo="o/t", clone=tmp_path, remote="upstream",
                               main_branch="main", has_ascend_analysis=True)
    recs = [_rec(f"{i:08x}" + "0" * 32, 100 + i, paths, cat)
            for i, (paths, cat) in enumerate(((["lib/a.cpp"], "improvement"), (["python/test/unit/t.py"], "infra"),
                                              (["lib/b.cpp"], "improvement"), (["lib/c.cpp"], "improvement")))]
    for r in recs:
        write_json(cfg.commits_dir / f"{r['sha']}.json", r)
    calls = []

    def fake_chat(messages, model, **kw):
        calls.append(len(messages))
        prompt = messages[-1]["content"]
        if len(calls) == 1 and "PR #103" in prompt:
            raise LLMError("HTTP 500")
        prs = [int(p.split(" ")[0]) for p in prompt.split("### PR #")[1:]]
        if len(calls) == 2:                                   # the model drops PR #100 the first time
            prs = [p for p in prs if p != 100]
        return {"cards": [{"pr": p, "summary": _S, "changes": ["x"], "layers": ["ir"]} for p in prs]}, LLMResult("{}", model)
    monkeypatch.setattr(cards, "chat_json", fake_chat)
    stats = cards.run_cards(cfg)
    assert stats["todo"] == 3 and stats["batches"] == 1            # the test-only commit never gets a card
    assert stats["cards"] == 0 and stats["failed"] == 3            # the batch failed: all three are marked and kept
    assert len(calls) == 1
    stored = read_commit_records(cfg.commits_dir)
    assert all(r.get("card_error", "").startswith("HTTP 500") for r in stored.values() if r.get("pr") != 101)
    stats = cards.run_cards(cfg)                                    # the failed ones are asked again
    assert stats["todo"] == 3 and stats["cards"] == 3 and stats["failed"] == 0
    assert len(calls) == 3                                          # the failed call, the batch (2 cards), one re-ask for the dropped PR
    assert cards.run_cards(cfg)["todo"] == 0                        # and nothing is left
    assert all(not r.get("card_error") for r in read_commit_records(cfg.commits_dir).values())
    bad = next(r for r in read_commit_records(cfg.commits_dir).values() if r.get("pr") == 102)
    bad["card"]["summary"] = "占位"                              # a placeholder that slipped into a record ...
    write_json(cfg.commits_dir / f"{bad['sha']}.json", bad)
    stats = cards.run_cards(cfg)                                 # ... is asked again on the next run
    assert stats["todo"] == 1 and stats["cards"] == 1 and stats["failed"] == 0
    assert read_commit_records(cfg.commits_dir)[bad["sha"]]["card"]["summary"] == _S
    carded = [r for r in read_commit_records(cfg.commits_dir).values() if r.get("card")]
    assert len(carded) == 3 and all(r["card"]["version"] == cards.CARD_VERSION for r in carded)
    final = read_commit_records(cfg.commits_dir)
    noise = next(r for r in final.values() if not r.get("card"))            # exactly one record has no card: the tests-only PR
    assert noise["files"][0]["path"] == "python/test/unit/t.py" and "card_error" not in noise
    assert sum(1 for r in final.values() if r.get("card")) == 3
    text = cards.card_text(carded[0])
    assert text.startswith(f"#{carded[0]['pr']} {carded[0]['title']}")
    assert "概要: 新增 tt.approx_divf 操作。" in text and "改动1: x" in text and "层: IR 定义" in text
    assert cards.layer_names({"card": {"layers": ["instrument", "nope"]}}) == "插桩与 sanitizer, nope"
