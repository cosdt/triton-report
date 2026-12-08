"""File-path rules and the phase-1 ``breaking`` flag of a commit record.

The feature pipeline (docs/design/02c) needs two things from every commit, and the file
paths settle both wherever they are unambiguous (``path_kind``):

``changes_product_code``  does the commit modify the shipped product code (compiler,
                          runtime, Python API, tools -- refactors included)?  false: CI,
                          build, dependency pins, tests, docs, tutorials, examples.  A
                          commit without product code gets no card and cannot be part of a
                          feature.  The model decides only for the few paths that do not
                          settle it (``cmake/`` files, top-level scripts, a lone version
                          file).
``breaking``              may downstream code have to adapt?  It is the pipeline's safety
                          net: a breaking PR that ends up in no feature is judged for Ascend
                          on its own (``insight.judge_unassigned``), and a breaking member is
                          marked when its feature is analysed.

Nothing else is asked.  The earlier ``intent`` sentence is replaced by the PR card; the
commit ``type``, the touched modules / interfaces and the per-commit ``ascend_relevance``
had no reader in the pipeline and were dropped on 2026-12-08.  Records annotated before
that (version 4, or the single ``category`` before 2026-12-05) are still read by
``labels``.
"""
from __future__ import annotations

from .config import MODEL_PHASE1, ProjectConfig
from .llm import LLMError, chat_json
from .store import now_iso, read_commit_records, write_json

PHASE1_VERSION = 5     # 5: only whether a commit is breaking (and, where the paths do not settle it, changes product code)

# --- file paths -----------------------------------------------------------------------------------
# Directory names (at any depth, case-insensitive) that never hold shipped code.
_NON_CODE_DIRS = {"test", "tests", "unittest", "unittests", "tutorial", "tutorials", "example",
                  "examples", "docs", "doc", "benchmark", "benchmarks", "bench"}
_NON_CODE_SUFFIXES = (".md", ".rst", ".txt", ".png", ".jpg", ".svg", ".yaml", ".yml", ".po", ".css",
                      ".bc")          # .bc: vendored libdevice bitcode (a dependency, not source)
_BUILD_FILES = {"CMakeLists.txt", "pyproject.toml", "Makefile", "pytest.ini", ".gitignore",
                "python/build_helpers.py"}
_TEST_HELPERS = ("python/triton/_internal_testing.py", "python/triton/_test_runner.py",
                 "python/triton/_compile_warmup")        # + _compile_warmup_pool / _state: pytest warm-up
_VERSION_FILE = "python/triton/__init__.py"       # holds the version line ...
_VERSION_META = {"setup.py", "pyproject.toml", "docs/conf.py"}   # ... which the packaging files repeat
_SOURCE_SUFFIXES = (".py", ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".cu", ".cuh", ".td",
                    ".mlir", ".ll", ".def", ".inc")
# Where Triton's own source lives (triton and triton-ascend alike).
_PRODUCT_TOP = ("lib", "include", "bin", "tools")
_PRODUCT_PREFIXES = ("python/src/", "python/triton/", "python/triton_kernels/triton_kernels/", "proton/")

def path_kind(path: str) -> str:
    """``"product"``: a file that is Triton's own source.  ``"noise"``: a file that can only
    belong to a test / docs / CI / build change.  ``"other"``: the path alone does not
    settle it (``cmake/`` files, top-level scripts, ``python/triton/__init__.py``)."""
    parts = path.split("/")
    dirs = {p.lower() for p in parts[:-1]}
    if (path.startswith((".github/", "docker/")) or path in _BUILD_FILES or path.startswith(_TEST_HELPERS)
            or (dirs & _NON_CODE_DIRS) or (path.startswith("third_party/") and "build" in dirs)):
        return "noise"
    if path.endswith(".patch"):        # triton-ascend applies these to the upstream source
        return "product" if parts[0] == "third_party" and "patch" in dirs else "noise"
    if (path.startswith("cmake/") and path.endswith(".json")):      # LLVM / ptxas version pins
        return "noise"
    if path.endswith(_NON_CODE_SUFFIXES) or (parts[-1].startswith("setup") and parts[-1].endswith(".py")):
        return "noise"
    if (path.endswith(_SOURCE_SUFFIXES) and path != _VERSION_FILE
            and (parts[0] in _PRODUCT_TOP or path.startswith(_PRODUCT_PREFIXES)
                 or (parts[0] == "third_party" and len(parts) > 2))):
        return "product"
    return "other"


def product_code_by_paths(rec: dict) -> bool | None:
    """Does the commit change product code, judged by its file paths alone?
    ``True`` when it edits a source file, ``False`` when every file is test / docs / CI /
    build, ``None`` when the model has to decide."""
    paths = [f["path"] for f in rec.get("files", [])]
    kinds = {path_kind(p) for p in paths}
    if "product" not in kinds and _VERSION_FILE in paths and set(paths) & _VERSION_META:
        return False                 # a release version bump
    if "product" in kinds:
        return True
    if kinds and kinds <= {"noise"}:
        return False
    return None

BATCH = 40
MAX_TOKENS = 4000
_COMPACT = "注意：你上一次的回答因为超过长度上限被截断了。请重新输出完整的 JSON，只保留 commits 列表。只输出 JSON。"


def labels(rec: dict) -> dict:
    """What the pipeline reads from the ``phase1`` block, in its normalised form:
    ``{"code": bool, "breaking": bool}``.

    The file paths have the last word on ``code`` (``product_code_by_paths``), so a
    record stays right even if it was annotated under older rules.  A record without any
    annotation counts as a product-code change: nothing is treated as noise merely
    because it was never analysed."""
    p1 = rec.get("phase1") or {}
    by_paths = product_code_by_paths(rec)
    if by_paths is False:
        return {"code": False, "breaking": False}
    if "changes_product_code" in p1:                 # version 4 or 5
        code = by_paths is True or p1.get("changes_product_code") is True
        return {"code": code, "breaking": code and p1.get("breaking") is True}
    cat = p1.get("category")                         # the single category before 2026-12-05
    code = by_paths is True or cat != "infra_docs_tests"
    return {"code": code, "breaking": code and cat == "breaking_change"}


def settle_product_code(phase1: dict, rec: dict) -> dict:
    """Let the file paths settle ``changes_product_code`` of an annotation block; the model's
    answer is kept only where the paths do not decide (``product_code_by_paths``)."""
    by_paths = product_code_by_paths(rec)
    if by_paths is not None and by_paths != phase1.get("changes_product_code"):
        phase1 = {**phase1, "changes_product_code": by_paths}
        if not by_paths:
            phase1["breaking"] = False
        else:
            # the model called it noise although it edits source: breaking was never judged
            phase1["breaking"], phase1["breaking_unjudged"] = False, True
    return phase1


def triage(cfg: ProjectConfig, rec: dict) -> dict:
    """Path-based pre-classification.  Returns flags; never calls the LLM.  A commit whose
    files are all test / docs / CI / build material is not sent to the model at all."""
    skip = product_code_by_paths(rec) is False
    return {
        "skip": skip,
        "skip_reason": "non_code_paths" if skip else None,
    }


def _card(rec: dict) -> str:
    files = rec.get("files", [])
    shown = [f["path"] for f in files[:15]]
    more = f" (+{len(files) - 15} more)" if len(files) > 15 else ""
    ds = rec.get("diff_stat", {})
    body = (rec.get("pr_meta") or {}).get("body_excerpt") or rec.get("body_excerpt") or ""
    body = " ".join(body.split())[:400]
    by_paths = product_code_by_paths(rec)
    lines = [
        f"### {rec['sha'][:12]}",
        f"title: {rec['title']}",
        f"date: {rec.get('date')}  size: +{ds.get('additions', 0)}/-{ds.get('deletions', 0)} in {ds.get('files', 0)} files",
        # the paths settle it for all but a handful of commits: say so instead of hoping the
        # model agrees (it answered "no product code" for ~4% of source edits otherwise)
        "product code: yes (the file paths settle it: the commit edits Triton's own source)"
        if by_paths is True else
        "product code: no (the file paths settle it: tests / docs / CI / build only)"
        if by_paths is False else
        "product code: unknown (the file paths do not settle it)",
    ]
    if body:
        lines.append(f"pr_body: {body}")
    lines.append("files: " + (", ".join(shown) + more if shown else "(none)"))
    return "\n".join(lines)


_SYSTEM = "You annotate upstream commits of the Triton compiler. Be factual and concise. Answer with JSON only."


# The two rules the model has to apply (first pass, and the re-ask of commits it called "no
# product code" although they edit source), kept in one place so they cannot drift apart.
_CODE_RULE = (
    "changes_product_code: each card states whether its file paths settle the question. For "
    "'product code: yes' answer true and judge breaking. For 'product code: no' answer false, "
    "breaking false. Only for 'product code: unknown' decide yourself: true if it changes "
    "Triton's own product code -- the compiler, IR and passes, runtime, driver, Python API, "
    "command-line tools, profilers -- whatever the intent (a new capability, a fix, a clean-up "
    "or a pure refactor all count as true); false if it only touches CI workflows, build or "
    "packaging scripts, dependency pins (including LLVM / ptxas version bumps), tests, test "
    "helpers, docs, tutorials, examples or release chores."
)
_BREAKING_RULE = (
    "breaking: true only when changes_product_code is true and downstream code may have to "
    "adapt: an API, IR op or attribute or its semantics changes, a default changes, a "
    "supported-environment requirement changes, something existing is removed or renamed, or "
    "programs that used to be accepted are newly rejected or change meaning. An API that only "
    "adds capability, a fix of clearly wrong behaviour and internal changes are not breaking."
)


def _user_prompt(cards: list[str]) -> str:
    schema = ('{"commits": [{"sha": "<12-char sha>", "changes_product_code": true, "breaking": false}]}')
    rules = [
        "One entry per commit, same sha, nothing skipped.",
        _CODE_RULE,
        _BREAKING_RULE,
    ]
    return ("Annotate the commits below.\n\nRules:\n- " + "\n- ".join(rules)
            + "\n\nOutput JSON schema:\n" + schema + "\n\nCommits:\n\n" + "\n\n".join(cards))


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    return value is True


def parse_annotation(item: dict) -> dict:
    """One model answer -> the ``phase1`` block (a missing ``changes_product_code`` counts as
    a product-code change: nothing is treated as noise by omission)."""
    code = True if item.get("changes_product_code") is None else _as_bool(item.get("changes_product_code"))
    return {
        "changes_product_code": code,
        "breaking": code and _as_bool(item.get("breaking")),
        "skip_reason": None,
        "version": PHASE1_VERSION,
    }


def _annotate(recs: list[dict]) -> dict[str, dict]:
    """One call for ``recs``: ``{sha: annotation}`` for the commits the answer covers."""
    data, _ = chat_json([{"role": "system", "content": _SYSTEM},
                         {"role": "user", "content": _user_prompt([_card(r) for r in recs])}],
                        model=MODEL_PHASE1, max_tokens=MAX_TOKENS, compact=_COMPACT)
    out: dict[str, dict] = {}
    for item in (data or {}).get("commits", []):  # type: ignore[union-attr]
        if not isinstance(item, dict):
            continue
        sha12 = str(item.get("sha", ""))[:12]
        rec = next((r for r in recs if r["sha"].startswith(sha12)), None)
        if rec is not None:
            out[rec["sha"]] = settle_product_code(parse_annotation(item), rec)
    return out


def analyze_batch(cfg: ProjectConfig, recs: list[dict]) -> dict[str, dict]:
    out = _annotate(recs)
    missing = [r for r in recs if r["sha"] not in out]
    if missing and len(missing) < len(recs):       # the answer dropped some commits: ask for those once more
        out.update(_annotate(missing))
    unanswered = [r for r in recs if (out.get(r["sha"]) or {}).get("breaking_unjudged")]
    if unanswered:
        _reask_breaking(cfg, unanswered, out)
    return out


def _reask_breaking(cfg: ProjectConfig, recs: list[dict], out: dict[str, dict]) -> None:
    """The model called a source-editing commit "no product code" (under 1% of commits, mostly
    CI / docs flavoured titles) and so never judged whether it is breaking.  The file paths
    settle that question, so ask only for ``breaking`` -- one small call instead of a
    default."""
    cards = []
    for r in recs:
        files = [f["path"] for f in r.get("files", [])][:15]
        cards.append(f"### {r['sha'][:12]}\ntitle: {r['title']}\nfiles: {', '.join(files)}")
    prompt = ("The commits below edit Triton's own source code (changes_product_code is true for all "
              "of them, whatever their title suggests). For each commit say whether it is breaking.\n\n"
              "Rules:\n- One entry per commit, same sha, nothing skipped.\n- " + _BREAKING_RULE
              + '\n\nOutput JSON schema:\n{"commits": [{"sha": "<12-char sha>", "breaking": false}]}\n\nCommits:\n\n'
              + "\n\n".join(cards))
    try:
        data, _ = chat_json([{"role": "system", "content": _SYSTEM}, {"role": "user", "content": prompt}],
                            model=MODEL_PHASE1, max_tokens=2000, compact=_COMPACT)
    except LLMError as exc:
        print(f"  breaking re-ask failed ({str(exc)[:100]}); keeping not breaking", flush=True)
        return
    for item in (data or {}).get("commits", []):  # type: ignore[union-attr]
        if not isinstance(item, dict):
            continue
        sha12 = str(item.get("sha", ""))[:12]
        rec = next((r for r in recs if r["sha"].startswith(sha12)), None)
        if rec is not None:
            out[rec["sha"]].update({"breaking": _as_bool(item.get("breaking"))})
            out[rec["sha"]].pop("breaking_unjudged", None)


def run_phase1(cfg: ProjectConfig, force: bool = False, limit: int | None = None) -> dict:
    """Fill ``phase1`` for every commit record that lacks it, was annotated by an older
    schema (``version``), is out of step with the current triage rule (skipped before but
    not now, or the other way round), whose previous batch failed (``phase1_error``), or
    whose breaking flag was never judged."""
    records = read_commit_records(cfg.commits_dir)

    def needs(r: dict) -> bool:
        p1 = r.get("phase1") or {}
        if force or not p1 or r.get("phase1_error"):
            return True
        if p1.get("version") != PHASE1_VERSION or p1.get("breaking_unjudged"):
            return True
        return bool(p1.get("skip_reason")) != triage(cfg, r)["skip"]

    todo = [r for r in records.values() if needs(r)]
    stats_retried = sum(1 for r in todo if r.get("phase1"))
    todo.sort(key=lambda r: (r.get("committed_at", ""), r["sha"]))
    stats = {"total": len(records), "todo": len(todo), "retried": stats_retried, "triaged_skip": 0,
             "analyzed": 0, "failed": 0, "batches": 0}
    pending: list[dict] = []
    for rec in todo:
        t = triage(cfg, rec)
        if t["skip"]:
            rec["phase1"] = {"changes_product_code": False, "breaking": False,
                             "skip_reason": t["skip_reason"], "version": PHASE1_VERSION}
            write_json(cfg.commits_dir / f"{rec['sha']}.json", rec)
            stats["triaged_skip"] += 1
            continue
        pending.append(rec)
    if limit:
        pending = pending[:limit]
    for i in range(0, len(pending), BATCH):
        batch = pending[i:i + BATCH]
        try:
            results = analyze_batch(cfg, batch)
        except LLMError as exc:
            print(f"  batch {i // BATCH + 1} failed: {exc}", flush=True)
            for rec in batch:
                rec["phase1_error"] = str(exc)[:200]
                write_json(cfg.commits_dir / f"{rec['sha']}.json", rec)
            stats["failed"] += len(batch)
            stats["batches"] += 1
            continue
        for rec in batch:
            p = results.get(rec["sha"])
            if p and not p.get("breaking_unjudged"):
                rec["phase1"] = p
                rec.pop("phase1_error", None)
                stats["analyzed"] += 1
            else:
                rec["phase1_error"] = "missing in batch output" if p is None else "breaking was never judged"
                if p is not None:
                    rec["phase1"] = p                  # keep the block, so that the next run asks again
                stats["failed"] += 1
            rec["phase1_at"] = now_iso()
            write_json(cfg.commits_dir / f"{rec['sha']}.json", rec)
        stats["batches"] += 1
        print(f"  phase1 {min(i + BATCH, len(pending))}/{len(pending)}", flush=True)
    return stats
