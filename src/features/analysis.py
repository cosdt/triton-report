"""Phase-1 commit analysis: cheap, batched annotation of every commit.

Produces the ``phase1`` block of a commit record (docs/design/01 §4).  Since
2026-12-05 the labels are orthogonal fields -- one question each -- instead of one
choice out of overlapping categories (``new_feature`` used to compete with
``breaking_change`` and with ``hardware_specific``, and bug fixes had no label at all):

``intent``             one sentence
``changes_product_code`` does the commit modify the shipped product code (compiler,
                       runtime, Python API, tools -- refactors included)?  false: CI,
                       build, dependency pins, tests, docs, tutorials, examples.  Only
                       these commits can anchor a feature.
``type``               for a product-code change: new_feature | bugfix | improvement |
                       perf | refactor
``breaking``           may downstream code have to adapt?
``touched_modules`` / ``touched_interfaces``
``ascend_relevance``   (triton only) none | potentially | likely

Whether a commit is vendor-specific is not asked: the [Area] tag and the file paths
say where the code lives, ``ascend_relevance`` says whether Ascend has to care.

In the feature pipeline (docs/design/02c) the paths decide which PRs get a card, and
``breaking`` is the safety net for the PRs that end up in no feature: those are judged
for Ascend on their own (``insight.judge_flagged``).

``changes_product_code`` is settled by the file paths wherever they are unambiguous
(``path_kind``): a commit touching only test / docs / CI / build files is triaged
without the LLM, a commit that edits a source file is a product-code change whatever
the model says.  The model only decides for the remaining paths (``cmake/`` files,
top-level scripts) -- asked twice, it flipped on 12 of 632 commits, among them the
triton_kernels library and a C++20 upgrade of 55 source files.
"""
from __future__ import annotations

from .config import MODEL_PHASE1, ProjectConfig
from .llm import LLMError, chat_json
from .store import now_iso, read_commit_records, write_json

PHASE1_VERSION = 4     # 4: the card states the path verdict, the model only labels what it edits
TYPES = ["new_feature", "bugfix", "improvement", "perf", "refactor"]   # order = tie-break priority
RELEVANCE = ["none", "potentially", "likely"]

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

BATCH = 20
_COMPACT = "注意：你上一次的回答因为超过长度上限被截断了。请重新输出完整的 JSON，并严格精简：intent 一句话，列表不超过 3 项。只输出 JSON。"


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


def labels(rec: dict) -> dict:
    """Phase-1 labels of a commit record in their normalised form:
    ``{"code": bool, "type": str | None, "breaking": bool}`` -- does the commit change
    product code, how, and is it breaking.

    The file paths have the last word on ``code`` (``product_code_by_paths``), so a
    record stays right even if it was annotated under older rules.  Records annotated
    before the fields were split (one ``category``) are mapped.  A record without any
    annotation counts as a product-code change: nothing is treated as noise merely
    because it was never analysed."""
    p1 = rec.get("phase1") or {}
    by_paths = product_code_by_paths(rec)
    if by_paths is False:
        return {"code": False, "type": None, "breaking": False}
    if p1.get("version") == PHASE1_VERSION:
        code = by_paths is True or p1.get("changes_product_code") is True
        return {"code": code,
                "type": p1.get("type") if code and p1.get("type") in TYPES else None,
                "breaking": code and p1.get("breaking") is True}
    cat = p1.get("category")
    code = by_paths is True or cat != "infra_docs_tests"
    return {"code": code,
            "type": cat if code and cat in TYPES else None,
            "breaking": code and cat == "breaking_change"}


def label_text(rec: dict) -> str:
    """The labels as shown next to a commit in a prompt: ``bugfix, breaking`` /
    ``new_feature`` / ``no product code change``."""
    lab = labels(rec)
    if not lab["code"]:
        return "no product code change"
    parts = [lab["type"]] if lab["type"] else []
    if lab["breaking"]:
        parts.append("breaking")
    return ", ".join(parts) or "product code change"


def settle_product_code(phase1: dict, rec: dict) -> dict:
    """Let the file paths settle ``changes_product_code`` of an annotation block; the model's
    answer is kept only where the paths do not decide (``product_code_by_paths``)."""
    by_paths = product_code_by_paths(rec)
    if by_paths is not None and by_paths != phase1.get("changes_product_code"):
        phase1 = {**phase1, "changes_product_code": by_paths}
        if not by_paths:
            phase1["type"], phase1["breaking"] = None, False
        elif phase1.get("type") is None:
            # the model called it noise although it edits source: no type was ever judged
            phase1["type"], phase1["type_fallback"] = "improvement", True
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
    tags = ",".join((rec.get("pr_meta") or {}).get("labels") or [])[:80]
    by_paths = product_code_by_paths(rec)
    lines = [
        f"### {rec['sha'][:12]}",
        f"title: {rec['title']}",
        f"date: {rec.get('date')}  area: {rec.get('area')}  type: {rec.get('type') or '-'}  "
        f"size: +{ds.get('additions', 0)}/-{ds.get('deletions', 0)} in {ds.get('files', 0)} files",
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
    if tags:
        lines.append(f"labels: {tags}")
    lines.append("files: " + (", ".join(shown) + more if shown else "(none)"))
    return "\n".join(lines)


_SYSTEM = (
    "You annotate upstream commits of the Triton compiler so they can later be grouped into "
    "features. Be factual and concise. Answer with JSON only."
)


# The two rules the model has to apply twice (first pass, and the re-ask of commits it called
# "no product code" although they edit source), kept in one place so they cannot drift apart.
_TYPE_RULE = (
    "type: required when changes_product_code is true; exactly one value, the first rule that "
    "applies: "
    "(1) bugfix -- corrects behaviour that was wrong: a wrong result, miscompile, crash, hang, "
    "memory error, or a case that should have worked but was rejected or mishandled (still a "
    "bugfix if it also adds a small helper or makes code faster); "
    "(2) new_feature -- adds a capability, API, IR op, pass, option or hardware target that "
    "did not exist before; "
    "(3) perf -- makes existing code run faster or use less memory with the same results and "
    "no new capability (including fixing a performance regression); "
    "(4) refactor -- restructures, renames, moves or removes code with no intended change in "
    "behaviour or capability (NFC, clean-up, dead-code removal); "
    "(5) improvement -- the code worked as intended but is made more general, more robust or "
    "more convenient: it handles more cases, relaxes an intentional limitation, improves "
    "diagnostics, adds configuration options."
)
_BREAKING_RULE = (
    "breaking: true only when changes_product_code is true and downstream code may have to "
    "adapt: an API, IR op or attribute or its semantics changes, a default changes, a "
    "supported-environment requirement changes, something existing is removed or renamed, or "
    "programs that used to be accepted are newly rejected or change meaning. An API that only "
    "adds capability, a fix of clearly wrong behaviour and internal changes are not breaking."
)


def _user_prompt(cards: list[str], want_ascend: bool) -> str:
    schema = (
        '{"commits": [{"sha": "<12-char sha>", "intent": "<one sentence, English: what this '
        'changes for users/developers of Triton>", "changes_product_code": true, "type": "<'
        + " | ".join(TYPES) + ' | null>", "breaking": false, '
        '"touched_modules": ["<top-level module or dir>"], '
        '"touched_interfaces": ["<IR op / Python API / C++ class or function that other code '
        'depends on; empty list if none"]'
        + (', "ascend_relevance": "<one of ' + " | ".join(RELEVANCE) + '>"' if want_ascend else "")
        + "}]}")
    rules = [
        "One entry per commit, same sha, nothing skipped.",
        "intent: what it does, not restating the title verbatim.",
        "changes_product_code: each card states whether its file paths settle the question. For "
        "'product code: yes' answer true whatever the intent (a doc-only edit of a source file "
        "included) and give its type and breaking. For 'product code: no' answer false, type null, "
        "breaking false. Only for 'product code: unknown' decide yourself: true if it changes "
        "Triton's own product code -- the compiler, IR and passes, runtime, driver, Python API, "
        "command-line tools, profilers -- whatever the intent (a new capability, a fix, a clean-up "
        "or a pure refactor all count as true); false if it only touches CI workflows, build or "
        "packaging scripts, dependency pins (including LLVM / ptxas version bumps), tests, test "
        "helpers, docs, tutorials, examples or release chores. When it is false, set type to null "
        "and breaking to false.",
        _TYPE_RULE,
        _BREAKING_RULE,
        "touched_interfaces: only names that other code may depend on (ops, passes, classes, "
        "public functions). Empty list for docs/tests.",
    ]
    if want_ascend:
        rules.append(
            "ascend_relevance: 'none' if purely CUDA/AMD/ROCm/HIP-specific, test-only or docs; "
            "'potentially' if it changes shared compiler/runtime code that the Ascend backend "
            "(triton-ascend) may rely on; 'likely' if it changes IR, core passes, the driver/"
            "launcher interface, or backend extension points that any non-NVIDIA backend must "
            "track."
        )
    return ("Annotate the commits below.\n\nRules:\n- " + "\n- ".join(rules)
            + "\n\nOutput JSON schema:\n" + schema + "\n\nCommits:\n\n" + "\n\n".join(cards))


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    return value is True


def parse_annotation(item: dict) -> dict:
    """One model answer -> the ``phase1`` block (invalid values fall back to the safest
    reading: a missing ``changes_product_code`` counts as a product-code change, an unknown
    ``type`` as ``improvement``)."""
    code = True if item.get("changes_product_code") is None else _as_bool(item.get("changes_product_code"))
    ctype = item.get("type")
    out = {
        "intent": str(item.get("intent", "")).strip(),
        "changes_product_code": code,
        "type": (ctype if ctype in TYPES else "improvement") if code else None,
        "breaking": code and _as_bool(item.get("breaking")),
        "touched_modules": [str(x) for x in item.get("touched_modules", [])][:8],
        "touched_interfaces": [str(x) for x in item.get("touched_interfaces", [])][:8],
        "skip_reason": None,
        "version": PHASE1_VERSION,
    }
    rel = item.get("ascend_relevance")
    if rel is not None:
        out["ascend_relevance"] = rel if rel in RELEVANCE else "potentially"
    return out


def analyze_batch(cfg: ProjectConfig, recs: list[dict]) -> dict[str, dict]:
    want_ascend = cfg.has_ascend_analysis
    cards = [_card(r) for r in recs]
    data, _ = chat_json([{"role": "system", "content": _SYSTEM},
                         {"role": "user", "content": _user_prompt(cards, want_ascend)}],
                        model=MODEL_PHASE1, max_tokens=8000, compact=_COMPACT)
    out: dict[str, dict] = {}
    for item in (data or {}).get("commits", []):  # type: ignore[union-attr]
        if not isinstance(item, dict):
            continue
        sha12 = str(item.get("sha", ""))[:12]
        rec = next((r for r in recs if r["sha"].startswith(sha12)), None)
        if rec is None:
            continue
        phase1 = settle_product_code(parse_annotation(item), rec)
        if not want_ascend:
            phase1.pop("ascend_relevance", None)
        out[rec["sha"]] = phase1
    unanswered = [r for r in recs if (out.get(r["sha"]) or {}).get("type_fallback")]
    if unanswered:
        _reask_type(cfg, unanswered, out)
    return out


def _reask_type(cfg: ProjectConfig, recs: list[dict], out: dict[str, dict]) -> None:
    """The model called a source-editing commit "no product code" (under 1% of commits, mostly
    CI / docs flavoured titles) and so never judged its type.  The file paths settle that
    question, so ask only for the type -- one small call instead of a default label."""
    cards = []
    for r in recs:
        files = [f["path"] for f in r.get("files", [])][:15]
        cards.append(f"### {r['sha'][:12]}\ntitle: {r['title']}\nfiles: {', '.join(files)}")
    prompt = ("The commits below edit Triton's own source code (changes_product_code is true for all "
              "of them, whatever their title suggests). For each commit give its type and breaking "
              "flag.\n\nRules:\n- One entry per commit, same sha, nothing skipped.\n- "
              + _TYPE_RULE + "\n- " + _BREAKING_RULE
              + '\n\nOutput JSON schema:\n{"commits": [{"sha": "<12-char sha>", "type": "<'
              + " | ".join(TYPES) + '>", "breaking": false}]}\n\nCommits:\n\n' + "\n\n".join(cards))
    try:
        data, _ = chat_json([{"role": "system", "content": _SYSTEM}, {"role": "user", "content": prompt}],
                            model=MODEL_PHASE1, max_tokens=2000, compact=_COMPACT)
    except LLMError as exc:
        print(f"  type re-ask failed ({str(exc)[:100]}); keeping the fallback label", flush=True)
        return
    for item in (data or {}).get("commits", []):  # type: ignore[union-attr]
        if not isinstance(item, dict) or item.get("type") not in TYPES:
            continue
        sha12 = str(item.get("sha", ""))[:12]
        rec = next((r for r in recs if r["sha"].startswith(sha12)), None)
        if rec is not None:
            out[rec["sha"]].update({"type": item["type"], "breaking": _as_bool(item.get("breaking"))})
            out[rec["sha"]].pop("type_fallback", None)


def run_phase1(cfg: ProjectConfig, force: bool = False, limit: int | None = None) -> dict:
    """Fill ``phase1`` for every commit record that lacks it, was annotated by an older
    label schema (``version``), is out of step with the current triage rule (skipped
    before but not now, or the other way round), whose previous batch failed
    (``phase1_error``), or whose type was never judged (``type_fallback``)."""
    records = read_commit_records(cfg.commits_dir)

    def needs(r: dict) -> bool:
        p1 = r.get("phase1") or {}
        if force or not p1 or r.get("phase1_error"):
            return True
        if p1.get("version") != PHASE1_VERSION or p1.get("type_fallback"):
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
            rec["phase1"] = {"intent": rec.get("desc") or rec["title"], "changes_product_code": False,
                             "type": None, "breaking": False,
                             "touched_modules": [], "touched_interfaces": [],
                             "skip_reason": t["skip_reason"], "version": PHASE1_VERSION}
            if cfg.has_ascend_analysis:
                rec["phase1"]["ascend_relevance"] = "none"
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
            if p:
                rec["phase1"] = p
                rec.pop("phase1_error", None)
                stats["analyzed"] += 1
            else:
                rec["phase1_error"] = "missing in batch output"
                stats["failed"] += 1
            rec["phase1_at"] = now_iso()
            write_json(cfg.commits_dir / f"{rec['sha']}.json", rec)
        stats["batches"] += 1
        if (i // BATCH + 1) % 5 == 0:
            print(f"  phase1 {min(i + BATCH, len(pending))}/{len(pending)}", flush=True)
    return stats
