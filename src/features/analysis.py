"""Phase-1 commit analysis: cheap, batched annotation of every commit.

Produces the ``phase1`` block of a commit record (docs/design/01 §4):
``intent`` (one sentence), ``category``, ``touched_modules``,
``touched_interfaces`` and (triton only) ``ascend_relevance``.

Pure test / docs / CI commits are triaged by path and never sent to the LLM.
"""
from __future__ import annotations

from pathlib import Path

from .config import MODEL_PHASE1, ProjectConfig
from .llm import LLMError, chat_json
from .store import now_iso, read_commit_records, write_json

CATEGORIES = ["new_feature", "improvement", "perf", "refactor", "breaking_change",
              "hardware_specific", "infra_docs_tests"]
RELEVANCE = ["none", "potentially", "likely"]

# Paths that never change compiler/runtime behaviour.  Deliberately NOT listed:
# ``third_party/<vendor>/`` (the AMD/NVIDIA backends' actual implementation) and
# ``include/`` (IR headers) — these are source code and must get an intent; ``cmake/``
# is analysed too (cheap, and a core LLVM pin bump is a real change for downstream
# backends while routine version bumps end up in "other" by category).
_NON_CODE_PREFIXES = (
    "python/test/", "python/tutorials/", "unittest/", "test/", "tests/", "docs/",
    ".github/", "examples/", "benchmarks/",
)
_NON_CODE_SUFFIXES = (".md", ".rst", ".txt", ".png", ".jpg", ".svg", ".yaml", ".yml")
# Hardware-specific areas / paths: irrelevant to Ascend but still need an intent.
_HW_AREAS = {"AMD", "NVIDIA", "ROCm", "Proton", "HSACO", "amdgcn", "gfx"}
_HW_PREFIXES = ("third_party/amd/", "third_party/nvidia/", "backend/nvidia/", "backend/amd/",
                "third_party/proton/", "python/test/gluon/test_amd", "lib/Dialect/GPU/")

BATCH = 20


def triage(cfg: ProjectConfig, rec: dict) -> dict:
    """Path-based pre-classification.  Returns flags; never calls the LLM."""
    files = [f["path"] for f in rec.get("files", [])]
    non_code = [p for p in files if p.startswith(_NON_CODE_PREFIXES) or p.endswith(_NON_CODE_SUFFIXES)]
    pure_non_code = bool(files) and len(non_code) == len(files)
    hw = (rec.get("area") in _HW_AREAS
          or any(p.startswith(_HW_PREFIXES) for p in files))
    return {
        "skip": pure_non_code,
        "skip_reason": "non_code_paths" if pure_non_code else None,
        "hardware_specific": hw,
    }


def _card(rec: dict) -> str:
    files = rec.get("files", [])
    shown = [f["path"] for f in files[:15]]
    more = f" (+{len(files) - 15} more)" if len(files) > 15 else ""
    ds = rec.get("diff_stat", {})
    body = (rec.get("pr_meta") or {}).get("body_excerpt") or rec.get("body_excerpt") or ""
    body = " ".join(body.split())[:400]
    tags = ",".join((rec.get("pr_meta") or {}).get("labels") or [])[:80]
    lines = [
        f"### {rec['sha'][:12]}",
        f"title: {rec['title']}",
        f"date: {rec.get('date')}  area: {rec.get('area')}  type: {rec.get('type') or '-'}  "
        f"size: +{ds.get('additions', 0)}/-{ds.get('deletions', 0)} in {ds.get('files', 0)} files",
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


def _user_prompt(cards: list[str], want_ascend: bool) -> str:
    schema = (
        '{"commits": [{"sha": "<12-char sha>", "intent": "<one sentence, English: what this '
        'changes for users/developers of Triton>", "category": "<one of '
        + " | ".join(CATEGORIES) + '>", "touched_modules": ["<top-level module or dir>"], '
        '"touched_interfaces": ["<IR op / Python API / C++ class or function that other code '
        'depends on; empty list if none"]'
        + (', "ascend_relevance": "<one of ' + " | ".join(RELEVANCE) + '>"' if want_ascend else "")
        + "}]}"
    )
    rules = [
        "One entry per commit, same sha, nothing skipped.",
        "intent: what it does, not restating the title verbatim.",
        "category: new_feature = new capability/API; improvement = existing capability made "
        "better; perf = performance only; refactor = no behaviour change; breaking_change = "
        "changes APIs/IR/behaviour that downstream code must adapt to; hardware_specific = only "
        "meaningful for a specific GPU vendor (CUDA/AMD/ROCm); infra_docs_tests = build, CI, "
        "docs, tests.",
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


def analyze_batch(cfg: ProjectConfig, recs: list[dict]) -> dict[str, dict]:
    want_ascend = cfg.has_ascend_analysis
    cards = [_card(r) for r in recs]
    data, _ = chat_json([{"role": "system", "content": _SYSTEM},
                         {"role": "user", "content": _user_prompt(cards, want_ascend)}],
                        model=MODEL_PHASE1, max_tokens=8000)
    out: dict[str, dict] = {}
    for item in (data or {}).get("commits", []):  # type: ignore[union-attr]
        sha12 = str(item.get("sha", ""))[:12]
        full = next((r["sha"] for r in recs if r["sha"].startswith(sha12)), None)
        if not full:
            continue
        cat = item.get("category")
        phase1 = {
            "intent": str(item.get("intent", "")).strip(),
            "category": cat if cat in CATEGORIES else "improvement",
            "touched_modules": [str(x) for x in item.get("touched_modules", [])][:8],
            "touched_interfaces": [str(x) for x in item.get("touched_interfaces", [])][:8],
            "skip_reason": None,
        }
        if want_ascend:
            rel = item.get("ascend_relevance")
            phase1["ascend_relevance"] = rel if rel in RELEVANCE else "potentially"
        out[full] = phase1
    return out


def run_phase1(cfg: ProjectConfig, force: bool = False, limit: int | None = None) -> dict:
    """Fill phase1 for every commit record that lacks it.

    Also picks up records that were skipped by an *older* triage rule but are no
    longer skipped (e.g. backend sources once treated as non-code), and records
    whose previous batch failed (``phase1_error``)."""
    records = read_commit_records(cfg.commits_dir)

    def needs(r: dict) -> bool:
        if force or not r.get("phase1") or r.get("phase1_error"):
            return True
        p1 = r["phase1"]
        return bool(p1.get("skip_reason")) and not triage(cfg, r)["skip"]

    todo = [r for r in records.values() if needs(r)]
    stats_retried = sum(1 for r in todo if r.get("phase1"))
    todo.sort(key=lambda r: (r.get("committed_at", ""), r["sha"]))
    stats = {"total": len(records), "todo": len(todo), "retried": stats_retried, "triaged_skip": 0,
             "analyzed": 0, "failed": 0, "batches": 0}
    pending: list[dict] = []
    for rec in todo:
        t = triage(cfg, rec)
        if t["skip"]:
            rec["phase1"] = {"intent": rec.get("desc") or rec["title"], "category": "infra_docs_tests",
                             "touched_modules": [], "touched_interfaces": [],
                             "skip_reason": t["skip_reason"]}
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
