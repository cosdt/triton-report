"""Stage 1 of the feature pipeline: one structured card per pull request.

A card is the commit record of one pull request.  Most of it is written by scripts and
holds facts (PR number, title, date, diff stat, files, references to other PRs and
issues); the LLM adds three fields in the ``card`` block, written from what a developer
reads to understand a PR -- the title, the full description, the changed files and an
excerpt of the diff:

``summary``   one or two sentences (Chinese, identifiers in English): what and where
``changes``   up to 3 concrete items: what was added / changed / removed, from the diff
``layers``    1-3 of the layer table, most significant first

Whether a PR changes product code is settled by its file paths
(``analysis.product_code_by_paths``); a PR that only touches tests / docs / CI gets no
card and cannot anchor a feature.

The card replaces the Phase-1 "intent" sentence.  That sentence was all the grouping
model ever saw of a commit -- it never saw the title, the description or a file name --
and its wording differed between two runs for all but 12 of 561 commits.  There is no
"change type" or "hardware" field: the first is subjective (the same prompt agreed with
itself on only 88% of commits) and neither helps to group PRs into features.  Ascend
impact is judged per feature once the features exist.
"""
from __future__ import annotations

import re

from . import analysis, gitutil
from .config import MODEL_PRO, ProjectConfig
from .llm import LLMError, chat_json
from .store import now_iso, read_commit_records, write_json

CARD_VERSION = 2
BATCH = 6                 # pull requests per call (each carries a diff excerpt)
DIFF_LINES = 110          # changed lines shown per PR ...
DIFF_PER_FILE = 12        # ... at most this many per file, declarations first
DIFF_FILES = 25           # product files looked at per PR
BODY_CHARS = 5000         # description characters shown per PR
FILE_LIST = 30
MAX_CHANGES = 3
MIN_SUMMARY = 10          # characters; the shortest real summary of 949 cards has 26
MAX_TOKENS = 16000
_COMPACT = "注意：你上一次的回答因为超过长度上限被截断了。请重新输出完整的 JSON，并严格精简：summary 不超过两句，changes 不超过 2 条。只输出 JSON。"

# What the model writes when it does not answer: a card that says this is not a card.
_PLACEHOLDER = {"占位", "占位符", "placeholder", "n/a", "none", "null", "无", "暂无", "未知", "unknown", "todo", "tbd"}

# The layers a change can live in (key -> the hint the model reads).  A fixed table, not
# free text: asked for a "component" in its own words the model wrote 569 different ones
# for 579 PRs.  ``other`` is a real value -- a change that fits none of the layers goes
# there and is counted, instead of being forced into a neighbouring layer.
LAYERS: dict[str, str] = {
    "language": "前端语言：tl.* 的 Python API、语义检查、代码生成",
    "ir": "IR 定义：dialect 与 op 定义",
    "passes": "编译 pass：pass 与分析、公共的 lowering",
    "nvidia": "NVIDIA 后端：third_party/nvidia 及其 lowering",
    "amd": "AMD 后端：third_party/amd 及其 lowering",
    "gluon": "Gluon：Gluon 语言、layout 及其 lower",
    "instrument": "插桩与 sanitizer：ConSan、GSan、FpSan",
    "runtime": "运行时与驱动：runtime、driver、launcher、解释器、JIT 缓存",
    "kernels": "算子库与基准：triton_kernels、tutorials、benchmarks",
    "proton": "Proton：profiler",
    "build": "构建与 CI：构建系统、CI、打包、依赖",
    "other": "其他：以上都不贴切时才选",
}
PROJECT_LAYERS: dict[str, dict[str, str]] = {"triton": LAYERS}    # triton-ascend: its own table

# A changed line that declares or names something: shown before the lines around it.
_DECL = re.compile(r"\b(def |class |struct |enum |interface |template|impl::|::build\(|LogicalResult|"
                   r"static |let |def\s+\w+\s*:|Op<|Trait<|constexpr|mlir::|export |@triton|@tt\.|"
                   r"tt\.|ttg\.|create\w+\()")
_SKIP_LINE = {"{", "}", ");", "};", "});", "else {", "return;", "break;", "continue", "pass", '"""', "'''"}


def layers_for(project: str) -> dict[str, str]:
    """The layer table of a project (the generic Triton table when it has none of its own)."""
    return PROJECT_LAYERS.get(project) or LAYERS


# --------------------------------------------------------------------------- raw material (script)

def diff_excerpt(clone, sha: str, paths: list[str], max_lines: int = DIFF_LINES,
                 per_file: int = DIFF_PER_FILE) -> str:
    """Changed lines of a commit in its product files, declarations first, with the file
    they belong to.  Blank, brace-only and comment lines are dropped."""
    product = [p for p in paths if analysis.path_kind(p) == "product"][:DIFF_FILES]
    if not product:
        return ""
    try:
        out = gitutil.run_git(clone, "show", "--format=", "--unified=0", "--no-color", sha, "--", *product)
    except gitutil.GitError:
        return ""
    wanted = set(product)
    blocks: list[dict] = []
    cur: dict | None = None
    for ln in out.splitlines():
        if ln.startswith("diff --git"):
            if ln.split(" b/")[-1] in wanted:
                cur = {"path": ln.split(" b/")[-1], "add": [], "del": []}
                blocks.append(cur)
            else:
                cur = None
        elif cur is None or ln.startswith(("+++", "---", "@@", "index ", "new file", "deleted file",
                                           "similarity ", "rename ")):
            continue
        elif ln[:1] in "+-" and not ln.startswith(("+++", "---")):
            text = ln[1:].strip()
            if not text or text in _SKIP_LINE or text.startswith(("//", "#", "/*", "*", "///", "!")):
                continue
            text = re.sub(r"\s+", " ", text)[:150]
            (cur["add"] if ln[0] == "+" else cur["del"]).append(text)
    shown: list[str] = []
    used = 0
    for b in blocks:
        lines = b["add"] + b["del"]
        if not lines:
            continue
        decl = [x for x in lines if _DECL.search(x)]
        pick = (decl + [x for x in lines if x not in decl])[:per_file]
        pick = pick[:max(0, max_lines - used)]
        if not pick:
            break
        used += len(pick)
        shown.append(f"## {b['path']}")
        shown += ["  " + ("+ " if x in b["add"] else "- ") + x for x in pick]
    return "\n".join(shown)


def card_input(rec: dict, clone) -> str:
    """Everything the model reads for one PR: title, description, files, diff excerpt."""
    meta = rec.get("pr_meta") or {}
    body = meta.get("body") or meta.get("body_excerpt") or rec.get("body_excerpt") or ""
    body = " ".join(body.split())[:BODY_CHARS]
    ds = rec.get("diff_stat", {})
    files = [f["path"] for f in rec.get("files", [])]
    product_set = {p for p in files if analysis.path_kind(p) == "product"}
    shown = [p for p in files if p in product_set] + [p for p in files if p not in product_set]
    shown = shown[:FILE_LIST]
    lines = [
        f"### PR #{rec.get('pr')} ({rec['sha'][:12]})",
        f"title: {rec.get('title')}",
        f"date: {rec.get('date')}  size: +{ds.get('additions', 0)}/-{ds.get('deletions', 0)} in {ds.get('files', 0)} files",
        "labels: " + (", ".join(meta.get("labels") or []) or "-"),
    ]
    if body:
        lines.append(f"description: {body}")
    lines.append("files: " + (", ".join(shown) or "(none)")
                 + (f" (+{len(files) - len(shown)} more)" if len(files) > len(shown) else ""))
    diff = diff_excerpt(clone, rec["sha"], files)
    if diff:
        lines.append("diff (changed lines in the product files; declarations first, excerpts only):\n" + diff)
    return "\n".join(lines)


# --------------------------------------------------------------------------- the model call

_SYSTEM = ("你是 Triton 编译器的资深开发者。你为每个 pull request 写一张结构化卡片，供后续把同一主题的 PR "
           "归纳成特性时使用。只根据给出的材料写，不要猜测；只输出 JSON。")


def _prompt(inputs: list[str], table: dict[str, str]) -> str:
    layer_help = "；".join(f"{key} = {text}" for key, text in table.items())
    return (
        "为下面每个 PR 写一张卡片。\n\n"
        "字段要求：\n"
        "- summary：一到两句中文，说清这个 PR 做了什么、改了哪里。API、op、pass、函数、硬件名等标识符保留英文原文；"
        "不要照抄标题。\n"
        "- changes：最多 3 条，每条一句话，写具体做了什么——新增、修改或删除了哪些 op、API、pass、函数或配置项；"
        "中文，标识符保留英文。依据 diff 节选和文件列表。\n"
        "- layers：从给定列表里选 1~3 个，按主次排列，第一个是最主要的层。按源码改动所在的位置选；"
        "测试、文档放在哪个目录不算。只在以上都不贴切时才选 other。\n"
        "- 每个 PR 都要有输出，pr 字段照抄，不要跳过。\n\n"
        f"layers 可选值：{layer_help}。\n\n"
        '输出 JSON：{"cards": [{"pr": 123, "summary": "...", "changes": ["..."], "layers": ["..."]}]}\n\n'
        + "\n\n".join(inputs))


def _one_line(value, limit: int) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def _clean_list(value, allowed: list[str] | None, limit: int) -> list[str]:
    """A list of short unique strings; with ``allowed`` only the known values are kept."""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for x in value:
        s = _one_line(x, 300)
        if not s or (allowed is not None and s not in allowed):
            continue
        if s.lower() not in {o.lower() for o in out}:
            out.append(s)
    return out[:limit]


def _is_placeholder(text) -> bool:
    """True for a text that only says "placeholder" / "unknown" / "none" in so many words."""
    bare = re.sub(r"[\s。．.，,;；:：!！?？`'\"“”()（）\-—_/|]+", "", str(text or "")).lower()
    return not bare or bare in _PLACEHOLDER


def parse_card(item: dict, table: dict[str, str] | None = None) -> dict:
    """One model answer -> the ``card`` block.  Unknown layer values are dropped."""
    changes = item.get("changes")
    return {
        "summary": _one_line(item.get("summary"), 400),
        "changes": [_one_line(c, 300) for c in (changes if isinstance(changes, list) else [])
                    if not _is_placeholder(c)][:MAX_CHANGES],
        "layers": _clean_list(item.get("layers"), list(table or LAYERS), 3),
        "version": CARD_VERSION,
    }


def valid_card(card: dict | None) -> bool:
    """A card is usable when it says something: now and then the model answers a PR with the
    literal placeholder ``占位`` (1 of 949 cards on 2026-12-07), which is not a summary."""
    summary = str((card or {}).get("summary") or "").strip()
    changes = (card or {}).get("changes") or []
    return bool(len(summary) >= MIN_SUMMARY and not _is_placeholder(summary) and changes
                and not any(_is_placeholder(c) for c in changes) and card.get("layers"))


LAST_RAW: list[str] = []      # raw answers of the most recent card calls (written to _debug by the CLI)


def build_cards(cfg: ProjectConfig, recs: list[dict]) -> tuple[dict[str, dict], list[str]]:
    """LLM cards for ``recs`` (one call): ``({sha: card}, [sha without a usable card])``."""
    table = layers_for(cfg.name)
    inputs = [card_input(r, cfg.clone) for r in recs]
    data, res = chat_json([{"role": "system", "content": _SYSTEM}, {"role": "user", "content": _prompt(inputs, table)}],
                          model=MODEL_PRO, max_tokens=MAX_TOKENS, compact=_COMPACT)
    LAST_RAW.append(res.content)
    by_pr = {r.get("pr"): r for r in recs}
    out: dict[str, dict] = {}
    for item in (data or {}).get("cards") or []:  # type: ignore[union-attr]
        if not isinstance(item, dict):
            continue
        try:                                    # models now and then quote the number: "pr": "11546"
            rec = by_pr.get(int(item.get("pr")))
        except (TypeError, ValueError):
            rec = None
        if rec is None:
            sha12 = str(item.get("sha", ""))[:12]
            rec = next((r for r in recs if sha12 and r["sha"].startswith(sha12)), None)
        card = parse_card(item, table)
        if rec is not None and valid_card(card):
            out[rec["sha"]] = card
    return out, [r["sha"] for r in recs if r["sha"] not in out]


def run_cards(cfg: ProjectConfig, force: bool = False, limit: int | None = None, workers: int = 1) -> dict:
    """Write ``card`` for every commit record of the project that changes product code and
    has no card of the current ``CARD_VERSION`` (or whose last call failed).  ``workers``
    batches are requested at the same time (the Zhipu endpoint answers 429 to six long
    requests in parallel; three of these short ones were fine)."""
    records = read_commit_records(cfg.commits_dir)

    def needs(r: dict) -> bool:
        if analysis.product_code_by_paths(r) is False:
            return False                      # tests / docs / CI only: no card, no feature
        return (force or r.get("card_error") or not valid_card(r.get("card"))
                or (r.get("card") or {}).get("version") != CARD_VERSION)

    todo = sorted((r for r in records.values() if needs(r)), key=lambda r: (r.get("committed_at", ""), r["sha"]))
    if limit:
        todo = todo[:limit]
    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    stats = {"total": len(records), "todo": len(todo), "cards": 0, "failed": 0, "batches": len(batches)}

    def one(batch: list[dict]) -> tuple[list[dict], dict[str, dict], str]:
        error = "missing or invalid in the batch output"
        got: dict[str, dict] = {}
        try:
            got, missing = build_cards(cfg, batch)
            if missing and len(missing) < len(batch):        # some answers dropped: ask for those once more
                again, _ = build_cards(cfg, [r for r in batch if r["sha"] in missing])
                got.update(again)
        except LLMError as exc:
            error = str(exc)[:200]
            print(f"  card batch {batch[0]['sha'][:12]}.. failed: {error[:120]}", flush=True)
        return batch, got, error

    done = 0
    workers = max(1, min(int(workers or 1), len(batches) or 1))
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(one, batches))
    else:
        results = [one(b) for b in batches]
    for batch, got, error in results:
        for rec in batch:
            card = got.get(rec["sha"])
            if card:
                rec["card"] = card
                rec.pop("card_error", None)
                stats["cards"] += 1
            else:
                rec["card_error"] = error
                stats["failed"] += 1
            rec["card_at"] = now_iso()
            write_json(cfg.commits_dir / f"{rec['sha']}.json", rec)
        done += 1
        print(f"  cards {min(done * BATCH, len(todo))}/{len(todo)}", flush=True)
    return stats


# --------------------------------------------------------------------------- for later prompts

def layer_names(rec: dict, table: dict[str, str] | None = None) -> str:
    """The card's layers as readable names: ``插桩与 sanitizer`` (the part before the colon)."""
    t = table or LAYERS
    return ", ".join(t.get(k, k).split("：")[0] for k in (rec.get("card") or {}).get("layers") or [])


def card_text(rec: dict, table: dict[str, str] | None = None) -> str:
    """A card as shown to the models that propose the feature list and assign cards to it: PR number,
    title, summary, changes and layers."""
    c = rec.get("card") or {}
    lines = [f"#{rec.get('pr')} {rec.get('title', '')}",
             f"   概要: {c.get('summary', '')}"]
    for i, ch in enumerate(c.get("changes") or [], 1):
        lines.append(f"   改动{i}: {ch}")
    lines.append(f"   层: {layer_names(rec, table)}")
    return "\n".join(lines)
