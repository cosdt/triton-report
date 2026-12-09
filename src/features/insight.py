"""Stage 5b of the feature pipeline: what each feature did, in which steps, what kind of
change it is, whether the release kept it, and what it means for Ascend.

For every feature of a materialised range one call reads the cards of its members in date
order and adds to the feature record:

* ``what``       one sentence: the thing that was done
* ``steps``      the steps, in time order, each naming the PRs that did it
* ``one_thing``  "是", or what is mixed into the feature -- the test a feature has to pass
                 (docs/design/02c), asked again here because this is where the members are
                 read as a whole
* ``category``   what kind of change the feature is, one of ``vocab.CATEGORIES``
* ``reverted``   True when every change of the feature was reverted before the range ended:
                 an attempt the release does not keep, listed apart from the features and
                 given no Ascend verdict.  The model decides, on the revert evidence
                 ``reverts`` reads off the titles and PR bodies and on the cards;
                 ``revert_note`` says which PRs were reverted by which.
* for triton only: ``verdict`` -- 需要适配 / 不需要 / 与昇腾无关, one answer, never "maybe" --
                 with ``verdict_reason``; for 需要适配 an ``impact`` whose ``reason`` is one
                 of ``vocab.REASONS`` (why Ascend has to adapt) and an ``adaptation``

The model is given the facts ``ascend_context`` holds: the layout of triton-ascend, the
hand-written path rules the feature triggers, the upstream files it touches that an Ascend
patch also modifies, the upstream version the Ascend snapshot is based on, and the names the
change touches that occur in the Ascend sources -- an interface change only counts where
Ascend has a call site, and the model cannot see call sites unless they are shown.

The unassigned PRs flagged breaking (phase-1 label) get a verdict of their own, so that
nothing a downstream backend has to know about is lost by being "not a feature".
"""
from __future__ import annotations

import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from . import analysis, ascend_context, cards, gitutil, reverts
from .config import MODEL_PRO, ProjectConfig
from .llm import LLMError, chat_json
from .materialize import ANALYSIS_VERSION, OTHER_ANALYSIS_VERSION, index_entry, rebuild_all_ranges, range_records, split_reverted
from .store import now_iso, read_commit_records, read_json, write_json
from .vocab import CATEGORIES, REASONS, vocabulary

VERDICTS = ("需要适配", "不需要", "与昇腾无关")
LEVEL_OF = {"与昇腾无关": ("none",), "不需要": ("low",), "需要适配": ("medium", "high")}
EFFORTS = ("S", "M", "L")
RISKS = ("low", "medium", "high")
PATCH_DIR = "third_party/ascend/patch"
_PATCH_REASON = "改动了被 Ascend patch 直接修改的上游文件：{files}。合入时要 rebase patch。"
_REBASE_STEP = {"title": "rebase Ascend patch", "files": [PATCH_DIR],
                "detail": "把 triton-ascend 的 patch 重基到包含这些改动的上游版本，解决冲突后重新生成 patch 文件。"}
MAX_STEPS = 8
STEP_CHARS = 500
WHY_CHARS = 500
MAX_TOKENS = 24000          # room for the hidden reasoning glm-5.4 does on long prompts
_COMPACT = ("注意：你上一次的回答因为超过长度上限被截断了。请重新输出完整的 JSON，并严格精简：每项一两句话，"
            "列表只保留必要项。只输出 JSON。")

_SYSTEM = "你是 triton-ascend（Triton 的昇腾 NPU 后端）的资深维护者，熟悉上游 Triton。你的判断要具体、明确，不空泛。只输出 JSON。"

_VERDICT_RULES = (
    "- verdict：三选一，必须明确。\n"
    "  - 与昇腾无关：改动落在昇腾用不到的代码里——NVIDIA、AMD 专属的后端 / dialect / 硬件路径，昇腾不运行的上游 pass、"
    "lowering 和分析（见上下文的编译流程），Gluon、上游 sanitizer、算子库，或是纯测试、文档、CI。\n"
    "  - 不需要：改动落在昇腾用得到的代码里（前端语言、运行时、昇腾依赖的接口），昇腾合入后就能用，不用改自己的代码，"
    "至多做验证。\n"
    "  - 需要适配：昇腾要改自己的后端、passes 或 patch 才能跟上：新增 op / API 要补实现，昇腾有调用点的接口变了要跟着改，"
    "昇腾 patch 改过的上游文件变了要 rebase，默认行为变了。\n"
    "- verdict_reason：一两句话，引用这个特性里的具体改动和给出的昇腾上下文。\n"
    "- 接口变化算不算需要适配，以“改动涉及的符号与昇腾代码的对照”为准：只有昇腾代码里出现过的、这次定义或签名变了的"
    "函数 / 类，才是昇腾有调用点的接口；昇腾代码里没有出现的名字，昇腾调不到，改名、改签名都不会让昇腾编译失败。"
    "只是包含了同一个头文件、用了同一个分析，不算。\n"
    "- 这个特性改动的上游文件里，被 Ascend patch 直接修改的（上下文最后列出的那些），一律算需要适配；"
    "除此之外没有别的适配工作时，reason 写 patch。\n"
    "- 判不准时问自己：昇腾合入这批上游代码、自己一行不改，昇腾上的对应测试或行为会不会与上游不一致或出错。"
    "会 → 需要适配；不会 → 不需要；改动只在昇腾用不到的代码里 → 与昇腾无关。\n"
)
_CALL_SITE_RULE = ("- 接口变化算不算需要适配，以“改动涉及的符号与昇腾代码的对照”为准：只有昇腾代码里出现过的、这次定义或"
                   "签名变了的函数 / 类，才是昇腾有调用点的接口；昇腾代码里没有出现的名字，昇腾调不到。只是包含了同一个"
                   "头文件，不算。\n")


# --------------------------------------------------------------------------- what the model reads

def _card_lines(r: dict, table: dict[str, str]) -> list[str]:
    text = (cards.card_text(r, table) if cards.valid_card(r.get("card"))
            else f"#{r.get('pr')} {r.get('title', '')}")
    first, *rest = text.split("\n")
    mark = "（破坏性变更）" if analysis.labels(r)["breaking"] else ""
    return [first + mark] + ["   " + x for x in rest]


def feature_block(rec: dict, recs: dict[str, dict], table: dict[str, str]) -> str:
    """The cards of the members, oldest first; a member flagged breaking says so."""
    ordered = sorted(rec["commits"], key=lambda c: (c.get("date") or "", c["sha"]))
    return "\n".join(line for c in ordered for line in _card_lines(recs.get(c["sha"]) or {}, table))


def member_paths(rec: dict, recs: dict[str, dict]) -> list[str]:
    return sorted({f["path"] for c in rec["commits"] for f in (recs.get(c["sha"]) or {}).get("files", [])})


_NAMED = re.compile(r"[A-Za-z_][A-Za-z0-9_]{4,}")
_CODE_SUFFIXES = (".py", ".cpp", ".cc", ".c", ".h", ".hpp", ".td")
_NOT_PRODUCT = ("/test/", "/tests/", "/benchmarks/", "/tutorials/", "/examples/")


def _is_named(name: str) -> bool:
    """camelCase, PascalCase, snake_case or UPPER_CASE -- not a plain English word."""
    return "_" in name or any(c.isupper() for c in name[1:])


def changed_symbols(cfg: ProjectConfig, shas: list[str]) -> Counter:
    """How often each named identifier occurs on the added and removed lines of these commits
    (tests, benchmarks and examples left out): the names the change touched."""
    out: Counter = Counter()
    for sha in shas:
        text = gitutil.run_git(cfg.clone, "show", "--unified=0", "--format=", sha, check=False)
        path = None
        for line in text.splitlines():
            if line.startswith("+++ "):
                path = line[6:] if line.startswith("+++ b/") else None
            elif path and line[:1] in "+-" and not line.startswith("---"):
                if path.endswith(_CODE_SUFFIXES) and not any(x in path for x in _NOT_PRODUCT):
                    out.update(m.group(0) for m in _NAMED.finditer(line[1:]) if _is_named(m.group(0)))
    return out


def _sym_count(entry) -> int:
    return entry[0] if isinstance(entry, list) else int(entry)


def _sym_label(name: str, entry) -> str:
    if isinstance(entry, list) and len(entry) >= 2 and entry[1]:
        return f"{name}({', '.join(entry[1])})"
    return f"{name}({_sym_count(entry)}个文件)"


def symbol_evidence(changed: Counter, ascend_symbols: dict) -> str:
    """The names the change touched, split into those the Ascend sources contain and those
    they do not.  A name Ascend never uses cannot be a call site; for rare names (<= 3 files)
    the Ascend file paths are shown so an unrelated field of the same name in another module
    (e.g. costmodel's ``constantValue`` vs ``AxisInfo::constantValue``) is not mistaken for
    a call site."""
    if not changed:
        return ("改动涉及的符号与昇腾代码的对照：这个特性的 diff 里没有可对照的标识符，"
                "接口层面的变化不会让昇腾编译失败。")
    present = sorted(((n, ascend_symbols[n]) for n in changed if n in ascend_symbols),
                     key=lambda t: (_sym_count(t[1]), -changed[t[0]]))
    absent = [n for n, _ in sorted(changed.items(), key=lambda t: -t[1]) if n not in ascend_symbols]
    lines = ["改动涉及的符号与昇腾代码的对照（脚本把这个特性的 diff 里 + / - 行上的标识符，和昇腾自己的源码（不含测试）对照过）："]
    if absent:
        lines.append("- 昇腾代码里没有出现的（按在 diff 里出现的次数，最多 40 个）：" + "、".join(absent[:40])
                     + "。昇腾没有它们的调用点，签名、名字变了也不会让昇腾编译失败。")
    if present:
        lines.append("- 昇腾代码里出现过的（括号里是包含它的昇腾文件：≤ 3 个直接列路径，否则给文件数，最多 30 个）："
                     + "、".join(_sym_label(n, entry) for n, entry in present[:30])
                     + (f"；另有 {len(present) - 30} 个" if len(present) > 30 else "")
                     + "。只有定义或签名被这次改动改了、且确实是调上游接口（而不是昇腾不相关模块里的同名字段，如 costmodel 内部结构）的，"
                     "才是昇腾要跟着改的接口。")
    else:
        lines.append("- 昇腾代码里没有出现任何一个：接口层面的变化不会让昇腾编译失败，不要因为昇腾包含了同一个头文件就判需要适配。")
    return "\n".join(lines)


def prompt(cfg: ProjectConfig, rec: dict, block: str, context: str = "", reverts_text: str = "") -> str:
    """The question for one feature: part one for every project, part two where the project
    is analysed against Ascend."""
    head = (f"下面是上游 {cfg.repo} 在区间 {rec['range']['from']}..{rec['range']['to']} 的一个特性，"
            "以及它的成员 PR 的卡片（按时间排序）。"
            + ("请回答两部分。\n\n" if cfg.has_ascend_analysis else "\n\n"))
    one = (
        "一、这个特性做了什么、分了几步\n"
        "- what：一句话，这个特性做成了什么。\n"
        "- steps：按时间把这件事拆成几步（一般 2~6 步；成员少就少写，只有一个 PR 就写一步），"
        "每步一句话：这一步做了什么，合入了哪些 PR（写 # 号）。\n"
        "- one_thing：写完再检查一遍，这个特性是不是“一件事”：一句话说得清、成员都是做这件事的几步。"
        "是就写“是”；不是的话用一句话说明它里面混了什么。\n"
        "- category：这个特性是哪一类改动，从下面选且只选一个最主要的，填代码："
        + "；".join(f"{code} {label}（{definition}）" for code, (label, definition) in CATEGORIES.items()) + "。\n"
        "- reverted：这个特性描述的改动，在区间结束时是否已经全部被回退——引入的改动都被后面的回退撤销、没有重新落地，"
        "最终版本里没有这个能力。先看下面的“区间内的回退记录”（脚本按 commit 标题和 PR 正文核对），再看你读到的卡片："
        "有的撤回不以 Revert 的形式出现，也有的特性中途回退后又重新落地。全部被回退填 true，"
        "并在 revert_note 里用一句话写明哪几个 PR 引入、被哪几个回退；否则填 false。\n"
        "\n# 区间内的回退记录\n" + reverts_text + "\n"
    )
    two = (
        "\n二、对昇腾意味着什么\n" + _VERDICT_RULES +
        "- level：none / low / medium / high，与 verdict 一致（与昇腾无关对应 none，不需要对应 low，"
        "需要适配对应 medium 或 high）。\n"
        "- verdict 是需要适配时，再写 impact 和 adaptation；否则这两项留空（null）。\n"
        "  - impact.rationale；reason（这次适配最主要的原因，五选一，填代码："
        + "；".join(f"{code} = {definition}" for code, (label, definition) in REASONS.items())
        + "）；affected_components（third_party/ascend/ 下真实存在的文件或目录，照上下文列出的写）；"
        "upstream_interfaces（被改变且昇腾有调用点的上游接口 / op / API）；patch_conflict_risk（low / medium / high）；"
        "context_note（与昇腾基线相关的依赖说明，没有就留空）。\n"
        "  - adaptation.effort（S 一人日以内，M 数人到两周，L 更多）；steps（每步 title、files、detail）；"
        "tests（要跑或要补的测试）；risks。\n"
    )
    body = (f"\n# 特性\n名称：{rec['name']}\n定义：{rec['definition']}\n"
            f"成员数：{len(rec['commits'])}；主要的层：{', '.join(rec.get('layers') or [])}；"
            f"涉及的主要目录：{', '.join(rec.get('paths') or [])}\n\n"
            "# 成员 PR 的卡片（按时间）\n" + block + "\n\n")
    common = '"what": "…", "steps": ["…"], "one_thing": "是", "category": "…", "reverted": false, "revert_note": ""'
    if not cfg.has_ascend_analysis:
        return head + one + body + "只输出 JSON：{" + common + "}"
    schema = ('只输出 JSON：{' + common +
              ', "verdict": "需要适配 | 不需要 | 与昇腾无关", "verdict_reason": "…", "level": "none | low | medium | high", '
              '"impact": {"rationale": "…", "reason": "op | interface | behavior | patch | deps", "affected_components": ["…"], '
              '"upstream_interfaces": ["…"], "patch_conflict_risk": "low | medium | high", "context_note": ""}, '
              '"adaptation": {"effort": "S | M | L", "steps": [{"title": "…", "files": ["…"], "detail": "…"}], '
              '"tests": ["…"], "risks": ["…"]}}')
    return head + one + two + "\n# 昇腾上下文\n" + context + "\n\n" + body + schema


# --------------------------------------------------------------------------- the answer

def _one(value, limit: int = 400) -> str:
    """One line of at most ``limit`` characters, cut after a clause rather than mid-word."""
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit].rstrip("，,；;、 ")
    boundary = max(cut.rfind(x) for x in ("。", "；", ";", "，", ","))
    return (cut[:boundary + 1] if boundary >= limit // 2 else cut) + "…"


def _list(value, limit: int, each: int = 200) -> list[str]:
    return [_one(x, each) for x in (value if isinstance(value, list) else []) if _one(x, each)][:limit]


def coerce(data, ascend: bool = True, exists=None, require_reason: bool = True) -> dict:
    """The model's answer as stored.  Raises ``ValueError`` when a required answer is missing
    or not one of the allowed values -- an unclear verdict is not accepted.  ``exists`` (a path
    test) drops Ascend components the model made up.  A feature the model calls fully reverted
    gets no verdict: it is not a capability of the release.  ``require_reason`` is dropped on
    the re-ask, so that a feature is not left without what / steps over a missing tag."""
    data = data if isinstance(data, dict) else {}
    category = _one(data.get("category"), 20)
    out = {"what": _one(data.get("what")), "steps": _list(data.get("steps"), MAX_STEPS, STEP_CHARS),
           "one_thing": _one(data.get("one_thing"), 200) or "是",
           "category": category if category in CATEGORIES else None,
           "reverted": data.get("reverted") is True,
           "revert_note": _one(data.get("revert_note"), 200) if data.get("reverted") is True else ""}
    if len(out["what"]) < 8 or not out["steps"]:
        raise ValueError("what 或 steps 缺失")
    if not ascend or out["reverted"]:
        return out
    verdict = _one(data.get("verdict"), 20)
    if verdict not in VERDICTS:
        raise ValueError(f"verdict 不是三选一：{verdict!r}")
    allowed = LEVEL_OF[verdict]
    level = _one(data.get("level"), 10)
    if level not in allowed:
        level = allowed[0] if len(allowed) == 1 else "medium"
    imp = data.get("impact") if isinstance(data.get("impact"), dict) else {}
    ad = data.get("adaptation") if isinstance(data.get("adaptation"), dict) else {}
    risk = _one(imp.get("patch_conflict_risk"), 10)
    reason = _one(imp.get("reason"), 20)
    if verdict == "需要适配" and require_reason and reason not in REASONS:
        raise ValueError(f"需要适配的 reason 不是五选一：{reason!r}")
    out.update({
        "verdict": verdict, "verdict_reason": _one(data.get("verdict_reason"), WHY_CHARS),
        "impact": None if verdict == "与昇腾无关" else {
            "level": level, "rationale": _one(imp.get("rationale")),
            "reason": reason if reason in REASONS else None,
            "affected_components": [c for c in _list(imp.get("affected_components"), 12) if exists is None or exists(c)],
            "upstream_interfaces": _list(imp.get("upstream_interfaces"), 12),
            "patch_conflict_risk": risk if risk in RISKS else "low",
            "context_note": _one(imp.get("context_note"), 300)},
        "adaptation": None if verdict == "与昇腾无关" else {
            "effort": ad.get("effort") if ad.get("effort") in EFFORTS else ("S" if verdict == "不需要" else "M"),
            "steps": [{"title": _one(s.get("title"), 120), "files": _list(s.get("files"), 8, 160),
                       "detail": _one(s.get("detail"), 400)}
                      for s in (ad.get("steps") or []) if isinstance(s, dict) and _one(s.get("title"), 120)][:12],
            "tests": _list(ad.get("tests"), 10), "risks": _list(ad.get("risks"), 8)},
    })
    return out


def _patch_reason(hits: list[dict]) -> str:
    return _PATCH_REASON.format(files="、".join(f"{h['path']}（{', '.join(h['patches'])}）" for h in hits))


def patch_verdict(verdict: str | None, reason: str, hits: list[dict],
                  reason_code: str | None = None) -> tuple[str | None, str, str | None]:
    """The same rule for a single PR outside every feature: ``(verdict, reason, reason code)``."""
    code = reason_code if reason_code in REASONS else None
    if not hits:
        return verdict, reason, (None if code == "patch" else code) if verdict == "需要适配" else None
    if verdict == "需要适配":
        return verdict, reason, code or "patch"
    own = f"模型只看改动本身时判的是「{verdict}」：{reason}" if verdict and reason and not reason.startswith("没有得到") else ""
    return "需要适配", _patch_reason(hits) + ((" " + own) if own else ""), "patch"


def settle_patch(out: dict, hits: list[dict]) -> dict:
    """A feature that changes an upstream file an Ascend patch also modifies needs that patch
    rebased, whatever the model said about Ascend: that is an adaptation, for the patch
    reason.  Decided here and not by the model, which was not consistent about it (three
    features with such a file were called irrelevant in one run and the same feature flipped
    between runs)."""
    imp = dict(out["impact"]) if out.get("impact") else {}
    if not hits:
        if imp.get("reason") == "patch":           # nothing patched was changed: that was not the reason
            imp["reason"] = None
        out["impact"] = imp or None
        return out
    imp["patch_hits"] = hits
    if out["verdict"] == "需要适配":
        if imp.get("reason") not in REASONS:
            imp["reason"] = "patch"
        if not imp.get("affected_components"):
            imp["affected_components"] = [PATCH_DIR]
        out["impact"] = imp
        return out
    reason = _patch_reason(hits)
    own = out["verdict_reason"] or imp.get("rationale") or ""
    out["verdict"], out["verdict_reason"] = "需要适配", reason
    imp.update({
        "level": "medium",
        "reason": imp["reason"] if imp.get("reason") in REASONS else "patch",
        "rationale": ((own + " ") if own else "") + reason,      # what the model itself found, kept next to the fact
        "affected_components": imp.get("affected_components") or [PATCH_DIR],
        "upstream_interfaces": imp.get("upstream_interfaces") or [h["path"] for h in hits],
        "patch_conflict_risk": imp.get("patch_conflict_risk") or "medium",
        "context_note": imp.get("context_note", "")})
    out["impact"] = imp
    out["adaptation"] = out.get("adaptation") or {"effort": "S", "steps": [dict(_REBASE_STEP)], "tests": [], "risks": []}
    return out


def ascend_evidence(cfg: ProjectConfig, shas: list[str], paths: list[str]) -> str:
    """The Ascend context of one feature or one set of PRs: the facts, the path rules, the
    patched files -- and the names the change touches as they stand in the Ascend sources."""
    return (ascend_context.context_block(paths) + "\n\n"
            + symbol_evidence(changed_symbols(cfg, shas), ascend_context.symbols()))


def analyze_feature(cfg: ProjectConfig, rec: dict, recs: dict[str, dict], events: list[dict] | None = None) -> dict:
    """One feature: the answer to its members' cards.  An invalid answer is asked for once
    more; a second invalid one is raised (``ValueError``)."""
    ascend = cfg.has_ascend_analysis
    paths = member_paths(rec, recs)
    shas = [c["sha"] for c in rec["commits"]]
    states = reverts.member_states([recs.get(s) or {"sha": s} for s in shas], events or [])
    context = ascend_evidence(cfg, shas, paths) if ascend else ""
    messages = [{"role": "system", "content": _SYSTEM},
                {"role": "user", "content": prompt(cfg, rec, feature_block(rec, recs, cards.layers_for(cfg.name)), context,
                                                   reverts.evidence(states))}]
    known = ascend_context.exists if ascend else None
    hits = ascend_context.patched_file_hits(ascend_context.patch_catalog(), paths) if ascend else []

    def settle(data, require_reason: bool) -> dict:
        out = coerce(data, ascend, known, require_reason)
        if out["reverted"]:
            return out
        if require_reason and not hits and (out.get("impact") or {}).get("reason") == "patch":
            raise ValueError("这个特性没有改动任何被 Ascend patch 修改的上游文件，reason 不能填 patch；请核对是否真的需要适配或改选其他原因")
        return settle_patch(out, hits)

    data, _ = chat_json(messages, model=MODEL_PRO, max_tokens=MAX_TOKENS, compact=_COMPACT)
    try:
        return settle(data, True)
    except ValueError as exc:
        print(f"  {rec['id']}: re-asked ({exc})", flush=True)
        again = messages + [{"role": "user", "content": f"上一次的回答有问题：{exc}。请按要求重新输出完整的 JSON，结论必须明确。"}]
        data, _ = chat_json(again, model=MODEL_PRO, max_tokens=MAX_TOKENS, compact=_COMPACT)
        return settle(data, False)


def run_analysis(cfg: ProjectConfig, label: str, workers: int = 3, force: bool = False) -> dict:
    """Fill what / steps / category / verdict (and impact, adaptation) for every feature of a
    range that lacks them, and set apart the attempts the release reverted.  Features that
    cannot be answered are reported at the end, after the others have been written."""
    recs = read_commit_records(cfg.commits_dir)
    rdir = cfg.features_dir / "ranges" / label
    index = read_json(rdir / "index.json")
    if cfg.has_ascend_analysis:                       # the facts the verdicts rest on must hold for the Ascend code analysed
        stale = ascend_context.check_facts()
        if stale:
            m = ascend_context.meta()
            raise SystemExit("data/ascend/map.json 的既定事实与 triton-ascend main "
                             f"{m.get('commit', '?')[:12]}（{m.get('commit_date', '?')}）对不上，先对照昇腾代码重新核实、"
                             "更新 map.json 再分析：\n- " + "\n- ".join(stale))
    if not index:
        raise SystemExit(f"nothing materialised in {rdir}; run materialize first")
    context = ascend_context.context_version() if cfg.has_ascend_analysis else ""
    events = reverts.events(range_records(cfg, label))

    def answered(e: dict) -> str | None:         # why a feature has to be asked again, None when it does not
        if not e.get("what") or not e.get("category"):
            return "not answered"
        if cfg.has_ascend_analysis and not (e.get("verdict") or e.get("reverted")):
            return "no verdict"
        rec = read_json(rdir / f"{e['id']}.json") or {}
        if (rec.get("provenance") or {}).get("analysis_version") != ANALYSIS_VERSION:
            return f"made by analysis version {(rec.get('provenance') or {}).get('analysis_version')}"
        return None

    entries = index["features"] + index.get("reverted", [])
    todo = [e for e in entries if force or answered(e)]
    stats = {"features": len(entries), "analyzed": 0, "skipped": len(entries) - len(todo), "failed": []}
    print(f"  [analyze] {len(todo)} of {len(entries)} features to answer", flush=True)

    def one(entry: dict):
        rec = read_json(rdir / f"{entry['id']}.json")
        try:
            return entry, rec, analyze_feature(cfg, rec, recs, events), None
        except (LLMError, ValueError) as exc:
            return entry, rec, None, str(exc)[:200]

    by_id = {e["id"]: e for e in entries}
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(todo)))) as ex:
        for entry, rec, out, error in ex.map(one, todo):           # written as each answer comes in
            if out is None:
                stats["failed"].append(f"{rec['id']} {rec['name']}: {error}")
                continue
            if out.get("reverted"):                       # a reverted attempt drops any earlier verdict
                for k in ("verdict", "verdict_reason", "impact", "adaptation"):
                    rec[k] = None
            rec.update(out)
            rec["provenance"].update({"analyzed_at": now_iso(), "analysis_model": MODEL_PRO, "context": context,
                                      "analysis_version": ANALYSIS_VERSION})
            write_json(rdir / f"{rec['id']}.json", rec)
            by_id[rec["id"]] = index_entry(rec)
            stats["analyzed"] += 1
            print(f"  {rec['id']} {('已回退' if out.get('reverted') else str(out.get('verdict') or '-')):<6} "
                  f"[{out.get('category') or '-'}] {rec['name']}", flush=True)
    index["features"], index["reverted"] = split_reverted([by_id[e["id"]] for e in entries])
    index["vocab"] = index.get("vocab") or vocabulary()
    if isinstance(index.get("stats"), dict):
        index["stats"]["features"] = len(index["features"])
        index["stats"]["reverted"] = len(index["reverted"])
    stats["reverted"] = len(index["reverted"])
    stats["no_category"] = sum(1 for e in index["features"] if not e.get("category"))
    try:
        judged, unanswered = judge_unassigned(cfg, index["other_bucket"], workers=workers, force=force, recs=recs)
    except LLMError as exc:
        judged, unanswered = 0, f"unassigned PRs not judged: {str(exc)[:200]}"
        stats["failed"].append(unanswered)
    else:
        stats["unassigned_judged"], stats["unassigned_unanswered"] = judged, unanswered
    index["analysis_updated_at"] = now_iso()
    if cfg.has_ascend_analysis:                      # what the verdicts were judged against
        m = ascend_context.meta()
        index["ascend"] = {"baseline": ascend_context.baseline_version(), "map_version": ascend_context.ensure_map().get("version"),
                           "commit": m.get("commit"), "commit_date": m.get("commit_date")}
    write_json(rdir / "index.json", index)
    rebuild_all_ranges(cfg)
    from . import export_xlsx
    export_xlsx.export_range(cfg, label)
    if stats["failed"]:
        raise LLMError(f"{len(stats['failed'])} not answered: {stats['failed']}")
    return stats


# --------------------------------------------------------------------------- the unassigned product-code PRs

UNASSIGNED_BATCH = 12


def enrich_other_bucket(cfg: ProjectConfig, bucket: dict, recs: dict[str, dict]) -> None:
    """Backfill card summary / layers / product flag onto ``other_bucket.prs`` so ranges
    materialised before this change gain the same fields without rebuilding every feature."""
    table = cards.layers_for(cfg.name)
    prs = bucket.get("prs") or []
    for it in prs:
        rec = recs.get(it["sha"]) or {}
        card = rec.get("card")
        product = cards.valid_card(card) if rec else (it.get("product") if "product" in it else it.get("layer") != "非产品代码")
        it["product"] = bool(product)
        if product and cards.valid_card(card):
            it["layers"] = [table[k].split("：")[0] for k in card["layers"] if k in table]
            it["layer"] = it["layers"][0] if it["layers"] else it.get("layer") or "其他"
            it["summary"] = card["summary"]
        else:
            it.setdefault("layers", [] if not product else [it["layer"]] if it.get("layer") else [])
            it.setdefault("summary", "")
        it.setdefault("category", None)
        it.setdefault("reason", None)
        it.setdefault("patch_hits", [])
    bucket["product_count"] = sum(1 for p in prs if p.get("product"))
    bucket["non_product_count"] = len(prs) - bucket["product_count"]


def pr_symbol_line(cfg: ProjectConfig, sha: str, ascend_symbols: dict) -> str:
    """One PR's diff identifiers intersected with the Ascend snapshot (never mixed across PRs)."""
    changed = changed_symbols(cfg, [sha])
    if not changed:
        return "   昇腾源码符号对照：diff 中无命名标识符（不会因接口变化编译失败）"
    present = sorted(((n, ascend_symbols[n]) for n in changed if n in ascend_symbols),
                     key=lambda t: (_sym_count(t[1]), -changed[t[0]]))
    if not present:
        return "   昇腾源码符号对照：diff 涉及的符号在昇腾源码中均未出现（无调用点，接口变化不会让昇腾编译失败）"
    return ("   昇腾源码出现过的符号（≤3个文件列路径）："
            + "、".join(_sym_label(n, entry) for n, entry in present[:12])
            + (f"；另有 {len(present) - 12} 个" if len(present) > 12 else ""))


def pr_patch_line(hits: list[dict]) -> str:
    if not hits:
        return "   命中的 Ascend patch 文件：无（不要填 reason=patch）"
    files = "、".join(f"{h['path']}（{', '.join(h['patches'])}）" for h in hits)
    return f"   命中的 Ascend patch 文件：{files}（一律算需要适配）"


def unassigned_prompt(cfg: ProjectConfig, items: list[dict], recs: dict[str, dict], table: dict[str, str],
                      context: str = "", hits_by_sha: dict[str, list[dict]] | None = None,
                      syms_by_sha: dict[str, str] | None = None) -> str:
    """Batch prompt for product-code PRs outside every main feature: category for all projects,
    plus Ascend verdict / reason / verdict_reason (with per-PR patch & symbol evidence) for triton."""
    ascend = cfg.has_ascend_analysis
    lines = []
    for i, it in enumerate(items, 1):
        card = _card_lines(recs.get(it["sha"]) or {}, table)
        lines += [f"[{i}] " + card[0]] + card[1:]
        if ascend:
            lines.append(pr_patch_line((hits_by_sha or {}).get(it["sha"], [])))
            if syms_by_sha and it["sha"] in syms_by_sha:
                lines.append(syms_by_sha[it["sha"]])
    cats = "；".join(f"{code} {label}（{definition}）" for code, (label, definition) in CATEGORIES.items())
    if not ascend:
        return (
            f"下面这些 {cfg.repo} 的产品代码 PR 未归入任何大型主线特性。请逐个判断 category（改动类别）。\n\n"
            f"- category（七选一，填代码）：{cats}。\n\n# PR\n" + "\n".join(lines)
            + '\n\n只输出 JSON：{"judgments": [{"id": 1, "category": "…"}]}'
        )
    reasons = "；".join(f"{code} = {definition}" for code, (label, definition) in REASONS.items())
    return (
        "下面这些上游 Triton 的产品代码 PR 未归入任何大型主线特性（小特性、单点修复、独立清理或破坏性校验）。"
        "请逐个给出改动类别（category）和对昇腾的适配结论。\n\n"
        "# 昇腾上下文（这批 PR 共享的既定事实与区域规则；每条 PR 的 patch 命中与符号对照各自写在 PR 下方）\n"
        + context + "\n\n# PR\n" + "\n".join(lines) + "\n\n"
        f"- category（七选一，填代码）：{cats}。\n"
        "- verdict（三选一，必须明确）：与昇腾无关（只涉及 NVIDIA/AMD 专属代码、昇腾不运行的 ttgir/lowering/sanitizer/Gluon/triton_kernels 等）；"
        "不需要（改动落在昇腾用得到的代码里，合入后无需改昇腾代码，至多验证）；"
        "需要适配（昇腾要改自己的后端、passes、接口调用或 rebase patch）。\n"
        f"- reason：verdict 是需要适配时五选一（填代码：{reasons}）；否则填 null。每条 PR 只看它自己下面列出的 patch 命中：无命中时严禁填 patch。\n"
        "- verdict_reason：一两句话，引用该 PR 的具体改动和昇腾上下文。\n"
        + _CALL_SITE_RULE +
        '\n每个 PR 都要输出，不要遗漏。只输出 JSON：{"judgments": [{"id": 1, "category": "…", "verdict": "…", '
        '"reason": "op | interface | behavior | patch | deps | null", "verdict_reason": "…"}]}'
    )


def parse_judgments(data, n: int, ascend: bool = True) -> dict[int, dict]:
    data = data if isinstance(data, dict) else {}
    out: dict[int, dict] = {}
    for item in data.get("judgments") or []:
        if not isinstance(item, dict):
            continue
        try:
            i = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        if not (1 <= i <= n) or i in out:
            continue
        cat = _one(item.get("category"), 20)
        entry = {"category": cat if cat in CATEGORIES else None}
        if ascend:
            verdict = _one(item.get("verdict"), 20)
            if verdict not in VERDICTS:
                continue
            code = _one(item.get("reason"), 20)
            entry.update({"verdict": verdict, "verdict_reason": _one(item.get("verdict_reason"), WHY_CHARS),
                          "reason": code if (verdict == "需要适配" and code in REASONS) else None})
        elif not entry["category"]:
            continue
        out[i] = entry
    return out


def judge_unassigned(cfg: ProjectConfig, bucket: dict, workers: int = 3, force: bool = False,
                     recs: dict[str, dict] | None = None) -> tuple[int, int]:
    """Batch-analyse every unassigned product-code PR (category + Ascend verdict/reason/patch_hits)
    so "小特性与单点变更" supports the exact same filters and Ascend grouping as main features.
    Missing or invalid items in a batch are re-asked once; patched files are always enforced by script."""
    recs = recs if recs is not None else read_commit_records(cfg.commits_dir)
    enrich_other_bucket(cfg, bucket, recs)
    ascend = cfg.has_ascend_analysis
    context = ascend_context.context_version() if ascend else ""
    todo = [it for it in bucket.get("prs") or []
            if it.get("product") and (
                force or it.get("verdict_version") != OTHER_ANALYSIS_VERSION
                or it.get("context") != context or not it.get("category")
                or (ascend and not it.get("verdict")))]
    if not todo:
        return 0, 0
    table = cards.layers_for(cfg.name)
    cat = ascend_context.patch_catalog() if ascend else {}
    ascend_syms = ascend_context.symbols() if ascend else {}
    paths_of = lambda it: sorted({f["path"] for f in (recs.get(it["sha"]) or {}).get("files", [])})  # noqa: E731
    batches = [todo[i:i + UNASSIGNED_BATCH] for i in range(0, len(todo), UNASSIGNED_BATCH)]
    print(f"  [analyze:other] {len(todo)} unassigned product PRs in {len(batches)} batches", flush=True)

    def _valid(ans: dict | None, hits: list[dict]) -> bool:
        if not ans or not ans.get("category"):
            return False
        if not ascend:
            return True
        v = ans.get("verdict")
        if v not in VERDICTS:
            return False
        if v == "需要适配" and not hits and ans.get("reason") not in (set(REASONS) - {"patch"}):
            return False
        return True

    def run_batch(batch: list[dict]) -> dict[str, dict]:
        hits_by_sha = {it["sha"]: (ascend_context.patched_file_hits(cat, paths_of(it)) if ascend else []) for it in batch}
        syms_by_sha = {it["sha"]: pr_symbol_line(cfg, it["sha"], ascend_syms) for it in batch} if ascend else {}
        shared = (ascend_context.context_block(sorted({p for it in batch for p in paths_of(it)}), cat, include_patches=False)
                  if ascend else "")
        prompt_text = unassigned_prompt(cfg, batch, recs, table, shared, hits_by_sha, syms_by_sha)
        data, _ = chat_json([{"role": "system", "content": _SYSTEM}, {"role": "user", "content": prompt_text}],
                            model=MODEL_PRO, max_tokens=16000, compact=_COMPACT)
        got = parse_judgments(data, len(batch), ascend=ascend)
        # Re-ask once for any dropped PR or false reason=patch / missing reason
        bad = [it for i, it in enumerate(batch, 1) if not _valid(got.get(i), hits_by_sha[it["sha"]])]
        if bad:
            print(f"  [analyze:other] re-asking {len(bad)} PR(s) in batch", flush=True)
            re_text = unassigned_prompt(cfg, bad, recs, table, shared, hits_by_sha, syms_by_sha)
            re_data, _ = chat_json([{"role": "system", "content": _SYSTEM}, {"role": "user", "content": re_text}],
                                   model=MODEL_PRO, max_tokens=12000, compact=_COMPACT)
            re_got = parse_judgments(re_data, len(bad), ascend=ascend)
            by_sha_fix = {it["sha"]: re_got.get(i) for i, it in enumerate(bad, 1) if re_got.get(i)}
        else:
            by_sha_fix = {}
        results: dict[str, dict] = {}
        for i, it in enumerate(batch, 1):
            hits = hits_by_sha[it["sha"]]
            ans = by_sha_fix.get(it["sha"]) or got.get(i) or {}
            if ascend:
                verdict, vreason, why = patch_verdict(ans.get("verdict"), ans.get("verdict_reason") or "没有得到明确的结论",
                                                      hits, ans.get("reason"))
                results[it["sha"]] = {"category": ans.get("category"), "verdict": verdict, "reason": why,
                                      "verdict_reason": vreason, "patch_hits": hits,
                                      "verdict_version": OTHER_ANALYSIS_VERSION, "context": context}
            else:
                results[it["sha"]] = {"category": ans.get("category"), "verdict_version": OTHER_ANALYSIS_VERSION,
                                      "context": context}
        return results

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(batches)))) as ex:
        for res_map in ex.map(run_batch, batches):
            for it in todo:
                if it["sha"] in res_map:
                    it.update(res_map[it["sha"]])
    if ascend:
        ok = sum(1 for it in todo if it.get("verdict") and it.get("category"))
    else:
        ok = sum(1 for it in todo if it.get("category"))
    return ok, len(todo) - ok
