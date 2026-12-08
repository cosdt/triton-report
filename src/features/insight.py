"""Stage 5b of the feature pipeline: what each feature did, in which steps, and what it
means for Ascend.

For every feature of a materialised range one call reads the cards of its members in date
order and adds to the feature record:

* ``what``       one sentence: the thing that was done
* ``steps``      the steps, in time order, each naming the PRs that did it
* ``one_thing``  "是", or what is mixed into the feature -- the test a feature has to pass
                 (docs/design/02c), asked again here because this is where the members are
                 read as a whole
* for triton only: ``verdict`` -- 需要适配 / 不需要 / 与昇腾无关, one answer, never "maybe" --
                 with ``verdict_reason``, and for 需要适配 an ``impact`` and an ``adaptation``

The model is given the facts ``ascend_context`` holds: the layout of triton-ascend, the
hand-written path rules the feature triggers, the upstream files it touches that an Ascend
patch also modifies, and the upstream version the Ascend checkout is based on.

The unassigned PRs flagged breaking (phase-1 label) get a verdict of their own, so that
nothing a downstream backend has to know about is lost by being "not a feature".
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor

from . import analysis, ascend_context, cards
from .config import MODEL_PRO, ProjectConfig
from .llm import LLMError, chat_json
from .materialize import ANALYSIS_VERSION, index_entry, rebuild_all_ranges
from .store import now_iso, read_commit_records, read_json, write_json

VERDICTS = ("需要适配", "不需要", "与昇腾无关")
LEVEL_OF = {"与昇腾无关": ("none",), "不需要": ("low",), "需要适配": ("medium", "high")}
EFFORTS = ("S", "M", "L")
RISKS = ("low", "medium", "high")
KINDS = ("code", "interface", "patch")      # what a needed adaptation mainly is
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
    "  - 需要适配：昇腾要改自己的后端、passes 或 patch 才能跟上：新增 op / API 要补实现，昇腾依赖的接口变了要跟着改，"
    "昇腾 patch 改过的上游文件变了要 rebase，默认行为变了。\n"
    "- verdict_reason：一两句话，引用这个特性里的具体改动和给出的昇腾上下文。\n"
    "- 这个特性改动的上游文件里，被 Ascend patch 直接修改的（上下文最后列出的那些），一律算需要适配；"
    "除此之外没有别的适配工作时，kind 写 patch。\n"
    "- 判不准时问自己：昇腾合入这批上游代码、自己一行不改，昇腾上的对应测试或行为会不会与上游不一致或出错。"
    "会 → 需要适配；不会 → 不需要；改动只在昇腾用不到的代码里 → 与昇腾无关。\n"
)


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


def prompt(cfg: ProjectConfig, rec: dict, block: str, context: str = "") -> str:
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
    )
    two = (
        "\n二、对昇腾意味着什么\n" + _VERDICT_RULES +
        "- level：none / low / medium / high，与 verdict 一致（与昇腾无关对应 none，不需要对应 low，"
        "需要适配对应 medium 或 high）。\n"
        "- verdict 是需要适配时，再写 impact 和 adaptation；否则这两项留空（null）。\n"
        "  - impact.rationale；kind（这次适配主要是哪一种：code = 要新增或修改昇腾自己的实现；interface = 昇腾依赖的"
        "上游接口变了，要跟着改；patch = 只是昇腾 patch 改过的上游文件变了，要 rebase patch，不改逻辑）；"
        "affected_components（third_party/ascend/ 下真实存在的文件或目录，照上下文列出的写）；"
        "upstream_interfaces（被改变且昇腾依赖的上游接口 / op / API）；patch_conflict_risk（low / medium / high）；"
        "context_note（与昇腾基线相关的依赖说明，没有就留空）。\n"
        "  - adaptation.effort（S 一人日以内，M 数人到两周，L 更多）；steps（每步 title、files、detail）；"
        "tests（要跑或要补的测试）；risks。\n"
    )
    body = (f"\n# 特性\n名称：{rec['name']}\n定义：{rec['definition']}\n"
            f"成员数：{len(rec['commits'])}；主要的层：{', '.join(rec.get('layers') or [])}；"
            f"涉及的主要目录：{', '.join(rec.get('paths') or [])}\n\n"
            "# 成员 PR 的卡片（按时间）\n" + block + "\n\n")
    if not cfg.has_ascend_analysis:
        return head + one + body + '只输出 JSON：{"what": "…", "steps": ["…"], "one_thing": "是"}'
    schema = ('只输出 JSON：{"what": "…", "steps": ["…"], "one_thing": "是", '
              '"verdict": "需要适配 | 不需要 | 与昇腾无关", "verdict_reason": "…", "level": "none | low | medium | high", '
              '"impact": {"rationale": "…", "kind": "code | interface | patch", "affected_components": ["…"], "upstream_interfaces": ["…"], '
              '"patch_conflict_risk": "low | medium | high", "context_note": ""}, '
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


def coerce(data, ascend: bool = True, exists=None) -> dict:
    """The model's answer as stored.  Raises ``ValueError`` when a required answer is
    missing or not one of the allowed values -- an unclear verdict is not accepted.
    ``exists`` (a path test) drops Ascend components the model made up."""
    data = data if isinstance(data, dict) else {}
    out = {"what": _one(data.get("what")), "steps": _list(data.get("steps"), MAX_STEPS, STEP_CHARS),
           "one_thing": _one(data.get("one_thing"), 200) or "是"}
    if len(out["what"]) < 8 or not out["steps"]:
        raise ValueError("what 或 steps 缺失")
    if not ascend:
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
    kind = _one(imp.get("kind"), 20)
    out.update({
        "verdict": verdict, "verdict_reason": _one(data.get("verdict_reason"), WHY_CHARS),
        "impact": None if verdict == "与昇腾无关" else {
            "level": level, "rationale": _one(imp.get("rationale")),
            "kind": kind if kind in KINDS else None,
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


def patch_verdict(verdict: str | None, reason: str, hits: list[dict]) -> tuple[str | None, str, str | None]:
    """The same rule for a single PR outside every feature: ``(verdict, reason, kind)``."""
    if not hits:
        return verdict, reason, None
    if verdict == "需要适配":
        return verdict, reason, "patch"
    own = f"模型只看改动本身时判的是「{verdict}」：{reason}" if verdict and reason and not reason.startswith("没有得到") else ""
    return "需要适配", _patch_reason(hits) + ((" " + own) if own else ""), "patch"


def settle_patch(out: dict, hits: list[dict]) -> dict:
    """A feature that changes an upstream file an Ascend patch also modifies needs that patch
    rebased, whatever the model said about Ascend: that is an adaptation, of the patch kind.
    Decided here and not by the model, which was not consistent about it (three features with
    such a file were called irrelevant in one run and the same feature flipped between runs)."""
    imp = dict(out["impact"]) if out.get("impact") else {}
    if not hits:
        if imp.get("kind") == "patch":            # nothing patched was changed: that was not the reason
            imp["kind"] = None
        out["impact"] = imp or None
        return out
    imp["patch_hits"] = hits
    if out["verdict"] == "需要适配":
        imp.setdefault("kind", None)
        if imp["kind"] not in KINDS:
            imp["kind"] = "patch"
        out["impact"] = imp
        return out
    reason = _patch_reason(hits)
    own = out["verdict_reason"] or imp.get("rationale") or ""
    out["verdict"], out["verdict_reason"] = "需要适配", reason
    imp.update({
        "level": "medium",
        "kind": imp["kind"] if imp.get("kind") in KINDS else "patch",
        "rationale": ((own + " ") if own else "") + reason,      # what the model itself found, kept next to the fact
        "affected_components": imp.get("affected_components") or [PATCH_DIR],
        "upstream_interfaces": imp.get("upstream_interfaces") or [h["path"] for h in hits],
        "patch_conflict_risk": imp.get("patch_conflict_risk") or "medium",
        "context_note": imp.get("context_note", "")})
    out["impact"] = imp
    out["adaptation"] = out.get("adaptation") or {"effort": "S", "steps": [dict(_REBASE_STEP)], "tests": [], "risks": []}
    return out


def analyze_feature(cfg: ProjectConfig, rec: dict, recs: dict[str, dict], context: str = "") -> dict:
    """One feature: the answer to its members' cards.  An invalid answer is asked for once
    more; a second invalid one is raised (``ValueError``)."""
    ascend = cfg.has_ascend_analysis
    paths = member_paths(rec, recs)
    context = context or (ascend_context.context_block(paths) if ascend else "")
    messages = [{"role": "system", "content": _SYSTEM},
                {"role": "user", "content": prompt(cfg, rec, feature_block(rec, recs, cards.layers_for(cfg.name)), context)}]
    known = ascend_context.exists if ascend else None
    hits = ascend_context.patched_file_hits(ascend_context.patch_catalog(), paths) if ascend else []
    data, _ = chat_json(messages, model=MODEL_PRO, max_tokens=MAX_TOKENS, compact=_COMPACT)
    try:
        return settle_patch(coerce(data, ascend, known), hits)
    except ValueError as exc:
        print(f"  {rec['id']}: re-asked ({exc})", flush=True)
        again = messages + [{"role": "user", "content": f"上一次的回答有问题：{exc}。请按要求重新输出完整的 JSON，结论必须明确。"}]
        data, _ = chat_json(again, model=MODEL_PRO, max_tokens=MAX_TOKENS, compact=_COMPACT)
        return settle_patch(coerce(data, ascend, known), hits)


def run_analysis(cfg: ProjectConfig, label: str, workers: int = 3, force: bool = False) -> dict:
    """Fill what / steps / verdict (and impact, adaptation) for every feature of a range that
    lacks them.  Features that cannot be answered are reported at the end, after the others
    have been written."""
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

    def answered(e: dict) -> bool:              # has what / verdict, made by the current prompt
        if not e.get("what") or (cfg.has_ascend_analysis and not e.get("verdict")):
            return False
        return ((read_json(rdir / f"{e['id']}.json") or {}).get("provenance") or {}).get("analysis_version") == ANALYSIS_VERSION

    todo = [e for e in index["features"] if force or not answered(e)]
    stats = {"features": len(index["features"]), "analyzed": 0, "skipped": len(index["features"]) - len(todo), "failed": []}
    print(f"  [analyze] {len(todo)} of {len(index['features'])} features to answer", flush=True)

    def one(entry: dict):
        rec = read_json(rdir / f"{entry['id']}.json")
        try:
            return entry, rec, analyze_feature(cfg, rec, recs), None
        except (LLMError, ValueError) as exc:
            return entry, rec, None, str(exc)[:200]

    by_id = {e["id"]: e for e in index["features"]}
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(todo)))) as ex:
        for entry, rec, out, error in ex.map(one, todo):           # written as each answer comes in
            if out is None:
                stats["failed"].append(f"{rec['id']} {rec['name']}: {error}")
                continue
            rec.update(out)
            rec["provenance"].update({"analyzed_at": now_iso(), "analysis_model": MODEL_PRO, "context": context,
                                      "analysis_version": ANALYSIS_VERSION})
            write_json(rdir / f"{rec['id']}.json", rec)
            by_id[rec["id"]] = index_entry(rec)
            stats["analyzed"] += 1
            print(f"  {rec['id']} {str(out.get('verdict') or '-'):<6} {rec['name']}", flush=True)
    index["features"] = [by_id[e["id"]] for e in index["features"]]
    try:
        flagged, unanswered = judge_flagged(cfg, index["other_bucket"])
    except LLMError as exc:
        flagged, unanswered = 0, f"flagged PRs not judged: {str(exc)[:200]}"
        stats["failed"].append(unanswered)
    else:
        stats["flagged"], stats["flagged_unanswered"] = flagged, unanswered
    index["analysis_updated_at"] = now_iso()
    if cfg.has_ascend_analysis:                      # what the verdicts were judged against
        m = ascend_context.meta()
        index["ascend"] = {"baseline": ascend_context.baseline_version(), "map_version": ascend_context.ensure_map().get("version"),
                           "commit": m.get("commit"), "commit_date": m.get("commit_date")}
    write_json(rdir / "index.json", index)
    rebuild_all_ranges(cfg)
    if stats["failed"]:
        raise LLMError(f"{len(stats['failed'])} not answered: {stats['failed']}")
    return stats


# --------------------------------------------------------------------------- the flagged unassigned PRs

def flag_prompt(items: list[dict], recs: dict[str, dict], table: dict[str, str], context: str) -> str:
    lines = []
    for i, it in enumerate(items, 1):
        card = _card_lines(recs.get(it["sha"]) or {}, table)
        lines += [f"[{i}] " + card[0]] + card[1:]
    return (
        "下面这些上游 Triton 的 PR 不属于任何特性，但改了产品代码并带破坏性变更。请逐个判断它对昇腾意味着什么。\n\n"
        "# 昇腾上下文\n" + context + "\n\n# PR\n" + "\n".join(lines) + "\n\n"
        "verdict 三选一，必须明确：与昇腾无关（只涉及昇腾没有的硬件）、不需要（合入上游代码即可，至多验证）、"
        "需要适配（昇腾要改自己的后端、passes 或 patch）。verdict_reason 用一两句话，引用具体改动。\n\n"
        '只输出 JSON：{"judgments": [{"id": 1, "verdict": "…", "verdict_reason": "…"}]}'
    )


def parse_judgments(data, n: int) -> dict[int, dict]:
    data = data if isinstance(data, dict) else {}
    out: dict[int, dict] = {}
    for item in data.get("judgments") or []:
        if not isinstance(item, dict):
            continue
        try:
            i = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        verdict = _one(item.get("verdict"), 20)
        if 1 <= i <= n and i not in out and verdict in VERDICTS:
            out[i] = {"verdict": verdict, "verdict_reason": _one(item.get("verdict_reason"), WHY_CHARS)}
    return out


def judge_flagged(cfg: ProjectConfig, bucket: dict) -> tuple[int, int]:
    """Give every breaking PR outside the features its verdict, written onto the bucket's
    entries.  Returns ``(with a verdict, still without one)``; one call, no re-ask -- a PR
    left without an answer is reported, not guessed.  A PR that changes an Ascend-patched
    upstream file needs adaptation whatever the model said."""
    todo = [it for it in bucket.get("prs") or []
            if it.get("breaking") and (not it.get("verdict") or it.get("verdict_version") != ANALYSIS_VERSION)]
    if not todo or not cfg.has_ascend_analysis:       # only the project analysed against Ascend judges them
        return 0, 0
    recs = read_commit_records(cfg.commits_dir)
    cat = ascend_context.patch_catalog()
    paths_of = lambda it: sorted({f["path"] for f in (recs.get(it["sha"]) or {}).get("files", [])})  # noqa: E731
    context = ascend_context.context_block(sorted({p for it in todo for p in paths_of(it)}))
    data, _ = chat_json([{"role": "system", "content": _SYSTEM},
                         {"role": "user", "content": flag_prompt(todo, recs, cards.layers_for(cfg.name), context)}],
                        model=MODEL_PRO, max_tokens=8000, compact=_COMPACT)
    got = parse_judgments(data, len(todo))
    for i, it in enumerate(todo, 1):
        answer = got.get(i) or {"verdict": None, "verdict_reason": "没有得到明确的结论"}
        verdict, reason, kind = patch_verdict(answer["verdict"], answer["verdict_reason"],
                                              ascend_context.patched_file_hits(cat, paths_of(it)))
        it.update({"verdict": verdict, "verdict_reason": reason, "kind": kind, "verdict_version": ANALYSIS_VERSION})
    return sum(1 for it in todo if it["verdict"]), sum(1 for it in todo if not it["verdict"])
