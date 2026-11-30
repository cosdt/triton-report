"""Feature analysis for triton: Ascend impact + adaptation plan per feature.

Retrieval-then-generate (docs/design/02 §5): the feature's commits (with
bounded diff excerpts), the aggregated Phase-1 interfaces, and the Ascend
context (map + patch-conflict hits + retrieved slices) go into one pro-model
call that returns structured impact / adaptation / summary fields.
"""
from __future__ import annotations

from . import ascend_context, gitutil
from .config import MODEL_PRO, ProjectConfig
from .llm import LLMError, chat_json
from .store import now_iso, read_json, write_json

LEVELS = ["none", "low", "medium", "high"]
EFFORTS = ["S", "M", "L"]
RISKS = ["low", "medium", "high"]

_SYSTEM = ("你是 triton-ascend（Triton 的昇腾 NPU 后端）的资深维护者，熟悉上游 Triton 编译器与 "
           "triton-ascend 的 patch 机制。你的判断要具体、可执行、不空泛。只输出 JSON。")


def _commits_block(cfg: ProjectConfig, rec: dict, recs: dict[str, dict], max_commits: int = 14,
                   diff_lines: int = 40) -> str:
    lines = []
    for i, c in enumerate(rec["commits"]):
        r = recs.get(c["sha"])
        if not r:
            continue
        p1 = r.get("phase1") or {}
        head = (f"{i + 1}. [{c['role']}] {r['title']}  ({r.get('date')}, #{r.get('pr')}, "
                f"area={r.get('area')}, cat={p1.get('category')}, ascend={p1.get('ascend_relevance')})")
        lines.append(head)
        if p1.get("intent"):
            lines.append(f"   intent: {p1['intent']}")
        if p1.get("touched_interfaces"):
            lines.append(f"   interfaces: {', '.join(p1['touched_interfaces'][:6])}")
        if c["role"] == "core" and i < max_commits and cfg.name == "triton":
            diff = gitutil.commit_diff(cfg.clone, r["sha"], max_files=4, max_lines_per_file=diff_lines)
            if diff.strip():
                lines.append("   ```diff\n   " + diff.replace("\n", "\n   ")[:3500] + "\n   ```")
    return "\n".join(lines)


def _prompt(rec: dict, commits_block: str, ascend_block: str) -> str:
    return f"""分析下面这个上游 Triton 特性对昇腾后端（triton-ascend，基于上游 3.6.0，通过 third_party/ascend 下的后端、passes 与对上游源码的 patch 实现）的影响，并给出适配方案。

# 特性
名称：{rec['name']}
类别：{rec['kind']}
定义：{rec['summary']}
涉及路径：{', '.join(rec.get('paths', []))}
commit 数：{len(rec['commits'])}（core {sum(1 for c in rec['commits'] if c['role'] == 'core')}）

# 相关 commit
{commits_block}

{ascend_block}

# 输出要求（JSON）
{{
 "summary": "中文，一段话：这个特性是什么、解决了什么问题、对使用 Triton 的开发者意味着什么",
 "impact": {{
   "level": "none | low | medium | high",
   "rationale": "中文，判定依据：引用具体的上游改动和昇腾侧对应组件",
   "affected_components": ["third_party/ascend/... 具体文件或目录"],
   "upstream_interfaces": ["被改变且昇腾依赖的上游接口 / IR op / Python API"],
   "patch_conflict_risk": "low | medium | high",
   "context_note": "可选：与昇腾当前基线（基于上游 3.6.0）相关的依赖说明，例如“依赖 3.7 引入的 X”；没有则空字符串"
 }},
 "adaptation": {{
   "effort": "S | M | L",
   "prerequisites": ["前置需要的其他上游特性或昇腾侧改造，没有则空"],
   "steps": [{{"title": "...", "files": ["third_party/ascend/..."], "detail": "这一步做什么、改哪个函数/类、注意什么"}}],
   "tests": ["python/test/... 或 unittest/... 下要跑或要补的测试"],
   "risks": ["中文，可能出问题的地方"]
 }},
 "confidence": 0.0到1.0
}}

判定口径：
- level none：纯 CUDA/AMD/ROCm/测试/文档，昇腾完全不涉及。low：无需改代码或仅需验证。medium：需修改现有 patch 或新增局部适配代码。high：涉及核心接口变更、与现有 patch 冲突、或需新增 backend 能力。
- effort S ≤ 1 人日；M 数人日至两周；L 超过两周或需跨团队。
- level 为 none 时 adaptation 可为空步骤，但 effort 仍需给出（通常是 S）。
- 文件路径必须是真实存在的 triton-ascend 路径（以上下文中列出的为准），不要编造。
"""


def _coerce(data: dict) -> dict:
    imp = data.get("impact") or {}
    ad = data.get("adaptation") or {}
    level = imp.get("level") if imp.get("level") in LEVELS else "low"
    eff = ad.get("effort") if ad.get("effort") in EFFORTS else "S"
    risk = imp.get("patch_conflict_risk") if imp.get("patch_conflict_risk") in RISKS else "medium"
    steps = []
    for s in ad.get("steps") or []:
        if isinstance(s, dict) and s.get("title"):
            steps.append({"title": str(s["title"]), "files": [str(f) for f in s.get("files", [])][:8],
                          "detail": str(s.get("detail", ""))})
    return {
        "summary": str(data.get("summary") or "").strip(),
        "impact": {
            "level": level, "rationale": str(imp.get("rationale") or "").strip(),
            "affected_components": [str(x) for x in imp.get("affected_components", [])][:12],
            "upstream_interfaces": [str(x) for x in imp.get("upstream_interfaces", [])][:12],
            "patch_conflict_risk": risk,
            "context_note": str(imp.get("context_note") or "").strip(),
        },
        "adaptation": {
            "effort": eff,
            "prerequisites": [str(x) for x in ad.get("prerequisites", [])][:8],
            "steps": steps[:12],
            "tests": [str(x) for x in ad.get("tests", [])][:10],
            "risks": [str(x) for x in ad.get("risks", [])][:8],
            "lessons": [],
        },
        "confidence": round(float(data.get("confidence", 0.7) or 0.7), 2),
    }


def analyze_feature(cfg: ProjectConfig, rec: dict, recs: dict[str, dict]) -> dict:
    paths = sorted({f["path"] for c in rec["commits"] for f in recs.get(c["sha"], {}).get("files", [])})
    interfaces = []
    for c in rec["commits"]:
        for i in (recs.get(c["sha"], {}).get("phase1") or {}).get("touched_interfaces", []):
            if i not in interfaces:
                interfaces.append(i)
    commits_block = _commits_block(cfg, rec, recs)
    ascend_block = ascend_context.render(paths, interfaces)
    data, _ = chat_json([{"role": "system", "content": _SYSTEM},
                         {"role": "user", "content": _prompt(rec, commits_block, ascend_block)}],
                        model=MODEL_PRO, max_tokens=8000)
    out = _coerce(data)  # type: ignore[arg-type]
    out["impact"]["confidence"] = out.pop("confidence")
    return out


def run_feature_analysis(cfg: ProjectConfig, label: str, force: bool = False) -> dict:
    """Fill impact / adaptation / summary for every feature of a range lacking them."""
    if not cfg.has_ascend_analysis:
        raise SystemExit("feature analysis (impact/adaptation) only applies to triton")
    from .store import read_commit_records
    recs = read_commit_records(cfg.commits_dir)
    rdir = cfg.features_dir / "ranges" / label
    index = read_json(rdir / "index.json")
    if not index:
        raise SystemExit(f"no index.json for range {label}; run `cluster` first")
    stats = {"features": len(index["features"]), "analyzed": 0, "skipped": 0, "failed": 0}
    for entry in index["features"]:
        path = rdir / f"{entry['id']}.json"
        rec = read_json(path)
        if not rec:
            continue
        if rec.get("impact") and not force:
            stats["skipped"] += 1
            continue
        try:
            out = analyze_feature(cfg, rec, recs)
        except LLMError as exc:
            print(f"  {entry['id']} failed: {exc}", flush=True)
            stats["failed"] += 1
            continue
        rec["summary"] = out["summary"] or rec.get("summary")
        rec["impact"] = out["impact"]
        rec["adaptation"] = out["adaptation"]
        rec.setdefault("provenance", {})["analyzed_at"] = now_iso()
        rec["provenance"]["analysis_model"] = MODEL_PRO
        write_json(path, rec)
        entry["impact_level"] = out["impact"]["level"]
        entry["effort"] = out["adaptation"]["effort"]
        entry["summary"] = rec["summary"]
        stats["analyzed"] += 1
        print(f"  {entry['id']} {out['impact']['level']:<6} {out['adaptation']['effort']}  {rec['name']}",
              flush=True)
    index["analysis_updated_at"] = now_iso()
    write_json(rdir / "index.json", index)
    return stats
