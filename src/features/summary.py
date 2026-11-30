"""summary stage: a readable paragraph per feature (triton-ascend; also fills in
for triton features whose impact analysis has not run yet).

Docs/design/03 §6: triton-ascend skips impact/adaptation, so its feature
records only get a one-line definition from clustering; this stage turns that
into a short human summary of what the feature is and why it matters.
"""
from __future__ import annotations

from .config import MODEL_PRO, ProjectConfig
from .feature_analysis import _commits_block
from .llm import LLMError, chat_json
from .store import now_iso, read_commit_records, read_json, write_json

_SYSTEM = "你是 Triton / triton-ascend 项目的变更分析助手，擅长把一组 commit 归纳成一段清晰的说明。只输出 JSON。"


def _prompt(cfg: ProjectConfig, rec: dict, commits_block: str) -> str:
    return f"""概括下面这个特性（{cfg.repo}）。

名称：{rec['name']}
类别：{rec['kind']}
初步定义：{rec.get('summary') or ''}
commit 数：{len(rec['commits'])}

{commits_block}

要求：写一段 2~5 句的中文说明：这个特性是什么、解决了什么问题、对使用 {cfg.repo} 的开发者意味着什么（如有新 API 或用法变化请点明）。不要罗列 commit，不要夸大。
输出 JSON：{{"summary": "..."}}"""


def summarize_feature(cfg: ProjectConfig, rec: dict, recs: dict[str, dict]) -> str:
    data, _ = chat_json([{"role": "system", "content": _SYSTEM},
                         {"role": "user", "content": _prompt(cfg, rec, _commits_block(cfg, rec, recs))}],
                        model=MODEL_PRO, max_tokens=1500)
    return str((data or {}).get("summary") or "").strip()  # type: ignore[union-attr]


def run_summaries(cfg: ProjectConfig, label: str, force: bool = False, min_len: int = 80) -> dict:
    recs = read_commit_records(cfg.commits_dir)
    rdir = cfg.features_dir / "ranges" / label
    index = read_json(rdir / "index.json")
    if not index:
        raise SystemExit(f"no index.json for range {label}")
    stats = {"features": len(index["features"]), "written": 0, "skipped": 0, "failed": 0}
    for entry in index["features"]:
        path = rdir / f"{entry['id']}.json"
        rec = read_json(path)
        if not rec:
            continue
        if not force and len(rec.get("summary") or "") >= min_len:
            stats["skipped"] += 1
            continue
        try:
            text = summarize_feature(cfg, rec, recs)
        except LLMError as exc:
            print(f"  {entry['id']} failed: {exc}", flush=True)
            stats["failed"] += 1
            continue
        if text:
            rec["summary"] = text
            rec.setdefault("provenance", {})["summarized_at"] = now_iso()
            write_json(path, rec)
            entry["summary"] = text
            stats["written"] += 1
    index["summaries_updated_at"] = now_iso()
    write_json(rdir / "index.json", index)
    return stats
