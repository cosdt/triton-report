"""Project configurations and shared paths for the feature pipeline."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("FR_DATA_DIR", REPO_ROOT / "data"))


@dataclass(frozen=True)
class ProjectConfig:
    """A monitored upstream repository."""

    name: str                 # directory name under data/projects/
    repo: str                 # GitHub owner/name
    clone: Path               # local source checkout used for git operations
    remote: str               # remote whose main branch we monitor (e.g. "upstream")
    main_branch: str
    has_ascend_analysis: bool  # triton: impact + adaptation; triton-ascend: features only

    @property
    def main_ref(self) -> str:
        return f"{self.remote}/{self.main_branch}"

    @property
    def data_dir(self) -> Path:
        return DATA_DIR / "projects" / self.name

    @property
    def upstream_dir(self) -> Path:
        return self.data_dir / "upstream"

    @property
    def commits_dir(self) -> Path:
        return self.upstream_dir / "commits"

    @property
    def features_dir(self) -> Path:
        return self.data_dir / "features"

    @property
    def releases_file(self) -> Path:
        return self.upstream_dir / "releases.json"

    @property
    def assignments_file(self) -> Path:
        return self.features_dir / "_assignments.json"

    @property
    def catalog_file(self) -> Path:
        return self.features_dir / "_catalog.json"


def _clone_path(env: str, default: str) -> Path:
    return Path(os.environ.get(env, default)).expanduser()


TRITON = ProjectConfig(
    name="triton",
    repo="triton-lang/triton",
    clone=_clone_path("TRITON_REPO_PATH", "/home/zhudada/project/triton"),
    remote="upstream",
    main_branch="main",
    has_ascend_analysis=True,
)

TRITON_ASCEND = ProjectConfig(
    name="triton-ascend",
    repo="triton-lang/triton-ascend",
    clone=_clone_path("TRITON_ASCEND_REPO_PATH", "/home/zhudada/project/triton-ascend"),
    remote="upstream",
    main_branch="main",
    has_ascend_analysis=False,
)

# The Ascend backend that triton features are analysed against.
ASCEND_CLONE = _clone_path("TRITON_ASCEND_REPO_PATH", "/home/zhudada/project/triton-ascend")
ASCEND_DATA_DIR = DATA_DIR / "ascend"
VIEWS_DIR = DATA_DIR / "views"

PROJECTS: dict[str, ProjectConfig] = {p.name: p for p in (TRITON, TRITON_ASCEND)}


def get_project(name: str) -> ProjectConfig:
    try:
        return PROJECTS[name]
    except KeyError as exc:
        raise SystemExit(f"unknown project {name!r}; known: {sorted(PROJECTS)}") from exc


# LLM settings (OpenAI-compatible chat/completions endpoint).
# The feature pipeline has its own optional provider variables (FR_LLM_*) so it can
# run on a different endpoint than the legacy per-commit pipeline, which reads
# LLM_API_KEY / LLM_API_BASE / LLM_MODEL.  Unset -> fall back to the shared ones.
LLM_API_KEY_ENV = "FR_LLM_API_KEY" if os.environ.get("FR_LLM_API_KEY", "").strip() else "LLM_API_KEY"
LLM_API_BASE = (os.environ.get("FR_LLM_API_BASE") or os.environ.get("LLM_API_BASE")
                or "https://api.deepseek.com").rstrip("/")
MODEL_PHASE1 = os.environ.get("FR_MODEL_PHASE1", "deepseek-v4-flash")   # cheap, bulk
MODEL_PRO = os.environ.get("FR_MODEL_PRO", "deepseek-v4-pro")          # clustering / analysis
