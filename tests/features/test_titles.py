"""Unit tests for title parsing and git rename notation (no network, no LLM)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features.gitutil import rename_target  # noqa: E402
from src.features.titles import infer_area_from_paths, parse_title  # noqa: E402


def test_triton_title_single_and_multi_area():
    p = parse_title("triton", "[Pipeliner] Fix assign latencies (#8628)")
    assert p["area"] == "Pipeliner" and p["areas"] == ["Pipeliner"] and p["pr"] == 8628
    p = parse_title("triton", "[AMD][BACKEND] Add async_copy to Gluon  (#8622)")
    assert p["areas"] == ["AMD", "BACKEND"] and p["desc"] == "Add async_copy to Gluon"
    p = parse_title("triton", "[NVIDIA] [NVIDIA] Double-buffer barriers (#10669)")
    assert p["areas"] == ["NVIDIA", "NVIDIA"] and p["desc"] == "Double-buffer barriers"


def test_triton_title_without_area_or_pr():
    p = parse_title("triton", "fix(autotuner): keep one config")
    assert p["area"] is None and p["pr"] is None and p["desc"].startswith("fix(autotuner)")
    p = parse_title("triton", "Bump version (#12)")
    assert p["pr"] == 12 and p["area"] is None
    # where the title has no tag, the files say where the change lives
    assert infer_area_from_paths(["lib/Analysis/a.cpp", "lib/Analysis/b.cpp", "python/triton/x.py"]) == "lib/Analysis"
    assert infer_area_from_paths(["third_party/ascend/backend/x.py"]) == "Ascend/backend"
    assert infer_area_from_paths([]) is None


def test_ascend_title_with_type_and_backport():
    p = parse_title("triton-ascend", "[dtype](feat) hifloat8 support (#3452)")
    assert p == {"area": "dtype", "areas": ["dtype"], "type": "feat", "desc": "hifloat8 support",
                 "pr": 3452, "backport_pr": None}
    p = parse_title("triton-ascend", "[ssbuffer](fix) fix accuracy (#3496) (#3521)")
    assert p["type"] == "fix" and p["pr"] == 3496 and p["backport_pr"] == 3521
    p = parse_title("triton-ascend", "!1790 merge sn into main")
    assert p["area"] is None and p["pr"] is None and p["desc"] == "!1790 merge sn into main"


def test_rename_target():
    assert rename_target("a/b.c") == "a/b.c"
    assert rename_target("lib/{old => new}.cpp") == "lib/new.cpp"
    assert rename_target("dir/{old => new}/file.h") == "dir/new/file.h"
    assert rename_target("old/path => new/path") == "new/path"
    assert rename_target('"x/{a => b}/c"') == "x/b/c"
