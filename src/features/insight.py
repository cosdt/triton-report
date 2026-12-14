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
                 with ``verdict_reason``; for 需要适配 an ``impact`` whose ``reasons`` are the
                 upstream modules Ascend has to follow (``vocab.REASONS``, several per feature)
                 and an ``adaptation`` whose steps each say what they do.  The reasons are not
                 chosen by the model: ``settle_patch`` reads them off the steps that change
                 Ascend's code, and a feature that only needs its patch applied again is ``patch``.

The model is given the facts ``ascend_context`` holds: the layout of triton-ascend, the
hand-written path rules the feature triggers, the upstream files it touches that an Ascend
patch also modifies, the upstream version the Ascend snapshot is based on, and the names the
change touches that occur in the Ascend sources -- an interface change only counts where
Ascend has a call site, and the model cannot see call sites unless they are shown.

The product-code PRs outside every feature get a verdict of their own in batches, so that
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
from .vocab import CATEGORIES, KINDS, MODULES, REASONS, is_unused, modules_of, vocabulary

VERDICTS = ("需要适配", "不需要", "与昇腾无关")
LEVEL_OF = {"与昇腾无关": ("none",), "不需要": ("low",), "需要适配": ("medium", "high")}
EFFORTS = ("S", "M", "L")
RISKS = ("low", "medium", "high")
PATCH_DIR = "third_party/ascend/patch"
_PATCH_REASON = "改动了被 Ascend patch 直接修改的上游文件：{files}。合入时要 rebase patch。"
_REBASE_STEP = {"title": "rebase Ascend patch", "kind": "patch", "module": None, "files": [PATCH_DIR],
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
    "lowering 和分析（见上下文的编译流程），Gluon、上游 sanitizer、算子库（下面“昇腾不用的代码”列了目录），或是纯测试、文档、CI。\n"
    "  - 不需要：改动落在昇腾用得到的代码里（前端语言、运行时、昇腾依赖的接口），昇腾合入后就能用，不用改自己的代码，"
    "至多做验证。\n"
    "  - 需要适配：昇腾要改自己的后端、passes 或 patch 才能跟上：新增 op / API 要补实现，昇腾有调用点的接口变了要跟着改，"
    "昇腾 patch 改过的上游文件变了要 rebase，默认行为变了。\n"
    "- verdict_reason：一两句话，引用这个特性里的具体改动和给出的昇腾上下文。\n"
    "- 接口变化算不算需要适配，以“改动涉及的符号与昇腾代码的对照”为准：只有昇腾代码里出现过的、这次定义或签名变了的"
    "函数 / 类，才是昇腾有调用点的接口；昇腾代码里没有出现的名字，昇腾调不到，改名、改签名都不会让昇腾编译失败。"
    "只是包含了同一个头文件、用了同一个分析，不算。\n"
    "- 这个特性改动的上游文件里，被 Ascend patch 直接修改的（上下文最后列出的那些），一律算需要适配。\n"
    "- 判不准时问自己：昇腾合入这批上游代码、自己一行不改，昇腾上的对应测试或行为会不会与上游不一致或出错。"
    "会 → 需要适配；不会 → 不需要；改动只在昇腾用不到的代码里 → 与昇腾无关。\n"
)
_CALL_SITE_RULE = ("- 接口变化算不算需要适配，以“改动涉及的符号与昇腾代码的对照”为准：只有昇腾代码里出现过的、这次定义或"
                   "签名变了的函数 / 类，才是昇腾有调用点的接口；昇腾代码里没有出现的名字，昇腾调不到。只是包含了同一个"
                   "头文件，不算。\n")

_UNUSED_TEXT = ("下面这些昇腾不用，改动只落在这里的，昇腾没有活要干：lib/Dialect/TritonGPU/、lib/Conversion/ 下的 "
                "TritonToTritonGPU / TritonGPUToLLVM / TritonInstrumentToLLVM、lib/Dialect/TritonNvidiaGPU/、lib/Target/、"
                "third_party/nvidia/、third_party/amd/、python/triton_kernels/，以及测试、教程、文档、基准。")

# What the model is told about each module: where it is upstream, and when Ascend has work in it.
# What Ascend has there -- the upstream classes it extends, the files its patch changes -- is
# read off the snapshot by ``module_table``; nothing about the Ascend side is written down here.
_MODULE_NOTES = {
    "language": ("python/triton/language/：core.py 是张量和 op 的 Python 定义，semantic.py 是调用前的语义检查，"
                 "另有 standard.py、math.py、random.py、target_info.py",
                 "tl 的 op、dtype、语义或默认行为新增或改了，昇腾要补实现、改自己 patch 里的语义处理，或同步默认值"),
    "ttir": ("include/triton/Dialect/Triton/IR/ 和 lib/Dialect/Triton/IR/（TritonOps.td、TritonTypes.td、TritonAttrDefs.td、"
             "Ops.cpp、Types.cpp、Traits.cpp 等 op、类型、属性、trait 的定义与 verifier、fold）；"
             "lib/Dialect/Triton/Transforms/ 和 include/triton/Dialect/Triton/Transforms/（TTIR 上的 pass：combine、"
             "reorder_broadcast、loop_unroll、loop_peeling、LICM 等）；lib/Analysis/ 和 include/triton/Analysis/"
             "（AxisInfo、Alias 等分析）；python/src/ir.cc、passes.cc（IR 和 pass 的 Python 绑定）",
             "TTIR 的 op、类型、属性、trait 增删改，或 verifier、fold 的规则变了，昇腾要补或改对这些定义的处理"
             "（lowering、自己的 pass、Python 绑定），或改自己 patch 里的定义；TTIR 上的 pass 或分析的行为、接口、"
             "默认开关变了，昇腾要同步自己的 pass、改调用方式，或改 patch 里的逻辑"),
    "codegen": ("python/triton/compiler/code_generator.py：把 @triton.jit 函数的 Python AST 翻译成 TTIR",
                "AST 到 IR 的生成规则变了（constexpr、控制流、类型处理、新语法），昇腾要改自己的 patch 或 tla 的生成器"),
    "pipeline": ("python/triton/compiler/compiler.py（compile()、各编译阶段的调度、CompiledKernel 的加载与启动）、"
                 "python/triton/compiler/errors.py、python/triton/backends/compiler.py（后端基类 BaseBackend、GPUTarget）",
                 "编译流程、阶段划分、编译选项的传递、CompiledKernel 的行为、编译钩子变了，昇腾要改 backend/compiler.py 或自己的 patch"),
    "autotune": ("python/triton/runtime/autotuner.py：Autotuner、Config、autotune、Heuristics",
                 "自动调优的流程、配置、测时方式、回调变了，昇腾要改自己的调优代码或 patch"),
    "jit": ("python/triton/runtime/jit.py（JITFunction：签名特化、参数绑定、启动入口）、cache.py（缓存键、缓存目录）、"
            "_async_compile.py（异步编译）、python/src/specialize.cc（参数特化的 C++ 实现）",
            "特化规则、启动路径、缓存键、钩子变了，昇腾要同步"),
    "driver": ("python/triton/backends/driver.py（DriverBase、GPUDriver）、python/triton/runtime/driver.py（驱动的选择与初始化）、"
               "python/triton/runtime/build.py 和 _allocation.py（运行时编译加载扩展、内存分配器），以及各后端自己的 driver.py 和 launcher",
               "设备管理、模块加载与卸载、启动器的参数封装、内存分配、驱动接口变了，昇腾的 driver / launcher 要跟着改"),
    "tools": ("Proton（third_party/proton/）；解释器（python/triton/runtime/interpreter.py、python/src/interpreter.cc）；"
              "AOT 编译与链接（python/triton/tools/ 的 compile.py、link.py 等）；命令行工具 bin/（triton-opt 等，含方言和 pass 的"
              "注册 RegisterTritonDialects.h）；插件机制（lib/Tools/PluginUtils.cpp、include/triton/Tools/PluginUtils.h）；"
              "Gluon（python/triton/experimental/gluon/、lib/Dialect/Gluon/）；sanitizer（python/triton/experimental/gsan/、"
              "lib/Dialect/TritonInstrument/）；插桩钩子 python/triton/_instrumentation.py",
              "昇腾接入的这些工具，接口或机制变了。只动了 Gluon、上游 sanitizer 而没碰昇腾共用代码的，昇腾没有活"),
    "build": ("LLVM / MLIR 版本（cmake/、scripts/build-llvm-project.sh）；根目录和各目录的 CMakeLists.txt（目标与链接结构）；"
              "C++ / Python 版本要求；Python 扩展的绑定框架（python/src/main.cc，例如 pybind11 换成 nanobind）；"
              "打包（setup.py、pyproject.toml、python/build_helpers.py）；第三方依赖（如 third_party/f2reduce/）",
              "上面任何一项变了，昇腾的构建脚本、CMake patch、绑定或 LLVM patch 要跟着改"),
}
_BASE_MODULE = {"BaseBackend": "pipeline", "GPUDriver": "driver", "DriverBase": "driver",
                "CodeGenerator": "codegen", "InterpreterBuilder": "tools"}
_MAX_PATCHED_LISTED = 8

_STEP_RULES = (
    "- verdict 是需要适配时，adaptation.steps 的每一步都要标 kind（三选一）：\n"
    "  - patch：只是把 Ascend patch 在新版本上重新应用，patch 里的逻辑不改。\n"
    "  - code：昇腾自己的代码、脚本要改，或者 patch 里的逻辑要改。这一步再填 module：跟的是哪个上游模块，单选，"
    "填“昇腾要跟的上游模块”里的代码。\n"
    "  - verify：只验证、跑测试、补测试，不改代码。\n"
    "  昇腾适配的原因标签不用你填，脚本从这些步骤汇总：有 code 步骤，标签就是这些步骤的 module（可以不止一个）；"
    "没有 code 步骤而命中了 patch 文件，标签就是 patch。\n"
    "- module 按昇腾要跟的是哪块功能来判，不按 diff 所在的目录。diff 落在昇腾不用的代码里、但昇腾有对应的实现要跟着改的，"
    "填对应的模块，并在 rationale 里写明昇腾的哪个文件要改。\n"
    "- 只给昇腾真的有活要干的步骤标 code。特性动到了某个模块，但昇腾在那个模块上什么都不用做，不写这一步。\n"
    "- knobs.py、_utils.py、__init__.py 这类公共小文件不单独算模块，按它服务的功能归。\n"
    "- 几个模块都有活，就分几步写，每步一个模块。\n"
    "- 所以：命中了 patch 文件、但昇腾代码不用改，就只有 patch 步骤和 verify 步骤，标签是 patch；"
    "没有命中任何 patch 文件、又没有 code 步骤，就不能是需要适配。不自洽的回答会被退回重问。\n"
)


def module_table(cat: dict | None = None) -> str:
    """The modules Ascend follows, as the model reads them: where each is upstream, what Ascend
    has there (the upstream classes its code extends, the files its patch changes -- both read
    off the snapshot) and when Ascend has work in it; then the ``patch`` case."""
    cat = cat or ascend_context.patch_catalog()
    patched = ascend_context.patched_by_module(cat)
    derived: dict[str, list[tuple[str, str, str]]] = {}
    for base, subs in ascend_context.derived_classes().items():
        derived.setdefault(_BASE_MODULE.get(base, ""), []).extend((name, base, path) for name, path in subs)
    lines = ["下面是昇腾要跟的上游模块。每个模块写三样：上游在哪、昇腾这边有什么、什么情况下昇腾在这个模块上有活要干。"]
    for code in MODULES:
        where, work = _MODULE_NOTES[code]
        have = [f"昇腾的 {name}（{path}）继承上游的 {base}" for name, base, path in derived.get(code, [])]
        files = patched.get(code, [])
        if files:
            have.append("Ascend patch 在这里改了 " + "、".join(files[:_MAX_PATCHED_LISTED])
                        + (f" 等 {len(files)} 个文件" if len(files) > _MAX_PATCHED_LISTED else ""))
        lines.append(f"- {code}（{REASONS[code][0]}）\n  上游：{where}\n"
                     f"  昇腾：{'；'.join(have) or '见“昇腾上下文”里的既定事实和目录'}\n  有活要干：{work}")
    lines.append(f"- patch（{REASONS['patch'][0]}）：{REASONS['patch'][1]}（上下文对不上），至多跑测试确认。")
    return "\n".join(lines)


def modules_line(paths: list[str]) -> str:
    """Which modules the feature's files lie in, by path.  A hint for the model: a module is
    chosen by what Ascend has to follow, not by the directory a diff sits in."""
    code = [p for p in paths if not any(x in p for x in _NOT_PRODUCT)]
    touched = modules_of(code)
    unused = sum(1 for p in code if is_unused(p))
    named = "、".join(f"{REASONS[m][0]}（{len(fs)} 个文件）" for m, fs in touched.items()) or "没有任何模块的文件"
    return (f"按改动文件的路径看，这个特性动到的模块：{named}；落在昇腾不用的代码里的文件 {unused} 个。"
            "这只是提示：模块按昇腾要跟的是哪块功能来判，不按文件的目录；动到了某个模块，不代表昇腾在上面有活。")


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


def prompt(cfg: ProjectConfig, rec: dict, block: str, context: str = "", reverts_text: str = "",
           paths: list[str] | None = None) -> str:
    """The question for one feature: part one for every project, part two where the project
    is analysed against Ascend.  ``paths`` are the files its members changed; when given, the
    modules they lie in are pointed out to the model."""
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
        "  - impact.rationale；affected_components（third_party/ascend/ 下真实存在的文件或目录，照上下文列出的写）；"
        "upstream_interfaces（被改变且昇腾有调用点的上游接口 / op / API）；patch_conflict_risk（low / medium / high）；"
        "context_note（与昇腾基线相关的依赖说明，没有就留空）。\n"
        "  - adaptation.effort（S 一人日以内，M 数人到两周，L 更多）；steps（每步 title、kind、module、files、detail）；"
        "tests（要跑或要补的测试）；risks。\n"
        + _STEP_RULES +
        "\n# 昇腾要跟的上游模块\n" + module_table() + "\n\n# 昇腾不用的代码\n" + _UNUSED_TEXT + "\n"
    )
    body = (f"\n# 特性\n名称：{rec['name']}\n定义：{rec['definition']}\n"
            f"成员数：{len(rec['commits'])}；主要的层：{', '.join(rec.get('layers') or [])}；"
            f"涉及的主要目录：{', '.join(rec.get('paths') or [])}\n"
            + (modules_line(paths) + "\n" if paths else "")
            + "\n# 成员 PR 的卡片（按时间）\n" + block + "\n\n")
    common = '"what": "…", "steps": ["…"], "one_thing": "是", "category": "…", "reverted": false, "revert_note": ""'
    if not cfg.has_ascend_analysis:
        return head + one + body + "只输出 JSON：{" + common + "}"
    schema = ('只输出 JSON：{' + common +
              ', "verdict": "需要适配 | 不需要 | 与昇腾无关", "verdict_reason": "…", "level": "none | low | medium | high", '
              '"impact": {"rationale": "…", "affected_components": ["…"], '
              '"upstream_interfaces": ["…"], "patch_conflict_risk": "low | medium | high", "context_note": ""}, '
              '"adaptation": {"effort": "S | M | L", "steps": [{"title": "…", "kind": "patch | code | verify", '
              f'"module": "{" | ".join(MODULES)}（kind 为 code 时填，否则空字符串）", "files": ["…"], "detail": "…"}}], '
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


def _step(s: dict) -> dict:
    """One adaptation step as stored: what it does (``kind``), the one upstream module it
    follows when it changes code, and the text the model wrote."""
    kind = _one(s.get("kind"), 12).lower()
    module = _one(s.get("module"), 20).lower()
    return {"title": _one(s.get("title"), 120), "kind": kind if kind in KINDS else None,
            "module": module if module in MODULES else None,
            "files": _list(s.get("files"), 8, 160), "detail": _one(s.get("detail"), 400)}


def coerce(data, ascend: bool = True, exists=None) -> dict:
    """The model's answer as stored.  Raises ``ValueError`` when a required answer is missing
    or not one of the allowed values -- an unclear verdict is not accepted.  ``exists`` (a path
    test) drops Ascend components the model made up.  A feature the model calls fully reverted
    gets no verdict: it is not a capability of the release.  The steps keep the kind and module
    the model gave, as they are: whether they fit the verdict and the patched files is judged
    by ``settle_patch``, which needs those files."""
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
    out.update({
        "verdict": verdict, "verdict_reason": _one(data.get("verdict_reason"), WHY_CHARS),
        "impact": None if verdict == "与昇腾无关" else {
            "level": level, "rationale": _one(imp.get("rationale")), "reasons": [],
            "affected_components": [c for c in _list(imp.get("affected_components"), 12) if exists is None or exists(c)],
            "upstream_interfaces": _list(imp.get("upstream_interfaces"), 12),
            "patch_conflict_risk": risk if risk in RISKS else "low",
            "context_note": _one(imp.get("context_note"), 300)},
        "adaptation": None if verdict == "与昇腾无关" else {
            "effort": ad.get("effort") if ad.get("effort") in EFFORTS else ("S" if verdict == "不需要" else "M"),
            "steps": [_step(s) for s in (ad.get("steps") or []) if isinstance(s, dict) and _one(s.get("title"), 120)][:12],
            "tests": _list(ad.get("tests"), 10), "risks": _list(ad.get("risks"), 8)},
    })
    return out


def _patch_reason(hits: list[dict]) -> str:
    return _PATCH_REASON.format(files="、".join(f"{h['path']}（{', '.join(h['patches'])}）" for h in hits))


def _modules_of_steps(steps: list[dict]) -> list[str]:
    """The upstream modules the steps that change Ascend's code follow, each once, in the order
    of the steps.  Raises ``ValueError`` when a step does not say what it does or, for code,
    which module it follows: a step of unknown kind cannot be labelled."""
    for s in steps:
        if s.get("kind") not in KINDS:
            raise ValueError(f"适配步骤「{s.get('title')}」没有标 kind（只能是 patch / code / verify）")
        if s["kind"] == "code" and not s.get("module"):
            raise ValueError(f"要改昇腾代码的步骤「{s['title']}」没有填 module（跟的是哪个上游模块，单选）")
    return list(dict.fromkeys(s["module"] for s in steps if s["kind"] == "code"))


def settle_patch(out: dict, hits: list[dict], strict: bool = True) -> dict:
    """The Ascend label(s) of a feature that needs adaptation, decided here from its steps and
    the patched files -- not chosen by the model, which was not consistent about either (it
    called features ``patch`` whose steps changed Ascend's code, and called a patched file
    irrelevant in one run and the same feature 需要适配 in the next).

    * a step that changes Ascend's code names the upstream module it follows: those modules are
      the labels, several per feature (``impact.reasons``);
    * with no such step, a changed patched file still means adaptation, for ``patch`` alone:
      Ascend's code stays as it is and only the patch has to be applied again.

    An answer that contradicts itself raises ``ValueError`` and is asked for once more
    (``strict``); on that second answer a 需要适配 with no work left to do is read as 不需要,
    which is what that verdict means."""
    if out.get("reverted"):
        return out
    imp = dict(out["impact"]) if out.get("impact") else {}
    ad = out.get("adaptation") if isinstance(out.get("adaptation"), dict) else {}
    steps = list(ad.get("steps") or [])
    if out["verdict"] == "需要适配":
        reasons = _modules_of_steps(steps)
        if not reasons and hits:
            reasons, steps = ["patch"], steps or [dict(_REBASE_STEP)]
        elif not reasons:
            if strict:
                raise ValueError("没有改动任何被 Ascend patch 修改的上游文件，适配步骤里也没有要改昇腾代码的步骤，"
                                 "不能是需要适配；请核对是不是不需要或与昇腾无关")
            out["verdict"] = "不需要"
            out["verdict_reason"] = " ".join(x for x in (
                out.get("verdict_reason"), "脚本更正：没有要改昇腾代码的步骤，也没有 patch 命中，按定义属于不需要。") if x)
            imp["level"] = "low"
            reasons = []
    elif not hits:
        if strict and any(s.get("kind") == "code" for s in steps):
            raise ValueError(f"结论是「{out['verdict']}」，适配步骤里却写了要改昇腾代码的步骤（kind = code）；"
                             "请统一：要么是需要适配并给每一步标对 kind / module，要么去掉 code 步骤")
        return out
    else:                                   # a patched file changed: adaptation, whatever the model said
        steps = [s for s in steps if s.get("kind") in KINDS]
        reasons = _modules_of_steps(steps) or ["patch"]
        if not any(s["kind"] == "patch" for s in steps):
            steps.append(dict(_REBASE_STEP))
        own = out.get("verdict_reason") or imp.get("rationale") or ""
        reason = _patch_reason(hits)
        out["verdict"], out["verdict_reason"] = "需要适配", reason
        imp.update({
            "level": "medium",
            "rationale": ((own + " ") if own else "") + reason,      # what the model itself found, kept next to the fact
            "affected_components": imp.get("affected_components") or [PATCH_DIR],
            "upstream_interfaces": imp.get("upstream_interfaces") or [h["path"] for h in hits],
            "patch_conflict_risk": imp.get("patch_conflict_risk") or "medium",
            "context_note": imp.get("context_note", "")})
    imp["reasons"] = reasons
    if hits:
        imp["patch_hits"] = hits
        if not imp.get("affected_components"):
            imp["affected_components"] = [PATCH_DIR]
    out["impact"] = imp or None
    if out["verdict"] == "需要适配" and steps != (ad.get("steps") or []):
        ad = dict(ad)
        ad.update({"steps": steps, "effort": ad.get("effort") or "S", "tests": ad.get("tests") or [], "risks": ad.get("risks") or []})
        out["adaptation"] = ad
    return out


def settle_pr(ans: dict, hits: list[dict], strict: bool = True) -> dict:
    """One PR outside every feature, under the same rules as ``settle_patch``.  ``work`` is what
    Ascend has to do for it -- apply the patch again (``patch``), change code (``code``, naming
    one ``module``) or only verify (``verify``).  Returns ``{verdict, verdict_reason, reasons}``."""
    verdict = _one(ans.get("verdict"), 20) or None
    vreason = _one(ans.get("verdict_reason"), WHY_CHARS)
    work, module = _one(ans.get("work"), 12).lower(), _one(ans.get("module"), 20).lower()
    code = module if (work == "code" and module in MODULES) else None
    if verdict == "需要适配":
        if code:
            reasons = [code]
        elif hits:
            reasons = ["patch"]
        elif strict:
            raise ValueError("没有命中任何 Ascend patch 文件，也没有要改昇腾代码的工作，不能是需要适配；请核对是不是不需要或与昇腾无关")
        else:
            verdict = "不需要"
            vreason = f"{vreason} 脚本更正：没有要改昇腾代码的工作，也没有 patch 命中，按定义属于不需要。".strip()
            reasons = []
    elif hits:                               # a patched file changed: adaptation, whatever the model said
        reasons = [code] if code else ["patch"]
        own = f" 模型只看改动本身时判的是「{verdict}」：{vreason}" if verdict and vreason and not vreason.startswith("没有得到") else ""
        verdict, vreason = "需要适配", _patch_reason(hits) + own
    else:
        reasons = []
    return {"verdict": verdict, "verdict_reason": vreason, "reasons": reasons, "patch_hits": hits}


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
                                                   reverts.evidence(states), paths)}]
    known = ascend_context.exists if ascend else None
    hits = ascend_context.patched_file_hits(ascend_context.patch_catalog(), paths) if ascend else []

    def settle(data, strict: bool) -> dict:
        return settle_patch(coerce(data, ascend, known), hits, strict)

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
            stats["analyzed"] += 1
            print(f"  {rec['id']} {('已回退' if out.get('reverted') else str(out.get('verdict') or '-')):<6} "
                  f"[{out.get('category') or '-'}] {rec['name']}", flush=True)
    def listed(e: dict) -> dict:             # every entry of the list from its record on disk, answered now or earlier
        rec = read_json(rdir / f"{e['id']}.json")
        return index_entry(rec) if rec else e

    index["features"], index["reverted"] = split_reverted([listed(e) for e in entries])
    index["vocab"] = vocabulary()          # the tags the dashboard shows follow the code, not an earlier index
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
        it.pop("reason", None)                     # the single reason of an earlier analysis: labels are a list now
        it.setdefault("reasons", [])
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
        return "   命中的 Ascend patch 文件：无（没有命中，就不能只是重新应用 patch）"
    files = "、".join(f"{h['path']}（{', '.join(h['patches'])}）" for h in hits)
    return f"   命中的 Ascend patch 文件：{files}（一律算需要适配）"


def unassigned_prompt(cfg: ProjectConfig, items: list[dict], recs: dict[str, dict], table: dict[str, str],
                      context: str = "", hits_by_sha: dict[str, list[dict]] | None = None,
                      syms_by_sha: dict[str, str] | None = None) -> str:
    """Batch prompt for product-code PRs outside every main feature: category for all projects,
    plus Ascend verdict / work / module / verdict_reason (with per-PR patch & symbol evidence)
    for triton."""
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
    return (
        "下面这些上游 Triton 的产品代码 PR 未归入任何大型主线特性（小特性、单点修复、独立清理或破坏性校验）。"
        "请逐个给出改动类别（category）和对昇腾的适配结论。\n\n"
        "# 昇腾上下文（这批 PR 共享的既定事实与区域规则；每条 PR 的 patch 命中与符号对照各自写在 PR 下方）\n"
        + context + "\n\n# 昇腾要跟的上游模块\n" + module_table() + "\n\n# 昇腾不用的代码\n" + _UNUSED_TEXT + "\n\n# PR\n"
        + "\n".join(lines) + "\n\n"
        f"- category（七选一，填代码）：{cats}。\n"
        "- verdict（三选一，必须明确）：与昇腾无关（改动只落在“昇腾不用的代码”里，或是纯测试、文档）；"
        "不需要（改动落在昇腾用得到的代码里，合入后无需改昇腾代码，至多验证）；"
        "需要适配（昇腾要改自己的代码或 patch 里的逻辑，或者要重新应用 patch）。\n"
        "- verdict_reason：一两句话，引用该 PR 的具体改动和昇腾上下文。\n"
        f"- work：verdict 是需要适配时必填，三选一，填代码：patch = 只是重新应用 Ascend patch，昇腾代码不改；"
        f"code = 昇腾自己的代码或 patch 里的逻辑要改，这时再填 module；verify = 只验证。verdict 不是需要适配时填 null。\n"
        f"- module：work 是 code 时填，单选，填上游模块的代码（{' / '.join(MODULES)}）；按昇腾要跟的是哪块功能来判，"
        "不按 diff 所在的目录。否则填 null。\n"
        "- 原因标签由脚本定：work 是 code 就是 module，否则命中了 patch 文件就是 patch。每条 PR 只看它自己下面列出的 patch 命中："
        "没有命中，就不能只是重新应用 patch；没有命中、work 也不是 code 的，不能是需要适配。\n"
        + _CALL_SITE_RULE +
        '\n每个 PR 都要输出，不要遗漏。只输出 JSON：{"judgments": [{"id": 1, "category": "…", "verdict": "…", '
        '"verdict_reason": "…", "work": "patch | code | verify | null", "module": "… | null"}]}'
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
            entry.update({"verdict": verdict, "verdict_reason": _one(item.get("verdict_reason"), WHY_CHARS),
                          "work": _one(item.get("work"), 12).lower(), "module": _one(item.get("module"), 20).lower()})
        elif not entry["category"]:
            continue
        out[i] = entry
    return out


def judge_unassigned(cfg: ProjectConfig, bucket: dict, workers: int = 3, force: bool = False,
                     recs: dict[str, dict] | None = None) -> tuple[int, int]:
    """Batch-analyse every unassigned product-code PR (category + Ascend verdict / labels /
    patch hits) so "小特性与单点变更" supports the exact same filters and Ascend grouping as main
    features.  Missing or inconsistent items in a batch are re-asked once; a changed patched
    file is always adaptation, by script."""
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
        """An answer that stands on its own: 需要适配 rests on a changed patched file or on code
        work that names a module, and nothing else claims code work."""
        if not ans or not ans.get("category"):
            return False
        if not ascend:
            return True
        v = ans.get("verdict")
        if v not in VERDICTS:
            return False
        if v == "需要适配":
            return bool(hits) or (ans.get("work") == "code" and ans.get("module") in MODULES)
        return ans.get("work") != "code"

    def run_batch(batch: list[dict]) -> dict[str, dict]:
        hits_by_sha = {it["sha"]: (ascend_context.patched_file_hits(cat, paths_of(it)) if ascend else []) for it in batch}
        syms_by_sha = {it["sha"]: pr_symbol_line(cfg, it["sha"], ascend_syms) for it in batch} if ascend else {}
        shared = (ascend_context.context_block(sorted({p for it in batch for p in paths_of(it)}), cat, include_patches=False)
                  if ascend else "")
        prompt_text = unassigned_prompt(cfg, batch, recs, table, shared, hits_by_sha, syms_by_sha)
        data, _ = chat_json([{"role": "system", "content": _SYSTEM}, {"role": "user", "content": prompt_text}],
                            model=MODEL_PRO, max_tokens=16000, compact=_COMPACT)
        got = parse_judgments(data, len(batch), ascend=ascend)
        # Re-ask once for any dropped PR or answer that does not stand on its own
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
                results[it["sha"]] = {"category": ans.get("category"),
                                      **settle_pr(ans | {"verdict_reason": ans.get("verdict_reason") or "没有得到明确的结论"}, hits, strict=False),
                                      "verdict_version": OTHER_ANALYSIS_VERSION, "context": context}
            else:
                results[it["sha"]] = {"category": ans.get("category"), "verdict_version": OTHER_ANALYSIS_VERSION,
                                      "context": context}
        return results

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(batches)))) as ex:
        for res_map in ex.map(run_batch, batches):
            for it in todo:
                if it["sha"] in res_map:
                    it.pop("reason", None)
                    it.update(res_map[it["sha"]])
    if ascend:
        ok = sum(1 for it in todo if it.get("verdict") and it.get("category"))
    else:
        ok = sum(1 for it in todo if it.get("category"))
    return ok, len(todo) - ok
