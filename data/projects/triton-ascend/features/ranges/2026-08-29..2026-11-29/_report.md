# 聚类评估：triton-ascend 2026-08-29..2026-11-29

- commit 总数 481；特性 15 个；其他变更 207（43%）
- 图：189 个社区 → 234 个候选簇（1511 条边，22 个枢纽文件被排除）；自检操作数 [10, 4]
- 目标密度 [7, 19]；单 commit 特性 0 个；平均置信度 0.87
- 其他变更按区域：ssbuffer 42, Docs 35, docs 24, compiler 11, Ascend/lib 10, CI 10, .github/workflows 7, Ascend/unittest 5, Proton 5, build 4

| # | 特性 | kind | commits (core) | 影响 | 工作量 | 置信 | 区间 |
|---|---|---|---|---|---|---|---|
| 1 | TritonToGraph optimizations | new_feature | 31 (7) | - | - | 0.90 | 2026-08-31 ~ 2026-11-25 |
| 2 | Inter-core synchronization in DynamicCV | hardware_specific | 7 (3) | - | - | 0.85 | 2026-08-31 ~ 2026-11-24 |
| 3 | Frontend dtype guards | improvement | 25 (8) | - | - | 0.90 | 2026-08-31 ~ 2026-11-26 |
| 4 | Launcher runtime and AOT tools | refactor | 40 (7) | - | - | 0.85 | 2026-09-03 ~ 2026-11-27 |
| 5 | Cube/Vector block merging | new_feature | 17 (4) | - | - | 0.90 | 2026-09-03 ~ 2026-11-26 |
| 6 | Autotuning and performance knobs | new_feature | 15 (4) | - | - | 0.85 | 2026-09-03 ~ 2026-11-27 |
| 7 | Libdevice and math operators | hardware_specific | 14 (5) | - | - | 0.90 | 2026-09-03 ~ 2026-11-13 |
| 8 | DynamicCV op classification and fusion | hardware_specific | 7 (4) | - | - | 0.85 | 2026-09-03 ~ 2026-11-19 |
| 9 | DynamicCV dataflow and sync analysis | improvement | 37 (12) | - | - | 0.85 | 2026-09-03 ~ 2026-11-28 |
| 10 | Hardware target support (A5/A6/Ascend950) | hardware_specific | 28 (8) | - | - | 0.85 | 2026-09-09 ~ 2026-11-19 |
| 11 | DynamicCV buffer and copy optimizations | improvement | 9 (2) | - | - | 0.85 | 2026-09-13 ~ 2026-11-24 |
| 12 | DynamicCV outer mainloop scheduling | new_feature | 5 (1) | - | - | 0.90 | 2026-09-14 ~ 2026-11-14 |
| 13 | TritonToLinalg conversion | refactor | 4 (2) | - | - | 0.80 | 2026-09-24 ~ 2026-11-19 |
| 14 | TLA programming model | new_feature | 29 (6) | - | - | 0.95 | 2026-10-26 ~ 2026-11-27 |
| 15 | DynamicCV scalar-bound scenarios | new_feature | 6 (2) | - | - | 0.85 | 2026-10-30 ~ 2026-11-24 |

## 每个特性的摘要与代表性 commit

### 1. TritonToGraph optimizations  (new_feature, 31 commits, areas: Ascend/backend, Ascend/unittest, GraphOptimize, Launcher, TritonToGraph)
定义：该特性在 TritonToGraph 图优化阶段引入了多项规则和成本模型改进，包括资源门控的动态程序映射、独立点积行合并、扫描/查询行提升、L0 缓冲容量建模等，以提升图级别性能。这些优化解决了固定网格启动、行合并不灵活和缓冲资源超额使用等问题。对开发者而言，部分优化规则默认启用（如 IAT/PTSM、原子锁移除），而扫描/查询行提升等规则默认关闭，需通过图优化掩码显式开启，使用时需注意编译选项和规则位组合的变化。
路径：third_party/ascend, setup_ascend.py, build_npuir.py, python/triton
- [core] 67bdc02141 [GraphOptimize](feat) add resource-gated program mapping (#2121)
- [core] 03d3ed845b [GraphOptimize](feat) Coalesce independent dot rows (#2212)
- [core] 74bab41508 [TritonToLinalg](feat) Support noinline func (#2793)
- [core] c51c2ce3b7 [TritonToGraph](feat) enforce L0A/L0B/L0C cube buffer budgets in grap (#2841)
- [core] 2402327427 [TritonToGraph](feat) merge batch and short axis (#2942)
- [core] a0bea5c81e [TritonToGraph](feat) implement RFC #2686 (scan + query-row lift) (#3024)
- ... 另有 25 个 commit

### 2. Inter-core synchronization in DynamicCV  (hardware_specific, 7 commits, areas: Ascend/include, ssbuffer)
定义：该特性为 Ascend 后端引入并完善了核间内存依赖同步机制，确保 DynamicCV 流水线中多核执行时共享内存写入的内存一致性。通过修正同步插入点、覆盖所有循环写入、优化小基本块位置等，解决了之前仅白名单内核启用同步和插入位置错误导致的潜在数据竞争问题。开发者使用 triton-lang/triton-ascend 时无需手动干预，后端会自动插入同步操作，从而获得更正确和稳定的多核执行结果。
路径：third_party/ascend
- [core] 84337cd52b [ssbuffer](fix) memdep sync for write (#1818)
- [core] e9f9b169f8 [ssbuffer](fix) fix mem wait insert point
- [core] 1367dee488 [ssbuffer](fix) start & end sync op insert point (#2513)
- ... 另有 1 个 commit

### 3. Frontend dtype guards  (improvement, 25 commits, areas: Ascend, DotScaled, TritonToLinalg, TritonToUnstructure, ascend)
定义：该特性在 Triton 前端引入 dtype 守卫机制，依据 Ascend 硬件平台支持情况，在编译前拒绝不支持的算子 dtype 组合，从而避免编译失败或产生错误结果。同时，一系列相关修复完善了针对 Ascend 后端的 scaled dot、FP8 cast、切片等算子行为，提高了精度和稳定性。对于开发者而言，使用不支持的 dtype 会在前端得到明确错误提示，部分算子的 dtype 限制有所放宽，dot_scaled 等操作的行为更贴近上游预期。
路径：third_party/ascend, docs/zh, python/triton
- [core] a610dbdd34 [dtype](fix) add dtype check (#2313)
- [core] e79c381bc3 [dtype](fix) add dtype check (#2190)
- [core] 21b1111e3d [TritonToLinalg](fix) remove add127 bias to fix dot_scaled bf16 accuracy issue (#2399)
- [core] 3e127b4729 [TritonToLinalg](fix) Correct software scaled-dot scales (#2993)
- [core] 7fd929fac7 [TritonToLinalg](fix) Unpack FP4 before software scaled dot (#2994)
- [core] 982d57800d [TritonToLinalg](fix) Match upstream scaled-dot operand types (#2980)
- ... 另有 19 个 commit

### 4. Launcher runtime and AOT tools  (refactor, 40 commits, areas: Ascend/include, Ascend/lib, Ascend/unittest, ControlFlowOpt, Deinterleave)
定义：该特性重构了 triton-ascend 的启动器运行时和 AOT 工具链，引入了共享指针分析（PtrAnalysis）和按核 Plan 等机制，统一了偏移量、标量/张量指针和块指针的分析逻辑。通过新增独立分析 pass、简化 TritonToLinalg 转换并移除 UseAnalysis，以及修复控制流、掩码分析和非结构化转换中的大量边界问题，显著提升了编译器在指针追踪、循环优化和内存访问方面的正确性与鲁棒性。对开发者而言，AOT 编译工具更加完善，隐式 permute 等优化现在支持更多场景，同时部分 pass 的调用方式和内部接口发生变化（如 TritonToLinalg 分阶段转换、PtrAnalysis API），但用户级编程接口保持稳定。
路径：third_party/ascend, .github/workflows
- [core] a03a733ed4 [TritonToStructure](feat) Add LoadBroadcastConverter and StoreBroa... (#2209)
- [core] e3707df243 [TritonToLinalg](feat) remove UseAnalysis with staged lowering (#2380)
- [core] 447dc14e98 [TritonToLinalg](feat) remove UseAnalysis with staged lowering (#2440)
- [core] 9fda729520 feat(ascend): add standalone shared pointer analysis (#2692)
- [core] 8f478f5d2b [TritonToStructure](feat) Add implicit permute for axis discrete offsets (#3018)
- [core] 6c380a0f94 [TritonMemoryAccess](fix) Simplify shared pointer analysis (#3035)
- ... 另有 34 个 commit

### 5. Cube/Vector block merging  (new_feature, 17 commits, areas: Ascend/lib, ssbuffer)
定义：该特性在 DynamicCV 流水线中引入 cube/vector 计算块的合并能力，通过合并相邻且无数据依赖的计算块来减少块数量和 UB 开销，提升执行效率。针对 cube 块，还支持合并共享相同向量前驱和后继的块，并处理了数据依赖、同步插入、循环状态保持等一系列正确性问题。对开发者而言，此特性可自动优化部分 kernel 的执行性能，无需修改代码，但部分 kernel 因不满足合并条件而被排除，不影响正确性。
路径：third_party/ascend
- [core] dc9941075f [ssbuffer](fix) merge compute blocks in computeBlockOptPass (#1775)
- [core] 33df0c1504 [ssbuffer](feat) add merge-cube-block pass (#2035)
- [core] cea41e6f59 [ssbuffer](fix) move sync from producer to subBlockEnd (#2155)
- [core] 7a0f9cb8f8 [ssbuffer](fix) move fixpipe into splittedif (#2098)
- ... 另有 11 个 commit

### 6. Autotuning and performance knobs  (new_feature, 15 commits, areas: Ascend, Ascend/unittest, Conv1d, CustomOp, Docs)
定义：该特性增强了 triton-lang/triton-ascend 的自动调优与性能配置能力，引入负缓存、失败报告和多缓冲等调优选项，并通过 triton.knobs.ascend 统一管理配置，简化性能调优流程。同时新增 al.conv2d、al.sparse_gather_load_to_L1buffer、hifloat8 等硬件加速操作与数据类型支持，并改进 conv1d 的不对称填充接口。对开发者而言，可以更精细地控制 Ascend 硬件执行策略，利用新算子提升计算效率，但需注意 conv1d 填充参数从 padding_size 改为 padding，以及部分 CustomOp 数据布局枚举被移除等接口变化。
路径：third_party/ascend, cmake, docs/zh, README.md, README_zh.md, docs/en
- [core] 6ff6d725a6 [TritonOP](feat) Add al.conv2d op (#1819)
- [core] 43827e69cb [Conv1d](feat) Add asymmetric padding support (#2355)
- [core] 0540279a15 [Ascend](feat) Add sparse_gather_load_to_L1buffer custom op (#2221)
- [core] 7a3ff2ea50 [dtype](feat) hifloat8 support (#3452)
- ... 另有 9 个 commit

### 7. Libdevice and math operators  (hardware_specific, 14 commits, areas: API, Ascend/backend, Ascend/language, Ascend/unittest, Backend)
定义：该特性更新了 libdevice 库并增强了 math 算子支持，包括重命名 libdevice 接口以匹配上游 Triton（如 umul24 改为 mul24）、弃用部分 math_ops 函数、修复 atan2 精度问题、支持 bool 类型的 index_select_simd，以及将 A5/A6 目标上的 libdevice 实现进行适配。对开发者而言，使用 libdevice 时需注意接口名称变化，math_ops 中的 atan2、isfinited、finitef 已软废弃，应改用 libdevice 等价功能；同时，Ascend 后端对 libdevice 的导入路径已重映射至 cann.libdevice，且 A5/A6 目标的算子实现有调整，可能影响精度或性能。
路径：third_party/ascend
- [core] 7d0fd45332 [libdevice](fix) Standardized libdevice operation interface (#1871)
- [core] 41b7168434 [API](feat) deprecate math_ops atan2 isfinited finitef (#1872)
- [core] ec9b9b8dfc [libdevice](fix) Fix atan2 precision issue (#2362)
- [core] 9ced8e2684 [Backend](fix) remap triton.language.extra.libdevice to cann.libdevice (#2385)
- [core] cb998a4aa4 [Libdevice](fix) Enable libdevice simd op input buffer reuse (#3053)
- ... 另有 8 个 commit

### 8. DynamicCV op classification and fusion  (hardware_specific, 7 commits, areas: Ascend/lib, Ascend/unittest, DynamicCVPipeline, opclassifier, ssbuffer)
定义：该特性改进了 Ascend DynamicCV 流水线中的算子分类与融合逻辑，通过引入外部同步属性、调整 CUBE 识别边界和修复错分情况，提高了算子分类的准确性。同时新增了对 C8V16 NZ 格式 softmax 的融合支持，开发者需注意原先基于名称的同步识别被属性标记取代，并移除了 cube-for 合并 pass。
路径：third_party/ascend
- [core] 984e145375 [ssbuffer](fix) Add attribute for external sync ops
- [core] 7b2223be7c [AscendNPU IR][CVPipeline] fix: Remove cube-for merge passes (#2259)
- [core] 8aa15d92d4 [ssbuffer](fix) mergeCube faulty scenario (#2402)
- [core] 6a41252a14 [DynamicCVPipeline](feat) support C8V16 NZ softmax (#3215)
- ... 另有 1 个 commit

### 9. DynamicCV dataflow and sync analysis  (improvement, 37 commits, areas: AOT, Ascend/backend, Ascend/lib, Compile, Docs)
定义：DynamicCV dataflow and sync analysis 特性为 triton-ascend 的动态 CV 流水线（DynamicCVPipeline）引入了数据流和同步分析，通过消除冗余同步、处理跨循环依赖以及修复相关分析错误来提升性能与正确性。它包含一系列改进，如自动检测并回退 unsupported patterns、增强依赖分析以支持跨核与 if/else 控制流、移除多余的显式同步、优化同步标志复用，以及增加 AOT 编译支持。对开发者而言，这意味着更稳健的流水线生成和更少的同步开销，同时新的 AOT 工具（triton.tools.npu.aot）和动态 Plan 运行时提供了额外的部署选项。
路径：third_party/ascend, docs/zh, docs/en, .github/docs-ci, python/triton
- [core] 8a02190e99 [ssbuffer](fix) fallback when existing iter_args dependency (#2003)
- [core] 4e762adac3 [ssbuffer](fix) fallback when tensor iter_args update-before-use (#2031)
- [core] a7629c9241 [ssbuffer](fix) include intraDeps in IfBlockDAG (#2226)
- [core] a976df28b0 [ssbuffer](fix) Add SplitIf FallBack Pattern (#2408)
- [core] 0ab6bf7d62 [Launcher](feat) restore shared runtime with dynamic DotRow support (#2685)
- [core] 99f59e29ae [Launcher](fix) size workspace by 64-bit program count (#2875)
- ... 另有 31 个 commit

### 10. Hardware target support (A5/A6/Ascend950)  (hardware_specific, 28 commits, areas: Ascend/backend, Ascend/unittest, Autotune, Docs, Libdevice)
定义：该特性为 triton-lang/triton-ascend 增加了对 Ascend 950 (A5)、A6 等新硬件目标的支持，包括目标识别、ABI、编译选项和 libdevice 适配。这解决了在新硬件上无法正确编译和运行 Triton 内核的问题。对开发者而言，现在可以在新硬件上使用 Triton，并可通过新增的 triton.knobs.ascend 和 multibuffer_mode 等选项进行调优。
路径：third_party/ascend, docs/en, docs/zh
- [core] eb8a5c9f3d [Autotune](feat) Add JIT-scoped cache for autotune compile failures (#2005)
- [core] 5a0162ca96 [compiler](feat) support multibuffer_mode option (#2439)
- [core] 5ad763ce9e [runtime](feat) add automatic constexpr reuse (#2633)
- [core] 2c4b878318 [knobs](feat) add triton.knobs.ascend and warmup coverage (#2734)
- [core] 52aeb4cd37 [compiler](feat) detect Ascend910_9691 (A6) as register-based target … (#2634)
- [core] cd2354d2d2 [Libdevice](feat) adapt libdevice A6 feature- #2767 #2767
- ... 另有 22 个 commit

### 11. DynamicCV buffer and copy optimizations  (improvement, 9 commits, areas: Msdebug, compiler, ssbuffer)
定义：该特性优化了 DynamicCV 流水线中的缓冲区和数据拷贝，通过改进 whileOp 中 iter_args 插入位置、修复 scf.if 区域内的 iter_args 处理、消除空张量的错误传输以及移除 UB 到 UB 的冗余拷贝，减少了不必要的数据搬运和内存占用，提升了执行效率。同时增加了空指针检查，并修复了 BishengIR 文本编译的缓冲区兼容性问题，使开发者能更安全、更高效地使用 DynamicCV 相关功能。
路径：third_party/ascend
- [core] a83aa309f0 [compiler](fix) restore BishengIR text with buffer compatibility (#2707)
- [core] 831b75ef27 [ssbuffer](feat) Eliminate ub2ub copy  (#3342)
- ... 另有 3 个 commit

### 12. DynamicCV outer mainloop scheduling  (new_feature, 5 commits, areas: Ascend/lib, Ascend/unittest, DynamicCVPipeline, ssbuffer)
定义：DynamicCV outer mainloop scheduling 为 DynamicCV 流水线新增外部主循环调度能力，通过识别匹配的 matmul 序列将 Cube 累加保持在单 tile 任务内，同时将独立的 Cube 工作分组，提升执行效率。该功能为可选启用（opt-in），相关修复确保了标量循环携带值、块边界及 ssbuffer.block_id 元数据在流水线转换过程中被正确保留，避免 IR 被拒绝或回退。对开发者而言，可以尝试开启此调度以优化动态 CV 场景下的性能，同时现有流程的兼容性和稳定性得到增强。
路径：third_party/ascend
- [core] 167c3dd685 [DynamicCVPipeline] feat: opt in to outer mainloop scheduling (#3091)

### 13. TritonToLinalg conversion  (refactor, 4 commits, areas: TritonToLinalg, ascend)
定义：该特性重构了 TritonToLinalg 转换流程，将其拆分为多个阶段以改进内存和数值降级，移除了 UseAnalysis，并增强了对 pointer 和标量的处理。主要解决了混合模式自定义算子检查、宽点积累加器保持、初始化 argmin/max 归约优先级以及 Ascend 后端中布尔 AND 结果作为加载掩码时的编译失败问题。这些修复提升了转换的准确性和后端兼容性，开发者将获得更稳定的编译结果，无需改变 API 使用方式。
路径：third_party/ascend
- [core] 9f1551541c [TritonToLinalg](fix) Preserve wide dot accumulators (#2273)
- [core] 02c73006b7 [TritonToLinalg](fix) prioritize initialized argmin/max reductions (#3109)

### 14. TLA programming model  (new_feature, 29 commits, areas: Ascend, Ascend/language, Ascend/unittest, TLA, ascend)
定义：引入新的 TLA（Triton Language for Ascend）前端和编程模型，提供标量/SIMD 操作、内存访问、同步原语等，支持编写更底层的 Ascend 内核。
路径：third_party/ascend, .github/workflows, cmake
- [core] b6dda4fa17 [ascend](feat) add TLA language frontend (#2725)
- [core] e76cc20ec1 [ascend](feat) add TLA SIMD/Sync/DMA interfaces (#2892)
- [core] 1d0824d202 [TLA](feat) Add scalar expression (#3001)
- [core] b74caa7667 [ascend](feat) add explicit A5 synchronization interfaces (#2971)
- [core] dd0eabab58 [ascend](feat) Add TLA MMAD L0 API (#2982)
- [core] 7154567477 [TLA](feat) simd interfaces (#3160)
- ... 另有 23 个 commit

### 15. DynamicCV scalar-bound scenarios  (new_feature, 6 commits, areas: Ascend/lib, ssbuffer)
定义：该特性扩展了 DynamicCV/ssbuffer 流水线以支持标量边界（scalar-bound）场景，改进了控制流条件的构建和循环迭代次数处理。它解决了原先在标量边界下流水线无法正确处理控制流、导致多余加载或计算浪费的问题，同时移除了 while 循环中每轮只能执行一个计算块的限制，并修复了相关性能回退。对于使用 triton-ascend 的开发者，这意味着在标量边界形状的 kernel 中可以获得更高效的流水线调度，而无需显式修改代码；但内部接口如 AddControlFlowCondition、UpdateConditionInfo 等发生了变化，可能影响底层 pass 的定制。
路径：third_party/ascend
- [core] 877602d686 [ssbuffer](feat) Enhance ssbuffer in scalar-bound scenarios (#3197)
- [core] 06df44469b [ssbuffer](feat) Add pattern for scalar bound path (#3348)
