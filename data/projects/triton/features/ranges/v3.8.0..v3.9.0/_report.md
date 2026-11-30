# 聚类评估：triton v3.8.0..v3.9.0

- commit 总数 684；特性 35 个；其他变更 173（25%）
- 图：182 个社区 → 254 个候选簇（3467 条边，33 个枢纽文件被排除）；自检操作数 [3, 47]
- 目标密度 [10, 27]；单 commit 特性 0 个；平均置信度 0.84
- 其他变更按区域：BACKEND 20, NVIDIA 14, TRITONGPU 11, ConSan 9, CI 8, lib/Dialect 8, AMD 6, TEST 6, FRONTEND 5, FPSan 5

| # | 特性 | kind | commits (core) | 影响 | 工作量 | 置信 | 区间 |
|---|---|---|---|---|---|---|---|
| 1 | Python Autotuner and Test Fixes | improvement | 7 (4) | medium | M | 0.85 | 2026-06-23 ~ 2026-09-05 |
| 2 | AMD backend LLVM bump and target support | hardware_specific | 11 (4) | medium | M | 0.85 | 2026-06-24 ~ 2026-09-29 |
| 3 | triton_kernels layout and conversion enhancements | perf | 44 (7) | low | S | 0.85 | 2026-06-24 ~ 2026-09-30 |
| 4 | Python bindings migration to nanobind and plugin system revamp | refactor | 9 (4) | high | L | 0.90 | 2026-06-24 ~ 2026-09-08 |
| 5 | Proton AMD profiling enhancements | new_feature | 26 (7) | low | S | 0.85 | 2026-06-24 ~ 2026-09-19 |
| 6 | GPU Sanitizer (GSan) Multi-CTA and GDC Support | new_feature | 12 (4) | low | S | 0.85 | 2026-06-24 ~ 2026-10-01 |
| 7 | AMD LLVM pinned updates | infra_docs_tests | 20 (4) | low | S | 0.80 | 2026-06-25 ~ 2026-09-28 |
| 8 | Concurrency Sanitizer (ConSan) Enhancements | new_feature | 45 (4) | high | L | 0.85 | 2026-06-25 ~ 2026-09-30 |
| 9 | NVIDIA Multi-CTA Cluster Barrier and Fence Modeling | hardware_specific | 10 (3) | low | S | 0.85 | 2026-06-25 ~ 2026-09-10 |
| 10 | Build system and packaging improvements | infra_docs_tests | 15 (5) | medium | M | 0.85 | 2026-06-26 ~ 2026-09-29 |
| 11 | Frontend language semantics | improvement | 49 (7) | medium | M | 0.85 | 2026-06-26 ~ 2026-09-29 |
| 12 | Reduce/ExpandDims/Reshape canonicalization | improvement | 7 (3) | medium | M | 0.85 | 2026-06-28 ~ 2026-08-30 |
| 13 | AMD backend fixes and optimizations | hardware_specific | 36 (10) | none | S | 0.85 | 2026-07-06 ~ 2026-10-01 |
| 14 | AMD and NVIDIA hardware-specific lowering | hardware_specific | 13 (5) | medium | M | 0.85 | 2026-07-06 ~ 2026-09-28 |
| 15 | AMD LDS and barrier fixes | hardware_specific | 7 (4) | none | S | 0.85 | 2026-07-07 ~ 2026-09-28 |
| 16 | NVIDIA Rubin and Blackwell support | new_feature | 7 (1) | low | S | 0.85 | 2026-07-07 ~ 2026-09-11 |
| 17 | NVIDIA Blackwell/Rubin Hardware Support | hardware_specific | 17 (10) | none | S | 0.85 | 2026-07-07 ~ 2026-09-29 |
| 18 | AMD gfx1250 Gluon examples and TDM support | hardware_specific | 12 (4) | low | S | 0.85 | 2026-07-09 ~ 2026-08-06 |
| 19 | Memory layout and shared memory descriptor validation | improvement | 12 (4) | medium | M | 0.80 | 2026-07-13 ~ 2026-09-24 |
| 20 | Membar and Synchronization Analysis | refactor | 33 (13) | high | L | 0.85 | 2026-07-13 ~ 2026-09-30 |
| 21 | AMD TDM and async copy enhancements | new_feature | 5 (3) | none | S | 0.85 | 2026-07-14 ~ 2026-09-22 |
| 22 | Gluon API and layout system | new_feature | 14 (4) | medium | M | 0.85 | 2026-07-15 ~ 2026-09-11 |
| 23 | AMD direct-to-LDS and scaled layouts fixes | hardware_specific | 6 (3) | none | S | 0.80 | 2026-07-17 ~ 2026-09-30 |
| 24 | Pipeliner and Scheduling Improvements | improvement | 23 (17) | medium | M | 0.85 | 2026-07-13 ~ 2026-09-17 |
| 25 | Interpreter and frontend consistency fixes | improvement | 12 (4) | medium | M | 0.85 | 2026-07-18 ~ 2026-09-29 |
| 26 | LLVM IR optimizations and backend passes | perf | 8 (4) | low | S | 0.80 | 2026-07-25 ~ 2026-09-02 |
| 27 | AMD RDNA buffer atomics and target cleanup | hardware_specific | 6 (4) | none | S | 0.80 | 2026-07-28 ~ 2026-09-30 |
| 28 | AMD buffer ops and pointer address space refactor | breaking_change | 9 (2) | high | L | 0.85 | 2026-07-28 ~ 2026-09-30 |
| 29 | Gluon CDNA5 API migration | refactor | 16 (3) | none | S | 0.85 | 2026-08-03 ~ 2026-09-24 |
| 30 | Gluon cache policy attributes | new_feature | 4 (2) | medium | M | 0.85 | 2026-08-09 ~ 2026-09-16 |
| 31 | NVIDIA reductions and redux enablement | perf | 10 (6) | low | S | 0.85 | 2026-08-13 ~ 2026-09-28 |
| 32 | AMD Scaled Downcast FP4/8 Gluon Ops | new_feature | 2 (2) | low | S | 0.85 | 2026-08-07 ~ 2026-08-21 |
| 33 | AMD TheRock support and backend refactors | hardware_specific | 6 (4) | medium | M | 0.85 | 2026-08-26 ~ 2026-09-14 |
| 34 | Layout conversion and reshape changes | breaking_change | 3 (2) | medium | M | 0.80 | 2026-09-02 ~ 2026-09-16 |
| 35 | NVIDIA atomic load/store and lowering | new_feature | 2 (2) | medium | M | 0.85 | 2026-09-09 ~ 2026-09-17 |

## 每个特性的摘要与代表性 commit

### 1. Python Autotuner and Test Fixes  (improvement, 7 commits, areas: AUTOTUNER, BACKEND, CORE, python/test, test/Conversion)
定义：该特性修复了 Python Autotuner 的多个问题：当分数 top_k 四舍五入为 0 时保留至少一个配置；在持久化缓存键中包含 ir_override；在 early pruning 之后应用分数 top_k；校验 autotune 配置键名必须是合法的内核参数。这些修复使自动调优更健壮，避免空配置崩溃、缓存冲突和静默忽略无效配置，提升开发体验。
影响：medium — 四个 core commits 均修改 python/triton/runtime/autotuner.py，该文件被 triton-ascend-3.6.0.patch 直接修改，存在 patch 冲突风险。昇腾后端在 third_party/ascend/backend/runtime/autotuner.py 和 __init__.py 中对 Autotuner 和 Config 进行了 monkey-patch（如 _patch_autotune、_patched_config_init），这些改动会影响 Autotuner 的行为，需要重新打补丁或适配。commit #10967 和 #11602 涉及 Autotuner 初始化方法签名的变化，可能影响昇腾侧自定义 BaseAutotuner 的兼容性。
路径：python/test, python/triton, third_party/nvidia, test/Conversion, AGENTS.md, lib/Dialect
- [core] 27c1b01fdc fix(autotuner): keep at least one config when a fractional top_k rounds to zero (#10689)
- [core] f151bed979 fix: include IR overrides in autotune cache keys (#10880)
- [core] b83aa684e4 fix(autotuner): apply fractional top_k after early pruning (#10967)
- [core] 20e6ba8648 [AUTOTUNER] Reject autotune name lists that are not kernel arguments (#11602)
- ... 另有 1 个 commit

### 2. AMD backend LLVM bump and target support  (hardware_specific, 11 commits, areas: AMD, BACKEND, Backend, LLVM, test/Conversion)
定义：该特性是一组 AMD 后端相关改动：更新 LLVM 依赖并增加 RDNA4/gfx117 目标支持，修复 AMD 原子操作映射等问题。它主要为 AMD GPU 引入新硬件支持和 LLVM 版本升级，对使用 Triton 的 AMD 开发者意味着更好的新硬件支持和更稳定的后端，但会带来 LLVM/MLIR API 变更。
影响：medium — 涉及 LLVM/MLIR 版本升级（#10739、#11163、#11421 等），改变了 RegionSuccessor API（如 isParent 改为 isOperation），并且此类变更会影响昇腾的 MLIR passes 和编译流程。特别是 bin/RegisterTritonDialects.h 被 Ascend patch 直接修改，存在合并冲突风险。此外，升级的 LLVM 版本带来了 MLIR 接口变更，可能需要更新昇腾侧的代码和 patch。
路径：third_party/amd, test/Conversion, test/TritonGPU, python/test, cmake, third_party/nvidia
- [core] be7e23cc65 [Backend] Bump to llvm/llvm-project@850a2b1b975c (#10739)
- [core] c327a6f427 [AMD] Add RDNA4m target (#10878)
- [core] 0890ea99f8 [AMD] Fix buffer atomic exchange intrinsic (#11019)
- [core] 640190e9ae [BACKEND] Pin LLVM at b010a18d (#11163)
- ... 另有 5 个 commit

### 3. triton_kernels layout and conversion enhancements  (perf, 44 commits, areas: AMD, Frontend, Gluon, KERNELS, Runtime)
定义：该特性集主要针对 NVIDIA Blackwell/Hopper 及 AMD RDNA 等硬件，优化了 triton_kernels 中的布局转换和 FP4 打包，减少内存分配，支持 out= 参数和直接目标分派，并改进了 matmul 调优约束。对昇腾开发者影响有限，大部分改动限于 NVIDIA/AMD 特定路径，仅少数通用改动（如线程数验证、浮点融合默认值）可能间接影响昇腾后端。
影响：low — 涉及 44 个 commit，绝大多数明确针对 NVIDIA（Blackwell/Hopper/SM100+）或 AMD（RDNA/CDNA），ascend 标记为 none，且涉及代码路径为 python/triton_kernels 中的 NVIDIA 特定分支、third_party/amd、third_party/nvidia。昇腾后端不包含这些硬件特定实现，因此直接代码影响极小。少数通用改动（如 #11711 线程数验证、#11270 浮点融合默认值）可能影响昇腾，但属于运行时行为调整，昇腾已有类似机制（如 knobs.py 中的环境开关），只需验证，无需修改核心逻辑。patch 冲突风险主要来自对 python/triton/compiler/compiler.py 等文件的通用修改，但这些修改较为独立，且昇腾的 patch 主要针对昇腾特定功能（如 metadata 导出），冲突可能性中等但可通过简单 rebase 解决。
路径：python/triton_kernels, python/triton, python/test, third_party/amd, third_party/nvidia, python/src
- [core] dedd4e6487 [triton-kernels] Zero padded Blackwell activation scales (#11030)
- [core] 0ce14a0450 Add matmul tuning constraints for swap_xw, group_m and use_output_tma (#11347)
- [core] 2ddf835cf6 [KERNELS] Reduce MXFP4 layout conversion allocations (#11360)
- [core] cd925d1d15 [KERNELS] Convert Hopper and Blackwell FP4 directly to strided layouts (#11387)
- [core] dda532b66d [triton_kernels] Support arbitrary top-k widths (#11445)
- [core] 109194a613 [KERNELS] Fuse forward FP4 layout conversion (#11495)
- ... 另有 38 个 commit

### 4. Python bindings migration to nanobind and plugin system revamp  (refactor, 9 commits, areas: FPSan, INTERPRETER, SANITIZER, TritonGPU, python/src)
定义：该特性将 Triton 的 Python C++ 绑定从 pybind11 迁移到 nanobind，并重构了插件注册机制，用显式的 extend_with() 函数取代 TRITON_PLUGIN_PATHS 环境变量。对开发者而言，这意味着更高效的绑定性能、更清晰的插件管理方式，但也要求自定义插件和依赖旧绑定方式的代码进行适配。
影响：high — 该特性触及了昇腾后端直接 patch 的上游文件 python/src/ir.cc，且昇腾后端可能通过自定义 pass 或扩展使用了插件机制。nanobind 迁移会改变绑定代码的编译依赖和 API 语义，需要同步修改昇腾侧的 C++ 绑定代码。插件注册机制的重构（TRITON_PLUGIN_PATHS 替换为 extend_with()）要求昇腾后端调整其插件加载方式。
路径：python/src, python/test, python/triton, third_party/proton, test/TritonGPU, third_party/nvidia
- [core] ec2b08420d Switch Python bindings to nanobind (#10283)
- [core] c05aa65087 [triton-ext] Prepend `add_` to pass functions (#10737)
- [core] 81a46fa0c0 [triton-ext] Prepend `create_` to custom operation builders (#10754)
- [core] 947a8528bc [triton-ext] Replace `TRITON_PLUGIN_PATHS` with explicit `.extend_with()` functions (#10775)
- ... 另有 3 个 commit

### 5. Proton AMD profiling enhancements  (new_feature, 26 commits, areas: AMD, CI, DOC, PROTON, Proton)
定义：该特性为 Proton 添加了 AMD ROCProfiler PC 采样、图归因和 CUDA 图支持，并改进了跟踪和测试。它主要面向 AMD GPU 的性能分析，对昇腾后端没有直接影响，因为昇腾后端不使用 ROCm 或 CUDA 图。然而，其中包含一些通用的测试基础设施变更（如 GC 禁用上下文管理器）和 Profiler 通用代码的改动，昇腾需要确保这些改动不会与现有 patch 冲突，并且不影响昇腾的 Profiler 功能。
影响：low — 大部分改动集中在 AMD/CUDA 特定的 Profiler 路径上，昇腾后端不使用这些路径。核心的新增功能（如 PC 采样、图归因）都是针对 HIP/CUDA 图的，昇腾不涉及。涉及的通用测试代码改动（如 cuda_graph_without_gc）仅影响测试基础设施，可能对昇腾的测试有轻微影响，但可以直接使用。需要关注的是一些通用 Profiler 代码的改动（如 TraceWriter、CircularLayoutParser 等），这些文件昇腾有 patch，可能会产生冲突，但根据列出的文件，本特性对其改动较小。
路径：third_party/proton, test/Proton, third_party/amd, .github/workflows, python/triton, python/triton_kernels
- [core] 758c62f228 [TESTING] Use context manager to disable GC during CUDA graph capture (#10712)
- [core] 8405b810b0 [AMD][PROTON] Add dependency on `external_correlation.h` and an API from it (#10845)
- [core] 87a4ab9259 [PROTON][AMD] Add ROCProfiler-SDK graph replay attribution (#10506)
- [core] 6e51a9bf1b [PROTON] Enable cudagraph metadata profiling (#10989)
- [core] 75c3f63da9 [PROTON] Intra kernel async event profiling (#11122)
- [core] 491ccd5cef [PROTON] Cross warp intra-kernel events (#11142)
- ... 另有 20 个 commit

### 6. GPU Sanitizer (GSan) Multi-CTA and GDC Support  (new_feature, 12 commits, areas: GSAN, GSan)
定义：该特性为 GPU Sanitizer (GSan) 增加了多 CTA 集群屏障、mbarrier 建模、GDC 操作支持以及分配和同步机制的扩展，包括原子操作链式释放、集群同步建模、图依赖支持等。它解决了 GSan 在多 CTA 集群、复杂同步和图启动场景下的数据竞争检测能力不足问题，对使用 Triton 的开发者意味着可以在更复杂的 CUDA 程序中获得更全面的内存安全检测，但该特性主要针对 NVIDIA GPU。
影响：low — 该特性主要涉及 GSan（GPU Sanitizer）在 CUDA/AMD 后端的功能增强，包括新增 LLVM IR 转换、NVIDIA 特定头文件、CUDA 运行时代码和 CUDA 测试，而这些部分昇腾后端不直接使用。尽管新增了 tt.grid_dependency_wait/launch_dependents IR 操作，但昇腾后端目前不参与 GSan 的 instrumentation 或 lowering，且这些操作对通用 Triton IR 的影响有限。昇腾侧需要关注的仅是可能因上游 IR 变更导致的编译兼容性，但当前无直接冲突。patch 冲突风险主要在 RegisterTritonDialects.h 等文件，但本特性未触及这些文件的核心内容。
路径：python/triton, python/test, include/triton, third_party/nvidia, lib/Conversion, test/Conversion
- [core] e957c4546f [GSan][IR] Make GDC ops IR nodes, and support PDL in GSan (#11020)
- [core] 76940ad348 [GSan] Model cluster synchronization (#11135)
- [core] 2cfa16702a [GSan] Add write_once allocations (#11774)
- [core] c5c826de2d [GSan] Support graphs of kernel dependencies (#12023)
- ... 另有 6 个 commit

### 7. AMD LLVM pinned updates  (infra_docs_tests, 20 commits, areas: AMD, BACKEND, Backend, LLVM, cmake/llvm-build-info.json)
定义：该特性主要针对 AMD 后端，更新其 LLVM 依赖版本，并将 AMDGCN 代码生成与 ELF 汇编打包为独立共享库，使其与核心 LLVM 解耦；同时增加 Windows ARM64 的 LLVM 构建支持。对使用 Triton 的开发者而言，AMD 后端更新更灵活，但核心 LLVM 版本保持稳定，不影响非 AMD 后端。
影响：low — 该特性主要涉及 AMD 后端 LLVM 版本更新、Windows ARM64 构建支持及 AMD LLVM 代码生成库解耦。昇腾后端未使用 AMD LLVM，无直接接口依赖；但特性触及了 CMakeLists.txt，该文件是昇腾 patch 直接修改的文件（triton-ascend-3.6.0.patch），可能产生 patch 冲突，尤其是 commit #11485 中引入的共享库构建逻辑可能影响 CMake 结构。
路径：cmake, third_party/amd, .github/workflows, python/src, python/test, .gitignore
- [core] 9b57ed8e9b Build LLVM for the Triton 3.8 release branch (llvm-project#203770) (#10714)
- [core] 24bb8414f7 [BACKEND] Package separately pinned AMD LLVM codegen (#11485)
- [core] 0e752ba9ac [AMD] build AMD CodeGen LLVM @ 9e5edb7ed944 (#11912)
- [core] 6264aa3359 [AMD] Update CodeGen to triton-lang/llvm-project@d26ff26e (#11916)
- ... 另有 14 个 commit

### 8. Concurrency Sanitizer (ConSan) Enhancements  (new_feature, 45 commits, areas: BACKEND, Backend, CONSAN, ConSan, FPSAN)
定义：该特性对并发消毒器（ConSan）进行了一系列增强，包括异步代理 fence 建模、mbarrier 生命周期跟踪、共享内存 scratch 跟踪、local_gather/scatter 支持、细粒度别名分析等，旨在提高对 warp 特化等复杂并发模式的诊断精度和降低误报。对开发者而言，能获得更准确的并发错误报告，但需适配各后端。
影响：high — 该特性涉及大量上游核心编译流程和 IR 定义变更，部分修改文件（如 bin/RegisterTritonDialects.h、python/src/ir.cc、python/triton/language/core.py、python/triton/language/semantic.py 等）已被 triton-ascend 的现有 patch 直接修改，存在明显的 patch 冲突风险。此外，ConSan 的运行时钩子（ConSanTargetHooks）需要昇腾后端提供实现，并且相关的分析 pass 行为变化会直接影响昇腾的编译流程。因此需要投入较大的适配工作。
路径：lib/Dialect, include/triton, test/Conversion, lib/Conversion, test/TritonGPU, third_party/amd
- [core] 5c2815acec [CONSAN] Implementing fence-async-proxy modeling (#10668)
- [core] b5b00c8957 [ConSan] Fine-grained alias analysis (#10948)
- [core] 9f95cc7fab [ConSan] Track barrier storage lifetimes (#11244)
- [core] 18a3c97406 [ConSan] Track compiler-owned scratch across function calls (#11268)
- ... 另有 39 个 commit

### 9. NVIDIA Multi-CTA Cluster Barrier and Fence Modeling  (hardware_specific, 10 commits, areas: ConSan, NVIDIA, include/triton)
定义：该特性为 NVIDIA 后端增强多 CTA 集群屏障、代理栅栏插入及 warp-specialized 场景下的同步建模，包括集群退出屏障、集群代理栅栏、ConSan 可见性优化等。对昇腾开发者无直接功能影响，但需关注上游分析框架（如 BufferRegion、ProxyFenceInsertion）潜在接口变化对昇腾自有 pass 的间接影响。
影响：low — 该特性主要修改 NVIDIA 相关路径（lib/Conversion, include/triton, third_party/nvidia, test/TritonNvidiaGPU），昇腾后端未使用 NVIDIA 集群屏障、代理栅栏或 ConSan 相关机制。涉及的上游文件分析（如 BufferRegion.h、Function.h）不会被昇腾 pass 直接依赖，且昇腾 patch 主要针对 compiler.py 等 Python 文件，与 C++ 分析 pass 无交集。因此无需代码适配，仅需在升级上游基线时做常规编译验证。
路径：lib/Dialect, include/triton, third_party/nvidia, python/test, test/Conversion, test/TritonGPU
- [core] 8c8f04f642 [NVIDIA] Synchronize multi-CTA kernels at exit (#10656)
- [core] fbb15d2d5e [NVIDIA] Use cluster proxy fence for multi-CTA CLC (#10843)
- [core] 2062702ea6 [NVIDIA] Make ProxyFenceInsertion better (#11128)
- ... 另有 4 个 commit

### 10. Build system and packaging improvements  (infra_docs_tests, 15 commits, areas: BACKEND, BUILD, Build, CD, CMakeLists.txt)
定义：本特性主要改进 Triton 的构建与打包系统：移除主机 LLVM 目标依赖，仅初始化 NVPTX/AMDGPU 目标；引入 Python Stable ABI (abi3) 支持（Python 3.12+）；并调整 triton-ext 打包内容。这些改动降低 Triton 的构建依赖、提高 wheel 的跨版本兼容性，并简化扩展开发。对开发者而言，构建更轻量、发布更统一，但也意味着后端必须显式初始化自己的 LLVM 目标，否则将无法生成代码。
影响：medium — 核心改动为移除主机 LLVM 目标初始化（python/src/llvm.cc），仅保留 NVPTX 和 AMDGPU 目标。昇腾后端使用 LLVM 进行 IR 到设备代码的转换，若未注册 Ascend 所需的 LLVM 目标（如 NPU GPU 目标），运行时将因 LLVM target 未初始化而报错。另外，CMakeLists.txt、bin/CMakeLists.txt、python/src/ir.cc 等文件被 Ascend patch 直接修改，存在 patch 冲突风险。abi3 支持对 nanobind 绑定有一定影响，可能涉及 ABI 兼容性。
路径：CMakeLists.txt, setup.py, python, python/src, .github/workflows, python/test
- [core] 26f54dd222 [BACKEND] Remove host LLVM target dependencies (#10732)
- [core] 23ca0e48a2 [release] Enable abi3 wheels for Python 3.12+ (#10958)
- [core] 56de38e2fb [triton-ext] Remove install targets added in #9534 and #9847 (#11157)
- [core] 4044be4dba [Build] Use internal mirror for build dependencies (#11467)
- [core] 08a3cd4364 Advance version 3.8.0->3.9.0 (#11891)
- ... 另有 9 个 commit

### 11. Frontend language semantics  (improvement, 49 commits, areas: BACKEND, BAKCEND, BC Breaking, BC breaking, BC-breaking)
定义：该上游特性集合改进了前端语言语义：修正列表推导（支持 if 过滤、tuple targets）、比较链、解包错误处理、squeeze/unsqueeze 负维度归一化、tl.topk 参数校验、类型转换等，同时包含若干文档、测试和 NVIDIA/AMD 相关改动。对开发者意味着编写 Triton 代码时语义更接近 Python，错误提示更友好，且部分 API 行为更一致，但也包含少量 BC breaking 变化（如 CatOp 移除、softmax 关键字参数等）。
影响：medium — 多个 core/related 提交直接修改了昇腾 patch 涉及的 python 前端文件（code_generator.py、standard.py、semantic.py、core.py、math.py、interpreter.py、jit.py）以及 C++ IR 相关（ir.cc），可能引发 patch 冲突；同时新增 IR op（ApproxDivFOp）和去除 CatOp 会影响昇腾 lowering。但大部分改动局限在前端语义层，昇腾后端编译流程可复用上游变化，仅需适配局部代码。
路径：python/test, python/triton, include/triton, lib/Dialect, python/triton_kernels, test/Conversion
- [core] 14abad9a74 [FRONTEND] Honor `if` filters in list comprehensions (#10888)
- [core] 567d94cd43 [FRONTEND] Normalize negative dim in squeeze / unsqueeze (#10892)
- [core] 7cda925d77 [FRONTEND] Reject mismatched tuple unpacking (#11053)
- [core] 0ec30b25ee [FRONTEND] Reject invalid k values in tl.topk (#11074)
- [core] 31b1bf9aed [FRONTEND] Fix tl.softmax normalizing along the wrong axis (#11406) (#11409)
- [core] 8ce2ac12d2 [BC Breaking][FRONTEND] Support keyword-only args in triton (#11418)
- ... 另有 43 个 commit

### 12. Reduce/ExpandDims/Reshape canonicalization  (improvement, 7 commits, areas: Backend, TRITON, lib/Dialect)
定义：该特性主要改进了 Triton 编译器中的 reduce 合并检测、引入 expand-dims reshape 并统一 reshape 在布局与广播 pass 中的处理。解决了之前只能识别特定 ExpandDimsOp 序列的问题，从而提升编译器的规范化能力，减少冗余布局转换，并优化了部分 broadcast-reduce-dot 模式的效率。对使用 Triton 的开发者来说，能够获得更简洁、更高效的编译结果。
影响：medium — 上游核心改动包括 ReshapeOp 新增 getExpandDimsAxis 并参与 canonicalization，RemoveLayoutConversions 对 ReshapeOp 的处理，Combine pass 中 broadcast-reduce-dot 模式改用 ReshapeOp，以及多处内部 ExpandDimsOp 替换为 ReshapeOp。昇腾后端基于上游 3.6.0 并通过 patch 修改，其 lowering（TritonToLLVM/ToStructured 等）可能依赖 ExpandDimsOp 和 ReshapeOp 的具体形式，且这些上游改动会改变 IR 结构，需要适配昇腾侧相关 pass 和 patch。
路径：lib/Dialect, test/TritonGPU, include/triton, test/Triton, test/Conversion, third_party/amd
- [core] b75cf6c899 Support expand-dims reshapes (#10516)
- [core] d1126b4454 Generalize broadcast-reduce dot combine (#10545)
- [core] dc267ee15e Replace compiler internal expand dims with reshape (#10555)
- ... 另有 1 个 commit

### 13. AMD backend fixes and optimizations  (hardware_specific, 36 commits, areas: AMD, python/test)
定义：该特性对 AMD 后端进行了一系列修复和优化，涵盖范围分析、调度和原子操作等方面。它修复了 AMD GPU 上的多个编译错误和性能问题，如 fp8 转换、原子操作的内存栅栏错误、pipeliner 对过小块的处理等，并添加了针对 gfx1250 的调度优化。对使用 Triton 的开发者而言，这意味着在 AMD GPU 上可以获得更稳定的编译和更好的性能，但该特性不直接涉及昇腾 NPU 后端。
影响：none — 所有 commit 都针对 third_party/amd、AMD CI 和 AMD 相关测试，昇腾后端代码（third_party/ascend）没有直接使用这些 AMD 特定的接口或 pass。上游 AMD 后端修改不涉及通用 Triton IR 或 MLIR 核心，不会影响昇腾后端的编译流程或运行时。
路径：third_party/amd, python/test, test/Conversion, test/TritonGPU, .github/amd-ci, include/triton
- [core] 409027b50b [AMD][gfx1250] Test compiler fence in AtomicRMWOp lowering (#10874)
- [core] d0ecc5eb44 [AMD][gfx1250] Optimize partitioned shared layout base-pointer selection (#10955)
- [core] 64d4a6f3a4 [AMD] Fix swapped structured binding in emitFence for buffer atomics (#11081)
- [core] 1a18cc9bf3 [AMD] Allow tt.assert for GenericLinearEncodingAttr (#11036)
- [core] f40e9afd6b [AMD] Re-enable true16 feature for gfx11 (#11188)
- [core] b6ce372c46 [AMD] Fix buffer_load_to_local with other: write other in the after-load block (#11256)
- ... 另有 30 个 commit

### 14. AMD and NVIDIA hardware-specific lowering  (hardware_specific, 13 commits, areas: AMD, NVIDIA, python/test, test/Conversion)
定义：该特性集包含一系列针对 AMD 和 NVIDIA 硬件的底层 lowering 修复与优化，例如修复 AMD 指针规范化中不对称 select 导致的类型不匹配、修复 AMD 范围分析中循环携带范围的欠近似问题、为 NVIDIA 引入 CLC（集群启动控制）基础支持、允许跳过共享内存原子操作之间的冗余屏障等。这些改动主要提升特定硬件上的正确性和代码生成质量，对使用 Triton 的开发者而言，意味着在 AMD/NVIDIA 后端上能获得更稳定的编译结果和潜在性能提升，但昇腾后端通常不直接受益。
影响：medium — 虽然大部分 commit 位于 third_party/amd 或 third_party/nvidia，对昇腾后端无直接影响，但其中两个 core commit 修改了通用 IR/接口：一是 [core] [NVIDIA] Skip barriers between commuting shared atomics (#11158) 在 lib/Dialect/TritonGPU/IR/Ops.cpp 中新增了 LocalAtomicScatterRMWOp::isCommutative() 接口，该 op 昇腾后端可能需要处理；二是 [core] [AMD][GLUON] Fix and simplify CGA layout handling of scaled_dot scales (#11443) 修改了 lib/Dialect/Triton/IR/Ops.cpp 中 DotScaledOp::verify()，并新增了 DialectInferLayoutInterface 的 verifyDotScaledOpEncodingCompatibility 虚函数，昇腾后端若实现该接口则需要跟进。此外，上游新增的 CLC 相关 ops 和 passes 位于 TritonNvidiaGPU 目录，昇腾后端不受影响。综合来看，由于涉及昇腾可能依赖的通用接口变更且需要确认现有 patch 是否冲突，判定为 medium。
路径：lib/Dialect, third_party/amd, test/TritonGPU, third_party/nvidia, test/Conversion, python/test
- [core] 932ceaa2b1 [AMD] CanonicalizePointers: fix asymmetric select on tensor result (#10804)
- [core] 5eff6ccb51 [NVIDIA] Skip barriers between commuting shared atomics (#11158)
- [core] 9f6f9e0866 [NVIDIA] Add core Triton CLC support (#11124)
- [core] 236bc7af2a [AMD] Fix under-approximated loop-carried ranges in range analysis (#11313)
- [core] 4313a23cc5 [AMD][GLUON] Fix and simplify CGA layout handling of scaled_dot scales (#11443)
- ... 另有 7 个 commit

### 15. AMD LDS and barrier fixes  (hardware_specific, 7 commits, areas: AMD)
定义：该特性是一组针对 AMD 后端的修复，主要解决 AMD GPU 上 LDS（本地数据共享）布局、屏障和同步问题，并新增对指针类型元素的共享内存加载存储支持。它通过限制低向量 swizzle 重排到最多 32 个 bank、优化 CDNA 架构的 segment 计算、添加波前同步周围的内存栅栏等方式，规避了跨波前 LDS 竞争，并允许指针作为 i64 在 LDS 中读写。对于使用 Triton 的开发者而言，这意味着在 AMD 硬件上能获得更稳定的共享内存行为和更丰富的 local_alloc/load/store/gather/scatter 操作支持，但对昇腾后端（Ascend NPU）几乎没有直接功能影响，因为昇腾 NPU 的共享内存和同步机制与 AMD 完全不同，相关代码路径不涉及昇腾后端。
影响：none — 这些 commit 全部位于 AMD 后端相关目录（third_party/amd、lib/Tools/GenericSwizzling.cpp 中的 AMD 特定分支、test/Conversion/amd 等），修改的函数如 TargetInfo::getGlobalTimer、BarrierOpConversion、optimalSwizzlingLdSt、GenericSwizzling::computeSegment、TargetInfo::warpSync、TransLocalLoadOpConversion 以及相关的测试和工具文件。昇腾后端（third_party/ascend）未使用这些组件：昇腾的 TargetInfo 实现在 third_party/ascend/lib 下，有独立的共享内存布局和屏障处理逻辑；上游 GenericSwizzling.cpp 中的 computeSegment 通用部分被修改，但昇腾后端不使用 AMD 的 swizzle 策略，且昇腾有自身的 swizzle 或布局实现；TransLocalLoadOpConversion 是 AMD 后端的 conversion 代码，昇腾的转换 pass 在 third_party/ascend/lib/TritonToLLVM 等中。此外，commit #12017 移除的 amdg.memory_counter_wait 和 TargetInfoBase::localLoadOpAnnotation 在昇腾后端无调用。因此，昇腾无需适配。
路径：third_party/amd, test/Conversion, lib/Tools, unittest/Dialect, include/triton, python/test
- [core] a664c06c6e [AMD] Fix getGlobalTimer for gfx11/gfx12 (#10755)
- [core] 7b337f1c51 [AMD][LAYOUTS] Restrict low-vector swizzle reorder to <=32 banks (#11169)
- [core] 0699c93421 [AMD][LAYOUTS] Refine segment computation to support DS_READ_B128 (#11365)
- [core] 9ee20d89e2 [AMD] Support shared-memory loads and stores of pointer elements (#11814)
- ... 另有 1 个 commit

### 16. NVIDIA Rubin and Blackwell support  (new_feature, 7 commits, areas: AccelerateMatmul, Blackwell, NVIDIA, Rubin, SM120)
定义：该特性为 NVIDIA Rubin 架构添加了初始支持，并增强了 Blackwell MMA 和 TMA 功能。主要解决了新的硬件架构下 FP4/FP8 混合精度 MMA 的分解路径、256 位访存、mbarrier 多播以及 scaled dot 转置时的标志传播等问题。对于使用 Triton 的开发者，这意味着可以在最新的 NVIDIA 硬件上获得更好的性能和正确性，特别是针对低精度矩阵乘法场景。
影响：low — 该特性涉及的改动集中在 NVIDIA 专属组件和 IR 定义：新增 TTNG_TensorMemoryScalesBlockRepOrderAttr 和枚举，扩展 TTNG_ArriveBarrierOp 以支持 ctaMask 多播，以及修改 AccelerateMatmul 和 MMALowering 等 pass 用于支持 Rubin/Blackwell 的 MMA 增强。这些改动仅通过 TritonNvidiaGPU Dialect 和 NVIDIA 后端相关代码实现，昇腾后端不依赖这些组件；从相关 commit 的接口列表看，昇腾侧标记均为 'none' 或 'potentially'，但实际涉及的 AccelerateMatmul 接口在昇腾后端中也没有对应实现。昇腾的 TritonToLLVM 等 pass 不处理 TritonNvidiaGPU 的操作，因此无需适配。
路径：lib/Dialect, test/TritonGPU, python/test, test/Conversion, third_party/nvidia, include/triton
- [core] 694c0c3bd4 [Rubin] Misc MMA enhancement and `mbarrier.arrive.multicast` support (#10941)
- ... 另有 1 个 commit

### 17. NVIDIA Blackwell/Rubin Hardware Support  (hardware_specific, 17 commits, areas: BACKEND, Blackwell, FIX, NVIDIA, lib/Dialect)
定义：该特性为 NVIDIA Blackwell/Rubin 架构添加硬件支持，包括 TMEM 操作、tcgen05 指令、packed arithmetic 及架构特定优化，这些改动集中在 NVIDIA 后端和 Dialect 中，对昇腾后端（triton-ascend）基本无直接影响。
影响：none — 特性涉及的改动集中在 third_party/nvidia、lib/Dialect/TritonNvidiaGPU、test/TritonNvidiaGPU 等 NVIDIA 专属路径，昇腾后端不依赖这些组件。相关上游接口如 TargetFeatures、TritonNvidiaGPU Ops 均为 NVIDIA 专用，昇腾侧未使用。唯一被 patch 触及的上游文件是 python/triton/compiler/compiler.py，但相关 commit 未修改该文件的昇腾关键逻辑，仅可能因上游整体更新产生微小合并冲突，需合并时注意。
路径：third_party/nvidia, lib/Dialect, test/Conversion, include/triton, python/test, test/TritonNvidiaGPU
- [core] dd04fadcac [Blackwell] Add pass to combine TMEM load followed by row reduction for sm103+ (#10551)
- [core] ab592f012f [NVIDIA] Initial support for Rubin (#10936)
- [core] 0b4e60ade8 [NVIDIA] Add packed arithmetic operation (#11002)
- [core] e66189cdbe [NVIDIA] Reuse TCGen5 A operands across N tiles (#11345)
- [core] a2d75c0e4d [NVIDIA] Subtile packed FP4 MMA to K96 on SM103 (#11438)
- [core] d1fc86be1b [NVIDIA] Preserve MMA input initialization during accumulator cleanup (#11887)
- ... 另有 11 个 commit

### 18. AMD gfx1250 Gluon examples and TDM support  (hardware_specific, 12 commits, areas: AMD, MLIR)
定义：该特性主要为 AMD gfx1250 的 Gluon 示例添加 TDM 融合、拆分和存储支持，并修复了 Gluon 分区布局推导中对 GenericLinearEncodingAttr 的选择逻辑，以及允许 scaled_upcast 消费紧凑 scale。这些改动主要面向 AMD 硬件，提升了 MXFP GEMM 等算子的性能与灵活性，对使用 Triton 的开发者而言，在 AMD 平台上可获得更好的 Gluon 编程体验和性能，但不影响其他后端。
影响：low — 该特性涉及的文件均在 third_party/amd 和 python/triton/experimental/gluon 下的 AMD 特定目录中，昇腾后端（third_party/ascend）不包含 Gluon 或 AMD WMMA 相关代码。核心改动如 Gluon 分区布局推导（#10809）仅修改 python/src/gluon_ir.cc 和 AMD 测试，昇腾侧虽通过 patch 修改 python/src/ir.cc，但该 patch 不涉及 gluon_ir.cc，且 GenericLinearEncodingAttr 与 LinearEncodingAttr 的选择逻辑不影响昇腾的线性布局推导。TDM 支持（#10913）只针对 AMD 的 AsyncTDMFusedCopyGlobalToLocalOp，昇腾后端没有对应算子。其他 commit 均为 AMD 示例、测试或 MLIR 性能优化（#11130），其中 #11130 使用 constant-time block splits，昇腾侧 DynamicCVPipeline 可能使用 splitBlock，但该改动是优化而非接口变更，不强制要求适配。因此，昇腾后端基本不受影响，无需代码修改，仅需在升级上游基线时确保相关编译不因上游改动而报错。
路径：third_party/amd, python/triton, lib/Conversion, python/src, test/TritonGPU, lib/Analysis
- [core] 81d1bd82d8 [AMD][gfx1250] Rewrite gluon partition layout derivation (#10809)
- [core] 223ea64876 [AMD][gfx1250] Support TDM Fusion and Split for MXFP GEMM (#10913)
- [core] 23cffbad32 [AMD][GLUON] Allow compact scales for fp `scaled_upcast' (#10979)
- [core] 511b0f9e33 [AMD] Support warp-based split-k for mxfp fa on gfx1250 (#11178)
- ... 另有 6 个 commit

### 19. Memory layout and shared memory descriptor validation  (improvement, 12 commits, areas: BACKEND, BAKCEND, GPU, IR, LAYOUTS)
定义：该特性是一组针对共享内存描述符和线性布局的验证与计算修复，包括放宽 memdesc_reinterpret 的大小约束、修复多缓冲子切片处理、支持非对齐偏移子切片、从线性布局计算分配大小、禁止跨 CTA 子切片重解释、要求共享内存描述符字节可寻址、保留 noinline helper 的 warp 上下文等。它解决了共享内存布局在广播、子视图和多 CTA 情况下的错误分配和误编译问题，对使用 Triton 的开发者意味着更严格的验证和更准确的共享内存分配，可能影响依赖这些特性的后端实现。
影响：medium — 上游改动涉及线性布局、分配分析、共享内存描述符验证和 warp 上下文处理，这些核心组件在昇腾后端均有使用。昇腾的 TritonToLLVM 和 AutoBlockify 等 passes 会继承上游分析行为，且 patch 集可能包含对相关文件的修改。特别是 #11024 从线性布局计算分配大小，可能影响昇腾共享内存分配；#11034 禁止跨 CTA 子切片重解释，需要昇腾验证其 TMA/共享内存描述符处理是否符合新规则；#11673 保留 warp 上下文可能影响昇腾的 warp specialize 相关功能。涉及 third_party/ascend/lib 下的 passes 和可能的 patch 冲突。
路径：lib/Dialect, include/triton, test/TritonGPU, test/Conversion, lib/Conversion, python/test
- [core] b5c76c8e4a [BACKEND] Support subslices at nonaligned offsets and reinterprets of contiguosu subviews (#10997)
- [core] c393f1ba43 [TritonGPU] Compute allocation sizes from linear layouts (#11024)
- [core] c2211551ac [BACKEND] Disallow reinterpreting a subslice that crosses CTAs (#11034)
- [core] 543275d4fe [GPU] Preserve warp context in noinline helpers (#11673)
- ... 另有 6 个 commit

### 20. Membar and Synchronization Analysis  (refactor, 33 commits, areas: Analysis, BACKEND, DIALECT, FPSAN, Gluon)
定义：该特性重构并扩展了 Triton 编译器的内存屏障与同步分析，支持跨 CTA、跨调用、共享内存别名分析、TMEM 同步及缓冲区分区，以提升多 CTA 同步的正确性和性能。对开发者而言，意味着更精确的同步插入和更少的不必要屏障，同时可能影响依赖上游分析结果的昇腾后端。
影响：high — 上游重构了 Membar、BufferRegion、CallGraph 等核心分析，并修改了 AllocationSlice、BufferRegionView 等接口。昇腾后端继承这些分析并可能受接口变更影响；同时 commit #11006 引入的 subslice 任意重塑涉及 LinearLayout 和 BufferRegion，可能影响昇腾的布局转换；多个 commit 标记为 ascend=likely/potentially，且昇腾 patch 可能基于旧有分析实现，存在冲突风险。
路径：lib/Dialect, include/triton, test/TritonNvidiaGPU, test/Conversion, third_party/nvidia, test/TritonGPU
- [core] bfb6c28b51 [analysis] Refactor synchronization and buffer-region analyses (NFC) (#11129)
- [core] b580312a0f [Membar] Enhance multi-buffered buffer-index disjointness analysis  (#10087)
- [core] f4fca2c0bc [MEMBAR] Handle cross call pending memory reads/writes (#11389)
- [core] dff2f7d035 [MEMBAR] process share mem dependency for op with scratch buffer (#11396)
- [core] c55f21c069 [MEMBAR] Track aliased shared memory effects (#11411)
- [core] 97de36a8bb [MEMBAR] Handle cross-call TMem and cluster barriers (#11391)
- ... 另有 27 个 commit

### 21. AMD TDM and async copy enhancements  (new_feature, 5 commits, areas: AMD, Gluon)
定义：该特性为 AMD 后端增加显式融合 TDM 拷贝操作、TDM 描述符存储/分散的软件流水线，以及优化异步加载间的屏障插入（方向和类型感知），以提升 gfx1250 上的拷贝性能并减少不必要的同步。对昇腾后端无直接影响，因为昇腾使用自有异步拷贝机制（如 AscendNPU 的 data_copy），不涉及 AMD TDM 或相关 IR trait。
影响：none — 所有改动均限定在 AMD 后端：新增 tdm.async_load_fused Gluon API 和 TritonAMDGPU fused TDM ops（仅用于 AMD gfx1250）；TDM 描述符存储/分散的流水线 pass 位于 TDMStoresPipeline，属于 AMD 专有 pass；Membar 过滤器的改进是针对 AMD 的 async_copy_global_to_local 操作新增 GlobalToLocalCopyTrait 并在 AMD 的 MembarUtility 中使用。昇腾后端不使用这些 AMD 特有的操作或 pass，也没有引用 GlobalToLocalCopyTrait，因此无代码影响。
路径：third_party/amd, test/Conversion, include/triton, python/triton, test/TritonGPU, python/test
- [core] 12686b2475 [Gluon][AMD][gfx1250] Add explicit fused TDM copy ops (#10628)
- [core] 682f467ab8 [AMD] Pipeline TDM descriptor stores and scatters in loops (#10564)
- [core] 28c3718e03 [AMD] Omit barriers between two async loads in Membar filter (#11367)

### 22. Gluon API and layout system  (new_feature, 14 commits, areas: BC Breaking, BC breaking, Examples, Gluon, gluon)
定义：该特性主要围绕 Gluon API 和布局系统进行更新，包括移除弃用的 block pointer、支持聚合类型运算、新增内联汇编和 packed 算术、改进自动布局传播等。对于昇腾后端，核心影响在于上游 Triton IR 和 Python 前端的变化需要适配，尤其是算子优先级、内联汇编操作数类型放宽以及布局推断逻辑调整。这些变化可能影响到昇腾对 Triton 语言的兼容性和代码生成流程。
影响：medium — 特性中多个核心 commit 涉及 Triton IR、Python 前端和 MLIR 基础设施，其中部分文件被昇腾 patch 直接修改，存在冲突风险。具体而言，commit #10990 修改了 code_generator.py 中的二元运算符分发逻辑，引入了算子优先级和聚合类型处理，而昇腾的 patch 也修改了该文件（如 tla/code_generator.py 中的 handle_scope_with 等），可能导致 patch 应用冲突或行为不一致。commit #11623 将 Triton elementwise_inline_asm 的输入类型从 TT_Type 放宽为 AnyType，并新增了 TTG_InlineAsmOp，这会影响昇腾的 TritonToLLVM 等 lowering passes，需要适配以支持新的操作数类型。commit #11685 改进了 Gluon 的自动布局传播，引入了新的 trait SameResultsType 并修改了 InferLayoutUtils.cpp，昇腾的布局相关 passes 可能需要同步调整。此外，移除 block pointer 会影响使用该特性的昇腾用户代码，但昇腾后端本身可能并无依赖。综合来看，需要修改现有 patch 并新增适配代码，故定为 medium。
路径：python/triton, python/test, python/examples, python/tutorials, include/triton, docs/gluon
- [core] 9d90c62ae8 [Gluon] Support aggregate operator dispatch (#10990)
- [core] 07a1b120fc [Gluon] Add native packed arithmetic API (#11084)
- [core] 4e33d6ddd0 [Gluon] Add per-thread inline assembly with descriptor operands (#11623)
- [core] 5cb4ad8e55 [Gluon] Improve auto layout propagation (#11685)
- ... 另有 8 个 commit

### 23. AMD direct-to-LDS and scaled layouts fixes  (hardware_specific, 6 commits, areas: AMD, Triton, triton_kernels)
定义：该特性是针对 AMD 后端的一组修复和改进，主要解决直接到 LDS 加载的布局不匹配问题，并改进紧凑 scale 张量在 scaled_upcast 中的处理，同时增强错误诊断、保留 volatile 载入、修正 E8M0 scale 解码等。对使用 Triton 的开发者而言，这些变更仅影响 AMD 硬件路径，提升 AMD GPU 上相关操作的编译正确性和代码质量。
影响：none — 本特性所有提交的涉及路径均为 third_party/amd 下的 AMD 专属代码、AMD 相关测试、以及 Python 端的 triton_kernels 等，昇腾后端不依赖这些 AMD 特定组件。唯一可能受影响的上游文件为 python/triton/runtime/interpreter.py，但其变更属于 E8M0 scale 解码的通用修复，仅当昇腾涉及相关数据类型（如 E8M0）且由上游 patch 修改该文件时才会产生 patch 冲突，但昇腾上下文未显示已修改 interpreter.py 的冲突点。由于昇腾专用代码路径不接触 AMD 布局或 scaled_upcast 逻辑，且无共享接口，判定为 none。
路径：third_party/amd, python/triton_kernels, python/test, test/Conversion, test/TritonGPU, python/triton
- [core] 7451f20359 [AMD][GFX9] Support blocked/shared order mismatch for direct-to-LDS loads (#10928)
- [core] 2419165d79 [AMD] Allow compact scales in scaled_upcast on CDNA4 (#11442)
- [core] a667a1aee8 [AMD][BACKEND] Improve emitted errors when a direct-to-LDS copy cannot be lowered (#10886)

### 24. Pipeliner and Scheduling Improvements  (improvement, 23 commits, areas: AMD, BACKEND, Blackwell, NFC, NVWS)
定义：该特性集主要改进 Triton 软件流水线和调度：修复了 Blackwell 上 back-to-back MMA 共享累加器的错误流水线，扩展 TMA store 流水线到 scf.while 循环，调整流水线缓冲区与谓词要求，并增强 warp-specialization 相关调度。对开发者而言，它能提升计算密集型 kernel 的性能，同时避免某些硬件上的错误优化。
影响：medium — 大部分改动面向 NVIDIA/AMD 硬件，但其中有几个核心改进直接触及通用流水线组件：TMA store 流水线扩展到 while 循环（#11125）修改了通用接口 pipelineTMAStores 和内部辅助函数，昇腾后端可能复用了这些接口或依赖其行为；Pipeliner 对非可推测操作的谓词要求（#11410 及其 revert）和缓冲区调整（#11786）会影响通用流水线，昇腾后端继承这些分析 pass 的行为。此外，一些 Blackwell 特定的修复引入在通用代码中但指向 NVIDIA 特定 op，对昇腾无直接影响，但 patch 冲突风险存在。
路径：lib/Dialect, test/TritonGPU, third_party/nvidia, include/triton, test/NVWS, python/test
- [core] 9e089e37bc [Blackwell] Fix incorrectly pipelined back-to-back MMAs sharing the same accumulator (#10858)
- [core] 156e20ee61 Revert "[Blackwell] Fix incorrectly pipelined back-to-back MMAs sharing the same accumulator" (#1097
- [core] 18f97b6f48 reland "[Blackwell] Fix incorrectly pipelined back-to-back MMAs sharing the same accumulator" (#1098
- [core] cc33962c4a [PIPELINER] Pipeline TMA stores in scf.while loops (#11125)
- [core] ad81746db1 [Pipeliner] Predicate non-speculatable operations (#11410)
- [core] bf9ad87232 Revert "[Pipeliner] Predicate non-speculatable operations" (#11427)
- ... 另有 17 个 commit

### 25. Interpreter and frontend consistency fixes  (improvement, 12 commits, areas: Frontend, INTERPRETER, TEST, interpreter)
定义：该特性修复了 Triton 解释器与编译后 GPU 行为不一致的多个问题，包括 int1 算术回绕、直方图边界处理、FMA 单次舍入、整数溢出回绕等，并改进了前端对整数到布尔存储和 tl.clamp 的支持。对昇腾后端而言，这些修复主要影响解释器模式下的语义正确性，部分前端改动可能影响昇腾的语义处理。
影响：medium — 多数改动集中在 python/triton/runtime/interpreter.py，该文件被昇腾 patch 直接修改，存在冲突风险。此外，python/triton/language/semantic.py 的改动涉及存储和 clamp 语义，昇腾后端可能依赖这些路径。核心解释器修复（如 FMA、溢出回绕）与昇腾设备行为一致性无直接关联，但需要确保昇腾 patch 不破坏这些修正，并验证昇腾扩展语义的兼容性。
路径：python/test, python/triton
- [core] e331a7c618 [INTERPRETER] Make int1 add/sub wrap around like the GPU (#10923)
- [core] cd513e2798 [INTERPRETER] Fix interpreter histogram counting values equal to num_bins (#11194)
- [core] 84741926ac [INTERPRETER] Fix double rounding in tl.fma (#11424)
- [core] 87b8277280 [INTERPRETER] Honor round_f32_to_tf32 on host tensor descriptor loads (#11751)
- ... 另有 6 个 commit

### 26. LLVM IR optimizations and backend passes  (perf, 8 commits, areas: BACKEND, BAKCEND, Backend, lib/Target)
定义：该特性为 Triton 编译器添加并调整 LLVM IR 优化遍，包括向量标量化和重新向量化，以改善代码生成。具体涉及新增用于消除冗余全集群 CTA 排名掩码的 pass、拆分部分使用 <2 x float> 向量的 pass、重新向量化提取加法的 pass，以及可选的 NVPTX 寄存器压力调度策略。这些优化主要针对 NVIDIA 后端，旨在提升特定内核性能，但部分 pass 位于通用 LLVMIR 层，可能对昇腾后端产生潜在影响。
影响：low — 该特性主要包含 8 个 commit，其中 4 个 core commit 均与 NVIDIA 后端强相关：commit 2 新增的 CanonicalizeLLVMIR pass 依赖 triton::nvgpu::ClusterCTAIdOp 和 triton::gpu::lookupNumCTAs，属于 NVIDIA 特有的集群支持；commit 3 和 4 新增的 ScalarizePackedFOpsPass 和 VectorizeExtractedAddsPass 明确针对 NVPTX，且 commit 5 已将其 revert；commit 6 的寄存器压力调度是 NVIDIA 后端编译选项。昇腾后端未使用这些 pass，也未通过 Python API 或 IR 接口依赖这些变更。相关 commit 中仅有 commit 1（PassInfoMixin 重构）可能影响公共头文件 LLVMPasses.h，但昇腾未直接使用这些 pass 类，且该重构仅为编译兼容性调整，对昇腾编译无影响。因此总体影响较低。
路径：lib/Target, python/src, python/test, test/LLVMIR, third_party/nvidia, lib/Conversion
- [core] 800558f674 [BACKEND] Canonicalize redundant full-cluster CTA-rank masks (#11332)
- [core] 0c91a25bf1 [Backend] Add LLVM pass to break up <2 x float> vectors (#11458)
- [core] 192c9543f2 [Backend] Add another SLPVectorizer workaround :( (#11502)
- [core] c349ce522e [BACKEND] Add per-kernel NVPTX register-pressure scheduling (#11477)
- ... 另有 2 个 commit

### 27. AMD RDNA buffer atomics and target cleanup  (hardware_specific, 6 commits, areas: AMD)
定义：该特性为 AMD GPU 后端添加了对 RDNA3/RDNA4 的 buffer 原子操作支持，并移除了对 RDNA1/RDNA2 的占位支持。它解决了 AMD 特定硬件上原子操作的性能和正确性问题，使开发者在支持的 AMD GPU 上能够使用更高效的 buffer 原子操作，同时清理了旧架构支持。
影响：none — 该特性仅涉及 AMD GPU 后端的代码和测试（third_party/amd 下），昇腾后端（third_party/ascend）完全独立于 AMD 后端，不依赖其 TargetFeatures、TritonAMDGPUOps 等接口。涉及的 test/Conversion、test/TritonGPU 等测试也是针对 AMD 的，昇腾不参与。因此对昇腾无影响。
路径：third_party/amd, test/Conversion, test/TritonGPU, include/triton, lib/Dialect, unittest/Dialect
- [core] c94564c10e [AMD] Fix buffer atomic min/max data type support matrix (#11018)
- [core] 61c02bcdba [AMD] Enable buffer atomics on RDNA3 (#11535)
- [core] 1298a6b13a [AMD] Enable RDNA4m buffer atomics and IEEE min/max (#11474)
- [core] 4c398335e0 [AMD] Remove RDNA1 and RDNA2 target support (#12042)

### 28. AMD buffer ops and pointer address space refactor  (breaking_change, 9 commits, areas: AMD, Backend)
定义：该特性包含两个核心变更：一是 AMD buffer 操作显式携带基地址指针类型，二是将 tt.ptr 地址空间从裸整数改为命名枚举。这一重构统一了指针类型表示，避免了通过臆造全局地址空间来推断指针类型的错误做法，使 IR 和 Python API 中的指针地址空间语义更清晰，对开发者意味着编写代码时需使用新的枚举值（如 global 或 descriptor）而非数字 1 或 0。
影响：high — 该特性修改了 tt.ptr 类型的地址空间参数类型（从 int 变为 PtrAddrSpace 枚举），并更改了 C++ 中的 getPointerType 和 getAddressSpace 函数签名。这些接口被昇腾后端直接或间接使用，且昇腾侧存在对上游源码的 patch（python/src/ir.cc、python/triton/language/core.py、python/triton/language/semantic.py），很可能产生冲突。此外，AMD buffer op 变更虽主要针对 AMD 后端，但其中对 getPointerTypeToElement 的 refactor 可能影响昇腾相关代码。总体需要修改现有 patch 或适配代码。
路径：test/TritonGPU, third_party/amd, test/Conversion, include/triton, python/test, third_party/proton
- [core] ecbf934568 [AMD] Carry buffer-op base address pointer in the op format (#11379)
- [core] bf4ce1b883 [Backend] Represent tt.ptr address space as a named enum (#11385)
- ... 另有 3 个 commit

### 29. Gluon CDNA5 API migration  (refactor, 16 commits, areas: AMD, Gluon, TEST, Test, docs)
定义：本特性是上游 Triton 对 AMD Gluon API 从 gfx1250 到 cdna5 的重命名迁移，主要涉及 Python 模块别名、示例/文档更新以及内部引用调整，对昇腾后端无直接功能影响。
影响：none — 该特性完全是 AMD Gluon 相关的 API 重命名、别名和文档/示例迁移，涉及路径均为 python/triton/experimental/gluon/amd、相关测试和文档，不触及 ascendas 后端核心。昇腾侧在 third_party/ascend 中使用的 Triton 接口（如 backend/compiler.py、driver.py 等）均不依赖这些 AMD 专用模块。所有相关 commit 中标记 ascend=none，说明上游开发者未发现对昇腾的影响。
路径：python/triton, third_party/amd, python/test, docs/gluon, python/src, test/TritonGPU
- [core] 4b65f412cd [AMD][Gluon] Add cdna5 alias for gfx1250 and document it (#11152)
- [core] 446f56ffd1 [Gluon][AMD] Move gfx1250 APIs to cdna5 (#11183)
- [core] 585d0892ff [AMD][Gluon] NFC: Migrate consumers to CDNA5 APIs (#11213)
- ... 另有 10 个 commit

### 30. Gluon cache policy attributes  (new_feature, 4 commits, areas: AMD, Gluon, include/triton)
定义：该特性将缓存策略从简单的 cache_modifier/eviction_policy 枚举对升级为统一的 CachePolicy IR 属性，并在 Gluon 中暴露丰富的 cache_policy 参数。这简化了缓存控制，提高了可移植性，并允许更细粒度的缓存提示。对使用 Triton 的开发者来说，这意味着更清晰、更可定制的缓存行为控制。
影响：medium — 核心变更引入了 TT_CachePolicyAttr 和 TTNG_CachePolicyAttr，替代了 load/store 操作中的 cache_modifier 和 eviction_policy 属性。昇腾后端依赖这些属性进行内存访问优化（TritonToLLVM 等 passes）和 Python 端语义处理，需要适配新的属性结构。同时，修改了被 Ascend patch 直接修改的 TritonAttrDefs.td 和 core.py/semantic.py/interpreter.py/ir.cc，存在 patch 冲突风险。相关 commit 还包含 AxisInfo hints 在 inline 后的保留（昇腾后端可能受益）和 AMD 地址空间映射（昇腾可能参考）。
路径：python/triton, include/triton, third_party/amd, lib/Dialect, test/Conversion, test/TritonGPU
- [core] 4631efa58d Preserve AxisInfo hints on inlined jit call results (#11150)
- [core] f9f6687617 [Gluon] Expose rich cache policies (#11482)

### 31. NVIDIA reductions and redux enablement  (perf, 10 commits, areas: Backend, GPU, NVIDIA)
定义：该特性为 NVIDIA Blackwell/Rubin 启用 FP32 三元归约和 64 位整数 redux 指令，并改进小规模归约的处理。对昇腾后端影响较小，因为昇腾硬件不支持 NVIDIA 专属的 redux 指令，且相关改动主要在 NVIDIA 后端代码中，昇腾侧无需适配或仅需验证通用接口变更。
影响：low — 核心改动集中在 third_party/nvidia 的 TargetInfo.cpp/h 中，昇腾后端不依赖 NVIDIA 的 redux 指令。部分改动涉及通用接口，如 commit 3、9、10 修改了 TargetInfoBase 或 ReduceOpToLLVM，但昇腾侧未直接调用这些接口或已有 patch 不会冲突。根据昇腾代码库，third_party/ascend 下无 TargetInfo 实现，其 reduce lowering 在 TritonToLLVM pass 中独立完成，因此影响有限。
路径：third_party/nvidia, test/Conversion, python/test, third_party/amd, include/triton, lib/Conversion
- [core] 4fa6ce6f86 [NVIDIA] Enable FP32 warp reductions on datacenter Blackwell and Rubin (#11299)
- [core] fe79f7557c [NVIDIA] Enable ternary min/max reductions (#11302)
- [core] d61ec7f6d0 [NVIDIA] Use redux for 64-bit integer min/max reductions (#11788)
- [core] e2e356723c [NVIDIA] Use redux for 64-bit integer sum reductions (#11816)
- [core] cc47464909 [NVIDIA] Use redux for 64-bit bitwise reductions (#11813)
- [core] 92d654e209 [Backend] Emit redux for < 32 elements (#11823)
- ... 另有 4 个 commit

### 32. AMD Scaled Downcast FP4/8 Gluon Ops  (new_feature, 2 commits, areas: AMD, gluon)
定义：该特性为 AMD GPU 新增了 amdgpu.scaled_downcast_fp4/8 操作，用于 MXFP4/MXFP8 格式转换，并映射到 CDNA4/CDNA5 硬件指令，同时改进了 Hopper FP4 张量描述符的离线构造。对昇腾后端而言，其核心改动（AMD 专属 op 和 Hopper 离线描述符构造）不直接涉及 NPU 路径，但上游将 UpcastFpOpInterface 重命名为 CastFpOpInterface，可能影响昇腾侧借用该接口的现有代码，需要适配。
影响：low — 上游改动主要新增 AMD GPU 的 Gluon ops（amdgpu.scaled_downcast_fp4/8）和 Hopper FP4 描述符离线构造，这两部分均不涉及昇腾后端。唯一可能影响昇腾的是将 UpcastFpOpInterface 重命名为 CastFpOpInterface，若昇腾代码中使用了该接口（例如 third_party/ascend/lib 下的 C++ passes），则需要同步修改，否则编译会报错。但昇腾侧并未直接修改该接口定义，且当前基线（基于上游 3.6.0）中该接口已存在，改名是上游行为，昇腾只需跟随修改引用处即可，影响范围很小。
路径：third_party/amd, python/triton, lib/Dialect, include/triton, python/test, test/TritonGPU
- [core] 87cc744f7d [AMD][GLUON] Add scaled_downcast for MXFP4/MXFP8 (#11377)
- [core] a41a23d70d [gluon] Allow offline FP4 descriptor construction (#11198)

### 33. AMD TheRock support and backend refactors  (hardware_specific, 6 commits, areas: AMD, BACKEND)
定义：该特性包含 6 个 commit，主要围绕 AMD TheRock 运行时支持与后端重构。核心改动包括：改进 HIP 库发现与加载、LLVM 选项管理线程安全化、AMD target triple 支持子架构、使用稳定 Python C API 以及避免 GIL 死锁。对使用 Triton 的开发者而言，这些改动提高了 AMD 后端在新运行时上的稳定性和性能，减少了与运行时环境的耦合；其中部分重构（如 LLVM 选项线程安全）可能影响所有后端，需要其他后端适配。
影响：medium — 该特性虽然主要针对 AMD 后端，但涉及多处跨后端接口的重构，可能影响昇腾后端的现有 patch 和构建。具体包括：
1. commit 5 对 LLVM 命令行选项管理进行线程安全改造，引入 ScopedLLVMOptions 和 ExclusiveLLVMOptionAccess，并修改了 LLVM 选项的使用方式。昇腾后端在编译过程中可能依赖类似的 LLVM 选项设置，其现有 patch 可能需对齐。
2. commit 5 将 AMD expert scheduling 从全局选项改为 per-function attribute，昇腾后端若有类似调度优化需关注 IR 属性变化。
3. commit 3 修改了 LLVM target triple 的构造方式，昇腾后端同样需要为 NPU 指定 target triple，若上游接口函数签名变化，昇腾后端的相关调用需要适配。
4. commit 6 将库查找逻辑从 Python 移至 C++ 扩展，虽主要针对 AMD 库，但昇腾后端也使用类似的动态库加载机制，可能需要参考该模式以避免 GIL 死锁。
5. 构建系统对 Instrumentation 插件增加了链接选项，昇腾后端若有类似插件需检查链接行为。
综合来看，需要修改昇腾后端的部分代码或 patch，以兼容上游接口变化。
路径：third_party/amd, python/test, lib/Tools, third_party/nvidia, unittest/Tools, python/triton_kernels
- [core] 040039b88c [AMD] Improve TheRock runtime support (#11398)
- [core] 528fece530 [AMD] Avoid false HIP runtime mismatch with TheRock (#11492)
- [core] 290d7da330 [AMD] Use subarchitecture-aware target triples (#11532)
- [core] 63eacee4d6 [AMD] Avoid GIL deadlock during HIP library lookup (#11265)

### 34. Layout conversion and reshape changes  (breaking_change, 3 commits, areas: BC BREAKING, test/TritonGPU)
定义：该特性包含三个相关 commit：第一个移除了 blocked layout 转线性布局时生成的零寄存器基（例如 [0,0] 向量），从而简化了线性布局表示并可能消除一些冗余转换；第二个回滚了之前 reshape 时推断切片编码的改动，因为该改动破坏了依赖 DistributedLinearLayout 的 Gluon 代码；第三个针对 legacy reshape（增减单位维度）恢复了切片编码推断，在不改变 broadcast 或元素每线程数时保留切片编码。对开发者而言，这意味着布局转换和 reshape 的编码推断行为发生了变化，可能影响生成的代码和性能，尤其是依赖特定布局编码的下游用户需要适配。
影响：medium — 昇腾后端实现了自己的 TritonGPU 到设备 IR 的转换（TritonToLLVM、TritonToStructured 等），并依赖上游的线性布局转换和 reshape 布局推断。commit 1 改变了线性布局的规范化形式，可能导致昇腾侧生成的 IR 中线性布局属性与预期不一致，进而影响下游 pass 的匹配和代码生成；commit 2 和 3 涉及 reshape 的切片编码推断，昇腾后端有自己的 reshape 处理逻辑（可能在 TritonToStructured 或相关 pass 中），需要确保与上游行为保持一致。此外，昇腾 patch 集中可能包含对上游相关代码的修改，存在 patch 冲突风险。
路径：test/TritonGPU, lib/Dialect, unittest/Dialect, test/Conversion, python/test, third_party/amd
- [core] 7ff97e3109 [BC BREAKING] Remove zero register bases from blocked layouts  (#11541)
- [core] 661a346716 Revert "Infer slice encodings for reshapes" (#11658)

### 35. NVIDIA atomic load/store and lowering  (new_feature, 2 commits, areas: Backend, Language)
定义：该特性引入了专用的 tl.atomic_load 和 tl.atomic_store 操作及其 Python API，用于替代之前通过原子 RMW 操作模拟普通原子读写的做法，并通过内联 PTX 指令修复了 NVIDIA GPU 上因编译器误优化导致的挂起问题，同时支持 128 位向量化原子操作。对开发者而言，可以更安全、高效地表达原子读写。
影响：medium — 上游新增了 AtomicLoadOp 和 AtomicStoreOp，并修改了 AtomicOpInterface 和 TargetInfoBase 接口，这些接口和操作会被昇腾后端的 TritonToLLVM 和 TritonToStructured 等 lowering 路径间接依赖；同时 Python 语言层新增了 atomic_load/atomic_store API，昇腾后端需要注册或兼容这些操作；此外，相关补丁文件可能直接修改了被昇腾 patch 覆盖的文件（如 python/triton/language/core.py、python/src/ir.cc），存在冲突风险。
路径：lib/Dialect, third_party/amd, third_party/nvidia, include/triton, lib/Conversion, python/test
- [core] cbd1e7df8a [Language] Add dedicated atomic_{load,store} ops (#11591)
- [core] 6254d1e2cf [Backend] Lower atomic_{load,store} with inline ptx (#11821)
