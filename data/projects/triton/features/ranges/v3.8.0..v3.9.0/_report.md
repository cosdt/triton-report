# 聚类评估：triton v3.8.0..v3.9.0

- commit 总数 684；特性 44 个；其他变更 182（27%）
- 图：160 个社区 → 246 个候选簇（2319 条边，57 个枢纽文件被排除）；自检操作数 None
- 目标密度 [10, 27]；单 commit 特性 0 个；平均置信度 0.76
- 其他变更按区域：AMD 53, BACKEND 31, CI 12, TEST 9, LLVM 7, Gluon 7, Build 7, DOCS 6, NVIDIA 5, python/test 3

| # | 特性 | kind | commits (core) | 影响 | 工作量 | 置信 | 区间 |
|---|---|---|---|---|---|---|---|
| 1 | Autotuner improvements | improvement | 4 (4) | - | - | 0.80 | 2026-06-23 ~ 2026-09-05 |
| 2 | Pointer address space representation | breaking_change | 10 (4) | - | - | 0.70 | 2026-06-24 ~ 2026-09-30 |
| 3 | triton_kernels MXFP4 layout conversion | perf | 11 (4) | - | - | 0.75 | 2026-06-24 ~ 2026-09-08 |
| 4 | Python bindings migration to nanobind & stable ABI wheels | refactor | 2 (2) | - | - | 0.70 | 2026-06-24 ~ 2026-07-28 |
| 5 | FPSan | improvement | 16 (5) | - | - | 0.80 | 2026-06-24 ~ 2026-09-29 |
| 6 | GSan (GPU sanitizer) | improvement | 22 (8) | - | - | 0.85 | 2026-06-24 ~ 2026-10-01 |
| 7 | RemoveLayoutConversions remat & hoisting | refactor | 16 (6) | - | - | 0.75 | 2026-06-24 ~ 2026-09-29 |
| 8 | ConcurrencySanitizer (ConSan) | new_feature | 33 (8) | - | - | 0.95 | 2026-06-25 ~ 2026-09-21 |
| 9 | Unique-element LLVM lowering | perf | 9 (4) | - | - | 0.75 | 2026-06-25 ~ 2026-09-28 |
| 10 | tl.atomic_load/store and atomic_poll | new_feature | 7 (5) | - | - | 0.85 | 2026-06-26 ~ 2026-09-17 |
| 11 | Multi-CTA cluster barrier & mbarrier | new_feature | 20 (6) | - | - | 0.80 | 2026-06-26 ~ 2026-09-30 |
| 12 | Frontend semantic fixes | breaking_change | 24 (6) | - | - | 0.70 | 2026-06-26 ~ 2026-09-29 |
| 13 | triton-ext plugin API | new_feature | 6 (3) | - | - | 0.70 | 2026-06-27 ~ 2026-09-26 |
| 14 | Reshape slice-encoding inference | improvement | 12 (3) | - | - | 0.70 | 2026-07-01 ~ 2026-09-16 |
| 15 | Proton RocprofSDK profiling | hardware_specific | 19 (7) | - | - | 0.90 | 2026-07-03 ~ 2026-09-19 |
| 16 | Software pipeliner | improvement | 24 (8) | - | - | 0.85 | 2026-07-05 ~ 2026-09-30 |
| 17 | AMD TDM async copies on gfx1250 | hardware_specific | 14 (3) | - | - | 0.80 | 2026-07-06 ~ 2026-09-29 |
| 18 | Membar analysis & BufferRegion | perf | 32 (8) | - | - | 0.85 | 2026-07-07 ~ 2026-09-10 |
| 19 | Reduction & scan lowering perf | perf | 16 (6) | - | - | 0.80 | 2026-07-07 ~ 2026-09-30 |
| 20 | triton_kernels topk | new_feature | 3 (3) | - | - | 0.75 | 2026-07-07 ~ 2026-08-25 |
| 21 | FP4/scaled-dot correctness | improvement | 9 (4) | - | - | 0.70 | 2026-07-07 ~ 2026-09-28 |
| 22 | TMEM subslice & Blackwell MMA lowering | new_feature | 10 (3) | - | - | 0.75 | 2026-07-07 ~ 2026-09-21 |
| 23 | gfx1250 Gluon examples | infra_docs_tests | 5 (3) | - | - | 0.65 | 2026-07-09 ~ 2026-08-05 |
| 24 | AMD target enablement & numeric fixes | hardware_specific | 11 (3) | - | - | 0.60 | 2026-07-10 ~ 2026-09-30 |
| 25 | triton_kernels matmul opt-flags | improvement | 20 (4) | - | - | 0.80 | 2026-07-11 ~ 2026-09-30 |
| 26 | OptimizeThreadLocality reductions | perf | 10 (3) | - | - | 0.80 | 2026-07-13 ~ 2026-09-21 |
| 27 | Blackwell packed arithmetic | hardware_specific | 7 (3) | - | - | 0.75 | 2026-07-14 ~ 2026-09-28 |
| 28 | Encoding trait dispatch refactor | refactor | 7 (3) | - | - | 0.70 | 2026-07-15 ~ 2026-09-15 |
| 29 | Frontend AST & JIT improvements | improvement | 22 (7) | - | - | 0.80 | 2026-07-15 ~ 2026-09-28 |
| 30 | NVIDIA Rubin support | hardware_specific | 9 (3) | - | - | 0.75 | 2026-07-17 ~ 2026-09-21 |
| 31 | Shared-memory alias and race analysis improvements | improvement | 3 (1) | - | - | 0.60 | 2026-07-17 ~ 2026-09-10 |
| 32 | Interpreter correctness | improvement | 13 (4) | - | - | 0.75 | 2026-07-18 ~ 2026-09-14 |
| 33 | Gluon cache policy & packed math | new_feature | 8 (2) | - | - | 0.75 | 2026-07-19 ~ 2026-09-23 |
| 34 | Gluon AMD FP4/MXFP conversion ops | new_feature | 7 (3) | - | - | 0.75 | 2026-07-20 ~ 2026-09-17 |
| 35 | NVIDIA codegen perf series | perf | 15 (4) | - | - | 0.75 | 2026-07-24 ~ 2026-09-18 |
| 36 | AMD RDNA4 enablement | hardware_specific | 15 (3) | - | - | 0.85 | 2026-07-29 ~ 2026-10-01 |
| 37 | CLC (cluster launch control) | new_feature | 7 (1) | - | - | 0.75 | 2026-07-30 ~ 2026-09-23 |
| 38 | Proton intra-kernel event instrumentation | new_feature | 3 (2) | - | - | 0.75 | 2026-08-04 ~ 2026-09-09 |
| 39 | AxisInfo analysis | improvement | 4 (3) | - | - | 0.75 | 2026-08-14 ~ 2026-09-02 |
| 40 | TCGen5 MMA performance optimizations | perf | 3 (2) | - | - | 0.75 | 2026-08-16 ~ 2026-08-24 |
| 41 | Gluon inline_asm descriptor operands and side-effect handling | new_feature | 3 (1) | - | - | 0.60 | 2026-09-01 ~ 2026-09-10 |
| 42 | Warp-specialization partition lowering fixes | improvement | 3 (2) | - | - | 0.70 | 2026-09-11 ~ 2026-09-21 |
| 43 | Histogram lowering | perf | 3 (3) | - | - | 0.90 | 2026-09-14 ~ 2026-09-18 |
| 44 | Gluon AMD codegen hints and MFMA fixes | hardware_specific | 5 (2) | - | - | 0.75 | 2026-08-06 ~ 2026-09-24 |

## 每个特性的摘要与代表性 commit

### 1. Autotuner improvements  (improvement, 4 commits, areas: AUTOTUNER, python/test)
定义：autotuner 配置剪枝、分数 top_k、参数校验与缓存键修复
路径：python/test, python/triton
- [core] 27c1b01fdc fix(autotuner): keep at least one config when a fractional top_k rounds to zero (#10689)
- [core] f151bed979 fix: include IR overrides in autotune cache keys (#10880)
- [core] b83aa684e4 fix(autotuner): apply fractional top_k after early pruning (#10967)
- [core] 20e6ba8648 [AUTOTUNER] Reject autotune name lists that are not kernel arguments (#11602)

### 2. Pointer address space representation  (breaking_change, 10 commits, areas: AMD, Backend)
定义：把 tt.ptr 地址空间改为命名枚举并显式携带基址指针类型，统一指针张量 lowering
路径：third_party/amd, test/Conversion, test/TritonGPU, third_party/proton, include/triton, python/triton
- [core] ecbf934568 [AMD] Carry buffer-op base address pointer in the op format (#11379)
- [core] bf4ce1b883 [Backend] Represent tt.ptr address space as a named enum (#11385)
- [core] aeafd7bd93 [AMD] Map tl.const pointer args to constant address space (#11294)
- [core] 4c398335e0 [AMD] Remove RDNA1 and RDNA2 target support (#12042)
- ... 另有 4 个 commit

### 3. triton_kernels MXFP4 layout conversion  (perf, 11 commits, areas: KERNELS, python/triton_kernels)
定义：Hopper/Blackwell MXFP4 存储布局的高性能直接转换与 out= 转换接口
路径：python/triton_kernels, python/triton
- [core] 2ddf835cf6 [KERNELS] Reduce MXFP4 layout conversion allocations (#11360)
- [core] cd925d1d15 [KERNELS] Convert Hopper and Blackwell FP4 directly to strided layouts (#11387)
- [core] e3ed292bbe [KERNELS] Allow layout conversion into existing storage (#11504)
- [core] 5198bceaf9 [KERNELS] Accelerate Blackwell and Hopper layout conversions (#11565)
- ... 另有 5 个 commit

### 4. Python bindings migration to nanobind & stable ABI wheels  (refactor, 2 commits, areas: python/src, release)
定义：把 Python C++ 绑定从 pybind11 迁移到 nanobind，并支持 Python Stable ABI (abi3) wheel 构建（TRITON_STABLE_ABI、Py_LIMITED_API）。
路径：python/src, third_party/proton, python/triton, CMakeLists.txt, python/test, setup.py
- [core] ec2b08420d Switch Python bindings to nanobind (#10283)
- [core] 23ca0e48a2 [release] Enable abi3 wheels for Python 3.12+ (#10958)

### 5. FPSan  (improvement, 16 commits, areas: FPSAN, FPSan, Gluon, SANITIZER, docs/programming-guide)
定义：浮点 sanitizer 改进：inline asm 插桩、payload 位混合优化、clamp/MMA 建模修复
路径：test/TritonGPU, lib/Dialect, python/test, docs/programming-guide, third_party/nvidia, python/triton
- [core] 9c795a41fc [FPSAN] Support clamp payload semantics (#10707)
- [core] 5e1c7de107 [FPSAN] Support inline assembly (#10857)
- [core] 3c6bc11c17 reland "[FPSAN] pure inline assembly instrumentation" (#10908)
- [core] 4a4243f426 [FPSAN] Mix every discarded downcast bit (#11083)
- [core] c4b6eebae5 [FPSan] Remove dead helpers and diagnose calls requiring inlining (#11489)
- ... 另有 10 个 commit

### 6. GSan (GPU sanitizer)  (improvement, 22 commits, areas: FPSAN, GSAN, GSan, INSTRUMENT, NVIDIA)
定义：设备端 GPU 竞态/错误检测器 GSan 的建模完善：PDL/GDC、mbarrier、原子操作、TMA 描述符、CUDA graph 依赖等
路径：python/triton, python/test, third_party/nvidia, include/triton, test/Conversion, lib/Dialect
- [core] 38bdcef164 [GSan] Support chaining releases with atomic rmw (#10677)
- [core] 068f82ae35 [GSan] Fix GSAN atomic lowerings (#10944)
- [core] e957c4546f [GSan][IR] Make GDC ops IR nodes, and support PDL in GSan (#11020)
- [core] 76940ad348 [GSan] Model cluster synchronization (#11135)
- [core] 3277063a66 [GSan] Avoid materializing full pointer tensors for TMA accesses (#11297)
- [core] ef08c7fc41 [GSan] Add gsan.reset() (#11342)
- ... 另有 16 个 commit

### 7. RemoveLayoutConversions remat & hoisting  (refactor, 16 commits, areas: TRITONGPU, TritonGPU, lib/Dialect, python/test, tritongpu)
定义：布局转换消除中的重物化、提升与广播吸收优化及其回归回退
路径：lib/Dialect, test/TritonGPU, include/triton, python/test, test/TritonNvidiaGPU
- [core] c18f1bae1d Fix dangling pointers in rematMapping (#10706)
- [core] 78c9b677f6 [TritonGPU] Preserve safe hoisting without remat splitting (#11003)
- [core] 8a53c53187 Fix missed updateRematMapping in backward remat (#11029)
- [core] d2bc731790 Block remat of non-pure ops (#11001)
- [core] 6e75873604 [TRITONGPU] Try reusing existing layout rematerialization before hoisting layout conversion  (#11538
- [core] 0d564c5bbf [TritonGPU] Restore dot operand rematerialization reuse (#11940)
- ... 另有 10 个 commit

### 8. ConcurrencySanitizer (ConSan)  (new_feature, 33 commits, areas: CONSAN, ConSan, Consan, include/triton)
定义：并发 sanitizer 对 mbarrier、async proxy、scratch 与 scatter 的竞态建模
路径：lib/Dialect, include/triton, test/TritonGPU, python/test, lib/Analysis, test/Analysis
- [core] 5c2815acec [CONSAN] Implementing fence-async-proxy modeling (#10668)
- [core] cd51bcc1e8 Support local gather and scatter in ConSan (#10736)
- [core] b5b00c8957 [ConSan] Fine-grained alias analysis (#10948)
- [core] 9f95cc7fab [ConSan] Track barrier storage lifetimes (#11244)
- [core] 9e5b3c8a28 [ConSan] Track mbarrier publications by phase (#11310)
- [core] 18a3c97406 [ConSan] Track compiler-owned scratch across function calls (#11268)
- ... 另有 27 个 commit

### 9. Unique-element LLVM lowering  (perf, 9 commits, areas: AMD, BACKEND, Backend, NVIDIA, lib/Conversion)
定义：布局下降只处理唯一元素，减少寄存器与 IR 膨胀
路径：lib/Conversion, third_party/nvidia, third_party/amd, test/Conversion, include/triton, lib/Dialect
- [core] 10aa0f91ba Remove broadcasted registers in llvm struct (#10722)
- [core] 9bf690792e Use unique elements in simple lowerings (#10752)
- [core] f2b81b7713 [BACKEND] Use unique registers for within-thread layout conversions (#10961)
- [core] 2074a1b8a5 [BACKEND] Allow warpshuffles when warp and block can read off broadcasted copies (#11646)
- ... 另有 3 个 commit

### 10. tl.atomic_load/store and atomic_poll  (new_feature, 7 commits, areas: BACKEND, Backend, Language, NVIDIA)
定义：新增专用原子读写与自旋轮询前端算子及其全栈下降支持
路径：test/Conversion, python/test, lib/Conversion, python/triton, include/triton, lib/Dialect
- [core] 8bf4c66360 [Language] Add tl.atomic_poll operation (#10723)
- [core] c57bbbd8c1 [BACKEND] Insert CTA barriers for atomic memory semantics (#10816)
- [core] d66e9c0980 [BACKEND] Generalize atomic_poll to tensor pointers (#11540)
- [core] cbd1e7df8a [Language] Add dedicated atomic_{load,store} ops (#11591)
- [core] 6254d1e2cf [Backend] Lower atomic_{load,store} with inline ptx (#11821)
- ... 另有 1 个 commit

### 11. Multi-CTA cluster barrier & mbarrier  (new_feature, 20 commits, areas: BACKEND, CONSAN, FIX, IR, MultiCTA)
定义：多 CTA mbarrier 语义、集群屏障插入与 CTA 布局分配改进
路径：third_party/nvidia, lib/Dialect, test/Conversion, include/triton, test/TritonNvidiaGPU, python/test
- [core] 8c8f04f642 [NVIDIA] Synchronize multi-CTA kernels at exit (#10656)
- [core] 56cac4e804 [BACKEND] Emit .{release,acquire}.cluster in barrier ops (#10922)
- [core] 63f3fd78b7 [BACKEND] Several cross-CTA synchronisation fixes (#10975)
- [core] ed9deeb586 [MultiCTA] Add `from_ctas` to arrive / expect (#10926)
- [core] 64c974fda6 [TRITONGPU] Simplify the PlanCTA and rename it to AssignCTALayouts (#10325)
- [core] 55372482a9 [NVIDIA] Fix CGA layout assignment for batched dots (#11811)
- ... 另有 14 个 commit

### 12. Frontend semantic fixes  (breaking_change, 24 commits, areas: BAKCEND, BC Breaking, BC-Breaking, BC-breaking, DOCS)
定义：tl 算子语义与类型提升修复：softmax/topk/flip、bf16 提升路径、cat/histogram 校验
路径：python/triton, python/test, test/Conversion, docs/python-api, third_party/nvidia, python/triton_kernels
- [core] dad62558eb [BC Breaking] fix(language): promote fp8 division and modulo to float32 (#10883)
- [core] 31b1bf9aed [FRONTEND] Fix tl.softmax normalizing along the wrong axis (#11406) (#11409)
- [core] 2a179bcd00 [BC-Breaking][Frontend] Fix min/max type promotion (#11472)
- [core] b8ccfc1d7d [BC-breaking][Frontend] Remove outdated bfloat16 promotion rules (#11473)
- [core] 972d18aa09 [BAKCEND] Use native FP16/BF16 conversions on SM90+ (#11699)
- [core] 27c767ca43 [Frontend] Support integers in tl.clamp (#12005)
- ... 另有 18 个 commit

### 13. triton-ext plugin API  (new_feature, 6 commits, areas: LLVM, triton-ext)
定义：Triton 扩展机制：以 .extend_with() 取代插件环境变量并随 wheel 分发头文件
路径：python/src, python/test, examples/plugins, CMakeLists.txt, Makefile, setup.py
- [core] c05aa65087 [triton-ext] Prepend `add_` to pass functions (#10737)
- [core] efc248cc48 [triton-ext] Add Triton headers/definitions to wheel (#10847)
- [core] 947a8528bc [triton-ext] Replace `TRITON_PLUGIN_PATHS` with explicit `.extend_with()` functions (#10775)

### 14. Reshape slice-encoding inference  (improvement, 12 commits, areas: AMD, BACKEND, BC BREAKING, lib/Dialect, test/TritonGPU)
定义：reshape 中 slice 编码的推断与保留，修复 Gluon DistributedLinearLayout 场景
路径：test/TritonGPU, lib/Dialect, include/triton, third_party/amd, unittest/Dialect, test/Triton
- [core] b75cf6c899 Support expand-dims reshapes (#10516)
- [core] 3f12c4582f Generalize split and join layout handling (#10749)
- [core] 16a0089b12 Infer slice encodings for legacy reshapes (#11799)
- ... 另有 6 个 commit

### 15. Proton RocprofSDK profiling  (hardware_specific, 19 commits, areas: AMD, PROTON, Proton, TEST, proton)
定义：Proton 在 AMD 上的 RocprofSDK 分析、时间戳对齐与生命周期修复
路径：third_party/proton, .github/workflows, third_party/amd
- [core] 87a4ab9259 [PROTON][AMD] Add ROCProfiler-SDK graph replay attribution (#10506)
- [core] 0f0408f078 [PROTON] Align CPU & GPU timestamps (#10954)
- [core] d6805c799a [AMD] rocprofsdk finalization fix for proton (#11009)
- [core] 6e51a9bf1b [PROTON] Enable cudagraph metadata profiling (#10989)
- [core] f9fd4f7689 [PROTON] Enable rocprof sdk periodic profiling with cudagraph (#10999)
- [core] c3b5ee68f7 [PROTON] Enable all cudagraph tests (#11042)
- ... 另有 13 个 commit

### 16. Software pipeliner  (improvement, 24 commits, areas: BACKEND, Blackwell, Gluon, NVIDIA, PIPELINE)
定义：软件流水线的正确性修复、TMA store 流水化与谓词化改进
路径：lib/Dialect, test/TritonGPU, python/test, python/tutorials, include/triton, python/triton
- [core] aeef4e77e4 [BACKEND] Disable unaligned descriptor -> TMA conversion (#10898)
- [core] 9e089e37bc [Blackwell] Fix incorrectly pipelined back-to-back MMAs sharing the same accumulator (#10858)
- [core] cc33962c4a [PIPELINER] Pipeline TMA stores in scf.while loops (#11125)
- [core] 8f80860f19 [TRITONGPU] FuseNestedLoops: only trust llvm.assume that dominates the loop (#11521)
- [core] 4a57ffb21d [TRITONGPU] Preserve empty inner loops during flattening (#11607)
- [core] 59c11c8d8d [TRITONGPU] Reland empty inner loop flattening fix (#11688)
- ... 另有 18 个 commit

### 17. AMD TDM async copies on gfx1250  (hardware_specific, 14 commits, areas: AMD, Gluon, MLIR)
定义：gfx1250 TDM 融合拷贝、流水线与 Gluon API 支持
路径：third_party/amd, test/TritonGPU, test/Conversion, lib/Conversion, include/triton, python/triton
- [core] 12686b2475 [Gluon][AMD][gfx1250] Add explicit fused TDM copy ops (#10628)
- [core] 682f467ab8 [AMD] Pipeline TDM descriptor stores and scatters in loops (#10564)
- [core] 561af66a81 [AMD][GFX1250] TDM copy reordering in the pipeliner (#11929)
- ... 另有 8 个 commit

### 18. Membar analysis & BufferRegion  (perf, 32 commits, areas: AMD, Allocator, Analysis, BufferRegion, DIALECT)
定义：基于 buffer 区域分析的 membar/屏障插入重构与冗余屏障消除
路径：include/triton, lib/Dialect, lib/Analysis, test/Analysis, test/TritonNvidiaGPU, test/TritonGPU
- [core] 85bd771052 [Allocator] Partition-aware allocation in calculateStarts (#10794)
- [core] c3351aa4ab [analysis] Generalize and refactor buffer region analysis (#11045)
- [core] b580312a0f [Membar] Enhance multi-buffered buffer-index disjointness analysis  (#10087)
- [core] 2062702ea6 [NVIDIA] Make ProxyFenceInsertion better (#11128)
- [core] 310241f824 [TRITONGPU][NVIDIA] Hoist cross cta mbarrier invalidation/initialization out of loops (#10727)
- [core] f4fca2c0bc [MEMBAR] Handle cross call pending memory reads/writes (#11389)
- ... 另有 26 个 commit

### 19. Reduction & scan lowering perf  (perf, 16 commits, areas: BACKEND, Backend, GPU, NVIDIA, TEST)
定义：redux.sync、直方图与 scan 的 lowering 性能优化系列
路径：test/Conversion, third_party/nvidia, python/test, lib/Analysis, third_party/amd, lib/Conversion
- [core] 78420176f2 [Backend] Use single shuffle for warp-flip in reversed scan (#11070)
- [core] fe79f7557c [NVIDIA] Enable ternary min/max reductions (#11302)
- [core] d61ec7f6d0 [NVIDIA] Use redux for 64-bit integer min/max reductions (#11788)
- [core] e2e356723c [NVIDIA] Use redux for 64-bit integer sum reductions (#11816)
- [core] cc47464909 [NVIDIA] Use redux for 64-bit bitwise reductions (#11813)
- [core] 92d654e209 [Backend] Emit redux for < 32 elements (#11823)
- ... 另有 10 个 commit

### 20. triton_kernels topk  (new_feature, 3 commits, areas: KERNELS, TRITON_KERNELS, triton_kernels)
定义：topk 支持非 2 的幂与大于 32 的宽度及相关修复
路径：python/triton_kernels
- [core] 559ff2960f [TRITON_KERNELS] Prevent padded top-k experts under FPSan (#10814)
- [core] 8512cf89a3 [KERNELS] topk: don't specialize on bitmatrix strides (fixes per-batch-size recompiles) (#10875)
- [core] dda532b66d [triton_kernels] Support arbitrary top-k widths (#11445)

### 21. FP4/scaled-dot correctness  (improvement, 9 commits, areas: AMD, AccelerateMatmul, BAKCEND, Blackwell, NVIDIA)
定义：MXFP4/NVFP4 MMA 选择、E8M0 scale 解码与 padded TMA 描述符选择等正确性修复
路径：lib/Dialect, third_party/amd, python/test, test/TritonGPU, python/triton_kernels, include/triton
- [core] 2ddb39586b [SM120] Fallback MN-packed FP4 MMA to the decomposition path (#10726)
- [core] 58e1098c97 [Blackwell] Fix NVFP4 MMA with MN-major packed operand (#11245)
- [core] 2419165d79 [AMD] Allow compact scales in scaled_upcast on CDNA4 (#11442)
- [core] 66aa2f8a62 [Triton] Fix E8M0 scale decoding (#11624)
- ... 另有 3 个 commit

### 22. TMEM subslice & Blackwell MMA lowering  (new_feature, 10 commits, areas: BACKEND, Blackwell, CORE, FPSAN, LinearLayout)
定义：TMEM 切分与切片支持及 tcgen05 融合下降 pass
路径：lib/Dialect, include/triton, third_party/nvidia, python/test, test/TritonNvidiaGPU, test/TritonGPU
- [core] dd04fadcac [Blackwell] Add pass to combine TMEM load followed by row reduction for sm103+ (#10551)
- [core] de48e467f8 [BACKEND] Allow to split TMEM along M (#10862)
- [core] c393f1ba43 [TritonGPU] Compute allocation sizes from linear layouts (#11024)
- ... 另有 4 个 commit

### 23. gfx1250 Gluon examples  (infra_docs_tests, 5 commits, areas: AMD)
定义：面向 gfx1250 的 MXFP GEMM/MoE/MQA attention Gluon 示例的构建、调优与 TDM 支持
路径：third_party/amd
- [core] ecfc62692a [AMD][gfx1250] Update mxfp fa example (#10824)
- [core] daa721bdb1 [AMD] f16_gemm_gfx1250.py support multi-cta (#10866)
- [core] 39dba30a27 [AMD][gfx1250] Add Benchmark Utility to MoE and MXFP GEMM (#10912)

### 24. AMD target enablement & numeric fixes  (hardware_specific, 11 commits, areas: AMD, GPU, IR)
定义：RDNA3/4/gfx11 目标特性启用与 AMD 数值转换（fp8/bf16/RTNE）正确性修复
路径：third_party/amd, test/Conversion, python/test, third_party/nvidia, include/triton, python/triton
- [core] 8d749c1660 [AMD] Fix fp8 e4m3fnuz/e5m2fnuz NaN (0x80) silently decoding to a finite value (#10747)
- [core] c94564c10e [AMD] Fix buffer atomic min/max data type support matrix (#11018)
- [core] a9eedb6c30 [IR] Add ApproxDivFOp and an explicit approximate fdiv mode (#11900)
- ... 另有 5 个 commit

### 25. triton_kernels matmul opt-flags  (improvement, 20 commits, areas: AMD, KERNELS, python/triton_kernels, triton-kernels, triton_kernels)
定义：matmul 启发式、显式调优约束与持久化调度优化
路径：python/triton_kernels
- [core] b0a08963c7 Add CLC mode to triton_kernels matmul (#11176)
- [core] 0ce14a0450 Add matmul tuning constraints for swap_xw, group_m and use_output_tma (#11347)
- [core] 2e42978004 [KERNELS] Correct shared-memory budgeting for FP4 reduction epilogues (#11648)
- [core] 2d4fce94e3 [KERNELS] Support unscaled FP8 E4M3 matmul with FP16/BF16 (#11652)
- ... 另有 14 个 commit

### 26. OptimizeThreadLocality reductions  (perf, 10 commits, areas: BACKEND, BAKCEND, NFC, OptimizeThreadLocality, TritonGPU)
定义：线程局部性归约重写的扩展与误编译修复
路径：lib/Dialect, test/TritonGPU, python/test, lib/Analysis, lib/Conversion, third_party/nvidia
- [core] eda33d4c25 [OptimizeThreadLocality] Handle reduce op outside accumulator loop (#11269)
- [core] e3674d2b8a [OptimizeThreadLocality] Rewrite the pattern matcher on the reduce path (#11370)
- [core] 657a12b0d7 [OptimizeThreadLocality] Support rank-one, non-innermost-axis, and cross CTA reduce (#11503)
- ... 另有 4 个 commit

### 27. Blackwell packed arithmetic  (hardware_specific, 7 commits, areas: Backend, Blackwell, NVIDIA, python/test)
定义：Blackwell 打包算术 ttng.packed_arith op 与原生 FP8/BF16 转换、256-bit 向量 load/store lowering
路径：test/Conversion, third_party/nvidia, python/test, include/triton, python/triton_kernels, lib/Dialect
- [core] 4e7d24c074 [Blackwell] [Gluon] Support Blackwell 256-bit global load/store LLVM lowering (#10861)
- [core] 0b4e60ade8 [NVIDIA] Add packed arithmetic operation (#11002)
- [core] caba8a5580 [NVIDIA] Use native packed BF16/FP8 conversions (#11340)
- ... 另有 1 个 commit

### 28. Encoding trait dispatch refactor  (refactor, 7 commits, areas: AMD, BACKEND, ConSan, LAYOUTS, lib/Dialect)
定义：布局 lowering 改为通过 Encoding trait 接口分派，替代枚举具体编码并放宽 subslice 支持
路径：lib/Dialect, include/triton, third_party/amd, test/Conversion, python/test, test/TritonGPU
- [core] b5c76c8e4a [BACKEND] Support subslices at nonaligned offsets and reinterprets of contiguosu subviews (#10997)
- [core] 86a4c4c37d [LAYOUTS] Dispatch dot-operand lowering through `MmaEncodingTrait` (#11025)
- [core] 58100bd95b [LAYOUTS] Dispatch shared-layout lowering through `SharedEncodingTrait` (#11764)
- ... 另有 1 个 commit

### 29. Frontend AST & JIT improvements  (improvement, 22 commits, areas: BC Breaking, FRONTEND, Frontend, Gluon, RUNTIME)
定义：AST 语义对齐 CPython、Gluon 编译入口与 JIT 缓存键修复
路径：python/triton, python/test, python/triton_kernels, third_party/amd, third_party/nvidia, docs/programming-guide
- [core] 903dd67530 [RUNTIME] Respect nonlocal shadowing in JIT dependency cache keys (#11224)
- [core] e8a76a7cbf [Frontend] Quadratic loop carry discovery (#11369)
- [core] 8ce2ac12d2 [BC Breaking][FRONTEND] Support keyword-only args in triton (#11418)
- [core] e51f653d5f [RUNTIME] Clear failed async compile futures (#11552)
- [core] af5988717c [Frontend] Enable triton.compile for gluon IR (#11628)
- [core] 84f99580ab [Gluon] Expose GluonASTSource for offline compilation (#11806)
- ... 另有 16 个 commit

### 30. NVIDIA Rubin support  (hardware_specific, 9 commits, areas: BACKEND, Gluon, NVIDIA, Rubin, TritonGPU)
定义：为 NVIDIA Rubin 架构添加初始编译器支持：更大 SMEM/TMEM、tcgen05 增强、MMA scale 布局
路径：lib/Dialect, python/triton, include/triton, third_party/nvidia, test/TritonGPU, python/test
- [core] ab592f012f [NVIDIA] Initial support for Rubin (#10936)
- [core] 694c0c3bd4 [Rubin] Misc MMA enhancement and `mbarrier.arrive.multicast` support (#10941)
- [core] f9f6687617 [Gluon] Expose rich cache policies (#11482)
- ... 另有 3 个 commit

### 31. Shared-memory alias and race analysis improvements  (improvement, 3 commits, areas: Analysis, CONSAN, include/triton)
定义：扩展 ConSan 与 AliasInfo 以跟踪编译器自有 shared scratch 分配及 shared 内存函数参数，从而改进竞争诊断与 cluster barrier 保留（scratch 跟踪改动因回归被回退）。
路径：include/triton, lib/Dialect, test/Conversion, lib/Conversion, lib/Analysis, test/TritonGPU
- [core] e6d3692115 [Analysis] Preserve shared-memory aliases through calls (#11671)

### 32. Interpreter correctness  (improvement, 13 commits, areas: INTERPRETER, TEST, interpreter, python/test)
定义：解释器与编译行为对齐：fma、溢出、直方图等修复
路径：python/test, python/triton, python/src
- [core] 4d2adc492b [INTERPRETER] Fix umulhi for signed operands (#11390)
- [core] 84741926ac [INTERPRETER] Fix double rounding in tl.fma (#11424)
- [core] 5c88256de5 [INTERPRETER] Fix integer overflow in tl.sum (#11531)
- [core] e587c2f650 [INTERPRETER] Implement fused multiply-add (FMA) for float32 and float64 types (#11641)
- ... 另有 7 个 commit

### 33. Gluon cache policy & packed math  (new_feature, 8 commits, areas: BC Breaking, Examples, FRONTEND, Frontend, Gluon)
定义：Gluon 新增 cache_policy 属性 API 与 Blackwell packed 算术暴露
路径：python/triton, python/test, docs/gluon, python/examples, python/src, python/tutorials
- [core] 5f0734705f [gluon] Add rubin module (#10953)
- [core] 07a1b120fc [Gluon] Add native packed arithmetic API (#11084)
- ... 另有 2 个 commit

### 34. Gluon AMD FP4/MXFP conversion ops  (new_feature, 7 commits, areas: AMD, Gluon)
定义：面向 CDNA4/CDNA5（gfx1250）的 Gluon FP4/MXFP 转换能力：新增 scaled_downcast_fp4/8、load_shared_fp4_repacked 等 op，scaled_upcast 支持压缩 scales 并提供 scaled_upcast_fp4 layout 推导 helper。
路径：python/triton, third_party/amd, docs/gluon, test/TritonGPU, python/src, python/test
- [core] 23cffbad32 [AMD][GLUON] Allow compact scales for fp `scaled_upcast' (#10979)
- [core] 1e06ced702 [AMD][Gluon] Add `load_shared_fp4_repacked` in Gluon (#11149)
- [core] 87cc744f7d [AMD][GLUON] Add scaled_downcast for MXFP4/MXFP8 (#11377)
- ... 另有 1 个 commit

### 35. NVIDIA codegen perf series  (perf, 15 commits, areas: BAKCEND, Backend, NVIDIA, TEST, lib/Target)
定义：NVIDIA lowering 的一系列小规模 SASS/PTX 生成性能优化
路径：third_party/nvidia, test/Conversion, lib/Target, python/test, python/src, test/LLVMIR
- [core] 216ecd5e51 [NVIDIA] move L2 cache policy register out of the load/store vectorization loop (#11033)
- [core] b3f02dc86d [NVIDIA] Optimize scalarized masked loads, stores, and cache policies (#11317)
- [core] 7369aa3d9b [NVIDIA] Lower unpredicated global loads and stores through LLVM (#11770)
- [core] 18f4ddc0c8 [NVIDIA] Restore fractional cache policies for cp.async (#11848)
- ... 另有 9 个 commit

### 36. AMD RDNA4 enablement  (hardware_specific, 15 commits, areas: AMD, python/test)
定义：RDNA4/gfx11 目标使能、scaled dot 路由与目标特性更新
路径：third_party/amd, test/TritonGPU, python/test, test/Conversion, include/triton, lib/Dialect
- [core] c327a6f427 [AMD] Add RDNA4m target (#10878)
- [core] 1298a6b13a [AMD] Enable RDNA4m buffer atomics and IEEE min/max (#11474)
- [core] 07f19f148e [AMD] Use AMD dot_scaled decomposition path for RDNA (#11629)
- ... 另有 9 个 commit

### 37. CLC (cluster launch control)  (new_feature, 7 commits, areas: NVIDIA, NVWS)
定义：引入 CLC 核心 ops 与 lowering，并扩展 CLC 调度的自动 warp specialization 和 kernel 内事件插桩
路径：lib/Dialect, third_party/nvidia, include/triton, test/NVWS, test/TritonNvidiaGPU, python/test
- [core] 9f6f9e0866 [NVIDIA] Add core Triton CLC support (#11124)
- ... 另有 1 个 commit

### 38. Proton intra-kernel event instrumentation  (new_feature, 3 commits, areas: PROTON)
定义：为 Proton 增加 pl.allocate_event/start_event/end_event 及跨 warp 的 kernel 内事件插桩、trace 记录与解码，并调整其 lowering 与 warp specialization 的 pass 顺序
路径：third_party/proton, test/Proton, test/lib, third_party/amd, third_party/nvidia
- [core] 75c3f63da9 [PROTON] Intra kernel async event profiling (#11122)
- [core] 491ccd5cef [PROTON] Cross warp intra-kernel events (#11142)

### 39. AxisInfo analysis  (improvement, 4 commits, areas: Analysis, AxisAnalysis)
定义：AxisInfo 常量传播改用 APInt 并修复 masked load、指针位转换与整除性计算
路径：lib/Analysis, test/Analysis, lib/Dialect, test/Triton, AGENTS.md, include/triton
- [core] 6606ea06c6 [AxisAnalysis] Perform constant propagation using APInt (#11337)
- [core] 36cb2499e0 [Analysis] Account for masked load's `other` constancy (#11548)
- [core] 4af25c84e8 [Analysis] Fix remainder divisibility at result group boundaries (#11546)

### 40. TCGen5 MMA performance optimizations  (perf, 3 commits, areas: NVIDIA)
定义：优化 NVIDIA TCGen5 MMA 性能：用两个 32 位字构造共享内存 MMA 描述符以消除 64 位进位链、在 1CTA 模式下跨 N tile 复用 A 操作数、在 SM103 上将 FP4 MMA 子块打包为 K96。
路径：test/Conversion, third_party/nvidia, include/triton, python/test
- [core] e66189cdbe [NVIDIA] Reuse TCGen5 A operands across N tiles (#11345)
- [core] a2d75c0e4d [NVIDIA] Subtile packed FP4 MMA to K96 on SM103 (#11438)

### 41. Gluon inline_asm descriptor operands and side-effect handling  (new_feature, 3 commits, areas: BACKEND, BAKCEND, Gluon)
定义：为 Gluon 内联汇编增加 shared/TMEM descriptor 操作数与显式结果布局，并处理非纯 elementwise 内联汇编的 remat/去重与共享内存广播（其中一次去重改动被回退）。
路径：include/triton, python/triton, lib/Conversion, test/TritonNvidiaGPU, lib/Analysis, lib/Dialect
- [core] 4e33d6ddd0 [Gluon] Add per-thread inline assembly with descriptor operands (#11623)

### 42. Warp-specialization partition lowering fixes  (improvement, 3 commits, areas: GPU, lib/Conversion)
定义：warp specialization 分区下降中的正确性修复：noinline helper 保留 warp 数、寄存器分配满足 NVVM 24 寄存器下限、分区 relayout 中 ConvertLayoutOp 合法性处理。
路径：lib/Conversion, test/Conversion, third_party/amd, include/triton, lib/Dialect, python/test
- [core] 543275d4fe [GPU] Preserve warp context in noinline helpers (#11673)
- [core] 0043f38229 Fix partition warp relayout for convert_layout (#11878)

### 43. Histogram lowering  (perf, 3 commits, areas: BACKEND, GPU)
定义：直方图的 warp-ballot 与多 CTA lowering 优化
路径：lib/Analysis, lib/Conversion, test/Conversion, python/test, test/TritonNvidiaGPU, include/triton
- [core] 984600ab6b [GPU] Count each histogram input once (#11767)
- [core] bd536ba3f2 [BACKEND][NVIDIA] Fix histogram multi-cta (#11775)
- [core] 39c755e515 [GPU] Count small histograms with warp ballots (#11820)

### 44. Gluon AMD codegen hints and MFMA fixes  (hardware_specific, 5 commits, areas: AMD)
定义：AMD 后端代码生成改进：cd_regclass 选择 AGPR/VGPR 累加器、hint.sched_barrier 调度约束，以及 CDNA5 WMMA 布局、XF32 MFMA lowering 与 NaN 处理等修复。
路径：python/test, python/triton, test/TritonGPU, third_party/amd, python/src, unittest/Dialect
- [core] 01c5d2ac6a [AMD][gfx950][Gluon] Add cd_regclass to mfma and mfma_scaled (#11792)
- [core] 53a6d74758 [AMD][GLUON] Expose sched barrier (#11932)
