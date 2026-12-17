# CTranslate2 patch series

`fw-refine` 后端要求打过补丁的 CTranslate2：WT refine 所需的 attention、beam winner lineage、
终止事件与 chosen logprob 都在 CT2 内部产生，只改 faster-whisper 无法在不做第二遍解码的前提下
恢复它们。

本目录是这些改动的 `git format-patch` 导出，**基线 `v4.8.1`（upstream `0d8bcd3`）**，顺序即依赖顺序。
它让本仓库能独立描述 CT2 侧需要什么，不必依赖某台机器上的本地 clone。

```bash
git clone https://github.com/OpenNMT/CTranslate2 && cd CTranslate2
git checkout 0d8bcd3
git am /path/to/tools/wt_refine_port/ct2-patches/*.patch
```

下面「构建」一节是 Windows + CUDA 的手工构建。其余平台（macOS CPU、Linux CUDA、AMD ROCm/HIP）
以及 Windows 的 CI 版由 `.github/workflows/build-ct2.yml` 编，逐平台脚本在
[`../ct2-build/`](../ct2-build/)，标志与本节一致（静态 oneDNN、不开 MKL 与 Ruy）；流程与发布规矩见
`docs/ct2-distribution.md`「CI 构建」。改本节的构建标志时，同步那些脚本。

| 补丁 | 内容 |
| --- | --- |
| 0001–0004 | WT 风格的 alignment 控制、attention 后处理、padding 与真实音频边界分离 |
| 0005–0008 | decoded alignment 前缀、compact one-pass trace 与 refine path、unfinished span |
| 0009–0010 | beam winner lineage（compaction-safe）、disfluency 所需的 refine weights |
| 0011 | 逐样本 `real_audio_frames`——multi-audio batch 的前置 |
| 0012 | `flash_attention` 只作用于 encoder 的 self-attention（上游 4.8.1 在 Whisper 上把它接到了 decoder），外加 `ctranslate2.flash_attention_available()` |
| 0013 | 构建：flash-attention 只编 Whisper encoder 用得到的 kernel（head dim 64、fp16、不要 split-KV / ALiBi / 滑窗 / 非整 head dim） |
| 0014 | CUDA 13：cuBLAS stub 退到 `CUDA_PATH` 找 DLL 时看 `bin\x64`（CUDA 13 toolkit 的 DLL 挪到了那里）；上游 PR #2160 的那一处，原作者署名 |

**0014 与 CUDA 13**：上游 4.8.1 只发 CUDA 12 构建。CUDA 13 下 4.8.1 的旧 `FindCUDA` 路径、CT2 自带的 CCCL 与
0001–0013 都不用改（2026-12-04 CI 试编，Linux 与 Windows 一次编过）；唯一要补的是 `src/cuda/cublas_stub.cc`
的一处：找不到 cuBLAS 时它把 `CUDA_PATH\bin` 设为 DLL 目录再试，而 CUDA 13 toolkit 把 DLL 装在 `bin\x64`。
0014 取自上游开着的 PR #2160（在 4.9.x 上编过、测过）的第一个提交，只取这一处、不取它的文档改动。
我们的运行环境不靠这条退路（cuBLAS 由 `speech/runtime/cuda_libs.py` 从 torch 或 `nvidia-cublas` wheel 里找），
它只管装了 CUDA 13 toolkit、靠 `CUDA_PATH` 找 cuBLAS 的环境。上游合入后升级基线时这个补丁应当消失。

**0012、0013 与 flash attention**（2026-10，A6）：上游 4.8.1 的 `flash_attention=True` 在 Whisper 上换掉的是
**decoder** 的 self-attention（`WhisperDecoder` 继承 `TransformerDecoder`，后者读 `model.use_flash_attention()`，
KV 缓存布局也随之改变），encoder 构造层时根本不传这个开关。收益在 encoder（1500 帧的 self-attention），
而 refine 轨迹全在 decoder 里，所以 0012 让 encoder 透传、decoder 明确关掉：开关开着时 decoder 用的 attention
实现和 KV 缓存布局与不开时相同；它经 cross-attention 读的 encoder 输出变了，所以 refine 轨迹的数值会跟着变（两份夹具上文本不变、
个别边界移动，见 `README_DEV.md`「开发专用的 ASR 开关」）。0012 还修了上游的一处：`FlashMultiHeadAttention` 不管自己在哪一层，都用 `FlashAttention` 默认的
`is_causal=true` 建 op，放在 encoder 里就成了因果掩码（每帧只看它之前的帧）——上游 encoder 开 flash 一直是错的，
只是没人在 encoder 上真用过；现在只有 decoder 是因果的。⚠ 这种错只看「能 encode、不报错」查不出来，验收要拿同一段
特征比较开 / 关时 encoder 的输出（应只差 fp16 噪声）。没编 `WITH_FLASH_ATTN` 的 wheel 照样接受这个参数、要到第一次 encode 才抛错，所以 0012 同时暴露
`flash_attention_available()`，调用方加载前查（`device.ct2_flash_attention`）。上游的硬条件：只有 CUDA（`WITH_HIP`
与 `WITH_FLASH_ATTN` 同开时 CMake 直接 FATAL）、compute capability ≥ 8.0、compute type 只能 fp16 / bf16、不能上
CPU，违反任何一条都在加载时抛错。kernel 源码用 `__CUDA_ARCH__ >= 800` 守住，架构表里留着 7.5 照样编得过。
0013 是体积与编译时间：上游开 flash 要多编 32 个 cutlass kernel 文件（head dim 32–256 × fp16 / bf16 × split），
每个在每档架构上都要几分钟、几 GB 内存，而且每个文件里又按 causal、even_MN、even_K、local、return_softmax、alibi
（split 版再乘 split、append_KV）层层展开出几十个 kernel。只保留 head dim 64 时实测 DLL 仍从 79.3 MB 涨到
192.4 MB（2026-10-10，本机），其中 split 版两个文件各 41 MB。0013 于是只编 Whisper encoder 真正走到的那一份：
- **head dim 正好 64**（Whisper 各尺寸都是），其他抛可读的错；
- **只有 fp16**（生产的 compute type 是 float16），bf16 抛错，调用方也只在 float16 / int8_float16 下开；
- **不编 split-KV**：它只服务 KV cache（decoder，已关 flash）和 SM 吃不满的小输入。encoder 那条路固定 1 个 split——
  上游的启发式在 batch × heads × ⌈seqlen_q/64⌉ 不到 SM 数 80% 时才分，large 的 encoder 是 20 × 24 = 480 每段，
  远在门槛之上；走到需要 split 的路径就抛错；
- **定义上游现成的 `FLASHATTENTION_DISABLE_ALIBI` / `_LOCAL` / `_UNEVEN_K`**：CT2 的 flash 路径里 alibi 本来就写死为空；
  滑窗与非整 head dim 被关掉后会被**静默当成没有**，所以 `FlashAttention` 遇到 `sliding_window > 0` 显式抛错，
  head dim 只接受正好 64。

这样每档架构只剩 6 个 kernel（原来是 28 + 约 70 个）。encoder 实际调用的那个 kernel 实例与瘦身前完全相同，本机实测
开 flash 时 encoder 输出与瘦身前逐位相同（2026-10-10，RTX 5070 Ti）。瘦身后 Windows 版 DLL 81.9 MB（不带 flash 79.3 MB，
+2.6 MB），wheel 18.2 MB（+0.94 MB），本机编译多约 3 分钟（1314 s 对 1154 s）。
⚠ `WITH_FLASH_ATTN=ON` 还给**所有** CUDA 编译单元加 `--expt-relaxed-constexpr --expt-extended-lambda`，不能假定
其余 kernel 的代码生成与不开时相同；要分清差异来自哪一步，用 `CT2_WITH_FLASH_ATTN=OFF` 编一份对照
（`../ct2-build/common.sh`）。

**本目录是长期方案，不是权宜之计。** 已决定不 fork CTranslate2，而是钉住上游某个版本
（当前 `v4.8.1` / `0d8bcd3`）、以本 patch series 打补丁、并预编译分发——避免长期维护一份上游分叉。
因此升级上游版本时，本目录需要重新 rebase 并重测，这是该方案的已知成本。

版本选择：`v4.8.1` 是 CTranslate2 当前最新 release，且满足 faster-whisper 1.2.1（当前最新）
声明的 `ctranslate2>=4.0,<5`。两者已在 `pyproject.toml` 精确钉版。**升级顺序是先 faster-whisper
后 CT2**——CT2 的可选范围由 fw 决定，反过来不成立。

## 构建（这一节是硬性要求，不是建议）

补丁只是源码，**必须编译**。构建标志不在补丁里，所以下面这些必须显式给出——
2026-08 的第一次构建就因为漏了其中两项而产出了一个只能在 Ampere 上跑、且完全无法用 CPU 的
二进制，两个问题都要到运行时才暴露。

以下命令在本机（Windows 11 / MSVC 2022 / CMake 4.2）用 CUDA 12.8 **实测配置通过**；CUDA 13.0 下的同一组标志
（架构表去掉 7.0，见「CUDA 版本要求」）由 CI 的 `windows-cuda.sh` 编过，本机还没用 CUDA 13 手工编过：

**三个构建输入都从 pip 拿，不需要装 oneAPI**（各解包到一个 CT2 的 `find_*` 认得的目录）：

```bash
pip download intel-openmp --only-binary :all: --no-deps   # libiomp5md.lib + .dll
# -> <IOMP>/lib/libiomp5md.lib, <IOMP>/bin/libiomp5md.dll

git clone --depth 1 --branch v3.12.3 https://github.com/oneapi-src/oneDNN
cmake -S oneDNN -B oneDNN/build-trim -G "Visual Studio 17 2022" \
      -DDNNL_LIBRARY_TYPE=STATIC -DDNNL_CPU_RUNTIME=OMP -DDNNL_GPU_RUNTIME=NONE \
      -DDNNL_BUILD_EXAMPLES=OFF -DDNNL_BUILD_TESTS=OFF -DDNNL_BUILD_DOC=OFF \
      -DONEDNN_BUILD_GRAPH=OFF -DDNNL_ENABLE_WORKLOAD=INFERENCE \
      -DDNNL_ENABLE_PRIMITIVE="CONVOLUTION;MATMUL;INNER_PRODUCT;REORDER" \
      -DDNNL_ENABLE_PRIMITIVE_CPU_ISA=ALL
cmake --build oneDNN/build-trim --config Release --parallel
cmake --install oneDNN/build-trim --config Release --prefix oneDNN/install-trim
```

后四个标志是**裁剪**，不是必需项，但收益明确：DLL 94.6 → 79.3 MB、wheel 21.6 → 17.3 MB，
而且**裁完还快了约 8%**（解码 16.2 → 14.9s，二进制小了、加载与指令缓存都受益）。
逐条理由：

- `ONEDNN_BUILD_GRAPH=OFF` —— graph 组件 CT2 完全不用（默认 ON）。
- `DNNL_ENABLE_WORKLOAD=INFERENCE` —— 只留前向传播（默认 TRAINING）。
- `DNNL_ENABLE_PRIMITIVE=...` —— 清单按 CT2 源码里真实出现的调用定：`dnnl_sgemm` /
  `dnnl_gemm_u8s8s32` → MATMUL + INNER_PRODUCT，`dnnl::convolution_forward` → CONVOLUTION，
  `dnnl::reorder` → REORDER。**加原语前先 grep CT2 源码，不要凭猜删**；裁少了会在 CT2 的
  link 阶段直接报错（响亮），裁掉运行时才用到的那类则由下面的最小验收兜住。
- `DNNL_ENABLE_PRIMITIVE_CPU_ISA=ALL` —— **有意保持 ALL**。ISA 实现正是 CPU 性能来源，
  为体积裁它会在部分 CPU 上变慢（文档说明裁了仍有编译器优化版兜底，即不会错，只会慢）。

```bash
# GPU wheel（一个 wheel 同时覆盖 GPU 与 CPU，见下）
cmake -S . -B build-cu -G "Visual Studio 17 2022" \
      -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
      -DOPENMP_RUNTIME=INTEL -DINTEL_ROOT=<IOMP> \
      -DWITH_CUDA=ON -DCUDA_DYNAMIC_LOADING=ON \
      -DWITH_FLASH_ATTN=ON \
      -DWITH_MKL=OFF -DWITH_RUY=OFF \
      -DWITH_DNNL=ON \
      -DDNNL_INCLUDE_DIR=<oneDNN>/install-trim/include \
      -DDNNL_LIBRARY=<oneDNN>/install-trim/lib/dnnl.lib \
      -DBUILD_CLI=OFF \
      -DCUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0+PTX"
cmake --build build-cu --config Release --parallel
```

打 wheel 时把 `ctranslate2.dll` **和 `libiomp5md.dll`** 一起拷进 `python/ctranslate2/`
（win32 的 `package_data` 收 `*.dll`），`CTRANSLATE2_ROOT` 指向 `cmake --install` 的前缀。
带上 OpenMP 运行时是照 stock wheel 的做法：否则 DLL 要靠调用方先 `import torch` 把
`torch/lib` 加进搜索路径才找得到 `libiomp5md.dll`。

`CMAKE_POLICY_VERSION_MINIMUM=3.5` 与补丁无关，是**上游 + 环境组合的产物，缺了配置阶段就失败**：
CMake 4.x 移除了对 `cmake_minimum_required < 3.5` 的兼容，而 `third_party/cpu_features` 仍是旧
声明（`ENABLE_CPU_DISPATCH` 默认 ON 会引入它）。

⚠️ **`OPENMP_RUNTIME` 与 CPU GEMM 后端的组合不是自由的，选错会得到一个只在运行时才暴露的
坏 wheel。** 三种组合都实测过（同一素材 `assets/harvard.flac`，AMD Ryzen 5 3600 / 12 线程，
`peak RSS` 为进程 peak working set，含已加载的 torch）：

| 配方 | 解码 | 峰值 RSS | 析构 |
| --- | --- | --- | --- |
| `WITH_RUY=ON`（4.8.1+wtrefine1 用的） | 22.1s | 3.95 GB | **永不返回** |
| `WITH_MKL=ON`（静态 MKL） | 21.3s | **6.96 GB** | 0.43s |
| **`WITH_DNNL=ON` 裁剪后（现行）** | **14.9s** | **3.78 GB** | 0.37s |

- **Ruy 会在模型析构时死锁**：CPU 上解码过一次之后 `del model` 永不返回，调用方拿不回控制权
  （产物已落盘但 pipeline 停在阶段末尾）。线程数 = 1 可规避（没有 worker 池要 join），代价是
  解码慢约 2×。这是 0.3.2 的现场故障。
- **MKL 不死锁但多吃 3.4 GB**，而且那 3.4 GB 在模型加载完就已经在了，`MKL_DISABLE_FAST_MM`
  和线程数都关不掉。CPU 回退用户恰恰是没有 GPU 的机器（4GB 档 `ram_limit` 就是 8GB），所以
  这条被否决。另外 MKL 默认只在 Intel CPU 上启用（`mayiuse_mkl_init` 返回
  `cpu_is_genuine_intel()`），**MKL-only 的 wheel 在 AMD 上会抛 `No SGEMM backend on CPU`** ——
  要走这条就得额外改上游那个厂商门槛。
- **oneDNN 两不占**：最快、内存与 Ruy 持平、不死锁，且对 Intel/AMD 一视同仁。唯一代价是构建链
  多一个 CMake 项目（上面那段），以及 DLL 从 61.2 MB 涨到 79.3 MB（wheel 12.1 → 17.3 MB，
  已按上面那四个标志裁过）。
- **`OPENMP_RUNTIME=INTEL` 是必需项**，不是偏好：`CMakeLists.txt` 在 `WITH_MKL=ON` 时直接
  `FATAL_ERROR: Building with MKL requires Intel OpenMP`；而对 DNNL 这条路，它保证进程里只有
  一个 OpenMP 运行时（torch 总会带进 Intel 的 `libiomp5md.dll`，若 CT2 链 MSVC 的
  `vcomp140.dll` 就会两个共存）。静态 oneDNN 用 MSVC `/openmp` 编没问题——静态库不做链接，
  最终链进 `ctranslate2.dll` 时 CT2 已带 `/nodefaultlib:vcomp` 并链 `libiomp5md`，DNNL 的
  OpenMP 调用与 CT2 自己 `/openmp` 编的代码走同一条路。
  验证方法：成品 DLL 里应只出现 `libiomp5md.dll`，不出现 `VCOMP140.DLL`。

验证架构真的生成了（不要只看 cache 里的 `CUDA_ARCH_LIST`，那只是输入）：

```bash
grep -rohE "compute_[0-9]+,code=[a-z_0-9]+" build-cu | sort -u
# 期望：compute_75..compute_89,code=sm_XX 各一条 + compute_90,code=compute_90（PTX）
```

构建完成后再验一次二进制本身：

```bash
cuobjdump --list-elf build-cu/.../ctranslate2.dll | grep -oE "sm_[0-9]+" | sort -u
```

**没有 `WITH_PYTHON` 这个选项**——Python 扩展由 `python/setup.py` 单独构建，不在 cmake 链内。

**一个 wheel 就够，不需要单独的 CPU wheel。** 覆盖「没有 NVIDIA 卡/驱动」的机器不需要另发一个
包——三层机制叠加使得同一个二进制在无驱动机器上也能 `import` 并走 CPU 路径：

1. **`CUDA_DYNAMIC_LOADING=ON`** 把 cuBLAS/NCCL/MPI 改成 stub（`src/cuda/cublas_stub.cc`），
   惰性 `LoadLibrary`，找不到才抛可捕获的 `runtime_error`。**它不管 cudart**。
2. **cudart 由 nvcc 默认静态链接**，因此根本不产生 `cudart64_*.dll` 依赖。
3. **驱动库 `nvcuda.dll` / `libcuda.so` 从来不是链接期依赖**，一直是运行时惰性加载。

`src/cuda/utils.cc` 的 `get_gpu_count()` 拿不到设备时吞掉错误码返回 0，不抛不崩。

本机实测导入表（`dumpbin /dependents`，CUDA 12 构建时）可交叉验证：

| | 加载期 CUDA 依赖 | 运行时查找 |
| --- | --- | --- |
| 旧构建（`DYNAMIC_LOADING=OFF`） | **`cublas64_12.dll`（在导入表里）** | — |
| 新构建（`ON`） | 无 | `cublas64_12.dll` |
| 官方 PyPI wheel 4.8.1 | 无 | `cublas64_12.dll` |

**新构建与官方 wheel 同构**——上游正是靠这套机制用一个包同时支持 CPU 与 GPU。CUDA 13 构建只是运行时查找的名字
换成 `cublas64_13.dll` / `libcublas.so.13`（名字由 toolkit 的主版本编进二进制），CI 冒烟（`../ct2-build/smoke.py`）
就是扫二进制里的这个名字，确认构建真的用了 CUDA 13。

⚠️ **仍未在真正没有 NVIDIA 驱动的机器上实测**（本机有卡）。证据链完整且与上游一致，
但这是推断加旁证，不是实测。

**CUDA 版本要求**：用 CUDA 13.0 编（`../ct2-build/` 的两个 CUDA 脚本）。`cublas64_13.dll` 里的 `13` 是主版本，
任何 CUDA 13.x 的 cuBLAS 都可以（minor version compatibility），CUDA 12 的不行。不需要 cuDNN（`WITH_CUDNN=OFF`）。
驱动要 R580 或更新（CUDA 13.0 的最低驱动，所有卡一样）。架构表是 `7.5;8.0;8.6;8.9;9.0+PTX`：
CUDA 13 的 nvcc 拒绝 `compute_70`，所以 **Volta（sm_70，TITAN V / V100）不再支持**，CUDA 12 构建时表里还有 7.0；
改表时同步 `../ct2-build/common.sh` 的 `CT2_CUDA_ARCH_LIST` 与 `device.CT2_MIN_COMPUTE_CAPABILITY`（后两者有测试钉在一起）。
sm_75–90 的卡有原生 SASS；Blackwell（sm_100 / sm_120）没有，靠驱动 JIT sm_90 的 PTX。

**cuBLAS 从哪来**：我们的 wheel 与官方 wheel 一样不打包 cuBLAS。真正用 GPU 时由
`speech/runtime/cuda_libs.py` 在建模型前把它找出来：Windows 上是 cu130 torch 自带的 `torch/lib/cublas64_13.dll`
（或装了的话 `nvidia-cublas` wheel 的 `nvidia/cu13/bin/x86_64`），Linux 上是 torch 依赖的 `nvidia-cublas`
（`nvidia/cu13/lib`）。所以 CT2 wheel 与 torch 必须是同一个 CUDA 主版本。

**~~本机没有 MKL / oneDNN / OpenBLAS，Ruy 是唯一零外部依赖的选择~~ —— 这个前提是错的
（2026-08-10 更正）。** MKL、oneDNN、Intel OpenMP 的构建输入 **PyPI 上都有**
（`mkl-static`/`mkl-include`、`onednn-devel`、`intel-openmp`），oneDNN 也可以从源码几分钟编出
静态库，都不需要装 oneAPI。当初因为这个前提选了 Ruy，而 Ruy 会死锁（见上表）。
选后端时不要再从「装不装 oneAPI」出发。

Ruy 构建的 CPU 实测（2026-08-02，8 秒音频）：**输出正确**——与 GPU 输出逐字相同；
解码 41.3s vs GPU 1.4s，约 30×。注意 Whisper encoder 无论音频多短都要过完整 30 秒窗口，
短片段的固定成本占比极高，真实 30 秒分组上的倍率会好得多。
（该构建**不可用**：死锁在析构，已换 oneDNN。）

`int8` 作为 CPU 提速旋钮的说法偏乐观：本机实测 `int8` / `int8_float32` 只比 `float32`
快约 15%（21.8s vs 26.3s，Ruy 构建），远不到常引用的 2–4×，且会改变输出。当前 CPU 路径固定
`float32`。

**`CUDA_ARCH_LIST` 不能省。** 默认值是 `"Auto"`，只编本机架构。更糟的是 CMake 的
`FindCUDA/select_compute_arch.cmake` 架构表**停在 Ampere**（最后一个分支是 CUDA≥11.1 加 8.6），
所以在更新的卡上 `Auto` 探测不到、静默回退到 8.6。

⚠️ **该模块无法表达 Blackwell。** 它的数值匹配正则是
`^([0-9]\.[0-9](\([0-9]\.[0-9]\))?)$`——**major 只允许一位数**，`12.0` 匹配不上，会走到名字比对
然后 `SEND_ERROR: Unknown CUDA Architecture`。列表里写 `9.0+PTX` 即可：RTX 50 系靠 PTX JIT 运行
（首次加载多花点时间，之后有驱动缓存）。要原生 sm_120 必须绕开该宏，直接往 `CUDA_NVCC_FLAGS`
追加 `-gencode arch=compute_120,code=sm_120`，或把 CMakeLists 迁到现代的
`CMAKE_CUDA_ARCHITECTURES`（那需要再加一个补丁）。

**CPU GEMM 后端不能全关，而「开了」也不等于「这台机器会用」。** 两个都只在运行时暴露：

- 一个都没开（`WITH_MKL=OFF` 且 DNNL/OpenBLAS/Ruy 全关）→ 第一次 encode 抛
  `No SGEMM backend on CPU`。
- 只开 MKL → 在**非 Intel CPU 上抛同一个错**，因为 `mayiuse_mkl_init()` 默认返回
  `cpu_is_genuine_intel()`（`CT2_USE_MKL=1` 可强开，但那等于交一个不设环境变量就坏的包）。

两种情况 `get_supported_compute_types("cpu")` 都照样报 `['float32']`，**查不出来**——所以
换 wheel 后的验收必须真解一次码，不能只看这个函数。仓库里的守卫是
`test/test_fw_refine.py` 的 `test_a_cpu_model_decodes_and_then_shuts_down`
（`heavy_resource`，子进程 + 超时，因为另一种失败模式是挂住而不是抛异常）。

**换 wheel 后的最小验收**（缺一不可，全部在 CPU 上、进程里要有 torch）：

1. 解码一次再 `del model`，进程必须退出——Ruy 那版就是死在这里。
2. 记录峰值 working set——MKL 那版正确但多吃 3.4 GB。
3. 记录解码耗时并与上表对照。
4. 成品 DLL 里只应出现 `libiomp5md.dll`，不应出现 `VCOMP140.DLL`。
5. `cuobjdump --list-elf` 的 SASS 架构与上一版逐条一致（确认只动了 CPU 侧）。

`WITH_CUDNN` 保持 OFF——本补丁集不需要 cuDNN，少一个分发依赖。

wheel 必须带明确的 PEP 440 local version（label 跟发布时的 finesub 版号走），并记录编译器、CUDA
版本与完整构建命令。带 local label 的 `==` 约束要求 local 部分完全一致，因此钉到该版本后
stock CT2 会被解析器直接拒绝——这正是想要的。
