# patched CTranslate2 的打包与分发

面向维护者。用户侧的安装步骤见
[`manual/guide/source-install.md`](manual/guide/source-install.md)；补丁内容与 CMake 构建标志见
[`../tools/wt_refine_port/ct2-patches/README.md`](../tools/wt_refine_port/ct2-patches/README.md)。
本文只讲**编译产物怎么变成用户能装的东西**。

## 决策：发 Release，不进仓库

wheel 约 17 MB（内含未压缩 79 MB 的 DLL），且每次 CT2/CUDA/补丁变动都要重编。git 按内容去重，同一份提交多次只占
一份，但每个**不同**版本都会在公开仓库里永久留一个 blob，clone 的代价落到所有人头上——
包括只用 LLM 层、根本不装 ASR 的人。Release 资产不进 clone，且给出稳定 URL。

`bin/windows-amd64/tokcount.exe`（17.9 MB）曾经提交进仓库，2026-08-17 起同样改发 Release、不再跟踪。

**用独立 tag**，形如 `ct2-<上游版本>+finesub<产品版本>`，例如 `ct2-4.8.1+finesub0.4.0`。
两段各有分工：`4.8.1` 是上游 CT2 版本，`finesub0.4.0` 记的是**引入这个 wheel 的那次 finesub
发布**——出问题时能直接对上是哪一版换的二进制。

⚠️ 这不等于「每发一次产品版本就重发 wheel」：wheel 的生命周期仍由上游 CT2 和补丁集决定，
后续 finesub 版本若没换二进制就继续用旧 label，不重发。反过来，升级 CT2 或重编补丁时才起新
label，取当次发布的产品版本号。

（本条 2026-08-10 修订：原先写的是「不跟产品版本走」，用 `wtrefine1` 这样的自增序号；改成
带产品版本是为了让「哪一版引入的」可追溯。`src/finesub_bootstrap/environment.py` 的
`REQUIRED_CTRANSLATE2_LOCAL_LABEL` 因此只匹配 `finesub` 而不含版本号——它判的是补丁版还是
原版，不该每次重编都跟着改。）

## 打包

前提：CT2 已按 `ct2-patches/README.md` 编译完成，得到

- `build-cu-dnnl/Release/ctranslate2.dll`（79 MB），以及 `cmake --install` 出来的
  `install-cu-dnnl/`（头文件 + `ctranslate2.lib`，供 `setup.py` 用）
- Intel OpenMP 的 `libiomp5md.dll`（1.6 MB，从 pip 的 `intel-openmp` 取，见 ct2-patches README）

`python/setup.py` 在 Windows 上已经声明了 `package_data["ctranslate2"] = ["*.dll"]`，
所以**把 DLL 拷进包源码目录**就会被打进 wheel：

```bash
cp build-cu-dnnl/Release/ctranslate2.dll python/ctranslate2/ctranslate2.dll
cp <IOMP>/bin/libiomp5md.dll            python/ctranslate2/libiomp5md.dll
```

这一步是自包含的关键。Python 3.8+ 从扩展模块**自身目录**解析依赖 DLL，因此装完不需要
`os.add_dll_directory()`，也不需要把任何东西加进 PATH——这正是 2026-08-03 之前那套
「把构建目录注入 `sys.path` 再手工 `add_dll_directory`」的替代品。

版本号改 `python/ctranslate2/version.py`：

```python
__version__ = "4.8.1+finesub0.4.0.cu128"
```

然后构建（需要 `pybind11`、`wheel`，以及编译 pybind 绑定用的 MSVC）：

```bash
cd python && CTRANSLATE2_ROOT=../install-cu-dnnl python setup.py bdist_wheel
```

产物落在 `python/dist/`，例如
`ctranslate2-4.8.1+finesub0.4.0.cu128-cp312-cp312-win_amd64.whl`（17.3 MB，含未压缩
79 MB 的 `ctranslate2.dll` 和 1.6 MB 的 `libiomp5md.dll`）。构建完把 `version.py` 还原
（`git checkout`）并删掉拷进去的 DLL——wheel 里已经带了各自的副本，源码树不该留。

## 发布

```bash
gh release create --repo caca2331/finesub "ct2-4.8.1+finesub0.4.0" \
  python/dist/ctranslate2-4.8.1+finesub0.4.0.cu128-cp312-cp312-win_amd64.whl \
  --title "patched CTranslate2 4.8.1+finesub0.4.0 (cu128)" \
  --notes "WT refine trace extension. Built from ct2-patches on upstream 0d8bcd3."
```

tag 名里的 `+` 在 URL 中要写成 `%2B`。

⚠️ **这一步漏过一次，代价是整个 0.4.0 装不上**（2026-08-18 发现，当天补发）：`efdeb84`
把重编后的引用改进了 `pyproject.toml` 和两份 `src/finesub_bootstrap/pylock.win-py312*.toml`，
sha256 也算对了，就是没跑上面那条 `gh release create`。产品 release 照常发出去，
`ct2-4.8.1+finesub0.4.0` 这个 tag 却不存在，于是所有前端的首次环境安装都 404 在 ASR 那步。

**没有任何测试能拦住它**：`ci.yml` 不装 `[asr]` 与 `[runtime]`，因此永远不会去
解析那条 direct reference。拦它的是发布流程里的一步——`scripts/check-pinned-urls.ps1`
（release skill 第 3 步），会把这里发的 tag 与 lock 里的 sha256 对照校验。
**改完 wheel 引用就顺手把 release 发掉**，别攒到发版时。

## CI 构建（多平台，2026-09-17 起）

上面的手工流程只产出 Windows + CUDA 那一个 wheel。其余平台由 `.github/workflows/build-ct2.yml`
在 GitHub 自带的 runner 上编，逐平台的脚本在 `tools/wt_refine_port/ct2-build/`：

| 变体 | runner | local label 末段 | 脚本 | CI 冒烟 |
| --- | --- | --- | --- | --- |
| macOS arm64 CPU | `macos-15` | `cpu` | `macos-cpu.sh` | 有 |
| Linux x86_64 CUDA 13.0 | `ubuntu-22.04`（manylinux_2_28） | `cu130` | `linux-cuda.sh` | 有（CPU 解码） |
| Windows x64 CUDA 13.0 | `windows-2022` | `cu130` | `windows-cuda.sh` | 有（CPU 解码） |
| Linux x86_64 ROCm/HIP | `ubuntu-24.04`（manylinux_2_28） | `rocm7.2` | `linux-rocm.sh` | 无（runner 没有 ROCm） |
| Windows x64 ROCm/HIP | `windows-2022` | `rocm7.2` | `windows-rocm.sh` | 无 |

⚠ **Windows ROCm 这一格发布前先看一眼 torch**：AMD 的 Windows 版 PyTorch 停在 2.9.1，所以那个组合走
`[asr-win-rocm]`（`docs/manual/guide/source-install.md`「其他平台：Linux、AMD、Intel、macOS」、计划 10.3 第 13 条）。这个 wheel 的 ROCm 运行库
来自那条线装的 ROCm SDK pip 包（`cuda_libs._preload_windows_rocm`）；改 torch 线时连它一起看。

- **CPU 侧与手工构建一致**：静态裁剪的 oneDNN 3.12.3，不开 MKL、不开 Ruy（理由见 `ct2-patches/README.md`）。
  macOS 用 Accelerate（我们在 CPU 上只跑 float32，SGEMM 足够），上游的 arm64 配方带 Ruy，这里去掉。
- **flash attention 只在两个 CUDA 变体里编**（`CT2_WITH_FLASH_ATTN`，默认 `ON`，在 `ct2-build/common.sh`）：ROCm 那边
  上游 CMake 不允许，macOS 没有 CUDA。编进去不等于用上：运行时由环境变量 `FINESUB_CT2_FLASH_ATTENTION` 决定、默认 `auto`
  （`README_DEV.md`「开发专用的 ASR 开关」）；它也是给用户的排查开关，`off` 的用法写在 `manual/guide/source-install.md`。补丁 0012 / 0013 的来由与上游的硬条件见 `ct2-patches/README.md`。
- **CUDA 架构列表与 AMD 目标列表**写在 `ct2-build/common.sh`，分别与 `device.CT2_MIN_COMPUTE_CAPABILITY`、
  `device.CT2_HIP_GFX_TARGETS` 对齐，`test_ct2_build_targets_match_the_device_layer` 钉着。
- **HIP 构建**照上游 v4.8.1 自己的 ROCm 配方（ROCm 7.2）。它同时定义 `CT2_WITH_CUDA`，所以补丁 0006
  的 `#ifdef` 生效，0003 的 `median_filter_gpu.cu` 按 HIP 语言编译。ROCm 库不打进 wheel，用系统的——
  而 PyTorch 的 ROCm 版自带一套，同进程两套运行库是 AMD 那条路的已知风险。
- **冒烟**（`ct2-build/smoke.py`）：local label 与补丁扩展在不在；`flash_attention_available()` 与该变体应有的一致
  （workflow 按变体传 `CT2_EXPECT_FLASH_ATTN`）；CUDA 变体二进制里写死的 cuBLAS 名正好是 `libcublas.so.13` /
  `cublas64_13.dll`（按变体传 `CT2_EXPECT_CUBLAS`，证明确实是 CUDA 13 编的）；真在 CPU 上解一次码；删模型限时返回
  （Ruy 那版就是死在析构）。它替不了换 wheel 后的完整验收（下面「换 Windows wheel 的验收」）。
- **耗时与资源**（2026-09-17 首次全绿）：CUDA / ROCm 变体各 30–45 分钟，macOS 约 2 分钟。GPU 内核的编译并行度
  固定为 2（`CT2_GPU_BUILD_JOBS`）：按核数并行时两个 Linux 变体把 16 GB 的 runner 拖到失联，连日志都没留下。

**触发与发布**：
- `workflow_dispatch` 是唯一能发布的入口（输入 `label`、`variants`、`publish`；`label` 没有默认值——手工 Windows
  wheel 占着 `0.4.0`，CI 版同名就会撞上）。发布 job 单独持有 `contents: write`，上传到 Release
  `ct2-4.8.1+finesub<label>`，**从不覆盖已有资产**：上传前先比对 Release 里已有的文件名，撞上一个就整批不传
  （pylock 记着 sha256，`scripts/check-pinned-urls.ps1` 对它校验）。重编某个变体就换一个补丁集版本号。
- 推到 `ct2-build-test/**` 分支只编译和冒烟、不发布，label 固定为 `0.0.0.dev0`。⚠ 这种分支要从公开的 `main` 起、
  把改过的构建输入（workflow、`ct2-build/`、`ct2-patches/`）叠上去，**不能从 `dev` 起**：公开仓库只收与 `dev` 没有共同历史的
  提交，`scripts/pre-push` 会拒掉从 `dev` 派生的推送。fork 的 PR 在本仓库不产生 push 事件；没有 `pull_request` 触发。
- **发布也在这种分支上触发**：`workflow_dispatch` 只要求 workflow 文件已在默认分支上（0.6.0 起就在），触发时
  `gh workflow run build-ct2.yml --repo caca2331/finesub --ref ct2-build-test/<名字> -f label=<版本> -f variants=all -f publish=true`
  跑的是那个分支上的 workflow 与脚本。这样构建输入改了不必先把 `dev` 快照到 `main`（快照要求改动已合进 `dev`，
  还会把「锁还指着旧 wheel」的中间状态发到公开的 `main`）。推分支本身会触发一次不发布的构建，取消掉即可。
  Release 的 tag 由发布 job 建在构建那个提交上（`--target`），分支删掉后 tag 仍留着它；用完照规矩删分支。

**现状**：五个变体发布在 Release `ct2-4.8.1+finesub0.8.0`（补丁 0001–0014，两个 CUDA 变体用 CUDA 13.0 编，随迁到 CUDA 13
一起换，见[约束与已定项](#约束与已定项)第一条）。之前的 `ct2-4.8.1+finesub0.6.0`（CUDA 12.8）与手工编的 `finesub0.4.0` 留在
Release 里给旧版本用。下次重编时同样换一个 label，照上面的「触发与发布」走。

**换 Windows wheel 的验收**：新编的 wheel 不会与上一版同一个 hash，所以换 wheel 时换补丁集版本号、发新 Release、重新生成
两份锁——**所有 Windows 安装会重建一次运行时**。换之前在两份逐字节夹具上与正在用的 wheel 比对，开关
`FINESUB_CT2_FLASH_ATTENTION` 关、开各一次；拿不到逐字节就按 `README_DEV.md` 开发原则 A 类刻画。做法与记录：
- 2026-10-10（`finesub0.6.0`，补丁 0001–0013）：CI 编的替换手工编的 `finesub0.4.0`，关时与手工版逐字节相同，开时与本机构建逐字节相同。
- 2026-12-05（`finesub0.8.0`，补丁 0001–0014，CUDA 13.0）：cu130 的 torch 配它，对 cu128 的 torch 配 `finesub0.6.0`。分离与 VAD
  两边共用同一份产物（不然比的是 torch 构建的差别），关、开两种都是 `-raw.srt` 逐字节相同，`-aligned` / `-stable` / `-metadata`
  的确定性字段 0 处差异；`test_fw_refine.py --run-heavy-resource` 全过；ASR 的 encode / decode 耗时在本机噪声内持平（RTX 5070 Ti，机器负载重，只能排除明显倒退）。

## Windows ROCm 导入准备

`cuda_libs.prepare_native_runtime_for_import()` 在加载 CTranslate2 前处理原生库共存。调用点有两个：
`fw_refine_backend` 导入 faster-whisper 之前，以及 `device.ct2_cuda_unusable_reason()` 查询 CTranslate2 之前。
前者覆盖模型后端加载，后者覆盖更早发生的 ASR 设备查询。

Windows ROCm 版 torch 带 LLVM OpenMP，CTranslate2 带 Intel OpenMP；同进程初始化可能直接退出。
准备入口只在 Windows 上、且 torch **已经导入**时，经 `device.is_rocm()` 判断 torch 构建，为尚未设置的
`KMP_DUPLICATE_LIB_OK` 填入 `TRUE`，仅在填入时记一条 debug。用户已有的值（包括 `FALSE`）原样保留，重复调用不重复记日志；
Linux、CUDA、CPU 与 XPU 版 torch 不设置它。torch 还没导入时不问、也不为此导入它：那时进程里还没有 LLVM OpenMP，
而导入它正是本模块要去掉的导入顺序依赖。生产管线在 ASR 之前总会先导入 torch，所以都覆盖到；先导入 CTranslate2、
再导入 ROCm 版 torch 的调用方不在覆盖内，要自己设这个变量。`device.py` 与 `cuda_libs.py` 模块导入本身都不设置它。

若 CTranslate2 是 Windows HIP 构建，同一入口还通过 `_preload_windows_rocm()` 准备 ROCm SDK 的 DLL 搜索路径。
当前版本尚未在 Windows ROCm 实卡上复验。

## 安装约束：只有 direct reference 能排除 stock

PEP 440 的一个反直觉之处：**不带 local label 的约束会匹配带 local label 的版本**。也就是
说 `ctranslate2==4.8.1` 同时接受 stock 的 `4.8.1` 和补丁版的 `4.8.1+finesub0.4.0.cu128`，
解析器装到哪个都合法。local version 本身**不构成**排除机制。

真正排除 stock 的是 direct reference。本项目不发 PyPI（只 `pip install -e .`），所以
`pyproject.toml` 可以直接写 URL：

```toml
asr = [
  "faster-whisper==1.2.1",
  "ctranslate2 @ https://github.com/caca2331/finesub/releases/download/ct2-4.8.1%2Bfinesub0.4.0/ctranslate2-4.8.1+finesub0.4.0.cu128-cp312-cp312-win_amd64.whl",
]
```

direct reference 优先级高于版本约束，解析器不会再去 PyPI 找。

**`[asr]` 不用它，`[runtime]` 用。** 取舍的分界是平台自由度：direct reference 把
URL 里的三元组（win_amd64 / cp312 / cu130）变成硬约束，任何其它平台连解析都过不去。

- `[asr]` 面向命令行用户，将来要支持别的平台，所以保留 `ctranslate2==4.8.1` 加用户手动
  覆盖一步（见 `manual/guide/source-install.md`）。
- `[runtime]` 只喂给 `src/finesub_bootstrap/pylock.win-py312.toml`，而托管运行环境本来就**只有**
  Windows / CPython 3.12 / cu130 这一个组合，钉死是零成本的。于是 lock 里直接锁到带
  sha256 的 wheel：

  ```toml
  [[packages]]
  name = "ctranslate2"
  version = "4.8.1+finesub0.8.0.cu130"
  archive = { url = "https://github.com/.../ctranslate2-4.8.1+finesub0.8.0.cu130-cp312-cp312-win_amd64.whl", hashes = { sha256 = "aa1559a..." } }
  ```

  端用户安装（`RuntimeEnvironment.install`）是 `uv pip install --requirement <lock>`，所以
  自动拿到补丁版，不需要补一步 force-reinstall。`src/finesub_bootstrap/environment.py` 的运行时探针再查一次
  `__version__` 里的 `finesub`（`REQUIRED_CTRANSLATE2_LOCAL_LABEL`，不含版本号），兜住环境被
  手工改坏的情况。

换 wheel（升级 CT2 或重编补丁）时要一起动的：`[runtime]` 里的 URL 与它末尾的 `#sha256=`（新 wheel 的摘要；直接
`pip install .[runtime]` 不经过 lock，只靠它校验），再重跑 `uv pip compile` 更新 lock（下节）。
`test_windows_ai_runtime_lock_matches_the_pipeline_extras` 在版本不一致时报错，
`test_the_runtime_direct_reference_carries_the_locks_hash` 在 URL 或摘要与 lock 不一致时报错。

## 约束与已定项

- **cuBLAS 把 wheel 绑在一个 CUDA 主版本上，现在是 CUDA 13（owner 2026-12-04，推翻 2026-08-20 的「钉在 CUDA 12 是目标」）。**
  2026-08-20 那条的理由是 CUDA 12.x「SONAME 不变、内部前后兼容」；13.x 内部同样如此（cu130 编的 CT2
  在之后任何 13.x 的 cuBLAS 上都能加载），而 12.x 这条线对 RTX 50 系已经到头：Windows 上 torch 2.12
  起只有 cu126 / cu130 / cu132，cu126 不支持 sm_120。所以 torch 用 cu130 构建（cu130 到 2.14 为止，2.15 起只有 cu132 / cu134）、补丁 CT2 用 CUDA 13.0 编，
  `cublas64_12.dll` 现在是**不受支持的环境**（一套没重建的 cu12x 旧环境）。代价是驱动下限 570 → 580、补丁 CT2 丢掉
  Volta（sm_70）。下面的机制记录说明这条钉子长什么样、以及为什么曾经是隐式的。

  拆 `ctranslate2.dll` 看到（2026-08-05，CUDA 12 构建）：CUDA runtime 是**静态链接**的（导入表里没有 cudart，二进制里也
  没有该字符串），但 cuBLAS 是**运行时 `LoadLibrary`** 的——二进制里有 `cublas64_12.dll`
  字符串却不在导入表。这个名字由编译时 toolkit 的主版本决定，CUDA 13 构建里是 `cublas64_13.dll`
  （Linux 上 `libcublas.so.13`，CI 冒烟逐个变体查它），于是：

  | torch 构建 | `torch/lib/` 里的 cuBLAS | CUDA 12 编的 CT2 | CUDA 13 编的 CT2 |
  | --- | --- | --- | --- |
  | cu126 / cu128 | `cublas64_12.dll` | ✅ 可用 | ❌ 找不到它要的 `_13` |
  | cu130 | `cublas64_13.dll` | ❌ 找不到它要的 `_12` | ✅ 可用 |

  同一主版本内前后兼容（SONAME 不变），**跨主版本则不兼容**：torch 与 CT2 必须一起换。锁里两者的主版本由
  `test_packaging.py` 的 `test_the_locked_torch_and_ct2_share_a_cuda_major` 钉着。

  **2026-08-20 修的是另一半：隐式的导入顺序依赖。**

  此前靠的是巧合（2026-08-05 剥 PATH 实测）：torch import 时会对 `torch/lib/` 做
  `add_dll_directory`，那里就有 `cublas64_12.dll`（当时是 cu128）；把 PATH 剥到只剩 `system32` 后，裸环境
  `LoadLibrary("cublas64_12.dll")` 失败，`import torch` 之后成功。链条成立只因为 torch 是
  `[asr]` 硬依赖、且 VAD 阶段必然先于 ASR 跑——**顺序变了就断，而断了没有任何征兆**。

  现在由 `finesub/speech/runtime/cuda_libs.py` 主动找：用 `find_spec` 定位包目录（**不导入
  torch**——导入它就等于把刚去掉的顺序依赖换个地方写回来，还会提前建 CUDA context），依次看
  `nvidia-cublas` 包的 `nvidia/cu13/bin/x86_64` 与 `torch/lib`，第一个真的有这个 DLL 的目录进 `add_dll_directory`。
  （CUDA 13 的 pip 包不再带 `-cu13` 后缀，解包到 `nvidia/cu13/` 下，不是 CUDA 12 那时的 `nvidia/cublas/`。）
  Linux 上动态链接器的搜索路径在进程启动时就定了，改为按全路径、`RTLD_GLOBAL` 先加载
  `nvidia/cu13/lib` 里的 `libcublasLt.so.13` 与 `libcublas.so.13`：Linux 的 cu130 torch 不把 cuBLAS 打进
  `torch/lib`，而是依赖 `nvidia-cublas`。
  调用点在 `RefinedWhisperModel.__init__` 里、`super().__init__` **之前**，由
  `test_cuda_libs.py` 的源码守卫钉住顺序。找不到不是致命错——装了系统级 CUDA 13 Toolkit 的机器
  照样能解析（CUDA 13 把 DLL 装在 `bin\x64`，CT2 经 `CUDA_PATH` 找到它靠补丁 0014）——所以只报一条
  `cublas-not-found` 告警，并说清它到底找到了什么。

  ⚠️ 本机在 cu130 的 torch 上跑通过 CUDA 12 编的 CT2，但那是因为这台机器装了系统级 CUDA Toolkit 12.8/12.6 且
  `bin` 在 PATH 上——**别把它读成跨代可用**。干净机器上没有这个巧合。

  搜到的若是别的世代，告警会**点名**（`已安装的包里只有 cublas64_12.dll…`，CUDA 12 那个包的旧目录也看）而不是说「找不到」：
  文件就在那儿，只是这个 build 用不了它，而「找不到」会把人支去找一个并不缺的文件。
  反过来的一种它看不见：源码安装把 torch 换成 cu130、CT2 还是 cu12x 的（`4.8.1+finesub0.6.0.cu128` 满足 `ctranslate2==4.8.1`，
  重装 extra 不会换掉它），这时 `torch/lib` 里的 `cublas64_13.dll` 让搜索满意，wheel 却在第一次矩阵运算时找 `_12`。所以搜之前
  先读已装 CT2 版本标签的末段（`cuXYZ`），主版本不是 13 就打 `ct2-cuda-generation`，让人换 wheel。

  **为什么 Windows 上不声明 `nvidia-cublas`**：Windows 上 torch 是把 CUDA 库**打进 `torch/lib`**
  而不是依赖那些 `nvidia-*` 包，所以加这个依赖等于在盘上放第二份约 400 MB 的同一个东西。
  搜索路径里仍然把它排在 torch 前面：装了它是某人的明确决定，torch 那份只是副产品。
- ~~**CPU GEMM 后端**~~ **已修（2026-08-10），保留记录以免重犯。** 上一版
  `4.8.1+wtrefine1.cu128` 的 CPU GEMM 后端只有 Ruy，而 **Ruy 会在模型析构时死锁**——CPU 上
  解码过一次之后 `del model` 永不返回，产物落盘但 pipeline 停在 ASR 阶段末尾，端到端 CPU
  回退不可用（0.3.2 的现场故障）。现版换成**裁剪过的静态 oneDNN**：解码 14.9s（Ruy 22.1s）、
  峰值 RSS 3.78 GB（Ruy 3.95）、析构 0.37s。
  **中途试过的 MKL 不要再走**：不死锁但多吃 3.4 GB 内存，且默认只在 Intel CPU 上启用
  （AMD 上会抛 `No SGEMM backend on CPU`）。完整配方与三后端实测矩阵见
  `tools/wt_refine_port/ct2-patches/README.md`。
  顺带收掉了「自包含」这条线的一半：wheel 现在把 `libiomp5md.dll` 打进包目录（照 stock 的做法），
  不再依赖「调用方先 import torch 才找得到 OpenMP DLL」这条隐式链。**剩下的一半仍是上面那条
  cuBLAS**。
  体积：DLL 61.2 → 79.3 MB，wheel 12.1 → 17.3 MB。oneDNN 已按 `DNNL_ENABLE_WORKLOAD=INFERENCE`
  + 四个原语 + 关掉 graph 组件裁过（未裁剪时是 94.6 / 21.6 MB，裁剪后反而快了约 8%）。**ISA 保持
  `ALL` 是有意的**——那正是 CPU 性能来源，为体积裁它会在部分 CPU 上变慢。
- **内嵌 GPU 架构：sm_75–90 原生 SASS，外加 compute_90 PTX**（owner 2026-08-20 确认新架构可用；CUDA 13 的 nvcc
  不再编 compute_70，Volta 随之去掉）。构建用 `CUDA_ARCH_LIST=7.5;8.0;8.6;8.9;9.0+PTX`，所以 sm_120（Blackwell）这类更新的卡上，CT2 自己的
  kernel 走 compute_90 PTX 的驱动 JIT，ASR 实测在 GPU 上跑通。⚠ 核对时别只看 `cuobjdump --list-elf`：它按定义
  只列 ELF（SASS），不列 PTX，会让人误以为没有 PTX。换**目标架构**（改编译参数）时仍要在真机验证，
  `ct2-patches/README.md` 里那条 `cuobjdump` 检查就是为此存在的。
- **手工 wheel 只有 Windows / CPython 3.12 / CUDA 12.8 一个组合**，其余平台见上「CI 构建」。
  wheel 是 CPython ABI 专属的（`cp312` 只能装 Python 3.12），换任意一维都要重编重发。
  Windows 与 Linux 上不需要单独的 CPU-only wheel：
  `CUDA_DYNAMIC_LOADING=ON` 让同一个二进制在无驱动机器上也能 import 并走 CPU 路径
  （理由见 `ct2-patches/README.md`）。
- **升级上游 CT2 时**，`ct2-patches/` 需要重新 rebase 并重测，这是该方案的已知成本。
  升级顺序是先 faster-whisper 后 CT2——CT2 的可选范围由 fw 决定。

## 锁的重建

终端用户的 Windows / Python 3.12 / CUDA 13.0 运行环境锁在 `src/finesub_bootstrap/pylock.win-py312.toml`
（2026-09-03 起住在包里，命令行与曾经的桌面端都读它）。更新 AI 依赖后，在仓库根目录重新生成：

```powershell
uv pip compile pyproject.toml `
  --extra asr `
  --extra harness `
  --extra runtime `
  --extra cloud `
  --python-platform x86_64-pc-windows-msvc `
  --python-version 3.12 `
  --torch-backend cu130 `
  --format pylock.toml `
  --output-file src/finesub_bootstrap/pylock.win-py312.toml
```

运行时 marker 记的是锁的**内容**摘要（`lock_content_digest`：去掉 `#` 注释行、统一行尾），所以
改头部注释或换一个 autocrlf 不同的 checkout 都不会被判成「依赖变了」。

只加一个依赖时不必让 uv 把整份锁重解一遍：先把现有锁拷到临时文件，用上面的命令把 `--output-file`
指向它（uv 会沿用里面已有的版本），逐包比对新旧版本号，确认只多出新依赖那一块，再把那一块贴进
正式的锁、重新生成地区锁。头注释里的命令照上面写（`--output-file` 指正式的锁），别带上临时文件的路径：锁随包发布。

改完 canonical lock **必须重新生成地区 lock**，否则两者会漂移：

```powershell
python -m scripts.make_cn_lock src/finesub_bootstrap/pylock.win-py312.toml `
  --output src/finesub_bootstrap/pylock.win-py312.cn.toml
```

它只改 artifact URL（镜像地址取自 `download-sources.json`），生成后立刻自检包名/版本/
marker/文件名/摘要是否与 canonical 逐项一致，不一致就删产物报错；`test/bootstrap/test_cn_lock.py`
对入库的两份文件再跑一次同样的比对。**运行时 marker 只哈希 canonical lock**——两份 lock 描述的是
同一批文件、只差谁发货，按实际安装用的那份算会让跨地区被判成「依赖变了」而重建整个环境。

外部工具（uv / ffmpeg / MinGit / yt-dlp / tokcount）**不进 lock**：它们在同目录的
`runtime-manifest.json` 里（url + size + sha256 + required_files；ffmpeg 与 yt-dlp 例外，见 [`download-routes.md`「会动的上游」](download-routes.md#6-会动的上游ffmpeg-与-digest_from)），由 `ResourceManager` 通用地
下载/校验/版本化/原子切换，切换后删掉旧版本。改 manifest 不碰运行时，改 lock 会触发整个 Python 环境重建——对
yt-dlp 这种自动跟最新版的工具，差别是 3MB 对上数 GB。

**附加包的锁**（`pylock.win-py312.<extra>.toml`，现在只有 `kb-phonetic`；做什么、何时装见
`src/finesub_bootstrap/addons.py` 开头）：只列主锁里没有的包，因为它装在运行环境旁边的目录、排在 site-packages
前面。改了主锁或那个 extra 都要重做，在 canonical lock 之后：

```powershell
Copy-Item src/finesub_bootstrap/pylock.win-py312.toml tmp/pylock.full.toml
uv pip compile pyproject.toml --extra asr --extra harness --extra runtime --extra cloud --extra kb-phonetic `
  --python-platform x86_64-pc-windows-msvc --python-version 3.12 --torch-backend cu130 `
  --format pylock.toml --output-file tmp/pylock.full.toml
python -m scripts.make_addon_lock tmp/pylock.full.toml --base src/finesub_bootstrap/pylock.win-py312.toml `
  --extra kb-phonetic --output src/finesub_bootstrap/pylock.win-py312.kb-phonetic.toml
python -m scripts.make_cn_lock src/finesub_bootstrap/pylock.win-py312.kb-phonetic.toml `
  --output src/finesub_bootstrap/pylock.win-py312.kb-phonetic.cn.toml
```

临时文件名要以 `pylock.` 开头（uv 只按名字认 pylock）。`make_addon_lock` 在完整解析挪动了主锁里任何一个包的版本时拒绝
写出：共用的依赖必须是运行环境里那一份。`test/bootstrap/test_addons.py` 钉着附加锁与主锁没有交集、extra 的包都在两份锁里、
地区版与它逐项一致。附加锁变了，已装的附加包下次运行前按新锁重装，主运行环境不动。
