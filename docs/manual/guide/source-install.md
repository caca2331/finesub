# 从源码安装（Linux / macOS / AMD / Intel / 开发者）

如果你在 **Linux / macOS** 上使用、显卡是 **AMD / Intel**，或者打算修改源码运行开发版，请按本页安装。安装完成后入口命令是 `python -m finesub.pipeline`，所有参数和安装版 `finesub` 完全一致。

> **Windows + NVIDIA 普通用户**：直接用 [快速上手里的安装版](../quickstart/install.md) 更省事，不用自己管 Python、PyTorch 和补丁版 CTranslate2。

## 准备条件

1. **获取代码**：
   ```powershell
   git clone https://github.com/caca2331/finesub.git
   cd finesub
   ```
2. **安装带 `libx264` 的 FFmpeg** 并加入 PATH（Windows 可用 `winget install Gyan.FFmpeg` 或下载 BtbN 的 `gpl` 构建；Linux 用系统包管理器）。确认支持编码器：`ffmpeg -encoders | findstr libx264`（Linux/macOS 用 `grep`）。
3. **Python 3.12**：推荐用 [uv](https://docs.astral.sh/uv/) 自动管理（无需预装 Python）。

## Windows + NVIDIA 源码安装

### 用 uv 安装（推荐）

```powershell
uv venv --python 3.12
.venv\Scripts\activate

# 1. 安装全栈依赖（--torch-backend cu130 确保装的是 CUDA 13 版 PyTorch）
uv pip install --torch-backend cu130 -e ".[asr,harness]"

# 2. 覆盖安装补丁版 CTranslate2（ASR 必需，见下方说明）
uv pip install --reinstall --no-deps "https://github.com/caca2331/finesub/releases/download/ct2-4.8.1%2Bfinesub0.8.0/ctranslate2-4.8.1+finesub0.8.0.cu130-cp312-cp312-win_amd64.whl"

# 3. 需要直接传 B站/YouTube 链接时顺手装 yt-dlp
uv pip install yt-dlp
```

### 用 pip 安装

如果不用 `uv`，务必**先把 CUDA 版 torch 三件套单独装进去**，再装项目本体（防止 pip 悄悄拉回 PyPI 上的 CPU 版）：

```powershell
python -m venv .venv
.venv\Scripts\activate

pip install torch==2.14.1 torchaudio==2.11.0 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[asr,harness]"
pip install --force-reinstall --no-deps "https://github.com/caca2331/finesub/releases/download/ct2-4.8.1%2Bfinesub0.8.0/ctranslate2-4.8.1+finesub0.8.0.cu130-cp312-cp312-win_amd64.whl"
```

## 其他平台：Linux、AMD、Intel、macOS

非 Windows 激活虚拟环境请用 `source .venv/bin/activate`。不同平台只需替换**第 1 步的 PyTorch 索引**和**第 2 步的补丁版 CTranslate2 wheel**（均在同一个 [GitHub Release](https://github.com/caca2331/finesub/releases/tag/ct2-4.8.1%2Bfinesub0.8.0) 里）：

| 平台 + 硬件 | PyTorch 装法 | 项目 extra | 补丁版 CTranslate2 文件名特征 |
| --- | --- | --- | --- |
| Linux（含 WSL2）+ NVIDIA | `--index-url https://download.pytorch.org/whl/cu130` | `.[asr,harness]` | `cu130` + `manylinux` |
| Linux + AMD | `--index-url https://download.pytorch.org/whl/rocm7.2`（系统另需 ROCm 7.2） | `.[asr,harness]` | `rocm7.2` + `manylinux` |
| Windows + AMD（Win11 / RX 7000、9000 或 Strix APU） | 从 `repo.radeon.com/rocm/windows/rocm-rel-7.2.1/` 先装 ROCm SDK 四件，再装 `2.9.1+rocm7.2.1` 三件套 | `.[asr-win-rocm,harness]` | `rocm7.2` + `win_amd64` |
| Windows + Intel Arc（Arc A/B 独显或带 Arc 核显的 Core Ultra / Python 3.12） | `--index-url https://download.pytorch.org/whl/xpu` 装 `2.11.0+xpu` 三件套 | `.[asr-win-xpu,harness]` | `cu130` + `win_amd64`（识别在 CPU 上跑，不依赖 N 卡驱动） |
| macOS（Apple Silicon） | 直接装 PyPI `torch==2.14.1 torchaudio==2.11.0 torchvision==0.29.1` | `.[asr,harness]` | `cpu` + `macosx`（只有 `--device cpu` 时的识别用它；默认识别与人声分离走 MLX，其余较慢的步骤走 PyTorch 的 MPS） |

> **AMD 显卡补充**：Linux + AMD 同时带有 PyTorch 自带的 ROCm 7.2 运行库与系统 ROCm 7.2；Windows + AMD 的补丁 wheel 直接读取第 1 步装的 ROCm SDK，**不用改 `PATH`**。两份 ROCm 补丁 wheel 均缺少实卡验收；结果异常时先加 `--device cpu` 对照，识别报错可改用同平台的 `cu130` wheel 让识别退回 CPU，人声分离与校验依然走 GPU 加速。

<details>
<summary>展开查看 Windows + AMD / Intel 显卡的完整安装命令</summary>

**Windows + AMD（Windows 11 / Python 3.12 / RX 7000、9000 系或 Strix APU / 驱动 26.2.2）**：

```powershell
# 1. 先装 ROCm SDK 四件套
pip install --no-cache-dir `
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl `
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl `
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl `
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm-7.2.1.tar.gz

# 2. 装 ROCm 版 torch 三件套与项目本体
pip install --no-cache-dir `
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torch-2.9.1+rocm7.2.1-cp312-cp312-win_amd64.whl `
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torchaudio-2.9.1+rocm7.2.1-cp312-cp312-win_amd64.whl `
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torchvision-0.24.1+rocm7.2.1-cp312-cp312-win_amd64.whl
pip install -e ".[asr-win-rocm,harness]"
# 随后覆盖安装 Release 里带 rocm 与 win_amd64 的补丁版 CTranslate2（直接读 SDK，无需改 PATH）
```

**Windows + Intel Arc（Arc A / B 系独显或带 Arc 核显的 Core Ultra / Python 3.12；Iris Xe、UHD 等老核显不支持）**：

```powershell
pip install --index-url https://download.pytorch.org/whl/xpu `
    torch==2.11.0+xpu torchaudio==2.11.0+xpu torchvision==0.26.0+xpu
pip install -e ".[asr-win-xpu,harness]"
# 随后覆盖安装 Release 里带 cu130 与 win_amd64 的补丁版 CTranslate2（识别、尾段校验、说话人分离与强制对齐留 CPU，属正常）

# Intel 专用自检（不要跑 torch.cuda.is_available()）
python -c "import torch; print(torch.xpu.is_available(), torch.xpu.get_device_name(0))"
```

</details>

## 只用云端转写

如果你只用[云端转写后端](asr-backends.md)（`mai2` / `qwen-asr` / `scribe` / `moss-pro` / `gemini-transcribe`），不需要本机 Whisper GPU 栈，可轻装 `[cloud]`（需要 LLM 纠错翻译再拼上 `harness`）：

```powershell
# 仅云端转写 + LLM 纠错翻译（Windows 下 PyPI 的 torch 默认就是 CPU 版）
pip install -e ".[cloud,harness]"

# 已经装了 [asr] 想再补上云端转写依赖
pip install -e ".[asr,cloud,harness]"
```

- **Linux 纯 CPU 环境**：请先执行 `pip install torch==2.14.1 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu`，再装 `.[cloud,harness]`，避免默认拉下 CUDA 版 torch。
- 首次使用任一云端转写后端时，会自动下载一个各家共用的约 **1.1 GB** 分句模型（仅装 `[cloud]` 时因无 `transformers`，`--asr-aligner auto` 会静默跳过强制对齐）。

## 安装补丁版 CTranslate2

FineSub 的高精度词级时间轴依赖打过补丁的 CTranslate2，**PyPI 上的原版 `4.8.1` 跑不起来**。装好后 `python -c "import ctranslate2; print(ctranslate2.__version__)"` 期望输出形如 `4.8.1+finesub0.8.0.cu130`（非 NVIDIA 平台末段为 `rocm7.2` 或 `cpu`）。

- **安装版用户**：已经自带补丁版，不需要手动装。如果报 CTranslate2 错，直接跑 `finesub setup --repair`。
- **源码用户**：每次重装或升级项目依赖时，pip/uv 会按版本号装回原版 `4.8.1`，记得**重新执行一次上面的补丁 wheel 覆盖命令**。
- **常见报错对照**：
  - `CTranslate2 was not built with the WT refine trace extension`：当前装的是原版，请重跑上面的补丁 wheel 覆盖命令。
  - `CTranslate2 was not built with WT disfluency weight support`：装的是旧版补丁，请换用本页最新 Release 的 wheel 重装。
  - `an AMD card needs the ROCm/HIP build`：AMD 显卡上装了 CUDA/CPU 版，请换成文件名带 `rocm` 的 wheel（若换用 `rocm` wheel 后仍出现异常，再退回同平台 `cu130` wheel 让识别走 CPU）。
  - `FlashAttention is built for ... only`（或在 RTX 30 / 40 系上识别异常）：设环境变量 `FINESUB_CT2_FLASH_ATTENTION=off`（PowerShell：`$env:FINESUB_CT2_FLASH_ATTENTION = "off"`），按 [重跑清理表](outputs.md#想重跑某一步该删什么) 删掉语音检测 / 识别 / 分句及其下游产物再重跑（**成品会一并删除，手改过的副本请先另存**）。

## 装完自检

跑完下面三条命令确认环境完全正常：

```powershell
# 1. 确认 torch 带对应平台后缀且检测到显卡
#    期望后缀：NVIDIA +cu130 / Linux AMD +rocm7.2 / Win AMD +rocm7.2.1 / Intel +xpu / macOS 无后缀
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
#    Intel Arc 显卡改跑下面这行：
# python -c "import torch; print(torch.__version__, torch.xpu.is_available(), torch.xpu.get_device_name(0))"

# 2. 确认 CTranslate2 带 +finesub 后缀（末段 cu130 / rocm7.2 / cpu；仅打印 4.8.1 说明装成了原版）
python -c "import ctranslate2; print(ctranslate2.__version__)"

# 3. 确认命令行入口可用
python -m finesub.pipeline --help
```

> 跑开发者测试套件请额外装 `dev` extra：`uv pip install -e ".[asr,harness,dev]"`，详见 [README_DEV.md](../../../README_DEV.md)。
