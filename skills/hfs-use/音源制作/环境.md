# MakeDiffSinger 环境检查与安装

仅在音源制作需要自动切句或对齐时执行。查用户指定的解释器、MakeDiffSinger 工作副本及其 `local/agent-setup.json`。使用同一 Python 3.12 环境检测核心 API。

```sh
python -c "from makediffsinger.api import Pipeline, discover_pairs, save_result; from makediffsinger.slicing import plan_slices, replay_slices; from makediffsinger.lyric_handoff import alignment_inputs"
```

**检测不到 MakeDiffSinger 时，直接向用户展示官方 agentic 分支下载链接、所缺环节以及下面的安装命令。** 有现成源码时优先定位其 Python 环境或在该目录执行可编辑安装。只有模型、子模块或语言字典缺失时指出具体缺项及对应下载页。安装范围遵循用户授权。继续整理原声、核词与模型逐句听审，记录实际采用的对齐方法。

- [MakeDiffSinger 下载 · agentic 分支](https://github.com/openvpi/MakeDiffSinger/tree/agentic) · [官方安装与模型资源](https://github.com/openvpi/MakeDiffSinger/blob/agentic/docs/installation.md)
- [PyTorch 安装选择器](https://pytorch.org/get-started/locally/) · [TIFA 强制对齐](https://github.com/openvpi/TIFA) · [GAME 切句与音符](https://github.com/openvpi/GAME)

在工具目录中使用 Git 递归下载固定版本的子模块。以下用 Windows PowerShell 和 CPU 环境演示。若本机已有对应设备的 PyTorch，复用该环境和官方安装命令。macOS/Linux 用 `python3.12` 和 `.venv/bin/python`。

```powershell
git clone --branch agentic --recurse-submodules https://github.com/openvpi/MakeDiffSinger.git
Set-Location MakeDiffSinger
python3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch>=2.8,<3" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[inference]"
if (!(Test-Path 'configs/resources.local.json')) {
    Copy-Item 'configs/resources.example.json' 'configs/resources.local.json'
}
```

从子模块说明获取支持目标语言的 TIFA 权重与匹配配置，按需准备 VED、GAME 和 ASR。模型目录放在 MakeDiffSinger 的 `local/models/`，在 `configs/resources.local.json` 填入真实路径，移除未用模型的占位值。长录音自动切句需有 `external/GAME/inference/slicer2.py`，音符提取才需要 GAME 权重。日语环境按需运行 `.\.venv\Scripts\python.exe -m unidic download`。已下载源码缺子模块时，在该工作副本内按上游安装说明补齐。

用刚安装的解释器再次执行导入检查，然后在 MakeDiffSinger 根目录验证资源。使用已配置的设备，下例为 CPU。通过后在 Skill 根目录用同一解释器执行后续命令，传入资源文件的绝对路径。先跑一条有词的实际短句，确认输出音素和读音边界。

```powershell
.\.venv\Scripts\python.exe .agents/skills/dataset-creator/scripts/resolve_runtime.py --tool-root . --require tifa --resources configs/resources.local.json --check-device --device cpu
```
