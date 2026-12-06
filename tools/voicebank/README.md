# Voicebank 制备、校准与快速放置

这套流程把一次性制备、逐句校准和工程中的快速搜索分开。制备工具复制原 WAV，不改写输入；标记与 WAV 同名，扩展名为 `.marks.json`。已存在的标记不会被重新制备覆盖。建议先把实验与生成结果放在项目的 `temp/` 中。

## 为连续音素材生成草稿

安装 Python 3.10 或更新版本后，在仓库根目录运行以下 PowerShell 命令。

```powershell
New-Item -ItemType Directory -Force .\temp\voicebank-tmp | Out-Null
$env:TEMP = (Resolve-Path .\temp\voicebank-tmp).Path
$env:TMP = $env:TEMP
python -m venv .\temp\voicebank-venv
$python = '.\temp\voicebank-venv\Scripts\python.exe'
$env:PYTHONPYCACHEPREFIX = Join-Path (Resolve-Path .\temp) 'pycache'
& $python -m pip install --no-cache-dir -r .\tools\voicebank\requirements.txt
& $python .\tools\voicebank\prepare.py prepare `
  '素材文件夹的路径' `
  .\temp\voicebank\prepared `
  --name '连续音音源库'
```

默认取 WAV 文件名并去掉头尾的 `x` 作为罗马字歌词，例如 `xanatanaradoyadex.wav` 得到 `anatanaradoyade`。输出目录包含 WAV 副本、逐句 `.marks.json`、`library.json` 和 `preparation-report.json`。复跑会跳过已存在的 sidecar，方便保留手工校准。不要把输出指向原始音频目录。

内置音素拆分支持罗马字与常见连写（如 `shi/chi/tsu`、拗音拼写、拨音和促音）。内置边界定位是基于声能、过零率和频谱变化的**自动草稿**，不是预训练歌声识别模型或人工级强制对齐；请在校准界面试听并修正。非罗马字文本可通过 `--transcripts` 提供 JSON 映射，例如 `{"folder/file.wav":"konnichiwa"}`。若已有外部对齐器结果，传 `--alignment-dir`，目录内按 WAV 基名放置 `.phones.json`，数组项形如 `{"label":"ka","start":0.12,"end":0.28}`（秒，句内时间）。对齐的数量与标签必须和 G2P 音素序列一致。

## 长录音断句

第一步只生成自然停顿候选，不切写音频：

```powershell
& $python .\tools\voicebank\prepare.py split .\input.wav .\temp\voicebank\session
```

打开 `phrases.json`，逐句检查 `start`、`end` 并填写罗马字 `text`。确认后导出 WAV 与歌词表：

```powershell
& $python .\tools\voicebank\prepare.py split .\input.wav .\temp\voicebank\session --plan .\temp\voicebank\session\phrases.json
& $python .\tools\voicebank\prepare.py prepare .\temp\voicebank\session .\temp\voicebank\prepared --name session
```

断句导出会拒绝覆盖已有 WAV。分句后的一批标记仍需要在校准工具里复核。

## 桌面应用

1. 在独立版应用的「视图 → 音源校准…」中选择 `temp/voicebank/prepared`。
2. 左侧按待复核状态、歌词、音素或 `#tag` 筛选句段。可在波形上拖动竖线，双击或按 `S` 拆分，选中竖线后按 `Delete` 合并。元音分析范围改变并提交后会重测音高。`Ctrl+S` 保存，`Ctrl+Z` / `Ctrl+Shift+Z` 撤销/重做。
3. 回到工程按 `Ctrl+F` 打开高级搜索。可输入发音或 `#tag`。拖动输入框旁的音高控件会试听相应琴键音并优先选相符音高。「仅看组合」筛出自动拼接结果。要换用同元音的其他素材，按右方向键进入分列，左方向键返回。普通搜索和高级搜索共用放置后自动规格化的设置。
4. 上下键选样并试听，空格从头试听，单击或 `Enter` 放置并关闭，`Shift+Enter` 放置后继续搜索。默认元音对齐播放光标，勾选网格对齐后改用最近的 BPM 网格线。同源连续音素直接截取，跨源组合会保留辅音旁一小段原元音，与替换元音交叉淡化。

快捷键可在应用的键位设置中调整。搜索界面会在存在音源库时记住目录；更换库时使用“打开音源库…”。标记写回每句 WAV 旁的 sidecar，采用版本冲突检查；校准撤销历史独立于工程时间线。
