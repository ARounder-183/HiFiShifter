# hifs 脚本指南：flow、step 与安全变量

本指南写给写脚本的人：怎样用 `hifs flow` 把“参数 + 有序 step”的流程跑在一个或多个音频文件上，怎样把流程保存为 `.hifs` 文本 flow 文件，以及怎样用 `vars` 让 step 参数随输入时长变化。字段真值仍以 `hifs describe`、`hifs describe --operation <KIND>` 与 `hifs tool schema <NAME>` 为准；本指南只讲入口选择与编排。装了 `hifs` 的机器可以直接运行 `hifs guide scripting` 阅读同一份正文。

默认输出是给人读的文本（`flow run` 一行一个 job，最后一行 `summary:`）。要解析结果就给命令加全局 `--json`：stdout 变成 `hifs-headless/1` 信封，失败走 stderr 并保持退出码。完整契约见 [headless-cli.md](headless-cli.md) 的「输出与退出码」。

## 1. 一分钟：不写 JSON 也能处理

先看有哪些内置 flow：

```text execute
hifs flow list
```

查看一个 flow 的参数和完整定义：

```text execute
hifs flow show flatten-to-note --set target_midi=62
```

直接对一个音频文件跑内置 flow。`--set` 覆盖 flow 声明的参数，不传时用默认值：

```text model-required
hifs flow run flatten-to-note --input <WORK>/in/voice.wav --output <WORK>/flatten-out/voice-c4.wav --set target_midi=62 --check
hifs flow run flatten-to-note --input <WORK>/in/voice.wav --output <WORK>/flatten-out/voice-c4.wav --set target_midi=62
```

`--check` 只读预演，不创建工程、临时文件或输出；`result.preflight.verdict` / `result.preflight.action` 与 `hifs batch --check` 同义。默认输出是人读文本：`flow run` 一行一个 job（`ok  in.wav -> out.wav`）加一行 `summary:`，`--check` 打 `preflight:` 与逐 job verdict。加全局 `--json` 才返回一份 `hifs-headless-report/1` 报告（`summary` / `jobs[]` / `outputs[]`），单文件与多输入同形；每个 job 带 `input` 与 `resolved_vars`。`--report <PATH>` 写的裸报告可直接交给 `hifs verify`。

## 2. 内置 flow

| ID | 作用 |
| --- | --- |
| `flatten-to-note` | 把整段音高拉平到目标 MIDI 音高，默认 C4 |
| `vibrato` | 在现有音高曲线上叠加正弦颤音 |
| `flatten-to-note-vibrato` | 先拉平，再加颤音；完整单文件工作流 |
| `pitch-shift` | 整段移调，保留旋律形状 |
| `parallel-harmony` | 主轨 + 一条固定音程的平行和声，混成一个输出 |

flow = 参数声明 + 有序 step + 输出设置，不包含输入文件路径：输入由调用方通过 `--input` / `--input-dir` 给出，因此同一份 flow 可以跑一个文件、多个文件或一个目录。内置 flow 与用户 flow 走同一个解析器与编译器；内置定义本身是 `flow-definitions/*.hifs` 文本文件，随 `hifs` 二进制内嵌。

`hifs flow show <FLOW>` 返回 `flow`（摘要，含参数）、`params`（生效值）、`definition`（`hifs-flow/1`）与 `step_catalog`（全部 step 的说明）；`--definition` 只输出生效的 flow 定义，`--compiled` 输出它编译成的 `hifs-headless-batch/1` 清单。`hifs flow list` 不加载模型、不触碰音频。

常用参数：`target_midi`（0..127）、`rate_hz`（0.1..30）、`depth`（0..12 半音）、`fade_sec`（0..10 秒）、`semitones`（-24..24）、`harmony_volume`（0..1）。所有内置 flow 默认 `output.peak_guard_dbfs: -1.0`；输出格式由 `--format` 或输出路径扩展名推断。

## 3. `.hifs` flow 文件与 `--step`

flow 文件是纯文本，一行一条指令，`#` 到行尾是注释，空行忽略：

```text illustrative
# flatten-vibrato.hifs
param target_midi number = 60 [0..127]
param depth number = 0.25 [0..12]
param fade_sec number = 0.045 [0..10]

var vib_fade = min($fade_sec, input.duration_sec * 0.20)
var vib_start = min($vib_fade, input.duration_sec * 0.20)
var vib_end = max($vib_start, input.duration_sec * 0.80)

step flatten-to-note target_midi=$target_midi
step vibrato rate_hz=5.5 depth=$depth attack_sec=$vib_fade release_sec=$vib_fade start_sec=$vib_start end_sec=$vib_end

output peak_guard_dbfs=-1
```

- 五种指令：`param NAME TYPE = DEFAULT [MIN..MAX]`（TYPE 为 `number` / `boolean` / `string`）、`var NAME = EXPR`、`step NAME KEY=VALUE ...`、`raw {"kind":"..."}` 与 `output KEY=VALUE ...`。
- `$name` 只引用当前 flow 的 `param` 或 `var`，编译成现有 `vars` 表达式引擎的 `{{vars.<name>}}` 占位符。
- `step` 与 `--step` 的字符串完全同构；`raw` 是一行的 `hfs_edit` operation 对象，作为逃生口。
- 语法错误带 `details.file` / `line` / `column` / `field`；未知 step 或参数时 `details.available` 列出可用项。
- 内置 flow 与文件 flow 的 `--set` 用法完全相同，不存在“只限模板”的开关。

step 词汇（由同一张 `StepDef` 表校验并生成 `step_catalog`）：

| step | 编译到 | 主要参数 |
| --- | --- | --- |
| `flatten-to-note` | `transform_curve` / `flatten_to_note`（`param: pitch`） | `target_midi` |
| `vibrato` | `transform_curve` / `vibrato` | `rate_hz`, `depth`, `attack_sec`, `release_sec`, `phase_deg` |
| `pitch-shift` | `transform_curve` / `shift` | `semitones` |
| `shift-to-note` | `transform_curve` / `shift_to_note` | `target_midi` |
| `smooth` | `transform_curve` / `smooth` | `window_frames` |
| `time-stretch` | `patch_clip` + `set_project_length`（`playback_rate = 1 / factor`、`length_sec = 当前长度 * factor`） | `factor`, `clip_id` |
| `trim` | `patch_clip`（`source_start_sec` + `length_sec`）+ `set_project_length` | `source_start_sec`, `source_end_sec`, `clip_id` |
| `fade` | `patch_clip`（`fade_in_sec` / `fade_out_sec` / `fade_*_shape` / `fade_*_dir`） | `in_sec`, `out_sec`, `in_shape`, `out_shape`, `in_dir`, `out_dir`, `clip_id` |
| `gain` | `patch_clip`（`item_gain`，clip gain） | `db` 或 `gain`, `clip_id` |
| `reverse` | `patch_clip.reversed` | `on`, `clip_id` |
| `loop` | `patch_clip.loop_enabled` | `on`, `clip_id` |
| `mute` | `patch_track.muted` | `on`, `track_id` |
| `solo` | `patch_track.solo` | `on`, `track_id` |
| `track-volume` | `patch_track.volume` | `db` 或 `gain`, `track_id` |
| `remove-silence` | `remove_clip_silence`（共享 detector） | `clip_id`, `method`, `threshold_db`, `min_silence_ms`, `action` 等 |
| `normalize` | `import_clip.normalize`（必须是第一条 step） | `mode`, `target_dbfs`, `max_gain`, `allow_attenuation` |
| `tempo` | `set_tempo`（按 step 顺序累积点） | `bpm`, `at_sec`, `numerator`, `denominator`, `bar_offset_sec`, `pickup_beats` |
| `new-track` | `create_track` | `id`, `name`, `volume`, `muted`, `solo`, `compose_enabled`, `color` |
| `import-audio` | `import_clip` | `path`, `track_id`, `clip_id`, `start_sec`, `source_start_sec`, `length_sec`, `playback_rate` |
| `raw` | 任意 `hfs_edit` operation 对象 | 无 |

音高曲线 step（`flatten-to-note` / `vibrato` / `pitch-shift` / `shift-to-note` / `smooth`）的公共参数：`start_sec`（默认 0）、`end_sec`（默认**当前工程长度**——最后一个 `set_project_length` 的请求值；没有改过长度时就是 `{{input.duration_sec}}`）、`track_id`（默认 `main`）、`include_unvoiced`（默认 true）。其余非曲线 step 不接受这些公共参数，各自参数见 `step_catalog`。需要完整字段时看 `hifs flow show <FLOW>` 的 `step_catalog`，不要背表。

step 词汇覆盖音高曲线（`transform_curve`，`param: pitch`）、时长/裁剪/淡化/增益、倒放、循环、轨道开关与音量、去静音、导入时归一化、tempo map 与多轨导入。`raw` 仍是任意 `hfs_edit` operation 的逃生口（例如 MIDI 编辑、`set_param_blocks`、其他参数的 `transform_curve` 以及需要自己组合的复杂编辑）；字段真值用 `hifs describe --operation <KIND>`。`raw` 是 JSON，`$name` 必须写在 JSON 字符串里：

```text illustrative
raw {"kind":"patch_track","track_id":"main","patch":{"name":"Lead"}}
```

`output start_sec` / `end_sec` 只裁导出窗口，不是裁剪；`output quality` 是对象字面量（`quality={"channel_mode":"mono","bit_depth":"i16"}`），没有顶层 `channels` 字段。

不落盘的内联 step：

```text model-required
hifs flow run --input <WORK>/in/voice.wav --output <WORK>/flatten-out/voice-c4.wav --step "flatten-to-note target_midi=62" --step "vibrato rate_hz=5.5 depth=0.3" --check
```

`<FLOW>` 与 `--step` 二选一；`--step` 可重复，按命令行顺序执行。把同一组 step 保存下来就是 flow 文件：

```text execute
hifs flow new my-flow.hifs --from vibrato --set depth=0.3
```

`hifs flow new` 默认从 `flatten-to-note` 渲染；`--from <FLOW>` 选择来源（内置 ID 或已有 `.hifs` 文件），`--set` 把生效值写进生成的定义。省略 `[PATH]` 时写当前目录的 `<FLOW>.hifs`。已存在文件默认拒绝（`MCP_OVERWRITE_DENIED` / `details.reason:"target_exists"`），需全局 `--overwrite`。三条 `flow list/show/new` 命令都不加载模型、不触碰音频、不创建临时工程。

## 4. 变速与输出时长

`time-stretch` 把 flow 自动导入的 `main_clip` 拉长（或缩短）并把工程长度设成同一值：`playback_rate = 1 / factor`、`length_sec = 当前长度 * factor`。它必须在音高曲线 step 之前，否则曲线窗口会超出已有的音高数据。

```text illustrative
var out_sec = input.duration_sec * 2

step time-stretch factor=2
step flatten-to-note target_midi=60 end_sec=$out_sec
step vibrato rate_hz=5.5 depth=0.25 start_sec=0 end_sec=$out_sec
output end_sec=$out_sec peak_guard_dbfs=-1
```

- `output start_sec` / `end_sec` 是**导出窗口**（不改 timeline 内容），接受字面量数字或一个完整的 flow 变量引用（`$name`，也接受 `{{vars.name}}`）。`2 * $name` 这类表达式或半串引用会被 `flow_output_value_invalid` 拒绝；未知变量是 `flow_output_var_unknown`。
- 不写 `output.end_sec` 时，导出窗口取最后一个 `set_project_length` 的请求值；没有就回退 `input.duration_sec`。所以 `step time-stretch factor=2` 之后可以不写 `output`。
- `--check` 的 `jobs[].export_coverage` 给出 `start_sec` / `end_sec` / `content_end_sec` / `covers_content` / `end_sec_source`。默认窗口盖不住内容时 job 是 `blocked`，`details.reason: "flow_export_truncated"`；显式写小的 `output.end_sec` 只记 `warnings: ["flow_export_truncated_explicit"]`。
- 先改时长、再变换曲线。若曲线窗口超出已有音高数据，`--check` 报 `curve_value_out_of_range`，`details` 带 `range_sec` / `project_length_sec`，并给出“先 time-stretch（或 set_project_length）再变换”的 remedy。
- 没有 `time-stretch` 时也可以写 `raw`：`patch_clip` 的 `playback_rate` / `length_sec` 加 `set_project_length`，两个 `length_sec` / `seconds` 都写 `"{{vars.out_sec}}"`。

## 5. 裁剪、淡入淡出、增益与常见音频 step

`trim` 按**媒体文件秒**裁剪 `main_clip`，并把工程长度与导出窗口一起设成裁剪后的时长：

```text illustrative
# 保留源文件 0.5–1.5 秒
step trim source_start_sec=0.5 source_end_sec=1.5

# 参数可以来自变量（源文件秒）
var cut_from = input.duration_sec * 0.25
var cut_to = input.duration_sec * 0.75
step trim source_start_sec=$cut_from source_end_sec=$cut_to
```

- `source_start_sec`（默认 0）与 `source_end_sec`（默认 `input.duration_sec`）都是**源文件秒**；`length_sec = (source_end_sec − source_start_sec) / playback_rate`，且 `source_end_sec` 必须大于 `source_start_sec`。
- 未写 `output.end_sec` 时，导出窗口跟着 `trim` 设的 `set_project_length` 走。
- 可与 `time-stretch` 任意顺序组合：`time-stretch` 把当前长度乘 `factor` 并把 `playback_rate` 除以 `factor`；`trim` 按当前 `playback_rate` 换算长度。例：`step time-stretch factor=2` 之后 `step trim source_start_sec=0 source_end_sec=1` 得到 `1 / 0.5 = 2` 秒。

`fade` 设 `main_clip` 的淡入淡出（`patch_clip` 的 fade 字段）：

```text illustrative
step fade in_sec=0.05 out_sec=0.05
step fade in_sec=0.1 out_sec=0.2 in_shape=3 out_shape=3
```

- `in_sec` / `out_sec` 默认 0；`in_shape` / `out_shape`（0 = 线性，1..6 预设，小数可透传）；`in_dir` / `out_dir`（-1..1）。不写 shape / dir 时不改该字段。

`gain` 设 `main_clip` 的 clip gain（`patch_clip.item_gain`）：

```text illustrative
step gain db=-3
step gain gain=0.7079
```

- `db` 是分贝（负值衰减）；`gain` 是线性倍数（1 = 不变，0 = 静音）。两个参数二选一。
- `db` 用 `pow(10, db / 20)` 换算，可来自 `$var`；`gain` 原样写入 `item_gain`。

### 反向、循环、轨道开关与音量

```text illustrative
# 倒放；on=false 恢复正向。loop 打开源循环（配合 time-stretch 延长）。
step reverse
step loop
step time-stretch factor=2

# 轨道静音 / 独奏：on 默认 true，on=false 关闭。
step mute
step solo
step mute on=false
step solo on=false

# 轨道音量：db 或线性 gain 二选一（0..16）。
step track-volume db=-3
step track-volume gain=0.5 track_id=main
```

- `reverse` / `loop` 写 `patch_clip.reversed` / `patch_clip.loop_enabled`，默认 `clip_id=main_clip`。
- `mute` / `solo` 写 `patch_track.muted` / `patch_track.solo`，默认 `track_id=main`；`on` 默认 true。
- `track-volume` 写 `patch_track.volume`（线性 0..16）；`db` 与 `gain` 二选一，`db` 同样用 `pow(10, db / 20)` 换算。

### 去静音

```text illustrative
step remove-silence threshold_db=-40 min_silence_ms=200 action=close
```

- 默认用 headless 的 `rms` detector：`method=rms`、`threshold_db=-50`、`min_silence_ms=120`、`padding_ms=10`、`cut_fade_ms=5`、`action=close`、`delete_silent_clips=true`、`sync_all_takes=false`；全部可覆盖。
- `method` 可为 `rms` / `peak` / `note_blocks`；`action` 可为 `close`（把发声段收拢）/ `keep` / `split`。`note_blocks` 需要已生成音符块，否则共享执行层会报 blocked。
- 去静音会切分/移动 clip，但**不会改工程长度**；默认导出窗口仍是之前 `set_project_length` 的值。若需要按新内容末端导出，请显式写 `output end_sec=<秒>`（或后续用 `set_project_length`）。后面的 `time-stretch` / `trim` 只作用于 `main_clip`，不会处理去静音产生的其它碎片。

### 导入时归一化

```text illustrative
# 必须是第一条 step：给自动导入的 main_clip 加 import_clip.normalize
step normalize mode=peak target_dbfs=-6
step normalize mode=rms target_dbfs=-18 max_gain=8 allow_attenuation=false
```

- 这是 flow 层的 import modifier，编译进自动 `import_clip.normalize`（不是额外的 hfs_edit operation）。测量窗口就是导入的源窗口，目前共享实现只读 WAV；`target_dbfs` 默认 peak -1 / rms -18 dBFS，`max_gain` 默认 16，`allow_attenuation` 默认 true。
- `normalize` 必须排在第一步，否则报 `flow_step_argument`（`details.must_be_first: true`）。

### 节拍网格：tempo

```text illustrative
step tempo bpm=120
step tempo bpm=140 at_sec=4 numerator=3 denominator=4
```

- 每条 `tempo` 写一个 `set_tempo` 点；编译器把前面已写的点一起重放，所以连续写就是一张递增的 tempo map。第一个点必须 `at_sec=0`（默认 0）；`denominator` 只能是 1/2/4/8/16/32。可选 `bar_offset_sec` / `pickup_beats`。
- 只影响节拍网格/映射，不改音频采样。

### 多轨：new-track 与 import-audio

```text illustrative
step new-track id=harmony name=Harmony volume=0.35 compose_enabled=true
step import-audio path="<WORK>/in/harmony.wav" track_id=harmony clip_id=harmony_clip
step pitch-shift semitones=4 track_id=harmony
```

- `new-track` 写 `create_track`（`id` 是 client id，不能是保留的 `main`）；`volume`（0..16，默认 1）、`muted` / `solo` / `compose_enabled`（默认 false）、可选 `name` / `color`。要在这条轨上做音高曲线 step，请设 `compose_enabled=true`。
- `import-audio` 写 `import_clip`：`path` 必填（可用 `$var` 提供字符串），`clip_id` 必填（后续 step 引用它），`track_id` 默认 `main`，可选 `start_sec`（默认 0）、`source_start_sec`、`length_sec`、`playback_rate`。

## 6. `vars`：只写必要的变量

flow 的 `var` 指令沿用现有 vars 表达式求值器（`input.duration_sec` 等），不增加新运算符：

| 情况 | 写法 | 例子 |
| --- | --- | --- |
| 固定值 | `param` 的默认值 | `param fade_sec number = 0.045 [0..10]` |
| 命令行覆盖 | `--set NAME=VALUE` | `--set target_midi=62` |
| 随输入变化 | `var NAME = EXPR` | `var vib_fade = min($fade_sec, input.duration_sec * 0.20)` |

```json illustrative
{
  "vars": [
    { "name": "fade", "value": 0.045 },
    { "name": "vib_fade", "expr": "min(vars.fade, input.duration_sec * 0.20)" },
    { "name": "vib_start", "expr": "min(vars.vib_fade, input.duration_sec * 0.20)" },
    { "name": "vib_end", "expr": "max(vars.vib_start, input.duration_sec * 0.80)" }
  ]
}
```

- flow 的 `var` 行是有序的；每个 `var NAME = EXPR` 编译成 batch `vars` 数组里的一条 `{ "name": NAME, "expr": EXPR }`。`param` 的生效值则是同一数组里的字面量。
- 在 `input_audio` 的头信息读出之后、第一步骤开始之前求值一次；同一 job 内所有步骤共享结果。
- 后续表达式用 `vars.<name>` 引用前面已定义的变量；不允许前向引用。
- 步骤参数用 `$name` 引用（文件）或 `--step NAME KEY=$name`（内联）；编译后是 `{{vars.<name>}}`。整串占位符保留 JSON 类型，嵌入字符串时转成文本。
- 名字只允许 `[A-Za-z_][A-Za-z0-9_]*`，同一 flow 内必须唯一。
- `hifs flow run --check` 的每个 job 给出 `resolved_vars`（与 `hifs batch` 的 `jobs[].resolved_vars` 同形）。

## 7. 常用公式

| 目的 | 可直接复制的表达式 | 说明 |
| --- | --- | --- |
| 按输入时长缩放 | `input.duration_sec * 0.12` | 把秒数按比例换算成参数 |
| 限制上下界 | `clamp(input.duration_sec * 0.12, 0.08, 0.45)` | 短素材和长素材都落在合理范围 |
| 取 20%–80% 区间 | `min(vars.fade, input.duration_sec * 0.20)` / `max(vars.start, input.duration_sec * 0.80)` | 颤音避开开头和结尾 |
| 按淡入淡出生成 start/end | `start = min(vars.fade_sec, input.duration_sec * 0.20)`；`end = max(vars.start, input.duration_sec * 0.80)` | 先定义 `fade_sec`，再定义 `start` 和 `end` |
| 保护短素材 | `min(vars.fade_sec, input.duration_sec * 0.20)` | 素材短于淡入淡出时自动缩短 |

## 8. 多输入、目录与输出命名

`hifs flow run` 同时接受单文件、重复 `--input` 与 `--input-dir`；N 个输入在同一个进程里成为 N 个 job，共享模型会话与渲染缓存。顺序始终按输入顺序 / 目录相对路径排序。

```text synopsis
hifs flow run [FLOW] --input FILE... [--input-dir DIR [--recursive]] (--output FILE | --output-dir DIR [--name PATTERN]) [--jobs N] [--fail-fast] [--skip-blocked] [--report PATH] [--check [--summary] [--max-errors N]] [--quiet]
```

- 1 个输入 + `--output FILE`：单文件输出。多个输入或 `--input-dir` 用 `--output-dir DIR`；`--output` 与 `--output-dir` 二选一。
- `--input-dir DIR [--recursive]`：扫描目录下支持的音频文件；默认第一层，递归保留相对目录结构。job id 是输入相对 `--input-dir` 的 POSIX 路径（含扩展名）。
- 输出默认 `<stem>.<ext>`；`--name` 模式支持 `{stem}` / `{ext}` / `{index}` / `{relpath}` 与 flow 参数名。碰撞按 Windows 大小写不敏感检查；拒绝 `..` 与目录穿越；已有输出默认拒绝，需全局 `--overwrite`。
- `--format` 默认 `wav`，与 `--name` 的 `{ext}` 一致。
- `--jobs` / `--fail-fast` / `--skip-blocked` / `--report` / `--check` / `--summary` / `--max-errors` 与 `hifs batch` 同义。
- `--quiet`：成功时 stdout 为空（退出码即结果）；失败仍把错误写到 stderr（`--json` 时是 `hifs-headless/1` 失败信封）。
- `--check` 不写输出、不创建目录、不改变任何状态。

```text model-required
hifs flow run my-flow.hifs --input-dir <WORK>/in --output-dir <WORK>/flatten-out --recursive --jobs 4 --name "{stem}_c4.{ext}" --check
```

## 9. 包装脚本

需要自定义时才写 `.hifs` 或 `--step`；常见处理直接用内置 flow。

Windows `.bat`（`%~dp0` 是脚本目录）：

```bat illustrative
@echo off
setlocal
if "%~1"=="" exit /b 2
if "%~2"=="" (set "OUT=%~dpn1_C4.wav") else (set "OUT=%~2")
hifs flow run flatten-to-note --input "%~1" --output "%OUT%" --set target_midi=62
exit /b %errorlevel%
```

PowerShell：

```powershell illustrative
param([Parameter(Mandatory = $true)][string]$InputFile, [string]$OutputFile)
if (-not $OutputFile) { $OutputFile = [IO.Path]::ChangeExtension($InputFile, '.c4.wav') }
hifs flow run flatten-to-note --input $InputFile --output $OutputFile --set target_midi=62
```

bash：

```bash illustrative
#!/usr/bin/env bash
set -euo pipefail
input="${1:?usage: flatten-to-note.sh INPUT [OUTPUT]}"
output="${2:-${input%.*}_C4.wav}"
hifs flow run flatten-to-note --input "$input" --output "$output" --set target_midi=62
```

## 10. 常见故障

| 现象 | 处理 |
| --- | --- |
| flow 不存在 | `INVALID_ARGUMENT` / `details.reason: "flow_unknown"`；`details.available` 列出内置 flow，或先跑 `hifs flow list` |
| 参数不存在 | `details.reason: "flow_param_unknown"`；`details.available` 列出该 flow 的参数名，或跑 `hifs flow show <FLOW>` |
| 参数越界或类型不对 | 看 `flow_param_range` / `flow_param_type` 的 `min` / `max` / `expected` / `actual` |
| `.hifs` 语法错 | `details.reason: "flow_syntax"`，带 `file` / `line` / `column` / `field`；从那一行改起 |
| 未知 step | `details.reason: "flow_unknown_step"`；`details.available` 列出可用 step 与 `raw` |
| step 参数错 | `details.reason: "flow_step_argument"`；`details.available` 列出该 step 的参数名 |
| 输出命名 token 未知 | `details.reason: "flow_name_token_unknown"`；看 `details.available` |
| 输出碰撞 / 越界 | `flow_output_collision` / `flow_output_escape`；改 `--name` 或 `--output-dir` |
| `output` 时间字段引用错 | `flow_output_var_unknown`（未知变量，看 `details.available`）或 `flow_output_value_invalid`（不是完整引用）；改成 `$name` 或字面量 |
| `--check` 报 `flow_export_truncated` | 默认导出窗口盖不住内容：加 `set_project_length`，或写 `output end_sec=$<长度>` |
| `--check` 报 `curve_value_out_of_range` | 曲线窗口超出已有音高数据：把 `time-stretch` / `set_project_length` 移到曲线 step 之前，或缩小 `end_sec` |
| `trim` 报 `flow_step_argument` | `source_end_sec` 必须大于 `source_start_sec`；看 `details.source_start_sec` / `details.source_end_sec` |
| `gain` 报 `flow_step_argument` | `db` 与 `gain` 二选一：给 `db=-3`（分贝）或 `gain=0.7079`（线性倍数） |
| `normalize` 报 `flow_step_argument` 且 `details.must_be_first` | `normalize` 只能放第一条 step；它修改自动 `import_clip`，移到最前 |
| `tempo` 的 `at_sec` 报错 | 第一个 `tempo` 点必须 `at_sec=0`；后续点写递增的 `at_sec` |
| `remove-silence` 的参数被拒 | 看 `details.allowed`：`method` 是 `rms` / `peak` / `note_blocks`，`action` 是 `close` / `keep` / `split` |
| `raw` 报 `flow_syntax` 且消息带 `quote $name` | `raw` 是 JSON：变量引用要放进字符串，写 `"length_sec":"$out_sec"` |
| `--check` 的 `incomplete` | 读 `result.preflight.action` 与 `unverified_steps`；这不是失败，按清单执行后核对 |
| 输出削波 | 读 `jobs[].outputs[].clipped` 与 `.peak`；可设 `output.peak_guard_dbfs`（-60.0..=0.0），回执在 `jobs[].outputs[].peak_guard` |
| 表达式失败 | 看 `details.reason` 的 `batch_var_*` 与 `details.field` 的 JSON Pointer；`details.remedies` 给可执行修复 |
| PATH 没刷新 | 重开终端；脚本可用 `where hifs`（Windows）或 `command -v hifs`（bash）先检查 |

## 11. 语法与错误参考

`hifs-headless-batch/1` 的每个 job 可以带可选 `vars` 数组；flow 的 `var` 与 `param` 编译成同一形状：

```text illustrative
expr := literal | var | '(' expr ')' | ('-' | '!') expr
      | expr ('+' | '-' | '*' | '/' | '%') expr
      | expr ('==' | '!=' | '<' | '<=' | '>' | '>=') expr
      | expr ('&&' | '||') expr
      | fn '(' expr (',' expr)* ')'
var  := input.<field> | job.id | job.index | workspace | vars.<name>
fn   := min | max | clamp | abs | floor | ceil | round | pow | if
```

- `input.*` 可取 `path`、`duration_sec`、`sample_rate`、`channels`、`stem`；`job.*` 可取 `id`、`index`。
- `min` / `max` 至少 1 个数字；`clamp(x, lo, hi)` 要求 `lo <= hi`；`if(cond, a, b)` 的 `cond` 必须是布尔；`pow(x, y)` 是 x 的 y 次方。
- 所有算术用 f64，结果必须是有限值；除零、`NaN`、无穷、类型不匹配都是求值错误，不做隐式字符串转数字。
- `round(x)` 采用 Rust `f64::round` 语义（半值远离零），不接受第二参数。
- 不支持数组、对象、索引、成员访问、变量赋值、循环、函数定义或任何宿主访问。
- 上限：每个 job 最多 256 个变量、单表达式最多 4 KiB、AST 深度最多 32。

| `code` / `details.reason` | 触发 |
| --- | --- |
| `INVALID_ARGUMENT` / `batch_var_syntax` | 表达式语法错误；`details.offset` 给字节偏移 |
| `INVALID_ARGUMENT` / `batch_var_unknown` | 未知变量或函数 |
| `INVALID_ARGUMENT` / `batch_var_type` | 运算数类型不匹配 |
| `INVALID_ARGUMENT` / `batch_var_eval` | 除零、`NaN`、无穷、`clamp` 区间非法 |
| `INVALID_ARGUMENT` / `batch_var_duplicate` | 变量重名或非法名字 |
| `INVALID_ARGUMENT` / `batch_var_limit` | 超过变量数、表达式长度或 AST 深度上限 |
| `INVALID_ARGUMENT` / `flow_syntax` | `.hifs` 语法错；`details` 带 `file` / `line` / `column` / `field` |
| `INVALID_ARGUMENT` / `flow_unknown_step` | 未知 step；`details.available` 列出可用 step |
| `INVALID_ARGUMENT` / `flow_step_argument` | step 参数名/类型/范围错；`details.available` 列出该 step 的参数 |
| `INVALID_ARGUMENT` / `flow_param_unknown` | `--set` 的名字不是 flow 的 param；`details.available` 列出参数名 |
| `INVALID_ARGUMENT` / `flow_param_type` / `flow_param_range` / `flow_param_duplicate` / `flow_param_malformed` | `--set` 的值与声明不符 |
| `INVALID_ARGUMENT` / `flow_output_collision` / `flow_output_escape` / `flow_name_token_unknown` | 输出命名冲突、越界或未知 token |
| `INVALID_ARGUMENT` / `flow_output_var_unknown` / `flow_output_value_invalid` | `output` 的 `start_sec` / `end_sec` 引用未知变量，或不是完整引用（`$name`） |
| `INVALID_ARGUMENT` / `flow_export_truncated` | `--check`：默认导出窗口盖不住内容（`details.content_end_sec` / `end_sec_source`） |
| `INVALID_ARGUMENT` / `curve_value_out_of_range` | `--check`：曲线窗口超出已有音高数据；`details.range_sec` / `project_length_sec` |
| `INVALID_ARGUMENT` / `flow_input_empty` / `flow_input_missing` / `flow_input_dir_missing` | 输入为空、缺少 `--input` 或目录不存在 |
| `INVALID_ARGUMENT` / `flow_unknown` / `flow_unreadable` | flow ID/路径不存在或文件不可读 |

`details` 统一包含 `job_index`、`field`（JSON Pointer）、`expression`、`variable`（如有）、`offset`（语法错误时）与 `remedies`。运行时缺少步骤占位符仍用现有的 `BATCH_VARIABLE_UNRESOLVED`。

## 相关入口

- 完整 CLI 手册：`hifs guide cli`（`docs/headless-cli.md`）。
- 通用 Agent 协议：`hifs guide agent`。
- 单条命令的 schema 与示例：`hifs describe --operation <KIND>`、`hifs tool schema hfs_export_audio`。
