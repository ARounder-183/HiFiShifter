# HiFiShifter 无头命令行（Headless CLI / `hfs`）

无头命令行把 HiFiShifter 的离线内核、MCP 工具契约与编辑规划器原样搬进一个无窗口进程：`hfs` 命令行、`hfs batch` 批处理、`hfs mcp` MCP 服务共享同一套 `hifishifter-editor-service` 执行层与 `hifishifter-mcp-contract` 词表。本文件是人的权威手册，也可以用 `hfs guide cli` 在装有 `hfs` 的机器上阅读同一份正文。

## 5 分钟：第一条脚本

前提：`hfs` 已在 PATH 中（见「安装与 PATH」），有一段人声 `D:/in/voice.wav`，模型库已安装。

PowerShell：

```powershell
$work = "D:/work/voice"
New-Item -ItemType Directory -Force $work | Out-Null

# 1) 新建工程
hfs project new "$work/voice.hshp" --name voice --bpm 120 --project-sec 30

# 2) 写一个 operations 数组：建轨、导入、拉平到 C4（MIDI 60）
@'
[
  { "kind": "create_track", "client_id": "voice", "name": "Voice" },
  { "kind": "import_clip", "client_id": "clip", "track_id": "voice", "path": "D:/in/voice.wav", "start_sec": 0 },
  { "kind": "transform_curve", "track_id": "voice", "param": "pitch", "start_sec": 0, "end_sec": 10,
    "transform": { "mode": "flatten_to_note", "target_midi": 60 } }
]
'@ | Set-Content -Encoding utf8 "$work/ops.json"

# 3) 应用并保存（省略 --expected-revision = 以打开的文件为准）
hfs edit "$work/voice.hshp" --operations "$work/ops.json" --save

# 4) 渲染并写输出清单
hfs render "$work/voice.hshp" --tracks all --output "$work/voice.wav" --manifest "$work/voice.outputs.json"

# 5) 校验导出结果
hfs verify "$work/voice.outputs.json"
```

bash：

```bash
WORK="$HOME/work/voice"
mkdir -p "$WORK"
hfs project new "$WORK/voice.hshp" --name voice --bpm 120 --project-sec 30
cat > "$WORK/ops.json" <<'JSON'
[
  { "kind": "create_track", "client_id": "voice", "name": "Voice" },
  { "kind": "import_clip", "client_id": "clip", "track_id": "voice", "path": "/in/voice.wav", "start_sec": 0 }
]
JSON
hfs edit "$WORK/voice.hshp" --operations "$WORK/ops.json" --save
hfs render "$WORK/voice.hshp" --tracks all --output "$WORK/voice.wav" --manifest "$WORK/voice.outputs.json"
hfs verify "$WORK/voice.outputs.json"
```

每一步的 stdout 都是一个 JSON 信封（`schema: "hfs-headless/1"`）：成功看外层 `ok`，失败看 `code` 与 `message`。把 `... | ConvertFrom-Json`（PowerShell）或 `| jq`（bash）接在后面即可。

## 五个概念

| 概念 | 一句话 | 例子 |
| --- | --- | --- |
| 工程文件 | `.hshp` 工程 | `hfs query song.hshp --kind timeline` |
| revision | 内容派生指纹 `hfs1:<16 位十六进制>`，跨进程稳定 | `project.revision`（来自 `hfs query`） |
| 操作（operation） | `hfs_edit.operations[]` 的一项 | `{"kind":"transform_curve",...}` |
| 查询类型（query kind） | `hfs_query.kind` 的 18 个取值 | `--kind clips` |
| 工作区（workspace） | 相对路径基准与默认可写根 | `--workspace D:/work` |

- **revision 是内容指纹**：同样的时间线 + 同样的音频设置得到同一个 revision。`hfs query` 的 `project.revision` 与 `result.revision` 是同一个值。
- **省略 `--expected-revision` 的单次 `hfs edit` 是安全的**：CLI 会把「打开时读到的 revision」作为 CAS 基准（结果里 `expected_revision_source: "open"`）。要跨进程「先读后改」时，显式传 `--expected-revision <revision>`。
- **client_id 只在本次请求内有效**：同一请求里可以用 `client_id` 当别名（例如 `create_track` 的 `client_id: "voice"` 之后用 `track_id: "voice"`）；提交后看 `created_ids`（`client_id` → 实际 id）。跨请求要用实际 id。
- **覆盖是一道开关**：CLI 上 `--overwrite` 或请求里的 `overwrite: true` 任一个即可（单门）。`hfs mcp` 仍要启动参数 `--allow-overwrite` 加请求字段两道门。
- **workspace 是相对路径基准**：`--workspace` 同时是默认可写根；`--allow-write` 追加可写根，`--allow-read` 只给读权限。CLI 上显式写出的输出路径（`--output`、`--save-as`、`--manifest`、`--report`、请求里的输出字段）自动获得写权限。

## 命令参考

全局旗标对每个子命令都生效：

界面文案跟随 `--lang`（或 `HIFISHIFTER_LANG`、已保存的 App 语言、系统语言）：`--help`、`hint`、`warnings` 与 `hfs describe` 的摘要会翻译成上述五种语言；`code`、`message` 与 JSON 字段名保持英文（机器契约）。`hfs describe.locale` 报告当前语言。

CLI 文案采用稳定键值：`backend/hifishifter-headless/locales/` 下的五份目录共享同一组 `cli.*` 键；中文源文案放在 `zh-CN.json`，新增 help/提示必须添加键并同步五语，不允许在源码里直接写新的用户可见文案。

| 旗标 | 含义 |
| --- | --- |
| `--workspace <DIR>` | 相对路径基准与默认可写根（默认：当前目录） |
| `--allow-read <DIR>` | 额外只读根（可重复） |
| `--allow-write <DIR>` | 额外可写根（可重复） |
| `--overwrite` | 允许覆盖已存在的输出（CLI 单门） |
| `--models-dir <DIR>` | 模型目录（进程级；也可用 `HIFISHIFTER_MODELS_DIR`） |
| `--isolated` | 忽略用户 UiSettings，使用代码默认值（可复现 CI） |
| `--pretty` | 格式化输出 JSON（默认单行） |
| `--timeout <SEC>` | 单次请求的超时秒数（0 = 不限） |
| `--lang <LOCALE>` | 界面语言：`zh-CN` / `zh-TW` / `en-US` / `ja-JP` / `ko-KR`（默认：`HIFISHIFTER_LANG` → 已保存的 App 语言 → 系统语言 → `en-US`） |
| `--log-level <LEVEL>` | 日志级别：`off` / `low` / `medium` / `high`（同 App 的日志档位；默认 `low`；JSON Lines 写 stderr） |
| `--progress <MODE>` | 进度事件：`off`（默认）或 `stderr`（JSON Lines 写 stderr） |

### describe

```text
hfs describe [--tool NAME | --operation NAME | --query-kind KIND] [--with-schemas] [--check]
```

- `--tool <NAME>`：只显示一个 MCP 工具的输入 Schema。
- `--operation <NAME>`：按名字查看一个 `hfs_edit` 操作：Schema 分支、`required` 与示例。
- `--query-kind <KIND>`：按名字查看一个 `hfs_query` 查询类型：字段与示例。
- `--with-schemas`：在 `tools[]` 中内联完整输入 Schema（约 88 KB）。
- `--check`：只读环境检查，报告 `workspace_exists` / `workspace_writable` / `models` / `settings`（不创建目录）。

`hfs describe` 还返回 `paths`（workspace / models_dir / config_dir）、`settings`（source / digest / applied）、`capabilities`、`command_details`、`error_code_details`（每个错误码的 `exit_class` 与 `retryable`）。

### validate

```text
hfs validate <PROJECT> [--check-media] [--check-hashes] [--strict] [--for-render]
```

只读结构/媒体校验；`findings[]` 稳定排序。有 error 时 `ok:false`、`code:"VALIDATION_FAILED"`、退出码 3。`--check-media` 检查引用媒体存在，`--check-hashes` 检查哈希，`--strict` 把 warning 当失败，`--for-render` 额外检查可渲染性。

### probe

```text
hfs probe <PATH>
```

音频文件返回 `kind:"audio"`（采样率、声道、帧数、时长）；工程文件返回 `kind:"project"`（名字、版本、轨道数、clip 数）。

### query

```text
hfs query <PROJECT> --kind KIND [options]
hfs query <PROJECT> --request query.json
```

| 旗标 | 含义 |
| --- | --- |
| `--request <FILE>` | 完整 QueryRequest JSON；`-` 从 stdin 读 |
| `--kind <KIND>` | 查询类型（18 种） |
| `--track-id <ID>` | 目标轨道 id（curve / static / param_blocks 必填） |
| `--root-track-id <ID>` | 根轨 id（track_id 的别名） |
| `--clip-id <ID>` | 目标 clip id |
| `--param <NAME>` | 参数 id（如 pitch） |
| `--take-id <ID>` | MIDI take id（省略 = 当前 take） |
| `--path <PATH>` | kind=midi_file 的 .mid/.midi 文件路径 |
| `--library-id <ID>` | 音源库 id（kind=phrases） |
| `--phrase-id <ID>` | 乐句 id（可重复；kind=phrases） |
| `--reference-track-id <ID>` | 参考轨 id |
| `--start-frame <N>` | 起始帧（5ms 帧） |
| `--frame-count <N>` | 帧数 |
| `--start-sec <SEC>` | 时间窗起点（工程秒） |
| `--end-sec <SEC>` | 时间窗终点（与 `--start-sec` 成对） |
| `--offset <N>` | 分页偏移 |
| `--limit <N>` | 分页大小 |
| `--include-waveform` | clips：内联 waveform_preview 浮点数组（大） |
| `--fields <FIELDS>` | clips：逗号分隔的字段投影（如 id,start_sec,length_sec） |

`--start-sec` / `--end-sec` 按 kind 自动映射：

- `curve` / `static` / `param_blocks` → 按 5 ms 帧换算成 `start_frame` / `frame_count`；
- `beat_position` / `phrases` → 原样写入 `project_start_sec` / `project_end_sec`；
- 其他 kind 给时间窗会报 `INVALID_ARGUMENT`（`details.accepted_kinds` 列出允许的 kind）。

`--start-frame` / `--frame-count` 与 `--start-sec` / `--end-sec` 互斥；`--request` 与所有快捷字段互斥。

### edit

```text
hfs edit <PROJECT> --operations ops.json [--save | --save-as PATH] [--dry-run] [--expected-revision REV]
hfs edit <PROJECT> --request edit.json
```

| 旗标 | 含义 |
| --- | --- |
| `--request <FILE>` | 完整 EditRequest JSON；`-` 从 stdin 读 |
| `--operations <FILE>` | 只含 operations 数组的 JSON；`-` 从 stdin 读 |
| `--save` | 成功后保存到当前工程文件 |
| `--save-as <PATH>` | 成功后另存到该路径（并成为当前工程） |
| `--dry-run` | 只预检（同样校验 revision）不提交 |
| `--expected-revision <REV>` | 期望的工程 revision（省略 = 以打开的文件为准） |
| `--idempotency-key <KEY>` | 幂等键（Agent 语义；人类脚本可省略） |
| `--label <TEXT>` | 审计标签（Agent 语义；人类脚本可省略） |

`--request` / `--operations` 互斥；`--save` 与 `--save-as` 互斥；`--dry-run` 与 `--save` / `--save-as` 互斥。`--dry-run` 的 revision 校验与正式提交相同：传一个过期 revision 会得到 `REVISION_CONFLICT`（退出 4）。

`--operations` 从 stdin 读：

```bash
cat ops.json | hfs edit song.hshp --operations - --save
```

### render

```text
hfs render <PROJECT> --tracks all --output out.wav [--start-sec S] [--end-sec E] [--manifest PATH]
hfs render <PROJECT> --request export.json
```

| 旗标 | 含义 |
| --- | --- |
| `--request <FILE>` | 完整 ExportAudioRequest JSON；`-` 从 stdin 读 |
| `--output <PATH>` | 输出音频路径（.wav / .mp3 / .flac） |
| `--tracks <LIST>` | `all` 或逗号分隔的根轨 id 列表 |
| `--track-id <ID>` | 根轨 id（可重复；与 `--tracks` 合并去重） |
| `--start-sec <SEC>` | 导出起点（默认 0） |
| `--end-sec <SEC>` | 导出终点（默认 max(最后 clip 末尾, project_sec)） |
| `--sample-rate <HZ>` | 输出采样率 |
| `--format <FORMAT>` | wav / mp3 / flac（省略按扩展名推断） |
| `--bit-depth <DEPTH>` | i16 / i24 / f32 |
| `--manifest <PATH>` | 把输出清单（`hfs-headless-outputs/1`）写到该路径 |

`--tracks all` 展开为「所有有 clip 的根轨」。默认终点是 `max(最后 clip 末尾, project_sec)`；当终点超过最后 clip 的末尾时，`warnings[]` 会有一条 `EMPTY_TAIL`（提示用 `--end-sec` 截掉静音尾巴）。`--manifest` 写的是与批处理报告 `outputs[]` 同构的输出清单，可直接交给 `hfs verify`。

### preview

```text
hfs preview <PROJECT> --request preview.json
```

`--request` 是 `RenderPreviewRequest`（`--` 不是；`-` 从 stdin 读）。

### project new

```text
hfs project new <PATH> [--name NAME] [--bpm BPM] [--project-sec SEC] [--base-scale KEY] [--beats-per-bar N]
```

### batch

```text
hfs batch <MANIFEST> [--jobs N] [--fail-fast] [--report PATH] [--check]
```

- `--jobs <N>`：并行 worker 数，1..=8（默认 1）。
- `--fail-fast`：首个 job 失败后停止；未执行的 job 标 `skipped:true, code:"BATCH_SKIPPED"`。
- `--report <PATH>`：把 `hfs-headless-report/1` 另存到该路径。
- `--check`：只解析、校验、检查占位符与工具参数，不执行任何 step。

`<MANIFEST>` 为 `-` 时从 stdin 读。详见「批处理」一节。

### verify

```text
hfs verify <REPORT|OUTPUTS_MANIFEST> [--deep]
```

接受 `hfs-headless-report/1`（批处理报告）与 `hfs-headless-outputs/1`（`hfs render --manifest` 的输出清单）两种清单。逐项核对 `bytes` / `sha256`；`--deep` 再核对 WAV 头（采样率、声道、`frames`）。有失败时 `code:"VALIDATION_FAILED"`、`result.failures[]`、退出 3。其他 JSON 报 `INVALID_ARGUMENT`。

### tool

```text
hfs tool list
hfs tool schema <NAME>
hfs tool call <NAME> [--project PATH] [--request FILE]
```

`hfs tool` 是 26 个共享 MCP 工具的逃生口。`hfs tool call` 的 `--request` 是工具参数 JSON（`-` 从 stdin 读），`--project` 先打开该工程（只读根）。

### guide

```text
hfs guide [TOPIC]
```

打印内嵌指南（Markdown）。无主题时逐行列出主题；`hfs guide cli` 打印本手册，`hfs guide headless` 打印 Agent 摘要。

### mcp

```text
hfs mcp --stdio [--project PATH] [--allow-edit] [--allow-overwrite]
hfs mcp --http 127.0.0.1:9000
```

- `--stdio`：stdio 传输（推荐）。
- `--http <ADDR>`：只接受回环地址（`127.0.0.1` / `::1` / `localhost`）；非回环报 `INVALID_ARGUMENT`。
- `--project <PATH>`：启动时打开该工程（只读根，不加入写根）。
- `--allow-edit`：允许修改工程（默认只读）。
- `--allow-overwrite`：允许覆盖已有输出。

### version

```text
hfs version        # JSON 信封
hfs --version      # clap 文本
```

## 输出与退出码

除 `hfs guide`（Markdown）、`hfs mcp`（MCP 帧）与 `--help` / `--version`（clap 文本）外，stdout 只有一个 JSON 信封，诊断信息走 stderr。

成功信封：

```json
{
  "schema": "hfs-headless/1",
  "ok": true,
  "command": "query",
  "project": { "path": "D:/work/song.hshp", "revision": "hfs1:0123456789abcdef" },
  "result": { "ok": true, "data": {}, "revision": "hfs1:0123456789abcdef" },
  "warnings": [],
  "elapsed_ms": 12
}
```

失败信封：

```json
{
  "schema": "hfs-headless/1",
  "ok": false,
  "command": "edit",
  "code": "REVISION_CONFLICT",
  "message": "the project changed since the revision you supplied",
  "details": { "current_revision": "hfs1:..." },
  "hint": "运行 hfs query <project> --kind timeline 读取 project.revision 后重试；省略 --expected-revision 时以打开的文件为准。",
  "warnings": [],
  "elapsed_ms": 3
}
```

- 外层 `ok` 是唯一判据；`warnings` 固定是对象数组（`{code, message, path?}`）。
- `details` 永远是对象；`hint` 是可选的一行修复建议。
- 部分命令（`validate`、`verify`、`batch`）在失败信封里还带 `result`（报告本身）。

退出码是粗分类（闭集）：

| 退出码 | 类 | 触发 |
| ---: | --- | --- |
| 0 | success | 外层 `ok:true` |
| 1 | runtime | 未归类的运行时失败（IO、执行器错误、超时取消等） |
| 2 | usage | clap 参数/用法错误、`INVALID_ARGUMENT` |
| 3 | validation | `validate` 发现 error、`verify` 校验失败、`VALIDATION_FAILED` |
| 4 | precondition | `REVISION_CONFLICT`、`IDEMPOTENCY_CONFLICT`、`MCP_OVERWRITE_DENIED`、`OUTPUT_EXISTS`、`PROJECT_DIRTY`、`PROJECT_VERSION_TOO_NEW`、`MCP_READ_ONLY`、`MCP_PATH_NOT_ALLOWED`、`MCP_RESOURCE_LIMIT`、`MODEL_UNAVAILABLE` |
| 5 | not_found | `TRACK_NOT_FOUND`、`CLIP_NOT_FOUND`、`TAKE_NOT_FOUND`、`PHRASE_NOT_FOUND`、`CANDIDATE_NOT_FOUND`、`MEDIA_MISSING` |
| 6 | batch_partial | 批处理有 job 失败（含 fail-fast 跳过） |
| 7 | unsupported | `MCP_HOST_CAPABILITY_UNAVAILABLE` |
| 8 | internal | `INTERNAL_ERROR`、`EDITOR_TASK_FAILED`、`SERIALIZATION_FAILED` |

每个错误码的 `exit_class` 与 `retryable` 可从 `hfs describe.error_code_details` 查到。脚本应看 `ok` / `code`，退出码用于粗分支。

## 日志、进度与中断

- `--log-level <LEVEL>` 把 `log` 记录以 JSON Lines 写到 stderr（`{"level":"info","target":"...","message":"..."}`）；stdout 仍只有一个 JSON 信封。四档与 App 相同：`off` / `low` / `medium` / `high`，默认 `low`。
- `--progress stderr` 在 stderr 写 JSON Lines 进度事件：`{"event":"start","command":"batch"}`、`{"event":"job_start","index":0,"id":"a"}`、`{"event":"job_finish","index":0,"id":"a","ok":true}`、`{"event":"finish","command":"batch","exit_code":0,"elapsed_ms":12}`。
- Ctrl-C 设置与 `--timeout` 相同的协作取消标志：正在执行的请求返回 `MCP_CANCELLED`、`details.reason:"signal"`，退出码 1；`hfs mcp` 收到 Ctrl-C 会优雅停止服务。

## 批处理

清单 schema 为 `hfs-headless-batch/1`（未知字段会被拒绝，并给出 JSON pointer）：

| 字段 | 说明 |
| --- | --- |
| `schema` | 必须为 `hfs-headless-batch/1` |
| `workspace` | 相对路径基准（省略 = 清单所在目录） |
| `defaults.overwrite` | 给所有带 `overwrite` 字段的工具补默认值 |
| `defaults.sample_rate` | 给 `hfs_export_audio` / `hfs_render_preview` 补默认采样率 |
| `jobs[].id` | 唯一、非空的作业 id |
| `jobs[].project` | `{"kind":"scratch","name":"..."}` 或 `{"kind":"open","path":"..."}` |
| `jobs[].input_audio` | 读音频头后提供 `input.*` 变量 |
| `jobs[].steps[].tool` | 共享 `hfs_*` 工具名 |
| `jobs[].steps[].arguments` | 与 MCP 参数对象同构（路径可相对 workspace） |
| `jobs[].steps[].save_as` | 把结果绑定为变量供后续步骤使用 |

变量：

| 变量 | 含义 |
| --- | --- |
| `{{input.path}}` | 输入音频绝对路径 |
| `{{input.duration_sec}}` | 时长（秒） |
| `{{input.sample_rate}}` | 采样率 |
| `{{input.channels}}` | 声道数 |
| `{{input.stem}}` | 文件名（不含扩展名） |
| `{{job.id}}` / `{{job.index}}` | 作业 id / 序号 |
| `{{workspace}}` | 生效的 workspace |
| `{{<save_as>.<field>}}` | 前序步骤的结果字段（如 `{{edit.created_track_ids}}`） |

示例：

```json
{
  "schema": "hfs-headless-batch/1",
  "workspace": "D:/work/flatten-out",
  "defaults": { "overwrite": false, "sample_rate": 44100 },
  "jobs": [
    {
      "id": "clip-01",
      "project": { "kind": "scratch", "name": "clip-01" },
      "input_audio": "D:/in/clip-01.wav",
      "steps": [
        {
          "tool": "hfs_edit",
          "save_as": "edit",
          "arguments": {
            "operations": [
              { "kind": "create_track", "client_id": "voice", "name": "Voice" },
              { "kind": "import_clip", "client_id": "clip", "track_id": "voice", "path": "{{input.path}}", "start_sec": 0 }
            ]
          }
        },
        { "tool": "hfs_export_audio", "arguments": { "track_ids": "{{edit.created_track_ids}}", "start_sec": 0, "end_sec": "{{input.duration_sec}}", "output_path": "clip-01.wav", "format": "wav" } }
      ]
    }
  ]
}
```

```text
hfs batch flatten.json --jobs 2 --report flatten.report.json
hfs batch flatten.json --check
hfs verify flatten.report.json
```

- `hfs batch --check` 只解析与校验：清单 schema、唯一 id、`input_audio` 可读、占位符引用（`input.*` / `job.*` / `workspace` / 前序 `save_as`）、工具名与参数反序列化；不执行任何 step。失败退出 1，`result.errors[]` 列出问题。
- 报告是 `hfs-headless-report/1`：`summary: {jobs, succeeded, failed, skipped}`；每个 job 有 `id`、`ok`、`steps[]`、`outputs[]`（失败时也有，含已产生的输出）、`elapsed_ms`；失败 job 还有 `code` / `message` / `details`。
- 默认一个 job 失败不影响其他 job；`--fail-fast` 立即停止，未执行的 job 是 `skipped:true, code:"BATCH_SKIPPED"`（不计入 `failed`）。
- 批处理中的 `hfs_edit` 若省略 `expected_revision`，runner 用本步开始时的当前 revision 补齐。
- `--jobs` 上限 8；`--jobs 0` 是 `INVALID_ARGUMENT`。报告顺序与 `--jobs` 无关，始终按清单顺序。

## 常见错误与修复

| code | 下一步 |
| --- | --- |
| `REVISION_CONFLICT` | 重新 `hfs query <project> --kind timeline` 拿 `project.revision` 再试；或省略 `--expected-revision`。 |
| `MCP_OVERWRITE_DENIED` / `OUTPUT_EXISTS` | 换输出路径，或加 `--overwrite`。 |
| `MCP_PATH_NOT_ALLOWED` | 把路径放进 `--workspace`，或用 `--allow-write` 增加可写根。 |
| `ANALYSIS_PENDING` | 音高分析未完成，稍后重试（`hfs query --kind timeline` 看状态）。 |
| `MODEL_UNAVAILABLE` | 安装模型库，或用 `--models-dir` / `HIFISHIFTER_MODELS_DIR` 指定。 |
| `INVALID_ARGUMENT` | 看 `message` / `details`；`<command> --help` 看可接受旗标。 |
| `VALIDATION_FAILED` | 看 `result.failures` / `findings`，修完再试。 |
| `MCP_CANCELLED` | 操作被取消（可能 `--timeout` 到期）；增大 `--timeout`。 |

## 安装与 PATH

`hfs` 随安装包分发，是可选组件（默认勾选）：

- Windows x64：安装器把 CLI 作为独立于主程序的顶层组件。默认装到主程序安装目录的 `bin` 文件夹（`<安装目录>\bin\hfs.exe`，同目录有 `hifishifter-hfs.cmd` 别名）；CLI 目录页可以改到其他文件夹。安装器另有可选的“将 hfs 加入 PATH”组件（默认勾选），未勾选时手动把 CLI 所在文件夹加入 PATH。
- Windows arm64：`<安装目录>\bin\hfs.exe`；安装后会提示把 `<安装目录>\bin` 加入 PATH。
- macOS：`/usr/local/bin/hifishifter-hfs` 启动脚本。
- Linux：`hifishifter-hfs` 包提供 `/usr/bin/hifishifter-hfs`（Debian/Ubuntu 的 `hfsutils` 占用了 `hfs` 这个名字）。

脚本里跨平台请用 `hifishifter-hfs`；Windows 上两者等价。模型与 App 共用同一份（共享模型库或 App 自带 `models/`）；`--models-dir` / `HIFISHIFTER_MODELS_DIR` 可显式覆盖。`hfs describe --check` 报告当前解析到的模型目录与来源。

从源码构建：`cargo build -p hifishifter-headless`（默认启用 `onnx`）。

## Shell 补全

`hfs completions <bash|zsh|powershell|fish>` 输出补全脚本（纯文本，不是 JSON 信封）。补全候选由隐藏的 `hfs __complete` 从同一棵 clap 命令树生成，因此与当前旗标始终一致。

PowerShell：

```powershell
hfs completions powershell | Out-File -Encoding utf8 "$HOME\Documents\PowerShell\hfs-completion.ps1"
. "$HOME\Documents\PowerShell\hfs-completion.ps1"
```

bash：

```bash
hfs completions bash > ~/.local/share/bash-completion/completions/hfs
```

zsh：`hfs completions zsh > ~/.zsh/_hfs` 并把 `~/.zsh` 放进 `$fpath`；fish：`hfs completions fish > ~/.config/fish/completions/hfs.fish`。

## 与 App MCP 的关系

- 同一套 `hifishifter-mcp-contract`：工具名、参数 Schema、错误码完全一致；`hfs_get_context.surface == "headless"`。
- `hfs mcp` 的权限来自启动参数：默认只读；`--allow-edit` 开编辑；`--allow-overwrite` 允许覆盖；写根来自 `--workspace` / `--allow-write`，`--allow-read` 只给读权限（`--project` 只把工程目录加入只读根）。
- `hfs_transport` / `hfs_editor_view` 在 headless 返回 `MCP_HOST_CAPABILITY_UNAVAILABLE`（`details.surface == "headless"`）。
- `hfs_get_context.headless.temp_dir` 恒为 `null`：headless 没有会话临时目录。
- `hfs_validate` 与 CLI `hfs validate` 同报告；`hfs_wait_ready` 在 headless 同步完成。

## 版本

- `schema: "hfs-headless/1"` 标识 CLI 信封格式；`hfs describe.protocol_version` 是信封协议号。
- `hfs describe.tool_schema_sha256` 是当前工具 Schema 的哈希，客户端可自检。
- `hfs describe.version`、`hfs --version` 与 MCP `server_info.version` 由 `scripts/release/version.py` 统一维护。
- 结果里的 `settings` 摘要（`hfs describe.settings.digest`）与模型信息（`hfs describe.models`）用于复现：同输入 + 同 settings + 同模型 → 同结果。`hfs render` 与 `hfs batch` 的 `result.provenance` 带 `{settings_digest, models_version, models_source, models_status, isolated}`。
- `--isolated` 忽略用户 UiSettings 用代码默认值（可复现 CI）；默认跟随用户设置。
