# HiFiShifter 无头命令行（Headless CLI / `hifs`）

无头命令行把 HiFiShifter 的离线内核、MCP 工具契约与编辑规划器原样搬进一个无窗口进程：`hifs` 命令行、`hifs batch` 批处理、`hifs mcp` MCP 服务共享同一套 `hifishifter-editor-service` 执行层与 `hifishifter-mcp-contract` 词表。本文件是人的权威手册，也可以用 `hifs guide cli` 在装有 `hifs` 的机器上阅读同一份正文。

Agent 入口：先运行 `hifs guide agent`。它是与当前二进制同版本的通用操作协议（源文件：[Agent 协议](headless-agent-protocol.md)），只规定循环、字段读取与错误处理，不包含任务配方。本手册继续作为完整人类参考。

## 5 分钟：第一条脚本

前提：`hifs` 已在 PATH 中（见「安装与 PATH」），有一段人声 `<WORK>/in/voice.wav`，模型库已安装。

只处理一个音频文件（不需要先建工程）：用 `hifs flow run <FLOW> --input <INPUT> --output <OUTPUT>` 直接跑内置 flow，或用 `--step` 内联自定义步骤、用 `.hifs` 文件保存固定流程。先运行 `hifs flow list`；完整示例与包装脚本见 [脚本指南](headless-scripting.md)（`hifs guide scripting`）。

PowerShell：

```powershell model-required
$work = "<WORK>/voice"
New-Item -ItemType Directory -Force $work | Out-Null

# 1) 新建工程
hifs project new "$work/voice.hshp" --name voice --bpm 120 --project-sec 30

# 2) 写一个 operations 数组：建轨、导入、拉平到 C4（MIDI 60）
@'
[
  { "kind": "create_track", "client_id": "voice", "name": "Voice", "compose_enabled": true },
  { "kind": "import_clip", "client_id": "clip", "track_id": "voice", "path": "<WORK>/in/voice.wav", "start_sec": 0 },
  { "kind": "transform_curve", "track_id": "voice", "param": "pitch", "start_sec": 0, "end_sec": 10,
    "transform": { "mode": "flatten_to_note", "target_midi": 60 } }
]
'@ | Set-Content -Encoding utf8 "$work/ops.json"

# 3) 应用并保存（省略 --expected-revision = 以打开的文件为准）
hifs edit "$work/voice.hshp" --operations "$work/ops.json" --save

# 4) 渲染并写输出清单
hifs render "$work/voice.hshp" --tracks all --output "$work/voice.wav" --manifest "$work/voice.outputs.json"

# 5) 校验导出结果
hifs verify "$work/voice.outputs.json"
```

bash：

```bash model-required
WORK="$HOME/work/voice"
mkdir -p "$WORK"
hifs project new "$WORK/voice.hshp" --name voice --bpm 120 --project-sec 30
cat > "$WORK/ops.json" <<'JSON'
[
  { "kind": "create_track", "client_id": "voice", "name": "Voice", "compose_enabled": true },
  { "kind": "import_clip", "client_id": "clip", "track_id": "voice", "path": "/in/voice.wav", "start_sec": 0 }
]
JSON
hifs edit "$WORK/voice.hshp" --operations "$WORK/ops.json" --save
hifs render "$WORK/voice.hshp" --tracks all --output "$WORK/voice.wav" --manifest "$WORK/voice.outputs.json"
hifs verify "$WORK/voice.outputs.json"
```

默认输出是给人读的文本（stdout 成功摘要、stderr 失败行）。要稳定的机器契约就加全局 `--json`：stdout 是一个 JSON 信封（`schema: "hifs-headless/1"`），成功看外层 `ok`，失败先看 `code`、`details.reason` 与 `details.remedies[]`；`message` 与 `hint` 只作可读说明。预演（`--dry-run` / `batch --check`）的 `result.preflight.verdict` 说明证明得有多完整，`result.preflight.action` 才是执行决定。把 `... | ConvertFrom-Json`（PowerShell）或 `| jq`（bash）接在后面即可。

## 五个概念

| 概念 | 一句话 | 例子 |
| --- | --- | --- |
| 工程文件 | `.hshp` 工程 | `hifs query song.hshp --kind timeline` |
| revision | 内容派生指纹 `hifs1:<16 位十六进制>`，跨进程稳定 | `project.revision`（来自 `hifs query`） |
| 操作（operation） | `hfs_edit.operations[]` 的一项 | `{"kind":"transform_curve",...}` |
| 查询类型（query kind） | `hfs_query.kind` 的 18 个取值 | `--kind clips` |
| 工作区（workspace） | 相对路径基准与默认可写根 | `--workspace D:/work` |

- **revision 是内容指纹**：同样的时间线 + 同样的音频设置得到同一个 revision。`hifs query` 的 `project.revision` 与 `result.revision` 是同一个值。
- **省略 `--expected-revision` 的单次 `hifs edit` 是安全的**：CLI 会把「打开时读到的 revision」作为 CAS 基准（结果里 `expected_revision_source: "open"`）。要跨进程「先读后改」时，显式传 `--expected-revision <revision>`。
- **client_id 只在本次请求内有效**：同一请求里可以用 `client_id` 当别名（例如 `create_track` 的 `client_id: "voice"` 之后用 `track_id: "voice"`）；提交后看 `created_ids`（`client_id` → 实际 id）。跨请求要用实际 id。
- **覆盖是一道开关**：CLI 上 `--overwrite` 或请求里的 `overwrite: true` 任一个即可（单门）。`hifs mcp` 仍要启动参数 `--allow-overwrite` 加请求字段两道门。
- **workspace 是相对路径基准**：`--workspace` 同时是默认可写根；`--allow-write` 追加可写根，`--allow-read` 只给读权限。CLI 上显式写出的输出路径（`--output`、`--save-as`、`--manifest`、`--report`、请求里的输出字段）自动获得写权限。
- **operation kind 与 MCP tool 是两套名字**：`transform_curve` 这类是 `hfs_edit.operations[].kind`（用 `hifs describe --operation <KIND>` 查）；`hfs_edit` 是共享 MCP 工具名（用 `hifs tool schema <NAME>` 或 `hifs describe --tool <NAME>` 查）。把工具名交给 `--operation` 会得到 `details.reason: "operation_name_is_tool"`，并指向正确的查询命令。
- **CLI 旗标的相对路径按 `--workspace` 解析**：`--output`、`--save-as`、`--manifest`、`--report`、`--input-dir` / `--output-dir`、`hifs project new <PATH>`、`hifs flow run --input` / `--output`、`query --path` 的相对路径 join 到生效的 `--workspace`（默认当前目录），再走同一 `path_safety` 检查；含 `..` 组件仍被拒绝（`MCP_PATH_NOT_ALLOWED` / `details.reason:"parent_dir"`）。`--request` / `--operations` 这些输入文件仍按当前目录解析；`hifs flow new [PATH]` 的相对 `PATH` 也按当前目录解析（它生成的是 flow 文件）。JSON 请求体里的输出/文件路径仍必须绝对（不会按 workspace 补全）。批处理里的相对工具路径按清单的 workspace 解析（见「批处理」）。
- **预演结果有独立判据**：`hifs edit --dry-run` 与 `hifs batch --check` 的 `result.preflight.verdict` 只有 `passed` 表示每一步都得到了同一规划器的计划（含显式假设），不代表运行时不会失败；`blocked` 是已知阻断，`incomplete` 是未能证明（不是 passed）。执行决定看 `result.preflight.action`：`execute`（直接提交）、`execute_and_verify`（可提交，按 `unverified_steps` 执行后逐项验证）、`fix_first`（不得提交，先修 `errors[].details.remedies`）。失败时的稳定原因是 `details.reason`，可执行修复在 `details.remedies[]`。

## 命令参考

全局旗标对每个子命令都生效：

界面文案跟随 `--lang`（或 `HIFISHIFTER_LANG`、已保存的 App 语言、系统语言）：`--help`、`hint`、`warnings` 与 `hifs describe` 的摘要会翻译成上述五种语言；`code`、`message` 与 JSON 字段名保持英文（机器契约）。`hifs describe.locale` 报告当前语言。

CLI 文案采用稳定键值：`backend/hifishifter-headless/locales/` 下的五份目录共享同一组 `cli.*` 键；中文源文案放在 `zh-CN.json`，新增 help/提示必须添加键并同步五语，不允许在源码里直接写新的用户可见文案。

| 旗标 | 含义 |
| --- | --- |
| `--workspace <DIR>` | 相对路径基准与默认可写根（默认：当前目录） |
| `--allow-read <DIR>` | 额外只读根（可重复） |
| `--allow-write <DIR>` | 额外可写根（可重复） |
| `--overwrite` | 允许覆盖已存在的输出（CLI 单门） |
| `--models-dir <DIR>` | 模型目录（进程级；也可用 `HIFISHIFTER_MODELS_DIR`） |
| `--isolated` | 忽略用户 UiSettings，使用代码默认值（可复现 CI） |
| `--json` | 输出机器可读的 `hifs-headless/1` JSON 信封（默认：人读文本） |
| `--pretty` | 格式化 JSON 输出（隐含 `--json`；默认单行） |
| `--timeout <SEC>` | 单次请求的超时秒数（0 = 不限） |
| `--lang <LOCALE>` | 界面语言：`zh-CN` / `zh-TW` / `en-US` / `ja-JP` / `ko-KR`（默认：`HIFISHIFTER_LANG` → 已保存的 App 语言 → 系统语言 → `en-US`） |
| `--log-level <LEVEL>` | 日志级别：`off` / `low` / `medium` / `high`（同 App 的日志档位；默认 `low`；JSON Lines 写 stderr，并写 hifs 日志目录的 `hifs.log`） |
| `--log-file <PATH>` | 日志文件路径（默认：hifs 日志目录的 `hifs.log`；`--log-file=-` 只写 stderr） |
| `--progress <MODE>` | 进度事件：`off`（默认）或 `stderr`（JSON Lines 写 stderr） |

### describe

```text synopsis
hifs describe [--tool NAME | --operation NAME | --query-kind KIND] [--with-schemas] [--check] [--brief]
```

- `--tool <NAME>`：只显示一个 MCP 工具的输入 Schema。
- `--operation <NAME>`：按名字查看一个 `hfs_edit` 操作：Schema 分支、`required` 与示例。`schema` 自带该分支可达的 `$defs` 闭包，所有 `$ref` 都能在同一个对象内解析（不需要 `--with-schemas`）。
- `--query-kind <KIND>`：按名字查看一个 `hfs_query` 查询类型：字段与示例。
- `--with-schemas`：在 `tools[]` 中内联完整输入 Schema（约 88 KB）。
- `--check`：只读环境检查，报告 `workspace_exists` / `workspace_writable` / `models` / `settings` / `runtime`（不创建目录）。`runtime` 给出 `os` / `arch` / `onnx`（`compiled` / `available` / `epChoice` / `error`）/ `vslib`（`compiled` / `available` / `version` / `error`）/ `platform_capabilities`（`onnx`、`directml`、`coreml`、`webgpu`、`vslib` 中本构建在本平台具备的项）。它只读编译期事实与既有状态，不建 ORT 会话、不加载模型；`onnx` / `vslib` 与 `hfs_get_edit_capabilities.algorithm_status` 同形。
- `--brief`：只返回精简投影（`schema` / `protocol_version` / `version` / `commit` / `commitShort` / `dirty` / `surface` / `agent_contract` / `guide_topics` / `limits` / `flows`，带 `--check` 时再加 `check`），并带 `brief:true` 与 `omitted[]`（被省去的顶层键）。与 `--tool` / `--operation` / `--query-kind` / `--with-schemas` 互斥。`hifs describe --check --brief` 小于 6 KB。

`hifs describe` 还返回 `agent_contract`（协议版本、`hifs guide agent` 入口、循环阶段名、失败字段名、预演 `verdict` / `action` / `unverified_steps` 的字段路径）、`guide_topics`、`flows`（内置 flow ID 列表）、`paths`（workspace / models_dir / config_dir）、`settings`（source / digest / applied）、`capabilities`、`command_details`、`error_code_details`（每个错误码的 `exit_class` 与 `retryable`）。`capabilities` 包含 `flow-run`、`flow-library` 与 `json-output`；`command_details` 含 `flow list` / `flow show` / `flow new` / `flow run`。`--operation` 的详情还带 `inspect[]` 只读导航提示（例如先看 `hifs capabilities` 或 `hifs query`，最后回到 `hifs edit --dry-run`）；它们不是另一份前置条件表。

`--operation` 对曲线类操作（`write_curve` / `restore_curve` / `transform_curve` / `set_param_blocks`）顶层带 `frame_period_ms`；`write_curve` 的 `field_notes` 写明 5 ms 帧期、逐帧语义、区间外不变与 200000 帧上限，`transform_curve` 的 `field_notes` 写明 `include_unvoiced`。

`hifs describe --operation hfs_edit` 会因为 `hfs_edit` 是工具名而失败：读 `details.reason` / `details.tool_schema_command`，改用 `hifs describe --tool hfs_edit` 或 `hifs tool schema hfs_edit`。

### capabilities

```text synopsis
hifs capabilities <PROJECT> [--track <ID>] [--summary]
```

用 `hifs-headless/1` 信封包装与 `hfs_get_edit_capabilities` 相同的运行时结果。`--track` 只看一个根轨或子轨，`--summary` 返回精简摘要。每个参数的 `writable`、`disabled_reason`、`remedies[]` 与 `effective_algorithm` 都来自当前工程的同一份校验器；这是读取状态，不是另一套规则。

### validate

```text synopsis
hifs validate <PROJECT> [--check-media] [--check-hashes] [--strict] [--for-render]
```

只读结构/媒体校验；`findings[]` 稳定排序。有 error 时 `ok:false`、`code:"VALIDATION_FAILED"`、退出码 3。`--check-media` 检查引用媒体存在，`--check-hashes` 检查哈希，`--strict` 把 warning 当失败，`--for-render` 额外检查可渲染性。

### probe

```text synopsis
hifs probe <PATH>
```

音频文件返回 `kind:"audio"`（采样率、声道、帧数、时长）；工程文件返回 `kind:"project"`（名字、版本、轨道数、clip 数）。

### query

```text synopsis
hifs query <PROJECT> --kind KIND [options]
hifs query <PROJECT> --request query.json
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

`hifs query --kind curve` 在 `analysis_pending: true` 时于 `result.hint` 给出下一步：用 `hifs wait-ready <PROJECT> --target pitch-analysis --track-id <id>` 触发并等待分析，再查询（`ok` 不变）。

### wait-ready

```text synopsis
hifs wait-ready <PROJECT> --target TARGET [--track-id ID]... [--clip-id ID]... [--root-track-id ID] [--timeout-ms MS]
```

`hfs_wait_ready` 的一等入口。`--target` 取 `pitch-analysis` / `clip-render` / `gui-view`；headless 下 `pitch-analysis` 会同步触发并等待分析收敛。返回与 `hfs_wait_ready` 相同的 `{ok, ready, timed_out, elapsed_ms, revision, status}`。`hifs query --kind curve` 返回 `analysis_pending: true` 时，用它触发并等待分析，再查询。

| 旗标 | 含义 |
| --- | --- |
| `--target <TARGET>` | `pitch-analysis` / `clip-render` / `gui-view`（必填） |
| `--track-id <ID>` | 根轨或子轨 id（可重复；省略 = 所有 compose 已启用的根轨） |
| `--clip-id <ID>` | clip id（可重复） |
| `--root-track-id <ID>` | 根轨 id（单个字符串） |
| `--timeout-ms <MS>` | 等待超时毫秒数（默认 5000，最大 30000） |

### edit

```text synopsis
hifs edit <PROJECT> --operations ops.json [--save | --save-as PATH] [--dry-run] [--expected-revision REV]
hifs edit <PROJECT> --request edit.json
```

| 旗标 | 含义 |
| --- | --- |
| `--request <FILE>` | 完整 EditRequest JSON；`-` 从 stdin 读 |
| `--operations <FILE>` | 只含 operations 数组的 JSON；`-` 从 stdin 读 |
| `--save` | 成功后保存到当前工程文件 |
| `--save-as <PATH>` | 成功后另存到该路径（并成为当前工程） |
| `--dry-run` | 语义预演（同样校验 revision）不提交；成功时 `result.preflight.verdict = "passed"` 且 `action = "execute"` |
| `--expected-revision <REV>` | 期望的工程 revision（省略 = 以打开的文件为准） |
| `--idempotency-key <KEY>` | 幂等键（Agent 语义；人类脚本可省略） |
| `--label <TEXT>` | 审计标签（Agent 语义；人类脚本可省略） |

`--request` / `--operations` 互斥；`--save` 与 `--save-as` 互斥；`--dry-run` 与 `--save` / `--save-as` 互斥。`--dry-run` 的 revision 校验与正式提交相同：传一个过期 revision 会得到 `REVISION_CONFLICT`（退出 4）。

`--dry-run` 克隆当前时间线并调用与执行相同的 `draft::apply` 规划器，不写工程、缓存或目录，也不改变 revision。成功时结果除 `created_ids` / 各类 receipts 外，还带：

```json illustrative
{ "preflight": { "mode": "semantic_preflight", "verdict": "passed", "action": "execute", "checked_steps": 1, "planned_steps": 0, "assumed_steps": 0, "unverified_steps": [] } }
```

失败信封在 `details.reason` 给出稳定原因，在 `details.remedies[]` 给出可直接并入请求的修复。例如参数被禁用时，remedy 的 `kind` 为 `insert_operations_before`，`operation_index` 是原 `operations[]` 的 0 起始下标，`operations` 是完整的 `Operation` 对象；按索引插入后重新 `--dry-run`，再决定是否执行。没有可执行修复时数组为空；`requires_user_confirmation: true` 必须先得到用户确认。

`--operations` 从 stdin 读：

```bash illustrative
cat ops.json | hifs edit song.hshp --operations - --save
```

### render

```text synopsis
hifs render <PROJECT> --tracks all --output out.wav [--start-sec S] [--end-sec E] [--manifest PATH]
hifs render <PROJECT> --request export.json
```

| 旗标 | 含义 |
| --- | --- |
| `--request <FILE>` | 完整 ExportAudioRequest JSON；`-` 从 stdin 读 |
| `--output <PATH>` | 输出音频路径（.wav / .mp3 / .flac） |
| `--tracks <LIST>` | `all`、`audible` 或逗号分隔的根轨 id 列表 |
| `--track-id <ID>` | 根轨 id（可重复；与 `--tracks` 合并去重） |
| `--start-sec <SEC>` | 导出起点（默认 0） |
| `--end-sec <SEC>` | 导出终点（默认 max(最后 clip 末尾, project_sec)） |
| `--sample-rate <HZ>` | 输出采样率 |
| `--format <FORMAT>` | wav / mp3 / flac（省略按扩展名推断） |
| `--bit-depth <DEPTH>` | i16 / i24 / f32 |
| `--manifest <PATH>` | 把输出清单（`hifs-headless-outputs/1`）写到该路径 |
| `--no-prepare-render` | 跳过导出前的同步 clip 渲染准备（严格两步：先 `wait-ready`） |

`hifs render` 默认在 `apply_pitch_edit` 为 true 时先在同一进程里做一次与 `hifs wait-ready --target clip-render` 相同的同步准备：一次性 CLI 进程无法复用另一个进程的渲染缓存，否则「先 wait-ready 再 render」必然 `RENDER_NOT_READY`。传 `--no-prepare-render` 可关闭这一自动准备（需要严格分离等待与导出的调用方）。`timeout_ms` 是等待预算，不会否定已经完成的同步渲染。

`--tracks all` 展开为「所有有 clip 的根轨」；`--tracks audible` 再按 muted/solo 规则筛出可听根轨（muted 根轨被排除）。`compose_enabled` 只控制合成，不等同于是否参与音频混音 —— 要在结果里核对应看 `participating_track_details[]`（`{id,name,root_id,role,compose_enabled,muted,contributes_audio}`）与 `excluded_tracks[]`；请求里可用 `track_selection: {scope:"ids"|"all"|"audible", include_muted:true}` 显式选择：`scope:"all"`/`"audible"` 时不传 `track_ids` 也能工作（`all` 为所有有 clip 的根轨，`audible` 再按 muted/solo 过滤）；只有 `scope:"ids"` 或省略 `track_selection` 时才必须给非空 `track_ids`（`scope:"ids"` 显式选中 muted 轨时结果里会标 `muted:true`）。默认终点是 `max(最后 clip 末尾, project_sec)`；当终点超过最后 clip 的末尾时，`warnings[]` 会有一条 `EMPTY_TAIL`（提示用 `--end-sec` 截掉静音尾巴）。`--manifest` 写的是与批处理报告 `outputs[]` 同构的输出清单，可直接交给 `hifs verify`。

### preview

```text synopsis
hifs preview <PROJECT> --request preview.json
```

`--request` 是 `RenderPreviewRequest`（`--` 不是；`-` 从 stdin 读）。

| 旗标 | 含义 |
| --- | --- |
| `--request <FILE>` | 完整 `RenderPreviewRequest` JSON；`-` 从 stdin 读 |
| `--no-prepare-render` | 跳过预览前的同步 clip 渲染准备（严格两步：先 `wait-ready`） |

与 `hifs render` 相同，`hifs preview` 在 `apply_pitch_edit` 为 true 时默认先做一次同步 clip 渲染准备；`--no-prepare-render` 关闭。

### project new

```text synopsis
hifs project new <PATH> [--name NAME] [--bpm BPM] [--project-sec SEC] [--base-scale KEY] [--beats-per-bar N]
```

### batch

```text synopsis
hifs batch <MANIFEST> [--jobs N] [--fail-fast] [--skip-blocked] [--report PATH] [--check [--summary] [--max-errors N]]
```

- `--jobs <N>`：并行 worker 数，1..=8（默认 1）；`--check` 同样按此并行，输出顺序与串行一致。`hifs batch` 作用域内 FCPE 音高分析最多使用 4 个会话（进程默认 1 个），所以含 pitch 分析的 `--check` 也随 `--jobs` 加速。
- `--fail-fast`：首个 job 失败（`--check` 下为首个 blocked job）后停止；未执行的 job 标 `skipped:true`（执行路径 `code:"BATCH_SKIPPED"`，`--check` 路径 `reason:"stopped_after_fail_fast"`）。
- `--skip-blocked`：先按 `--check` 的同一语义预演全部 job；`verdict:"blocked"` 的 job 记 `skipped:true` / `code:"BATCH_SKIPPED"` / `details.reason:"blocked_by_preflight"`（`details.errors[]` 带原错误），其余 job 照常执行；`incomplete` 不跳过。`summary.skipped` 计入被跳过的 job，`ok:false`，退出 6。与 `--check` / `--fail-fast` 互斥。`report.status` 为 `ok` / `partial` / `failed`；0 failed + ≥1 skipped 时顶层 `code` 是 `BATCH_PARTIAL`（message 以 “batch completed:” 开头），只有 `failed > 0` 才是 `BATCH_FAILED`。
- `--report <PATH>`：把 `hifs-headless-report/1` 另存到该路径。它是裸报告（不是 CLI 信封）：顶层是 `schema` / `ok` / `summary` / `jobs[]`，读 `j.summary` 与 `j.jobs[]`，不要读 `j.result.summary`。
 - `--check`：schema 校验 + 内存语义预演。`hfs_edit` 步骤按顺序复用真实 `draft::apply`；`hfs_export_audio` 步骤复用执行路径的同一个导出规划器（只做校验与预算，不写盘、不建目录）；`hfs_wait_ready` 不执行，但把它的 postcondition 记为显式假设。其它有外部副作用的步骤不执行，只做 schema 校验并标 `incomplete`。以 `result.preflight.verdict` 与 `result.preflight.action` 判定，不以旧的 `ok` 单独判定；退出码 4 时先看 `action`，不要只看 `ok`。
 - `--check --summary`：只输出决策摘要：删去 `jobs[]` 与 `preflight.unverified_steps[]`，保留 `summary` 计数（`job_verdicts` / `step_verdicts` / `checked_steps` / `planned_steps` / `assumed_steps` / `unverified_by_reason` / `skipped_jobs`）、`preflight` 与 `errors`。大清单用它把 stdout 压到可截断的规模。
 - `--max-errors <N>`：最多返回 N 条 `errors`；被截断时追加 `errors_truncated: true` 与 `errors_total`。

`<MANIFEST>` 为 `-` 时从 stdin 读。`hifs batch` 是高级 / 工具级的多步骤编排入口；脚本用户应优先用 `hifs flow run`（见 `flow`）。详见「批处理」一节。

### flow

```text synopsis
hifs flow list
hifs flow show <FLOW> [--set NAME=VALUE]... [--definition | --compiled]
hifs flow new [PATH] [--from FLOW] [--set NAME=VALUE]...
hifs flow run [FLOW] --input FILE... [--input-dir DIR [--recursive]] (--output FILE | --output-dir DIR [--name PATTERN]) [--step STEP]... [--set NAME=VALUE]... [--format FORMAT] [--jobs N] [--fail-fast] [--skip-blocked] [--report PATH] [--check [--summary] [--max-errors N]] [--quiet]
```

flow = 参数声明 + 有序 step + 输出设置，不包含输入文件路径。`hifs flow run` 把 flow 编译成 `hifs-headless-batch/1` manifest，走同一 `check_batch` / `run_batch`、同一报告与 `hifs verify`。`<FLOW>` 可以是内置 flow ID 或 `.hifs` 文件路径（`-` 从 stdin 读）；`--step` 是内联 step（可重复），二者二选一。step 词汇见 `hifs flow show <FLOW>` 的 `step_catalog`；`raw {"kind":"..."}` 可写一行任意 `hfs_edit` operation。

- `flow list`：按固定顺序返回内置 flow 摘要（`id` / `title` / `summary` / `requires` / `params[]`，参数含 `name` / `type` / `default` / 范围 / `description`）。
- `flow show <FLOW>`：返回 `flow` 摘要、`params`（生效值）、`definition`（`hifs-flow/1`）、`output_window`（生效导出窗口：`start_sec` / `end_sec` / `end_sec_source`，来源是 `output.end_sec` / `set_project_length` / `input.duration_sec`）与 `step_catalog`。`--definition` 只输出生效定义；`--compiled` 输出编译后的 `hifs-headless-batch/1` manifest。默认文本只列摘要、参数、step、output 与导出窗口。
- `flow new [PATH] [--from FLOW] [--set NAME=VALUE]...`：把 flow 渲染成可编辑的 `.hifs` 文本。`PATH` 省略时写当前目录的 `<FLOW>.hifs`；不写 `--from` 时来源是 `flatten-to-note`；相对 `PATH` 按当前目录解析。已存在默认拒绝（`MCP_OVERWRITE_DENIED` / `details.reason:"target_exists"`），需全局 `--overwrite`。三条 `flow list/show/new` 命令都不加载模型、不触碰音频、不创建临时工程。
- `flow run`：一个或多个输入。`--input FILE` 可重复；`--input-dir DIR [--recursive]` 扫描支持的音频文件（默认第一层，递归保留相对目录结构），job id 是相对 POSIX 路径。1 个输入用 `--output FILE`；多个输入或 `--input-dir` 用 `--output-dir DIR`。输出默认 `<stem>.<ext>`，`--name` 支持 `{stem}` / `{ext}` / `{index}` / `{relpath}` 与 flow 参数；碰撞（Windows 大小写不敏感）与目录穿越被拒。`--format` 默认 `wav`；`--jobs` / `--fail-fast` / `--skip-blocked` / `--report` / `--check` / `--summary` / `--max-errors` 与 `hifs batch` 同义。
- `--set NAME=VALUE`：覆盖任何 flow（内置或文件）的参数；值按 flow 声明的 `number` / `boolean` / `string` 类型解析。错误为 `INVALID_ARGUMENT`，`details.reason` 为 `flow_param_unknown` / `flow_param_type` / `flow_param_range` / `flow_param_duplicate` / `flow_param_malformed`。
- `--check`：只读预演，不创建目录、工程或输出。`result.preflight` 与 `hifs batch --check` 同形（`verdict` / `action` / `unverified_steps`）。每个 `hfs_export_audio` 步骤的 job 摘要带 `export_coverage`（`start_sec` / `end_sec` / `content_end_sec` / `covers_content` / `end_sec_source`）：flow 的默认导出窗口盖不住内容时 job 变 `blocked`（`details.reason: "flow_export_truncated"`）；显式 `output.end_sec` 截断只记 `warnings: ["flow_export_truncated_explicit"]`。
- `--quiet`：成功时 stdout 为空（退出码即结果）；失败仍把错误写到 stderr（`--json` 时是 `hifs-headless/1` 失败信封）。`--progress stderr` 可独立开启。
- 成功结果统一是 `hifs-headless-report/1` 的一 job / N-job 报告：`summary` / `jobs[]` / `outputs[]`，每个 job 带 `input` 与 `resolved_vars`。`--report PATH` 写裸报告，`hifs verify` 可直接验证。

`.hifs` 文本 flow 一行一条指令：`param NAME TYPE = DEFAULT [MIN..MAX]`、`var NAME = EXPR`、`step NAME KEY=VALUE ...`、`raw {"kind":"..."}`、`output KEY=VALUE ...`；`#` 到行尾是注释，空行忽略。`$name` 只引用该 flow 的 param / var。`output start_sec` / `end_sec` 接受字面量或一个完整变量引用（`$name`）；不写 `output.end_sec` 时导出窗口取最后一个 `set_project_length` 的请求值。`step time-stretch factor=N` 把 `main_clip` 拉长并把工程长度设成同一值（必须在音高曲线 step 之前）；`step trim` 按媒体文件秒裁 `main_clip`（`source_start_sec` / `source_end_sec`），`step fade` 设淡入淡出，`step gain` 设 clip gain（`db` 或线性 `gain`）。其余音频/轨道 step：`reverse` / `loop` / `mute` / `solo` / `track-volume` / `remove-silence` / `normalize`（必须第一条 step，写入自动 `import_clip.normalize`） / `tempo` / `new-track` / `import-audio`；参数见 `step_catalog`，去静音的导出长度注意事项见脚本指南。语法错误带 `details.file` / `line` / `column` / `field`；未知 step 给 `flow_unknown_step` 与 `details.available`。完整语法、step 表与包装脚本见 [脚本指南](headless-scripting.md)（`hifs guide scripting`）。

### verify

```text synopsis
hifs verify <REPORT|OUTPUTS_MANIFEST> [--deep]
```

接受 `hifs-headless-report/1`（批处理报告）与 `hifs-headless-outputs/1`（`hifs render --manifest` 的输出清单）两种清单。逐项核对 `bytes` / `sha256`；`--deep` 按 `format`（缺失时按扩展名）分派：WAV 走 hound 头检查，FLAC 解析 STREAMINFO，MP3 解析 MPEG 帧头（不做有损 padding 的逐帧相等比较）；未知格式报 `UNSUPPORTED_OUTPUT_FORMAT`。削波输出会在 `result.warnings[]` 里给 `OUTPUT_CLIPPED`（不是失败）；输出记录没有 `clipped` 字段时，`--deep` 会扫描 WAV PCM 计算 clipped/peak（`clipping_source:"pcm_scan"`），无法扫描的 FLAC/MP3 则给 `CLIPPING_UNVERIFIED`，不再把未知当 0。`result.clipping_coverage.clipped` 为 `complete` / `partial` / `not_checked`。有失败时 `code:"VALIDATION_FAILED"`、`result.failures[]`、退出 3。其他 JSON 报 `INVALID_ARGUMENT`。

### tool

```text synopsis
hifs tool list
hifs tool schema <NAME>
hifs tool call <NAME> [--project PATH] [--request FILE]
```

`hifs tool` 是 29 个共享 MCP 工具的逃生口。`hifs tool call` 的 `--request` 是工具参数 JSON（`-` 从 stdin 读），`--project` 先打开该工程（只读根）。

`hifs tool call hfs_export_pitch_midi --project <PROJECT> --request <FILE>` 与 App「导出为 MIDI」走同一音高线导出内核（默认智能分段，可传 `segmentation_mode: "legacy"`）；先用 `hifs tool call hfs_preview_pitch_midi_export --project <PROJECT> --request <FILE>` 查看音频覆盖与 GAME 窗口数。`hifs batch` 也可以把它们作为步骤执行；与 `hfs_export_midi` 一样，`batch --check` 只做 schema 校验并标 `incomplete`（不会预演推理或写盘）。

`hifs tool call hfs_plan_reference_pitch --project <PROJECT> --request <FILE>` 走同一个只读参考音高规划器，输出 `hifs-reference-pitch-plan/1` 与可直接提交给 `hfs_edit` 的 `write_curve` 操作；需要同会话把 `plan_id` 交给 `hfs_compare_preview` 时用 `hifs mcp` 或 App MCP，不要跨进程假定计划仍存在。

`hfs_wait_ready` 的 `targets` 是字符串数组（`pitch_analysis` / `clip_render` / `gui_view` 中可用的值），`track_ids` / `clip_ids` 也是数组；`root_track_id` 是单个字符串，不是数组。完整字段见 `hifs tool schema hfs_wait_ready`，不要凭印象拼类型。

`hfs_history` 的 `action`（`undo` / `redo`）与 `position`（`hfs_query --kind history` 的 `position`，0 起始状态下标）必须恰好给一个；同时给或都不给返回 `INVALID_ARGUMENT`。越界或等于当前位置返回 `HISTORY_POSITION_INVALID`（`details` 有 `target_position`、`current_position`），目标状态没有快照返回 `HISTORY_SNAPSHOT_MISSING`；跨人类/导入步骤仍需 `allow_human_undo: true`。

### guide

```text synopsis
hifs guide [TOPIC]
```

打印内嵌指南（Markdown）。无主题时逐行列出主题，`agent` 排第一；`hifs guide agent` 打印通用 Agent 协议，`hifs guide cli` 打印本手册，`hifs guide headless` 打印 Agent 摘要，`hifs guide scripting` 打印脚本指南（`docs/headless-scripting.md`）。

### mcp

```text synopsis
hifs mcp --stdio [--project PATH] [--allow-edit] [--allow-overwrite]
hifs mcp --http 127.0.0.1:9000 [--http-token-file PATH] [--http-info PATH]
```

- `--stdio`：stdio 传输（推荐）；不需要 token（本地管道，没有网络边界）。
- `--http <ADDR>`：只接受回环地址（`127.0.0.1` / `::1` / `localhost`）；非回环报 `INVALID_ARGUMENT`。**一律要求 bearer token**（`Authorization: Bearer <token>`）：优先 `--http-token-file`，其次环境变量 `HIFS_MCP_HTTP_TOKEN`，都没有则启动时生成 256-bit token 并在 stderr 打印一行 `mcp_http_listening` JSON（`{"event":"mcp_http_listening","url":"http://127.0.0.1:PORT/mcp","auth":"bearer","token":"<64hex>"}`）。没有 token 或 token 错误时请求得到 401 + `WWW-Authenticate: Bearer`。
- `--http-token-file <PATH>`：从文件读 token（trim 空白，至少 32 字节）；不可读 → `INVALID_ARGUMENT` / `details.reason:"http_token_unreadable"`，过短 → `http_token_too_short`。由文件或环境变量提供 token 时不回显 token。
- `--http-info <PATH>`：启动成功后把同一份连接信息 JSON 原子写到该文件（Unix 0600），退出时删除；写失败 → `INVALID_ARGUMENT` / `details.reason:"http_info_write_failed"`。
- `--project <PATH>`：启动时打开该工程（只读根，不加入写根）。
- `--allow-edit`：允许修改工程（默认只读）。
- `--allow-overwrite`：允许覆盖已有输出。

### version

```text synopsis
hifs version        # 文本；加 --json 为 JSON 信封
hifs --version      # clap 文本
```

## 输出与退出码

默认输出是给人读的文本：成功时 stdout 打印命令自己的摘要（`flow list` 的列表、`flow run` 的逐 job 行、`validate` 的计数等），失败时 stdout 为空、stderr 打印一行 `hifs: error[CODE]: message` 加 `hint:` 与 details 的标量字段。文本输出随 `--lang` 本地化，不是稳定契约——不要用脚本解析它。

加全局 `--json` 时，除 `hifs guide`（Markdown）、`hifs mcp`（MCP 帧）与 `--help` / `--version`（clap 文本）外，stdout 只有一个 `hifs-headless/1` JSON 信封，诊断信息走 stderr。`--pretty` 隐含 `--json`。Agent 与脚本应始终加 `--json`。

成功信封：

```json illustrative
{
  "schema": "hifs-headless/1",
  "ok": true,
  "command": "query",
  "project": { "path": "<WORK>/song.hshp", "revision": "hifs1:0123456789abcdef" },
  "result": { "ok": true, "data": {}, "revision": "hifs1:0123456789abcdef" },
  "warnings": [],
  "elapsed_ms": 12
}
```

失败信封：

```json illustrative
{
  "schema": "hifs-headless/1",
  "ok": false,
  "command": "edit",
  "code": "REVISION_CONFLICT",
  "message": "the project changed since the revision you supplied",
  "details": { "current_revision": "hifs1:..." },
  "hint": "运行 hifs query <project> --kind timeline 读取 project.revision 后重试；省略 --expected-revision 时以打开的文件为准。",
  "warnings": [],
  "elapsed_ms": 3
}
```

- 外层 `ok` 是唯一判据；`warnings` 固定是对象数组（`{code, message, path?}`）。
- `details` 永远是对象；`hint` 是可选的一行修复建议。
- 部分命令（`validate`、`verify`、`batch`）在失败信封里还带 `result`（报告本身）。
- 文本模式不写 JSON 信封：失败走 stderr，退出码不变。

文本模式的形状：

- `flow list`：每个 flow 的 `id — title`、摘要、`requires:` 与参数行（`name: type = default [min..max]  description`）。
- `flow show`：摘要 + `params:` / `steps:` / `output:` + `step catalog:`。
- `flow run` / `batch`：每个 job 一行 `ok  <id> -> <output>  1.2s`（失败 `failed  <id>` + `code: message`），最后 `summary: jobs=1 succeeded=1 failed=0 skipped=0`；`--check` 打 `preflight: <verdict> (action: <action>)` 与逐 job verdict。
- 其他命令：`<command>: ok` 后接缩进的 `key: value` 树。

退出码是粗分类（闭集）：

| 退出码 | 类 | 触发 |
| ---: | --- | --- |
| 0 | success | 外层 `ok:true` |
| 1 | runtime | 未归类的运行时失败（IO、执行器错误、超时取消等） |
| 2 | usage | clap 参数/用法错误、`INVALID_ARGUMENT` |
| 3 | validation | `validate` 发现 error、`verify` 校验失败、`VALIDATION_FAILED` |
| 4 | precondition | `REVISION_CONFLICT`、`IDEMPOTENCY_CONFLICT`、`MCP_OVERWRITE_DENIED`、`OUTPUT_EXISTS`、`PROJECT_DIRTY`、`PROJECT_VERSION_TOO_NEW`、`MCP_READ_ONLY`、`MCP_PATH_NOT_ALLOWED`、`MCP_RESOURCE_LIMIT`、`MODEL_UNAVAILABLE`、`PREFLIGHT_BLOCKED`、`PREFLIGHT_INCOMPLETE` |
| 5 | not_found | `TRACK_NOT_FOUND`、`CLIP_NOT_FOUND`、`TAKE_NOT_FOUND`、`PHRASE_NOT_FOUND`、`CANDIDATE_NOT_FOUND`、`MEDIA_MISSING` |
| 6 | batch_partial | 批处理有 job 失败（含 fail-fast / skip-blocked 跳过） |
| 7 | unsupported | `MCP_HOST_CAPABILITY_UNAVAILABLE` |
| 8 | internal | `INTERNAL_ERROR`、`EDITOR_TASK_FAILED`、`SERIALIZATION_FAILED` |

每个错误码的 `exit_class` 与 `retryable` 可从 `hifs describe.error_code_details` 查到。脚本应看 `ok` / `code`，退出码用于粗分支。

缺少子命令的 `hifs` 调用（包括只带全局旗标，如 `hifs --pretty` 或 `hifs --lang en-US`）是用法错误：`--json` 时 stdout 为 `INVALID_ARGUMENT` 失败信封（`details.reason:"missing_subcommand"`）且 stderr 为 usage 文本；默认文本模式把 `hifs: error[INVALID_ARGUMENT]: ...` 与 usage 写到 stderr。退出 2。`hifs --help` / `hifs --version` 仍退出 0。

## 日志、进度与中断

- `--log-level <LEVEL>` 把 `log` 记录以 JSON Lines 写到 stderr（`{"level":"info","target":"...","message":"..."}`）；stdout 的文本 / `--json` 信封不受影响。四档与 App 相同：`off` / `low` / `medium` / `high`，默认 `low`。默认 `low` 只保留故障信号；ORT / FCPE 的会话构建、设备选择、烟测等启动诊断在 `medium` 才输出（真正的构建失败与降级仍是 `warn` / `error`）。
- 日志同时写入 hifs 日志目录（Windows `%LOCALAPPDATA%\HiFiShifter\logs`、macOS `~/Library/Logs/HiFiShifter`、Linux `$XDG_STATE_HOME/HiFiShifter/logs`）的 `hifs.log`：复用 `hifishifter_kernel::logfile` 的行格式、会话头 / 会话尾（带版本号与 Commit）和 8 MiB × 3 轮转，但使用独立文件名，不与 App / 插件的日志混写。`--log-file <PATH>` 可改路径，`--log-file=-` 关闭文件日志，`HIFISHIFTER_LOG_DIR` 可改目录；`--log-level off` 严格不产生日志（不建目录、不开文件）。
- `--progress stderr` 在 stderr 写 JSON Lines 进度事件：`{"event":"start","command":"batch"}`、`{"event":"job_start","index":0,"id":"a"}`、`{"event":"job_finish","index":0,"id":"a","ok":true}`、`{"event":"finish","command":"batch","exit_code":0,"elapsed_ms":12}`。
- Ctrl-C 设置与 `--timeout` 相同的协作取消标志：正在执行的请求返回 `MCP_CANCELLED`、`details.reason:"signal"`，退出码 1；`hifs mcp` 收到 Ctrl-C 会优雅停止服务。

## 批处理

目录 / 多输入批处理请用 `hifs flow run`（`--input` 可重复，或 `--input-dir DIR [--recursive]`）：一个 flow 对一个目录中的每个音频文件各生成一个 job，所有 job 在同一个进程中共享模型会话与渲染缓存。`hifs flow run` 使用标准 `hifs-headless-report/1` 报告，job id 是输入相对目录的 POSIX 路径；输出命名、碰撞与 `--name` 模式见 `flow` 一节。

清单 schema 为 `hifs-headless-batch/1`（未知字段会被拒绝，并给出 JSON pointer）：

| 字段 | 说明 |
| --- | --- |
| `schema` | 必须为 `hifs-headless-batch/1` |
| `workspace` | 相对路径基准（省略 = 清单所在目录） |
| `defaults.overwrite` | 给所有带 `overwrite` 字段的工具补默认值 |
| `defaults.sample_rate` | 给 `hfs_export_audio` / `hfs_render_preview` 补默认采样率 |
| `jobs[].id` | 唯一、非空的作业 id |
| `jobs[].project` | `{"kind":"scratch","name":"..."}` 或 `{"kind":"open","path":"..."}` |
| `jobs[].input_audio` | 读音频头后提供 `input.*` 变量 |
| `jobs[].vars` | 可选的安全数值表达式数组（`{name, value}` 或 `{name, expr}`），求值后可用 `{{vars.<name>}}` 引用 |
| `jobs[].steps[].tool` | 共享 `hfs_*` 工具名 |
| `jobs[].steps[].arguments` | 与 MCP 参数对象同构；导出/渲染工具的路径字段可相对 workspace，`hfs_edit` 内的 `import_clip.path` 等操作字段仍要求绝对路径或 `{{input.path}}` 这类绝对路径变量 |
| `jobs[].steps[].save_as` | 把结果绑定为变量供后续步骤使用 |
| `jobs[].steps[].export_end_sec_source` | flow 编译器标注的 `hfs_export_audio.end_sec` 来源（`output.end_sec` / `set_project_length` / `input.duration_sec`）；执行器忽略，`--check` 用于 `export_coverage` |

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

整串占位符保留 JSON 类型（例如 `{{edit.created_track_ids}}` 是数组），嵌入字符串时转成文本。变量表只保存顶层字段：不支持数组下标、成员访问或表达式（`{{edit.created_track_ids.0}}` 不是合法变量）。前序步骤失败或未模拟时，依赖其结果的变量会让 `--check` 返回 `incomplete`，而不是猜一个值。

`jobs[].vars`（flow 的 `var` 与 `param` 编译成同一形状）是可选的有序表达式数组：每个元素是 `{ "name": ..., "value": ... }` 或 `{ "name": ..., "expr": ... }`，在读取 `input_audio` 头之后、第一步骤之前求值一次；表达式只能读 `input.*`、`job.*`、`workspace` 与前序 `vars.*`（不能读 `save_as` 结果）。步骤参数用 `{{vars.<name>}}` 引用，整串占位符保留 JSON 类型。`--check` 成功时每个 job 的 `resolved_vars` 给出确定值（`hifs flow run --check` 同形）。语法、上限与 `batch_var_*` 错误见 [脚本指南](headless-scripting.md)。

示例：

```json fixture
{
  "schema": "hifs-headless-batch/1",
  "workspace": "<WORK>/flatten-out",
  "defaults": { "overwrite": false, "sample_rate": 44100 },
  "jobs": [
    {
      "id": "clip-01",
      "project": { "kind": "scratch", "name": "clip-01" },
      "input_audio": "<WORK>/in/clip-01.wav",
      "steps": [
        {
          "tool": "hfs_edit",
          "save_as": "edit",
          "arguments": {
            "operations": [
              { "kind": "create_track", "client_id": "voice", "name": "Voice", "compose_enabled": true },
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

```text model-required
hifs batch flatten.json --jobs 2 --report <WORK>/flatten.report.json
hifs verify flatten.report.json
```

- `hifs batch --check` 做 schema 校验和内存语义预演：唯一 id、`input_audio` 可读、占位符、工具名与参数反序列化，然后对 `hfs_edit` 步骤按顺序调用与执行相同的 `draft::apply`，对 `hfs_export_audio` 步骤调用与执行相同的导出规划器（`plan_export_audio`：参数、时间窗、预算、路径权限、track 选择与 render-ready 检查），并把 `hfs_wait_ready` 的 postcondition 记为显式假设。它不执行渲染/导出、不写报告、工程或目录（规划器不建目录、不写临时文件）。`result.preflight.verdict` 说明证明完整度，`result.preflight.action` 是执行决定；上面的示例每一步都得到了规划器或显式假设，因此 `--check` 为 `passed` / `execute`。`passed` 只表示每一步都得到了同一规划器的计划（含 `assumed` 步骤），不代表运行时不会失败（磁盘满、编码器错误等）。有 `blocked` 或 `incomplete` 时退出 4（`code` 分别为 `PREFLIGHT_BLOCKED` / `PREFLIGHT_INCOMPLETE`），`result.errors[]` / `unverified_steps[]` 列出原因；两项的每个条目都同时有 `job`（序号）与 `job_id`（清单 `id`）。`checked_steps` 只统计真正进入 `draft::apply` 语义模拟的 `hfs_edit` 步骤；`planned_steps` 统计被规划器接受的步骤（`hfs_export_audio` 与记录假设的 `hfs_wait_ready`）；`assumed_steps` 统计依赖显式假设的步骤（`hfs_wait_ready` 自身与依赖其 postcondition 的导出）。只读工具步骤与未模拟步骤不计。每个规划成功的 `hfs_export_audio` 步骤所在的 job 摘要带 `export_coverage`：`start_sec` / `end_sec` / `content_end_sec`（`latest_clip_end_sec`，不是 `project_sec`）/ `covers_content` / `end_sec_source`；默认来源的窗口盖不住内容时 job 变 `blocked`（`details.reason: "flow_export_truncated"`）。
- `--check --summary` 的 `summary` 给出 `job_verdicts` / `step_verdicts` / `checked_steps` / `planned_steps` / `assumed_steps` / `unverified_by_reason` / `skipped_jobs` 计数并删去 `jobs[]` / `preflight.unverified_steps[]`；`--max-errors N` 截断 `errors[]`（`errors_truncated` / `errors_total`）。
- `--check --jobs N` 只改变耗时：`summary` 与逐 job 的顺序与串行一致；`hifs batch` 作用域内的 FCPE 会话池最多 4 个，pitch 分析随 `--jobs` 加速。`--check --fail-fast` 在首个 blocked job 后停止，未执行的 job 在 `jobs[]` 中标 `skipped:true` / `reason:"stopped_after_fail_fast"`（`verdict:"incomplete"`），并计入 `summary.skipped_jobs`。
- 报告是 `hifs-headless-report/1`：`summary: {jobs, succeeded, failed, skipped}`；每个 job 有 `id`、`ok`、`steps[]`、`outputs[]`（失败时也有，含已产生的输出）、`elapsed_ms`；失败 job 还有 `code` / `message` / `details`。成功 step 的 `StepReport.operation_receipts` 复制该步结果的 `operation_receipts`（`curve_write` / `curve_transform`）：`frame_count` / `end_frame` / `range_sec` / `written_frames` / `skipped_unvoiced_frames` / `frame_period_ms`；`hifs edit --dry-run` 的 `result.operation_receipts` 是同一形状的预测。
- 默认一个 job 失败不影响其他 job；`--fail-fast` 立即停止，未执行的 job 是 `skipped:true, code:"BATCH_SKIPPED"`（不计入 `failed`）。`--skip-blocked` 的 skipped job 用 `details.reason:"blocked_by_preflight"` 与 `details.errors[]` 区分于 fail-fast 的 `details.reason:"fail_fast"`。
- 批处理没有 per-job skip 语法：某个 job 需要透传时，删掉该 job 的 transform 步骤即可（其余步骤照常执行）。
- 批处理中的 `hfs_edit` 若省略 `expected_revision`，runner 用本步开始时的当前 revision 补齐。
- `--jobs` 上限 8；`--jobs 0` 是 `INVALID_ARGUMENT`。报告与 `--check` 的输出顺序与 `--jobs` 无关，始终按清单顺序。

## 常见错误与修复

| code | 下一步 |
| --- | --- |
| `REVISION_CONFLICT` | 重新 `hifs query <project> --kind timeline` 拿 `project.revision` 再试；或省略 `--expected-revision`。 |
| `MCP_OVERWRITE_DENIED` / `OUTPUT_EXISTS` | 换输出路径，或加 `--overwrite`。 |
| `MCP_PATH_NOT_ALLOWED` | 把路径放进 `--workspace`，或用 `--allow-write` 增加可写根。 |
| `ANALYSIS_PENDING` | 音高分析未完成，稍后重试（`hifs query --kind timeline` 看状态）。 |
| `MODEL_UNAVAILABLE` | 安装模型库，或用 `--models-dir` / `HIFISHIFTER_MODELS_DIR` 指定。 |
| `INVALID_ARGUMENT` | 看 `message` / `details`；`<command> --help` 看可接受旗标。 |
| `PREFLIGHT_BLOCKED` | 读 `result.preflight` 与 `result.errors[].details.remedies`；修复后重新 `--check`。 |
| `PREFLIGHT_INCOMPLETE` | 读 `result.preflight.action` 与 `unverified_steps`；可执行，执行后逐项验证。 |
| `PARAM_DISABLED` | 读 `details.reason`（如 `compose_disabled`）与 `details.remedies[]`；按 remedy 插入后重新 `--dry-run`。 |
| `BATCH_VARIABLE_UNRESOLVED` | 只使用 `input.*` / `job.*` / `workspace` / 前序 `save_as` 顶层字段；不要写数组下标。 |
| `VALIDATION_FAILED` | 看 `result.failures` / `findings`，修完再试。 |
| `MCP_CANCELLED` | 操作被取消（可能 `--timeout` 到期）；增大 `--timeout`。 |

## 安装与 PATH

`hifs` 随安装包分发，是可选组件（默认勾选）：

- Windows（x64 与 arm64）：安装器把 CLI 作为独立于主程序的顶层组件。默认装到主程序安装目录的 `bin` 文件夹（`<安装目录>\bin\hifs.exe`，无额外别名）；CLI 目录页可以改到其他文件夹。安装器另有可选的“将 hifs 加入 PATH”组件（默认勾选），未勾选时手动把 CLI 所在文件夹加入 PATH。arm64 安装器与 x64 共用同一套安装器组件与卸载逻辑，只是没有 VST3/CLAP 插件组件（插件为 x86_64）。
- macOS：`/usr/local/bin/hifs` 启动脚本。
- Linux：`hifs` 包提供 `/usr/bin/hifs`（Debian/Ubuntu 的 `hfsutils` 占用了 `hfs`，因此选 `hifs`）。

Windows 的 CLI 组件目录（无论默认 `bin` 还是自定义 `HeadlessDir`）只放可执行文件与运行库，不放文档：该目录会被加入 PATH，`AGENT.md` 这类文件放在这里会变成命令名（普通终端输入 `AGENT.md` 会直接打开它），也会被扫描 PATH 的 Agent 读到而干扰无关任务。`docs/headless-cli.md`（本手册）、`docs/headless-agent-protocol.md`（通用 Agent 协议）与 `skills/hfs-use`（完整 skill）随 App 安装包放在资源根（Windows 为安装目录的 `docs/` 与 `skills/`，macOS 为 `HiFiShifter.app/Contents/Resources`，Linux 为 `/usr/lib/HiFiShifter`）。卸载只清理安装器拥有的 CLI 文件，不递归删除用户自定义目录；协议与手册正文也内嵌在 `hifs` 中，因此即使只拿到 `hifs.exe` 路径也能 `hifs guide agent` / `hifs guide cli`。

脚本里各平台统一用 `hifs`。模型与 App 共用同一份（共享模型库或 App 自带 `models/`）；`--models-dir` / `HIFISHIFTER_MODELS_DIR` 可显式覆盖。`hifs describe --check` 报告当前解析到的模型目录与来源。

从源码构建：`cargo build -p hifishifter-headless`（默认启用 `onnx`）。

安装自检（不需要工程文件）：

```text execute
hifs version
hifs describe --check
hifs guide agent
```

## 环境变量

- `HIFISHIFTER_ORT_EP`：ONNX Runtime 执行提供者的全局兜底，取值 `auto`（默认）/ `cpu` / `gpu` / `directml` / `webgpu` / `coreml`；`cpu` 是强制 pin，优先于 UI 设置，其余取值在 UI 的推理设备设置（默认 `auto`）未覆盖时生效。`auto` 在 Windows 用 DirectML（允许 CPU fallback），macOS Apple Silicon 先 CoreML 再 WebGPU，Linux x86_64 用 WebGPU；生效的 EP 选择为显式 `directml` / `gpu` 时（UI 设置或单模型环境变量）会先尝试 strict DirectML（禁用 CPU fallback）并记录诊断，`--log-level high` 可看到 strict 探针与 EP 选择日志。`hifs describe.environment.HIFISHIFTER_ORT_EP` 给出同一份取值。
- 单模型覆盖：`HIFISHIFTER_HIFIGAN_ORT_EP`（声码器）、`HIFISHIFTER_FCPE_ORT_EP`（音高检测）、`HIFISHIFTER_HNSEP_ORT_EP`（谐波/噪声分离）、`HIFISHIFTER_GAME_ORT_EP`（GAME 分段）。
- `HIFISHIFTER_LOG_DIR`：覆盖日志目录（与 App / 插件同一个环境变量）。

## Shell 补全

`hifs completions <bash|zsh|powershell|fish>` 输出补全脚本（纯文本，不是 JSON 信封）。补全候选由隐藏的 `hifs __complete` 从同一棵 clap 命令树生成，因此与当前旗标始终一致。

PowerShell：

```powershell illustrative
hifs completions powershell | Out-File -Encoding utf8 "$HOME\Documents\PowerShell\hifs-completion.ps1"
. "$HOME\Documents\PowerShell\hifs-completion.ps1"
```

bash：

```bash illustrative
hifs completions bash > ~/.local/share/bash-completion/completions/hifs
```

zsh：`hifs completions zsh > ~/.zsh/_hifs` 并把 `~/.zsh` 放进 `$fpath`；fish：`hifs completions fish > ~/.config/fish/completions/hifs.fish`。

## 运行模型、并发与共享状态

- **每次 `hifs` 调用都是独立进程**：模型加载与 ONNX Runtime 会话初始化要重付一次；跨进程 `hifs wait-ready` → `hifs render` 不会复用另一进程的渲染缓存（`render` 默认在同一进程里自动做一次同步准备，见 `render`）。能一次完成的工作用同进程的 `hifs flow run` / `hifs batch`，不要拆成多次独立 CLI 调用；需要常驻时用 `hifs mcp --stdio`，不要另造 worker。
- **并发上限**：`--jobs` 取值 1..=8；`hifs batch` 作用域内 FCPE 音高分析会话池最多 4 个（进程默认 1 个），所以 `--check` 也随 `--jobs` 加速。
- **进程级共享状态**：UiSettings 与 stretch overrides 在进程内共享；同一批作业不要混用不同工程设置。需要严格复现时加 `--isolated`（忽略用户 UiSettings，用代码默认值）。
- **无播放 / 试听**：`hfs_transport` / `hfs_editor_view` 在 headless 返回 `MCP_HOST_CAPABILITY_UNAVAILABLE`；听感验收仍需 App 或 DAW。
- **`hifs mcp --http` 一律要求 bearer token**：`Authorization: Bearer <token>`（`--http-token-file` / `HIFS_MCP_HTTP_TOKEN`，否则启动时生成并只打印到 stderr 的 `mcp_http_listening` JSON / `--http-info` 文件）。只允许回环地址；`--stdio` 不需要 token。
- **CLI 旗标的相对路径按 `--workspace` 解析**：`--output` / `--save-as` / `--manifest` / `--report` / `--input-dir` / `--output-dir` / `project new <PATH>` / `flow run --input` / `flow run --output` / `query --path` 都按生效的 `--workspace` 解析（默认当前目录）；`..` 仍 `MCP_PATH_NOT_ALLOWED` / `details.reason: "parent_dir"`。JSON 请求体里的输出字段仍必须绝对（不会按 workspace 补全）。
- **退出码 4 不是「失败」**：读 `result.preflight.action` —— `execute` 直接提交；`execute_and_verify` 可以执行，执行后逐项核对 `unverified_steps`；`fix_first` 才必须修复。不要只看 `ok`。

## 与 App MCP 的关系

- 同一套 `hifishifter-mcp-contract`：工具名、参数 Schema、错误码完全一致；`hfs_get_context.surface == "headless"`。
- `hifs mcp` 的权限来自启动参数：默认只读；`--allow-edit` 开编辑；`--allow-overwrite` 允许覆盖；写根来自 `--workspace` / `--allow-write`，`--allow-read` 只给读权限（`--project` 只把工程目录加入只读根）。
- `hfs_transport` / `hfs_editor_view` 在 headless 返回 `MCP_HOST_CAPABILITY_UNAVAILABLE`（`details.surface == "headless"`）。
- `hfs_get_context.headless.temp_dir` 恒为 `null`：headless 没有会话临时目录。
- `hfs_validate` 与 CLI `hifs validate` 同报告；`hfs_wait_ready` 在 headless 同步完成。不带 `--project` 的一次性 `hifs tool call hfs_validate` 没有活动工程，返回 `INVALID_ARGUMENT`（`details.reason == "no_active_project"`），传 `--project` 或请求里的 `path` 即可校验。

## 版本

- `schema: "hifs-headless/1"` 标识 CLI 信封格式；`hifs describe.protocol_version` 是信封协议号。
- `hifs describe.tool_schema_sha256` 是当前工具 Schema 的哈希，客户端可自检。
- `hifs describe.version`、`hifs --version` 与 MCP `server_info.version` 由 `scripts/release/version.py` 统一维护。
- `hifs version` 的 `commit` / `commitShort` / `dirty` / `repoUrl` 与 App / 插件「关于」对话框同源（`hifishifter_kernel::build_info`）；`hifs --version` 与日志会话头带短 Commit（脏工作区加 `dirty`）。`hifs describe` 顶层也带 `commit` / `commitShort` / `dirty`。非 git 构建（源码 zip）时为空 / `null`，回退纯版本号。
- 结果里的 `settings` 摘要（`hifs describe.settings.digest`）与模型信息（`hifs describe.models`）用于复现：同输入 + 同 settings + 同模型 → 同结果。`hifs render` 与 `hifs batch` 的 `result.provenance` 带 `{settings_digest, models_version, models_source, models_status, isolated}`。
- `--isolated` 忽略用户 UiSettings 用代码默认值（可复现 CI）；默认跟随用户设置。
