# App MCP 使用说明

HiFiShifter 的独立 App 可作为本机 MCP 服务，供 Agent 读取和编辑**当前可视工程**。轨道、素材、音高和其他参数都写入 App 当前状态，人可以继续试听、修改、撤销和保存。

> 语言约定：本页与 `skills/hfs-use` 的规范正文为简体中文；工具名、字段名、错误码、资源 URI 和 `automationId` 保持英文。界面可见标签可能已本地化。请用用户使用的语言回复，并按稳定 ID 定位控件。

本页描述当前 App MCP 的工具、参数规则和失败处理。实际操作工程可从 [hfs-use](../skills/hfs-use/SKILL.md) 选择流程。

## 1. 启用与连接

1. 启动独立 App，打开需要编辑的工程。
2. 打开 **选项 → Agent MCP**，打开“允许 Agent 连接”开关。服务只监听 `127.0.0.1`。访问令牌、首选端口与“启动时自动启用 MCP”都在展开后的**高级设置**里。
3. 在“连接 Agent”区按 Agent 的可视化 MCP 表单填写：名称、启动命令、参数（本地命令）或 URL、认证（URL）；点字段旁的“复制”可直接粘贴。也可点“复制连接配置”复制完整 JSON（开启访问令牌时，Streamable HTTP 配置带 `Authorization: Bearer <token>` 请求头；未开启时只有 `url`）。仅支持 stdio 的客户端可在高级设置里点击“复制本地命令配置”（App 使用 `HiFiShifter --mcp-stdio`，插件使用随包携带的 `hfs-mcp-bridge --mcp-plugin`）。
4. 默认只读。打开“允许 Agent 修改工程”（插件为“允许 Agent 修改此文档”）授权编辑；“更多权限…”里可以再开启“允许 Agent 控制播放和选择”“允许 Agent 覆盖已有文件”，并用“允许访问的文件夹”添加输出/读取目录。
5. 高级设置里的“测试本机服务”会做一次真实的 MCP initialize 探测。Agent 会先调用 `hfs_get_guide(topic="start")` 和 `hfs_get_context`。

Streamable HTTP 配置示意（实际 URL/token 以 App 显示为准；token 不进入 URL、不写日志，也不在 `hfs_get_context` 中返回。未开启访问令牌时没有 `headers` 字段）：

```json
{
  "mcpServers": {
    "HiFiShifter": {
      "url": "http://127.0.0.1:39393/mcp",
      "headers": { "Authorization": "Bearer <token>" }
    }
  }
}
```

stdio 配置示意（App：`command` 填 App 可执行文件的实际路径；插件：填插件资源根下 `bin/hfs-mcp-bridge`，参数为 `--mcp-plugin`）：

```json
{
  "mcpServers": {
    "HiFiShifter": {
      "command": "<HiFiShifter 可执行文件>",
      "args": ["--mcp-stdio"]
    }
  }
}
```

- 默认关闭；菜单启用和启动参数 `--enable-mcp` 都先尝试用户的首选端口（默认 `127.0.0.1:39393`，可在 **选项 → Agent MCP** 中设置 `1..65535`，设为 `0` 表示自动选择空闲端口）；首选端口被占用时自动改用空闲回环端口（`--mcp-port=<端口|auto>` 可显式指定）。修改首选端口时，正在运行的服务会按新偏好重启。实际地址以状态或复制的配置为准。
- **访问令牌默认关闭**，由用户在设置中自主选择“启用访问令牌”。开启后，每次启用生成新的 256-bit 随机 token，所有 HTTP 请求必须带 `Authorization: Bearer <token>`；缺失或错误返回 `401` 与 `WWW-Authenticate: Bearer`。关闭时任何本机进程都可连接，请只在可信环境使用。无论开关如何，Host/Origin 校验都保留：错误的 Host 或任何携带浏览器 `Origin` 的请求返回结构化 `403`（`MCP_FORBIDDEN`）。token 不进入 URL、日志、审计或 `hfs_get_context`。
- 每次启用 MCP 时，App 会在本机用户私有数据目录 `mcp/instances/<instance_id>.json` 原子写入实例租约（含 PID、端口、endpoint、项目规范路径、更新时间、租约 TTL 与握手标识；仅在开启访问令牌时写入 token），并每 15 秒心跳；停止或退出时清理。过期、PID 不存活或握手指纹不匹配的记录不会被选中。
- **内置 `stdio` 桥接模式**：针对仅支持 `stdio` 的客户端，可直接配置命令 `HiFiShifter --mcp-stdio`（可选 `--mcp-project=<工程名或路径>`、`--mcp-url=<url>` 或 `--mcp-token-file=<path>`），进程不会拉起第二个 GUI，而是自动寻址本机活跃实例；开启访问令牌时会自动注入 `Authorization`。`--mcp-project` 未命中时直接报错，不会回退到其他工程。stdio 桥支持并发请求、超时与 `notifications/cancelled` 转发；App 重启后的 404/410 会触发重新初始化。通过发现租约解析端点的桥每 2 秒检查该租约和绑定的 target：租约消失、过期、宿主 PID 不再存活或 target 从 `documents[]` 移除并持续 30 秒宽限期后，桥会关闭 stdout 并退出，不再驻留后台；宽限期让 App/宿主重启后的重新初始化仍然可用（可用 `--mcp-exit-grace=<秒>` 调整，`0` 表示租约一消失就退出）。`--mcp-url` 显式端点没有自己的租约可观察（仅当恰有同 endpoint 的 live 租约时也监视），只在 stdin EOF 时退出。
- **插件 Hub 的发现与 stdio 目标选择**：启用插件 Hub 后也会写 `mcp/instances/<instance_id>.json` 租约（`kind: "plugin-host"`，`documents[]` 列出每个 live target 的 `target_id`/`name`/`kind`（`ara-document` 或 `capture`）/`host_kind`/`revision`/`view_attached`，另有 `host` 宿主描述）；每 15 秒刷新，禁用时删除，target 出现或关闭时立即刷新。插件包在资源根 `bin/` 携带专用 stdio 桥 `hfs-mcp-bridge`（不依赖 App 安装），插件高级设置里的“复制本地命令配置”指向它，参数为 `--mcp-plugin`。`HiFiShifter --mcp-stdio` 未带 `--mcp-target`/`--mcp-plugin` 时只匹配 App 租约（不会误连插件 Hub）；App 的 `HiFiShifter --mcp-stdio --mcp-plugin` 兼容入口继续可用。`hfs-mcp-bridge --mcp-plugin`（或兼容入口）稳定跟随唯一的插件 target：恰有一个 plugin-host 租约且其只有一个 live target 时连接并自动 `hfs_use_target` 绑定，宿主重启后可重新解析；多个 host/target 或 0 个 target 直接报错并列出 `host`/`target_id`/`name`/`kind`，绝不猜、不回退 App。`HiFiShifter --mcp-stdio --mcp-target=<target_id>`（以及与 `--mcp-plugin` 同用）仍是精确选择：只在插件 Hub 的 `documents[]` 中查找，并从租约注入 endpoint 与 bearer token，不自动换 target。`--mcp-target` / `--mcp-plugin` 不能与 `--mcp-project`、`--mcp-url` 或 `--mcp-token-file` 同用；目标不存在或已关闭时直接报错并列出可用 `target_id`，不会回退到 App 或其他 target。桥接在 `initialize` 成功后自动调用 `hfs_use_target` 把该 MCP 会话绑定到指定 target；若绑定失败则初始化直接报错，且不会把后续请求以未绑定会话转发（避免服务器在只剩一个目标时自动选中别的 target）。该模式需要服务器返回 `Mcp-Session-Id` 的有状态会话。`target_id` 可从 `hfs_list_targets` 或插件 MCP 对话框取得。
- App 的权限开关、允许目录、访问令牌开关、首选端口与“启动 HiFiShifter 时自动启用 MCP”会保存到用户配置 `app_config.json` 的 `ui.mcp`，重启后继续生效；插件只持久化令牌偏好 `ui.mcp.pluginTokenEnabled`。开启自动启动后，每次启动 App 都会按已保存的权限和首选端口启用 MCP。
- 使用官方 Rust SDK `rmcp`。协议实现覆盖 `2025-11-25` 初始化式调用和 `2026-07-28` 每请求元数据调用；`server/discover` 只广告到 `2025-11-25`，让自动协商客户端保留 HiFiShifter 所需的工作区、声库和计划会话状态（显式 2026 请求仍可作无状态单次调用）。
- **插件版 MCP（VST3/ARA/CLAP，v1 受控编辑）**：插件在 DAW 宿主进程内运行一个进程级 MCP Hub（不是每个插件实例一个）。在插件菜单 **选项 → Agent MCP** 中显式启用；默认关闭，访问令牌默认关闭、可在高级设置开启（开启后每次启用生成新的 256-bit token），只监听 `127.0.0.1` 的临时端口，禁用、插件模块卸载或宿主退出即停止（模块卸载时同步停止 Hub 并删除发现租约）。令牌偏好保存在共享配置 `ui.mcp.pluginTokenEnabled`（与 App 的 `tokenEnabled` 分开）；权限与 target 仍是会话级内存状态。一个 DAW 进程内的 target 是已存在的编辑会话：**ARA 文档**（`kind: "ara-document"`，`target_id = doc:{pid}:{document_id}`）或 **Capture 会话**（`kind: "capture"`，`target_id = capture:{pid}:{session_serial}`；`hfs_list_targets` 不会创建会话，Capture 在 `capture_stop` 或打开编辑器后出现）。用 `hfs_list_targets` 列出、`hfs_use_target` 按 MCP 会话绑定一个 target；绝不猜“最近活跃”实例。目标未绑定时若只有一个 target 才自动绑定（`selected_by: "sole"`），多个则返回 `MCP_TARGET_REQUIRED`。目标关闭后返回 `MCP_TARGET_GONE` 且不自动改绑其他 target。权限按 target 授予、默认只读，在插件对话框里可为任意 live target 开启 `edit_document`（ARA：`hfs_edit` 的 `write_curve`、`restore_curve`、`transform_curve`、`set_static` 与仅 mix/algo 字段的 `patch_track`；Capture 另外允许轨道名称/颜色、`set_tempo` 与 `set_param_blocks`；以及 `hfs_settings`、`hfs_notebook`、`hfs_history` 写入）、`control_ui`（`hfs_editor_view`、`hfs_transport`）、`allow_overwrite` 和 `file_roots`。插件 `hfs_edit` 必须带 `expected_revision` 与 `idempotency_key`，不支持 `expected_scope`；宿主/捕获投影拥有的几何、片段、MIDI、工程长度等操作会整批以 `MCP_HOST_CAPABILITY_UNAVAILABLE` 拒绝，绝不半 apply（Capture 的轨道/片段几何由捕获存储投影，不能持久化）。`hfs_history` 在本地历史 target 上支持 Agent 步骤 undo/redo（Capture 恒为本地历史）；DAW 拥有撤销栈时返回 `MCP_HOST_CAPABILITY_UNAVAILABLE`。`hfs_render_preview`（≤30 秒 WAV）、`hfs_export_audio`（`wav`/`mp3`/`flac`，必须显式 `track_ids`；`track_selection` 返回 `MCP_UNSUPPORTED_IN_PLUGIN`）、`hfs_export_midi` 与音高线导出的 `hfs_export_pitch_midi` / `hfs_preview_pitch_midi_export` 已支持，但只覆盖当前 HiFiShifter target 映射的时间线，不是整个 DAW 工程；`split_tracks_dir`、`collect_media_dir`、`project_copy_path`、voicebank 字段以 `MCP_UNSUPPORTED_IN_PLUGIN` 拒绝。输出必须位于当前 target 的 `file_roots` 或插件私有 workspace（`hfs_set_workspace`；默认在每用户本地数据目录的 `mcp-plugin-workspace` 下）；覆盖还需 `allow_overwrite: true` 且请求 `overwrite: true`，源媒体永不覆盖。预览/导出全进程并发为 1，随 MCP 请求取消而中止，不写入当前 target 或撤销栈。工程生命周期、voicebank、计划与 compare 工作流仍为 App-only，返回 `MCP_UNSUPPORTED_IN_PLUGIN`。`hfs_get_context` 在插件里带 `surface: "plugin"`、`target`、`host_capabilities`、`tool_availability`（按 target 计算）、`target_kind`，`scope_revisions` 为 `null`。插件调用审计按宿主 PID 写入用户数据目录的 `mcp/plugin-calls-<pid>.jsonl`（8 MB 轮转，保留一份 `plugin-calls-<pid>.1.jsonl`，不与 App 的 `calls.jsonl` 共写；只记录 tool/session/结果元数据，不含参数全文、token 或音频）。独立 App 的 MCP 功能不受影响，两者不共享 token 或权限。插件资源根（VST3 的 `Contents/Resources`、CLAP 的 `<stem>-resources`）同样携带 `docs/` 与 `skills/` 文档束；插件对话框的“打开 MCP 文档”优先用系统默认应用打开本地 `docs/mcp.md`，缺失时回退到内嵌快速指南。

## 2. 无头命令行 MCP（surface: headless）

没有打开的 App 时，`hifs mcp --stdio` 会用同一个工具契约服务一个文件工程（`surface: "headless"`）：工具名、参数 Schema、错误码与 App MCP 一致（含 `hfs_validate`），权限来自启动参数而不是 App 设置，默认只读。`hfs_get_context.surface == "headless"`，`target` 为 `headless:active`。GUI 专属的 `hfs_transport` / `hfs_editor_view` 返回 `MCP_HOST_CAPABILITY_UNAVAILABLE`；`hfs_wait_ready` 的 `pitch_analysis` 同步完成。完整命令行、批处理与 JSON 信封见 [`docs/headless-cli.md`](headless-cli.md)。

```text
hifs mcp --stdio --project D:/work/song.hshp --allow-edit --workspace D:/work/out
```

## 3. 工具一览

当前共 **29** 个工具（App 与插件共用同一份工具契约；插件 v1 的可用性子集见上文与 `hfs_get_context.tool_availability`）。工具的完整机器 JSON Schema 快照位于 [`docs/schemas/mcp-tools.schema.json`](schemas/mcp-tools.schema.json)（由 `schema_snapshot` 测试强制防漂移）；按工具整理的请求字段、嵌套类型与响应说明见 [`docs/mcp-api-reference.md`](mcp-api-reference.md)。以下参数例子是 **`tools/call.arguments`**，不包含客户端 SDK 包装的 JSON-RPC 字段。

| 工具 | 用途 |
| --- | --- |
| `hfs_list_targets` | 列出当前 MCP 服务可服务的文档目标（App 仅一个；插件每个 live 编辑会话一个：ARA 文档或 Capture 会话），含 `target_id`、`name`、`kind`、`host_kind`、`view_attached`、`permissions`、`revision`、`document_id`、`capabilities_summary`、`bound_sessions`；不猜活跃目标 |
| `hfs_use_target` | 将**本 MCP 会话**绑定到 `hfs_list_targets` 返回的某个 `target_id`（`null` 解绑）；不改其他会话或 target；目标已关闭返回 `MCP_TARGET_GONE` |
| `hfs_get_context` | 当前工程全局 `revision`、按根轨分片的 `scope_revisions`、有效设置与 `app_preferences`、模型状态、GUI 同步状态、会话 `workspace`、权限、活动摘要、`session_id`/会话过期信息、`guide_version`/`guide_root`、`preview_transport: "local_wav_files_only"`、发现目录 |
| `hfs_set_workspace` | 设置/清除/读取当前 MCP 会话的本机输出工作区（试听 WAV 与波形文件）；目录必须位于已授权文件夹或 App 私有输出根内；仅内存绑定，不改工程、撤销栈或播放状态 |
| `hfs_get_edit_capabilities` | 轨道属性、有效调音算法、根轨参数及其单位/范围/门禁（含主音高、子轨虚拟参数与 `track_scope_revision`），以及 `playback_rate_range`、`preview_contracts`、`normalize_contract`、`midi_contract`、`plan_contracts`、`query_contracts`、`wait_contracts` 契约；`summary: true` 返回精简摘要 |
| `hfs_query` | 用 `beat_position` 核对拍位和时值，分页读取 `timeline`/`tracks`/`clips`、`curve`/`static`/`param_blocks`、`settings`、`playback`、`render`、`history`、`notebook`、`ledger`，以及 MIDI Take 的 `midi_take` / `midi_notes` / `midi_expression` 与 `.mid` 文件摘要 `midi_file`；`clips` 默认返回本地波形文件引用而不内联波形或 MIDI 音符数组 |
| `hfs_edit` | 原子批量修改轨道、素材、多候选 Take（`import_candidate_takes`）、曲线（含 `hermite_transition`/`vibrato`/`smooth`）、保留音阶的 Tempo Map、参数块与 MIDI Take（新建/改音符/CC/量化/移调/连奏/音高来源/`.mid` 导入替换/监听设置/挂接与烘焙音高来源）；支持全局 `expected_revision` 或根轨级 `expected_scope`、放置时 `normalize` 与倍率回执 |
| `hfs_wait_ready` | 服务端就绪等待栅栏：按需触发并等待 `pitch_analysis`、`clip_render`、`gui_view` 就绪或超时返回，替代客户端盲目轮询 |
| `hfs_render_preview` | 离线混音并把单个本地 float32 WAV 写到会话/请求工作区或 `output_wav_path`，返回声学指标、绝对路径、字节数、SHA-256 与 `manifest_path`；可选 `include_midi_monitor: true` 叠加 App 同款 MIDI 试听合成（默认关闭、不改工程或导出）；不返回内联音频或 base64 |
| `hfs_notebook` | 读取工程记事本，或无损插入/更新/移除带 `<!-- hfs-agent:start:<id> -->` 围栏的 Agent 审校章节（绝不覆盖人工笔记） |
| `hfs_history` | 使用同一个 App 撤销栈执行 undo/redo，并检查预期 revision；默认只能撤销/重做 Agent 来源步骤，跨人类步骤需要 `allow_human_undo: true` |
| `hfs_transport` | 播放、停止、定位当前 App 工程 |
| `hfs_settings` | 回读默认/有效拉伸配置，或显式设置工程拉伸 override |
| `hfs_editor_view` | 查询或操作实际 GUI 的轨道/素材选择、活动参数、参考轨道、工具模式与时间窗聚焦（`focus_start_sec`/`focus_end_sec`/`seek_playhead`），等待 GUI 回执 |
| `hfs_save_project` | 无对话框保存可重新打开的 `.hshp` 工程副本（`mode: "snapshot_copy"`，不切换当前工程、不清 dirty）；拒绝覆盖已有目标 |
| `hfs_project` | 当前活动工程生命周期：`status`、`new`、`open`、`save`、`save_as`、`import`、`close`；写动作需 `edit_project`，未保存工程需显式 `discard_unsaved=true` 才可丢弃 |
| `hfs_voicebank_open` | 打开并完整校验 v1 音源库（`voicebank.json` + 逐句 WAV / `*.marks.json`），返回 `library_id`、`library_revision`、覆盖/待审统计和全部结构化问题 |
| `hfs_voicebank_query` | 按乐句、读音、元音、类别、前后音、音区、时长、标签与审核状态查询候选，返回锚点/稳定区/F0/上下文试听窗/排序原因 |
| `hfs_plan_arrangement` | 用绝对 WAV 路径与源窗规划切片、共享增益、淡化、音高及表情，支持追加、对听和换样 |
| `hfs_plan_syllables` | 读取目标音节候选，生成绑定库版本与工程版本/作用域的只读拼字计划，支持原生 CV/VCV/CVVC（`mode`/`previous_vowel`/`transition_candidate_id`）、源/工程窗、重叠、淡化/接缝/音高轮廓/按音归一化细调、冲突与替代项；支持 `replace` 按已应用绑定原子换样 |
| `hfs_plan_reference_pitch` | 读取目标/参考根轨的音高曲线，生成只读参考匹配计划：`contour` 逐帧复制参考有效音高（含颤音），`center` 按中位数对齐并保留目标自身起伏；返回 `write_curve` 操作、差异统计与同窗试听提示 |
| `hfs_compare_preview` | 在同一冻结工程快照与时间原点上离线对比参考/现有/候选组，分组写本地 WAV（新 job 目录 + `manifest.json`，可选 `reel.wav`），返回绝对路径、实际参与轨、响度匹配增益、峰值、削波与接缝检查 |
| `hfs_export_audio` | 按显式轨道集合与目标范围导出固定快照音频：`wav`/`mp3`/`flac`（`format` 与扩展名必须一致），可选编码质量、分轨、媒体收集与工程副本；WAV 超过 512 MiB PCM 时自动流式分块导出，MP3/FLAC 仍受 512 MiB 预算；报告缺失媒体、峰值、末字与快照版本 |
| `hfs_voicebank_review` | 读取待审队列/单句标记，或原子发布审核补丁与来源/听审记录；Agent 不可写 `confirmed`，自报听审只标为 `agent_self_report`、不能解锁自动草稿 |
| `hfs_get_guide` | 读取内嵌的 HiFiShifter 工作流指南（`start`/`project-edit`/`midi`/`beat-transcription`/`audition-delivery`/`voicebank`/`voicebank-production`/`computer-use`/`headless`），返回 Markdown、版本与资源 URI，无需仓库 |
| `hfs_export_midi` | 把一个 MIDI Take 或选中的全局音符下标导出为 `.mid`/`.midi` 文件（原子写入授权目录），返回 `snapshot_revision`/`bytes_written`/`sha256`/音符数/时间范围；不修改工程或撤销栈 |
| `hfs_preview_pitch_midi_export` | 只读音高线 MIDI 导出预览：按 `tracks[]` 返回音频覆盖秒数、未覆盖秒数、GAME 窗口数与逐条覆盖；不读音频、不跑推理、不写文件 |
| `hfs_export_pitch_midi` | 把**编辑后的音高线**（不是 MIDI Take）按范围导出为 `.mid`/`.midi`：默认智能分段（有音频处用 GAME 音符边界，其余用经典曲线分段），可选 `segmentation_mode: "legacy"`；返回音符数、GAME/经典计数、警告、字节数与快照版本；不修改工程或撤销栈 |
| `hfs_validate` | 只读校验当前工程或显式 `path` 的 `.hshp`：返回 `ok`/`summary`/`findings[]`（`check_media`/`check_hashes`/`strict`/`for_render`），不修改工程；无头命令行（Headless CLI）的 `hifs validate` 与之同源 |

### 权限与默认只读

权限由用户在 **选项 → Agent MCP** 中设置，Agent 不能通过工具自行扩大权限；修改立即生效。`hfs_get_context.permissions` 返回当前值。`activity` 只描述连接与进行中的调用（`connected_sessions` / `active_calls` / `phase` / `last`）；是否可编辑只看对应 target 的 `permissions`，不再有全局 `activity.mode`。

| 权限 | 默认 | 允许的能力 | 未开启时 |
| --- | --- | --- | --- |
| 只读 | 启用即可 | `hfs_get_context`、`hfs_get_edit_capabilities`、`hfs_get_guide`、`hfs_query` 只读查询、`hfs_wait_ready`、只读的 `hfs_editor_view`、App 私有目录与授权目录中的 preview/waveform 写入 | — |
| `edit_project` | **关闭** | `hfs_edit`、`hfs_history`、`hfs_notebook` 写入、`hfs_settings` 写入、`hfs_voicebank_review` 写入（含 patch 或 audit）、`hfs_project` 的写动作（`status` 除外） | `MCP_READ_ONLY` |
| `control_ui` | **关闭** | `hfs_editor_view` 的写字段、`hfs_transport` | `MCP_UI_CONTROL_DISABLED` |
| `allow_overwrite` | **关闭** | 覆盖已授权目录内已存在的输出文件（还要在调用里显式传 `overwrite: true`） | `MCP_OVERWRITE_DENIED` |
| `file_roots` | 空（仅有 App 私有输出根） | 预览/导出/保存副本/媒体收集/工作区目录、`.mid` 文件读取与导出、voicebank manifest 的读取与写入 | `MCP_PATH_NOT_ALLOWED` |

- 被权限拒绝时不会产生任何副作用：`details.permission` 指明缺少的开关，`details.next_action` 说明去哪里打开。
- 所有文件路径先做绝对路径、`..`、symlink/reparse、Windows ADS 与保留设备名校验，再按规范化路径检查是否位于已授权根（或 App 私有输出根）内。被拒绝的路径返回 `MCP_PATH_NOT_ALLOWED`，`details.allowed_roots` 列出当前可写根。
- 文件写入统一使用同目录临时文件 → 同步 → 原子发布。失败不会损坏已有目标；`overwrite=true` 还需用户开启“允许覆盖已有文件”，并且**永远不能覆盖当前活动工程或任何项目引用的源媒体**。
- 当前会话无法把工作区设到授权根之外；要换目录，请让用户在“允许访问的文件夹”中添加。
- 插件版权限在 **选项 → Agent MCP** 中按 target 授予（每个 target 各自一组开关，默认只读），只保存在宿主进程内存中；重新启用 Hub 或 target 关闭后恢复只读。未开启 `edit_document` 时 `hfs_edit` 返回 `MCP_READ_ONLY`，`details.target_id` 指明目标；每个成功写入都以 `expected_revision` 做整 target CAS，并用 `(session_id,target_id,idempotency_key)` 幂等 ledger 重放原结果。

### 文档、资源与提示词

- `hfs_get_guide` 请求 `{"topic": "start", "format": "markdown"}`（`format` 可省略）。可用 topic（与 `backend/hifishifter-mcp-contract/src/guide.rs` 的注册表一致）：`agent`、`start`、`project-edit`、`midi`、`beat-transcription`、`audition-delivery`、`voicebank`、`voicebank-production`、`computer-use`、`headless`、`cli`、`scripting`。`agent` 是 Headless Agent 协议；`cli` 与 `scripting` 分别是 `hifs` 命令行手册与 flow/steps/vars 脚本指南；`computer-use` 是 Agent 通过语义无障碍树操作界面的指南（键盘模型、精确数值编辑、播报、平台限制）；普通用户不再有独立的「键盘与读屏」菜单页。返回 `topic`、`title`、`format`、`guide_version`、`guide_root`、`resource_uri`、`markdown` 与脚本路径说明；`hfs_get_guide` 内嵌核心指南，不要求访问仓库。
- 安装包在资源根携带完整文档束：`docs/mcp.md`、`docs/mcp-api-reference.md`、`docs/schemas/` 与 `skills/hfs-use/`。Windows 安装器/便携包位于 exe 所在目录，macOS 位于 `HiFiShifter.app/Contents/Resources`，Linux 位于 `/usr/lib/HiFiShifter`（AppImage 内为 `$APPDIR/usr/lib/HiFiShifter`）。完整 skill 文档、脚本和机器 schema 以该本地目录为准；App 的 `hfs_get_context.guide_root` 返回实际存在的 `skills/hfs-use` 路径，Agent MCP 对话框的“打开 MCP 文档”打开本地 `docs/mcp.md`。
- MCP resources：`hifishifter://guide/{topic}`、`hifishifter://reference/mcp`（`docs/mcp.md`）、`hifishifter://reference/mcp-api`（`docs/mcp-api-reference.md`），内容与嵌入的指南同源。
- MCP prompts：`inspect-project-readonly`（只读检查）、`fix-vocal-midi`（按 MIDI 修人声）、`tail-fade-and-audition`（尾音淡化并试听）。
- 工具元数据包含 `title` 与标准 `annotations`（`readOnlyHint`/`destructiveHint`/`idempotentHint`/`openWorldHint`），并提供通用 `outputSchema`。客户端若只显示名称和描述，仍可按本页的说明工作。

### 配置权威

调音与拉伸使用 App 已有配置。自动编排新轨道默认使用 HiFi-GAN；已有轨道的有效算法由根轨设置决定。MCP 不在曲线请求中另设一份声码器，也不自动覆盖人工选择。

当前代码的调音算法/Compose 属于轨道，合成通常按根轨生效；拉伸 override 属于工程并继承 App 默认。`hfs_settings` 会明确返回 `scope=project/app`，不能把它当作某个 clip 的独立拉伸算法。

## 4. 推荐流程

1. `hfs_get_context` 获取 `revision` 与 `workspace` 状态；需要稳定的本机输出位置时调用 `hfs_set_workspace` 指定绝对目录（可选）。
2. `hfs_get_edit_capabilities` 找到目标轨道和参数、合法值范围、依赖，以及 `playback_rate_range`、`normalize_contract`、`plan_contracts`、`query_contracts` 等契约。
3. 用 `hfs_query` 查询需要修改的对象/区间，不反复读取整份工程；`kind=clips` 的波形默认以本地文件引用返回，需要数组时显式传 `include_waveform: true`。
4. 发送一个带 revision、幂等键和操作列表的 `hfs_edit`；导入素材时用可选 `normalize` 按实际放置源窗自动定电平，响应中的 `write_receipts` / `normalization_receipts` 给出倍率回读与归一化回执。
5. 确认写入成功后，查询 `kind=render` 和 GUI/模型状态；编辑提交不等于声音已渲染。
6. 试听用 `hfs_render_preview` / `hfs_compare_preview`：只写本地 WAV 文件并返回绝对路径，不返回内联音频；用 `workspace`、`output_wav_path` 或会话工作区决定落盘位置，可传 `expected_revision` 拒绝过期快照。
7. 人在同一 App 时间线和参数面板中检查、试听和修改。可用 `hfs_editor_view` 选中目标。

### 原子写入、根轨级并发（`expected_scope`）与幂等重试

`hfs_edit` 支持两种乐观并发控制模式（二选一）：

1. **全局 CAS（`expected_revision`）**：校验整份工程的 `revision`（修改全局 Tempo Map、工程长度或跨多条根轨联动编辑时使用）。
2. **根轨级作用域 CAS（`expected_scope`）**：支持真人与 Agent 在不同轨道组上同时编辑而不互相打断：
   - `{"mode": "isolated_new_tracks", "tempo_revision": "..."}`：仅新建独立候选/实验根轨及其内部素材和曲线；即使真人同时在主唱轨调音，只要拍速未变即可零冲突合并。
   - `{"mode": "root_track", "root_track_id": "...", "track_revision": "...", "tempo_revision": "..."}`：仅修改单个目标根轨子树（子轨、Clip、Take、曲线、参数块），提交时仅将该根轨子树原子拼回实时时间线，完整保留真人同期在其他根轨上的改动。

同一请求的网络重试使用**相同的 `idempotency_key` 和完全相同的请求内容**。请求若已完成，会返回原结果并设置 `replayed=true`。相同 key 搭配不同内容会报 `IDEMPOTENCY_CONFLICT`。成功结果按 TTL 保留（30 分钟），不再按 128 条数量驱逐；`hfs_query(kind="ledger")` 返回 `idempotency_ledger`（仅 `idempotency_key`/`session_id`/`age_sec`）与持久化审计 `entries`。幂等缓存不跨进程重启，重启后不要复用旧 key 重放未确认的写入。

收到 `REVISION_CONFLICT` 时重新读取相关状态，重新计算操作并使用新 key；不要无条件覆盖人工编辑。GUI 正在持有撤销分组时可能返回 `EDITOR_BUSY`。

**撤销来源与安全撤销。** Agent 的 `hfs_edit` 检查点带 `source: "agent"` 与可选 `label`（写入 `detail_label`），GUI 撤销历史显示“Agent：…”。`hfs_history` 默认只允许 undo/redo 来源为 `agent` 的步骤；如果下一步是人类或导入来源，返回 `HUMAN_EDIT_WOULD_BE_UNDONE`（`details` 带 `source`/`detail_label`/`at_ms`）。只有先向用户展示该步骤并获得明确确认，才可传 `allow_human_undo: true`；GUI 中的人工撤销不受此限制。`hfs_history` 还接受 `position`（`hfs_query kind=history` 的 `position`）做绝对历史跳转，与 `action` 二选一；越界或等于当前位置返回 `HISTORY_POSITION_INVALID`，目标状态无快照返回 `HISTORY_SNAPSHOT_MISSING`，来源保护相同。

**持久审计。** 所有工具调用（包括只读、失败、权限拒绝）都记录到用户数据目录下的 `mcp/calls.jsonl`（8 MB 轮转，保留一份 `calls.1.jsonl`）；编辑还写入 `mcp/audit.jsonl`（512 条内存环 + 8 MB 轮转）。记录包含 session_id、tool、label、操作 kind 摘要、结果码、耗时、revision 与输出路径摘要，**不包含参数全文、notebook 内容、token 或音频数据**。

## 5. 轨道、素材与批处理

下面的例子创建一条轨道并开启合成，算法沿用 App 默认：

```json
{
  "expected_revision": "<hfs_get_context 返回的 revision>",
  "idempotency_key": "create-lead-001",
  "operations": [
    { "kind": "create_track", "client_id": "lead", "name": "Lead", "compose_enabled": true }
  ]
}
```

`client_id` 是同一批中后续操作可引用的别名。结果的 `created_ids` 返回别名→真实 ID，`created_track_ids` / `created_clip_ids` 也包含复制、切分等操作新建的对象。

轨道操作：

- `create_track`、`patch_track`、`move_track`、`duplicate_track`、`remove_track`。`create_track` 可选初始字段 `compose_enabled` / `muted` / `solo` / `volume` / `color`（默认 false / false / false / 1.0 / 调色板），不必先建轨再 patch。
- patch 支持名称、颜色、静音、独奏、线性音量、Compose 和调音算法；移轨支持顺序和父轨。
- 轨道层级不能形成环。删除轨道沿用 App 的子树/素材删除语义，只移除工程对象，不删除源文件。

素材操作：

- `import_clip`：现有绝对音频路径、轨道、工程起点、源起点、长度和播放倍率。
- `patch_clip`：裁剪、时长、倍率、增益/Item 增益、静音、倒放、循环、颜色和淡化。
- `move_clip`、`split_clip`、`remove_clip`、`duplicate_clips`（可选 `target_track_id` 跨轨复制）、`group_clips`。
- Take 支持 `set_active_take`、`rename_take`、`duplicate_take`、`remove_take`、`pack_takes`、`explode_takes`；还可用 `set_clip_take_reversed` / `set_clip_take_channel_mode` 单独修改某条 Take。可先导入多个版本，再打包为 Take；换样后的几何/调音需按版本边界重新安排。
- 其它 GUI 编辑：`glue_clips`（同轨至少两片，重复 ID 或跨轨会拒绝）、`close_track_gaps`、`replace_clip_source`（新路径必须已授权）、`remove_clip_silence`（复用 GUI 静音检测，省略项沿用 App 上次参数）、`scan_fake_stereo`（**默认 `dry_run: true` 只报告**，显式 `false` 才折叠）、`split_midi_clip_tracks`（会新建根轨，必须用 `expected_revision`）。

例如，在已有轨道导入一段单音：

```json
{
  "expected_revision": "<最新 revision>",
  "idempotency_key": "place-note-001",
  "operations": [
    {
      "kind": "import_clip",
      "client_id": "note",
      "track_id": "<真实轨道 ID>",
      "path": "E:/audio/ka.wav",
      "start_sec": 2.0,
      "source_start_sec": 0.02,
      "length_sec": 0.4,
      "playback_rate": 1.0
    }
  ]
}
```

所有位置是**工程绝对秒**，源起点是**原文件秒**，长度是**工程时长**；有效消费速率由 App 的 clip/Take 模型决定。导入时源窗口不能超出文件。单音库文件名/音素/元音边界的推断由外部处理，不由这个导入接口猜测。

### 播放倍率契约与放置时归一化

`import_clip`、`import_candidate_takes.candidates[]`、`patch_clip`、`hfs_plan_arrangement` 以及 `hfs_plan_syllables` 共用原生 `playback_rate` 范围 `[0.1, 10.0]`（见 `hfs_get_edit_capabilities.playback_rate_range`）。越界值（如 `0.075757`）返回 `INVALID_ARGUMENT`，`details` 含 `field/requested/actual:null/min/max/effective_source/range_source/reason: "playback_rate_out_of_range"`，**不会**静默钳制到 `0.1`。合法且显式写了倍率的 `hfs_edit` 在 `write_receipts[]` 中返回 `{field:"clip.playback_rate", clip_id, track_id, requested, actual, matches_request, effective_source, source_window_sec, reason}`，`actual` 是提交前从候选时间线回读的值。

放置时可在 `import_clip`、`import_candidate_takes.candidates[]`、`hfs_plan_arrangement.units[]` 和 `hfs_plan_syllables.units[]` 传可选 `normalize`：

```json
{ "normalize": { "mode": "peak", "target_dbfs": -1.0, "max_gain": 12.0 } }
```

- `mode`：`peak`（默认，目标默认 -1 dBFS）或 `rms`（目标默认 -18 dBFS）；`max_gain` 默认且最大 16；`allow_attenuation` 默认 true。
- 导入/候选只测量**实际放置的源窗**。计划单元测量**该 unit 所有 part 源窗的并集**一次：同一源文件的重叠/相邻窗先合并，避免 RMS 重复计数；例如整个 k/a 音节（`head`/`vowel`/`tail`）共享一个增益，而不是逐 part 归一化或整句归一化。同一增益应用到该 unit 的所有 part（含 `vc`/`transition`），再乘以显式 `gain`。
- 静音不放大：`gain=1`、`reason: "silence_no_gain"`；超过上限为 `max_gain_clamped`；禁止衰减且需要衰减时为 `attenuation_disabled`；正常为 `normalized`。
- 只把增益存进 clip/take/plan part 的 gain，不改源文件与音源库，不生成持久化的归一化媒体副本，也不会重复叠加。`hfs_edit` 在 `normalization_receipts[]` 返回回执；计划在 `units[].normalization` 返回（`scope:"unit_parts_union"`、`source_windows[] [{path,start_sec,end_sec}]`、`source_window_sec`（单个合并区间或 `null`）、`normalize` 回显、`gain`、`reason`、`unit_gain`、`applied_normalization_gain`）。规格无效返回 `INVALID_ARGUMENT`，计划中则是带 `field_path` 的 `NORMALIZATION_FAILED` 冲突。

### 查询 `kind=clips` 的本地波形

`hfs_query(kind="clips")` 默认**不内联** `waveform_preview` 数组：有缓存波形的 clip 返回 `waveform_preview: null`，并给出 `waveform_preview_file`（本地 SVG 绝对路径）、`waveform_preview_url`、`waveform_preview_json_file`、`waveform_preview_json_url` 与 `waveform_preview_summary {points, max_abs, mean_abs, rms}`；顶层 `meta` 为 `{waveform_preview_storage: "local_file"|"inline", include_waveform, waveform_dir, notes}`。文件落在会话工作区的 `waveforms/`（未配置时为临时回退目录），按 clip 内容哈希命名。仅当显式传 `include_waveform: true` 才返回旧的内联浮点数组（`meta.waveform_preview_storage="inline"`）。`fields` 投影始终保留 `id`，拒绝未知字段；可用字段包括上述 `waveform_preview_*` 名称。此前 349 条记录各带 `waveform_preview`、单次响应约 27.4M 字符的问题因此得到解决。

### 元音伸缩与交叉淡化

Agent 可以在一批操作中导入同源的两段 clip，分别设置源窗/倍率，并设置左段淡出、右段淡入。拉伸算法仍由 App 设置决定。

中间必须有真实重叠，两侧 fade 使用同一个**工程秒重叠宽度**，同时检查 auto fade 是否覆盖 manual fade。不是各写一个源域 handle 时长，也不是让两个零间隙片段分别淡出/淡入。

若目标元音的拍线为 `A`，交叉淡化宽度为 `F`，左段源时长为 `Lsrc`，右段源时长为 `Rsrc`，目标音符时长为 `D`，当前实现推荐：

```text
左段起点 = A + F - Lsrc
左段 fade-out = F
右段起点 = A
右段工程时长 = D
右段 playback_rate = Rsrc / D
右段 fade-in = F
```

相邻音符属于同一连续乐句时，可以先缩短前一个元音，使后一个辅音有清晰的进入空间；保留的重叠只用于交叉淡化。若中间存在休止或乐句边界，不要用滑音或淡化跨过休止。

当前 MCP 提供这些可组合编辑原语，不替外部 CLI 自动检测稳定元音、选择同音版本或解析 UST。

### MIDI Take

MIDI clip 是本地 Take 的内容（`midi_take`），不是音频源：可以用 MCP 创建、读取和编辑，但它不参与 `hfs_render_preview` / `hfs_export_audio` 的音频合成（试听合成只在 App GUI 的监听路径里）。

先读 `hfs_query(kind="midi_take", clip_id="...")`（可带 `take_id`；省略 = active take）：返回 `content_hash`、`note_count`、`expression_count`、`length_sec`、`pitch_source`、`pitch_target`、`expression_round_trip` 等元数据。`midi_notes` / `midi_expression` 各自按 `offset` / `limit`（默认 100，最大 500）分页；每条 `notes[].index` / `events[].index` 都是按内核规范化排序后的**整份快照全局下标**（不是页内下标）。`kind=clips` 现在会剥掉 `midi_note_data` / `midi_take_note_data`，请用这两个分页查询读音符/CC。

创建一个 MIDI Clip（与同一批里其他操作一样只占一个 undo 步）：

```json
{
  "expected_revision": "<revision>",
  "idempotency_key": "create-midi-1",
  "operations": [{
    "kind": "create_midi_clip",
    "client_id": "lead-midi",
    "track_id": "<track_id>",
    "start_sec": 0.0,
    "length_sec": 4.0,
    "name": "Lead",
    "notes": [
      {"start_sec": 0.0, "end_sec": 0.5, "note": 60.0, "velocity": 100, "channel": 0}
    ],
    "expression": [
      {"time_sec": 0.25, "kind": {"type": "control_change", "channel": 0, "controller": 64, "value": 127}}
    ],
    "pitch_source": {"channels": 65535, "flatten": "highest", "fill_gaps": false}
  }]
}
```

`pitch_source` 出现即启用并采用给定规则；省略则是普通 MIDI 内容（试听默认开）。`client_id` 映射到 `created_ids`；响应的 `midi_receipts[]` 给出每个 MIDI 操作后的 `clip_id`/`take_id`/`content_hash`/`note_count`/`expression_count`/`length_sec`/`pitch_source`。

编辑一个 Take（`expected_content_hash` 必须来自上面的查询）：

```json
{
  "kind": "edit_midi_take",
  "clip_id": "<clip_id>",
  "take_id": "<optional_take_id>",
  "expected_content_hash": "<content_hash>",
  "ops": [
    {"kind": "insert_notes", "notes": [{"start_sec": 1.0, "end_sec": 1.5, "note": 62.0, "velocity": 100, "channel": 0}]},
    {"kind": "update_notes", "updates": [{"index": 0, "note": {"start_sec": 0.0, "end_sec": 0.4, "note": 61.0, "velocity": 110, "channel": 0}}]},
    {"kind": "set_length", "length_sec": 4.0},
    {"kind": "set_name", "name": "Lead"}
  ]
}
```

- `ops.kind` 支持 `insert_notes` / `remove_notes` / `update_notes` / `replace_notes` / `set_expression` / `set_length` / `set_name`；`update_notes` 是**整条音符替换**，`replace_notes` 与其它音符增删改互斥。`set_expression` 是整表替换（先读 `midi_expression`）。
- **时间域**：音符、表情、`length_sec` 全是 Take **源域秒**，不是工程秒；`clip.start_sec` 是放置位置，`clip.length_sec` 是片段矩形。改片段宽度用 `patch_clip`；改内容长度不会移动片段。
- 下标相对 `expected_content_hash` 对应同一份规范化快照；过期哈希返回 `MIDI_CONTENT_CONFLICT`（`details.current_content_hash`）且整批不写。缺 Clip/Take、非 MIDI Take 分别是 `CLIP_NOT_FOUND` / `TAKE_NOT_FOUND` / `NOT_A_MIDI_TAKE`。

下例只调整音高来源的开关与规则，保留音符的静音状态。关闭来源时可单独传 `enabled: false` 保留规则。

```json
{
  "kind": "set_midi_pitch_source",
  "clip_id": "<clip_id>",
  "expected_content_hash": "<content_hash>",
  "enabled": true,
  "options": {"channels": 1, "flatten": "lowest", "fill_gaps": true}
}
```

`channels` 的 bit i 对应 channel i（`0xFFFF` = 全部）；可选的 `keep_indices` 会重写整份音符的静音状态，列表内取消静音，列表外静音，状态改变时 `content_hash` 随之变化。下标越界整笔拒绝。只改 `enabled`/`options` 时内容哈希可不变，但项目 `revision` 与 `committed` 仍会推进（fingerprint 覆盖 MIDI 状态，不只看内容哈希）。

量化 / 移调 / 连奏是独立的原子操作，每次取最新的 `expected_content_hash` 和全局下标。`selection` 省略时处理全部音符。下面是三种可单独放入 `operations` 的示例，量化网格从 Take 源零点起算。

```jsonl
{"kind": "quantize_midi_take", "clip_id": "...", "expected_content_hash": "...", "grid_sec": 0.125, "target": "both", "strength": 0.8, "selection": [0, 1]}
{"kind": "transpose_midi_take", "clip_id": "...", "expected_content_hash": "...", "semitones": 2}
{"kind": "legato_midi_take", "clip_id": "...", "expected_content_hash": "...", "mode": {"type": "fixed_length", "length_sec": 0.2}}
```

预算：每个 `edit_midi_take.ops` 1..64 条；每个 `hfs_edit` 批次合计 MIDI 音符写入最多 4096 条、表情事件 4096 条且序列化字节最多 262144；查询页上限 500。`.mid` 文件上限 64 MiB、最多 256 轨、每文件最多 200000 个音符和 1000000 个表情事件；导入/替换同样受每批写入预算限制。超限返回 `MCP_RESOURCE_LIMIT`，`details.reason="midi_budget_exceeded"` 并带 `scope/requested/limit`；全部在写入前检查，不会部分提交。

### MIDI 文件（`.mid` / `.midi`）读写

`.mid` 文件访问必须在用户授权文件夹或 App 私有根内，否则返回 `MCP_PATH_NOT_ALLOWED`。

1. **摘要**：`hfs_query` 传 `{"kind":"midi_file","path":"<绝对 .mid/.midi>"}`。返回 `file_size_bytes`、`track_count`、`note_count`、`initial_bpm`、`has_tempo`、`duration_sec`、`ticks_per_beat`、`is_smpte`、tempo/拍号/调号计数、最多 256 项的 `tempo_events_preview` 与 `tracks[]`（每轨 `index`/`name`/`note_count`/`min_note`/`max_note`/`channel_mask`/`has_cc`/`has_pitch_bend`/`length_sec` 等）。**不内联音符数组**。
2. **导入**：`hfs_edit.operations` 使用 `import_midi_take`：

```json
{
  "kind": "import_midi_take",
  "client_id": "melody-file",
  "path": "E:/midi/melody.mid",
  "track_id": "<track_id>",
  "start_sec": 0.0,
  "track_indices": [1],
  "merge_tracks": true,
  "note_bpm_mode": "midi",
  "as_pitch_source": false,
  "name": "Melody"
}
```

   `as_pitch_source` 是**必填的显式布尔值**：`true` 把导入 Take 直接作为音高来源（启用默认规则、关闭监听）；`false` 仅导入数据（开启监听）。不沿用 GUI 的隐式默认。`note_bpm_mode` 可选 `midi`（保留文件速度图，默认）/ `project`（缩放到工程 BPM）/ `specified`（配 `specified_bpm`）。`merge_tracks` 默认 true 合并为一条 Take；`false` 时多轨拆成多个 Clip，后续轨会新建根轨（`expected_scope=root_track` 会拒绝）。`close_leading_gap` 省略时沿用 `as_pitch_source`；`track_indices` 省略时选择所有含内容的轨道。成功响应 `created_ids[client_id]`、`created_clip_ids` 与 `midi_receipts[]`。
3. **替换**：`replace_midi_take` 用 `expected_content_hash` 锁定目标 Take（可带 `take_id`；省略为 active），从新文件替换内容并保留目标的 `pitch_source` 与 `preview` 设置。哈希过期返回 `MIDI_CONTENT_CONFLICT` 且整批不写；成功回执的 `previous_content_hash`/`content_hash` 可核对。
4. **导出**：独立工具 `hfs_export_midi`（不是 `hfs_edit` 操作）：`clip_id`、可选 `take_id`/`note_indices`/`expected_revision`、`output_path`（`.mid`/`.midi`）、`overwrite`。`note_indices` 使用 `midi_notes` 返回的全局下标；省略导出全部。它不修改工程或撤销栈，返回 `snapshot_revision`、`bytes_written`、`sha256`、`note_count`、`start_sec`、`end_sec` 与 `selected_note_indices`。已有目标默认拒绝（`MCP_OVERWRITE_DENIED`）。
5. **监听设置**：`set_midi_preview`（`clip_id`、`enabled`，可选 `gain_db`/`timbre`=`triangle|saw|soft_sine`/`polyphony`/`channels`）只改 App 试听设置，不改变导出/渲染音频；`content_hash` 可不变，`preview` 可在 `midi_take` 与 `midi_receipts[]` 中回读。
6. **挂接与烘焙**：`attach_midi_pitch_source`（`clip_id` 目标音频 Clip、`source_clip_id` 带 `pitch_source.enabled` 的 MIDI Clip、可选 `take_id`、`options{channels,flatten,fill_gaps}`）把来源音符写入目标 Take 并设置 `pitch_target`（来源出处），同时关闭该 Take 试听。`bake_midi_pitch_source`（`source_clip_id`、可选 `take_id`、`expected_content_hash`、`target`=`same_track|new_track_above|new_track_below`（默认 `new_track_below`）、`name`）把派生行烘焙为新的独立 Clip/Track；回执含真实的 `created_clip_ids`/`created_track_ids`。`target` 新建轨道时只能使用 `expected_revision`（root_track scope 只允许 `same_track`）。

当前仍不提供宿主 MIDI item、MIDI 剪贴板、从源文件重新分轨的 `split_midi_clip_tracks` 等价操作，也不把 MIDI 监听合成进 `hfs_render_preview`/`hfs_export_audio`（MIDI 是数据，试听请用 App 监听或用 `midi_notes`/`midi_expression` 数据核验）。

### 音高线导出 MIDI（不是 MIDI Take）

`hfs_export_midi` 只导出 MIDI Take；**编辑后的音高线（参数帧）** 用另一对工具，走与 App「导出为 MIDI」弹窗相同的内核路径。

1. 先读 `hfs_query(kind=clips)` / `tracks` 组装范围：每个 `tracks[]` 项是工程绝对秒的 `{track_id, root_track_id, name?, start_sec, end_sec, clip_id?}`。Compose 根轨按 `root_track_id` 去重时不带 `clip_id`；非 Compose 轨道用 `clip_id` 作为曲线回退。
2. `hfs_preview_pitch_midi_export`（只读）：传 `tracks`，返回 `game_available`、`game_unavailable_reason`、`total_sec`、`audio_covered_sec`、`audio_uncovered_sec`、`game_window_count`、`game_unit_count`、`legacy_unit_count` 与逐条 `tracks[]`。它不读音频、不跑 FCPE/GAME、不写文件，用来决定是否改走 `legacy`。
3. `hfs_export_pitch_midi`：同样的 `tracks` 加 `output_path`（授权根内绝对 `.mid`/`.midi`）、可选 `segmentation_mode`（`auto` 默认；`legacy` 不读音频）、`export_slides_as_pitch_bend`（默认 false；关闭时不写任何弯音轮，含灵敏度 RPN）、`move_export_region_to_start`（默认 false；开启时导出范围从 tick 0 开始并重定基速度图）、`overwrite`、`expected_revision`。返回 `snapshot_revision`、`output_path`、`bytes_written`、`sha256`、`note_count`、`game_note_count`、`legacy_note_count`、`game_window_count`、`fallback_range_count`、`warnings[]`、`elapsed_ms`。
4. 导出是纯读：不写 `take.syllable_analysis` / `game_block_baseline`，不改工程、撤销栈或 dirty 状态。`warnings[].code` 可能是 `GAME_MODEL_UNAVAILABLE`、`GAME_ANALYSIS_FAILED`、`GAME_EMPTY_SEGMENTATION`、`GAME_SKIPPED_PITCH_SOURCE`、`GAME_PITCH_RANGE_CLAMPED`；有 warning 仍可成功导出（该段已回退经典曲线分段）。
5. 无音频覆盖、MIDI 音高来源（`pitch_source_notes`）或 GAME 模型不可用时，`auto` 会自动回退经典曲线分段；`legacy` 的输出与旧版一致。MIDI Take、MIDI 编辑器与 `hfs_export_midi` 不受影响。

## 6. 参数曲线、调音与参数块

查询区间曲线：

```json
{
  "kind": "curve",
  "track_id": "<真实轨道 ID>",
  "param": "pitch",
  "start_frame": 400,
  "frame_count": 100
}
```

`track_id` 是规范字段；`kind=curve/static/param_blocks` 在省略 `track_id` 时也接受 `root_track_id` 作为根轨别名（仅根轨），两者都给时以 `track_id` 为准。两者都缺返回 `INVALID_ARGUMENT`，`details` 含 `missing_fields`、`target_root_track_id` 与 `example`。`hfs_wait_ready` 仍使用 `root_track_id`（音高分析）或 `track_ids`。

以返回的 `frame_period_ms` 为准；当前为 5 ms，因此 frame 400 对应工程 2 秒。响应始终包含 `orig`、`edit`、`edited` 三个数组：`orig` 是原线，`edit` 是解析后的编辑线，`edited` 是逐帧显式编辑掩码（Compose 关闭时也存在但为空数组 `[]`，不是布尔值）。另含 `analysis_pending`、`compose_enabled`、`empty_reason`（如 `compose_disabled`、`empty_curve_range`）、`target_track_id`、`track_id_alias_used`。观察 `analysis_pending` 和模型状态，缺少音高分析时先等待 App 分析。

参数包括主音高、`volume/pan/dyn`、当前算法的共振峰/气声/张力/怒音等曲线、静态枚举，以及子轨音分差、音阶度数差、共振峰差。通过能力工具读取完整 ID 和单位，尤其不要混淆 MIDI 半音、cents、scale steps、线性增益和绝对动态电平。

编辑操作：

| operation.kind | 语义 |
| --- | --- |
| `import_candidate_takes` | 一步导入 1–16 个排序候选窗口并自动打包为同一 Clip 的多条命名 Take（第 1 项为当前激活 Take，供人工按 `T`/`Shift+T` 原位盲听切换） |
| `write_curve` | 从 `start_frame` 连续写 values，区间之外保持原状；帧期、逐帧语义、区间外不变与 200000 帧上限以 `hifs describe --operation write_curve` 的 `field_notes` 为准 |
| `restore_curve` | 指定帧区间恢复基线，取消显式编辑 |
| `set_static` | 设置描述符中列出的静态枚举值 |
| `transform_curve` | 指定工程秒区间，应用 `contour` 多控制点曲线、`hermite_transition`、`ramp`、`shift`、`shift_to_note`、`flatten_to_note`、`vibrato` 或 `smooth`；`contour` 默认以平滑 S 曲线连接锚点，也可逐段指定直线 |
| `set_tempo` | 更新 Tempo Map；省略 `scale` 时自动继承同位置既有音阶（不会冲掉子轨度数差所需的音阶），也可显式传 `scale` 或 `clear_scale: true` |
| `set_param_blocks` | 以查询得到的 schema 替换根轨参数块布局；与曲线写入可放在同一事务 |

参数块使用当前 App 的 `ParamBlockEditSet` v2 契约。先查询：

```json
{
  "kind": "param_blocks",
  "track_id": "<根轨或子轨 ID>"
}
```

返回的 `layout` 是可写权威，核心结构为：

```json
{
  "schemaVersion": 2,
  "revision": 3,
  "blocks": []
}
```

`view` 是由当前时间线与 `layout` 派生出的只读显示结果，不能作为写回值。修改时提交完整 `layout`；`revision` 必须来自最近一次查询，MCP 会在事务中生成下一 revision。块中的 Take 成员使用源域时间，不能写成固定的工程绝对帧，具体字段以 `hfs_query(kind=param_blocks)` 的实时返回为准。

例如，把 2.0–2.4 秒的有声音高拉平到 C4：

```json
{
  "expected_revision": "<最新 revision>",
  "idempotency_key": "tune-note-001",
  "operations": [
    {
      "kind": "transform_curve",
      "track_id": "<真实轨道 ID>",
      "param": "pitch",
      "start_sec": 2.0,
      "end_sec": 2.4,
      "transform": { "mode": "flatten_to_note", "target_midi": 60.0 }
    }
  ]
}
```

`shift_to_note` 根据该区间原线的有声音高中位数移到目标音高，保留起伏；`shift` 在当前编辑线上加参数单位的 amount（pitch 的 1.0 为半音）。拉平/平移音高会保留无声帧；缺少可靠原线返回 `ANALYSIS_PENDING` 或 `PITCH_UNAVAILABLE`。`include_unvoiced: true` 可显式写入区间内全部帧（默认 false；字段说明见 `hifs describe --operation transform_curve`）。`vibrato.depth` 使用参数原生单位：pitch 为 MIDI 半音（1.0 = 100 cents，范围 0–12，与 UI 的 ±1200 cents 对齐），其他参数 0–2400；`rate_hz` 为 Hz（0.1–30），`phase_deg` 为度，`attack_sec` / `release_sec` 为秒。

曲线属于根轨，不是独立 clip 效果。同根下多个 clip 的重叠会共享一份目标线；不同目标音高需要分配独立根轨，不能靠两个子轨获得两份独立主音高曲线。子轨差值参数则通过其专用 ID 操作。

Compose 和分离开关等门禁会在能力工具中给出 `disabled_reason`。例如，需要气声/张力时先显式启用 `breath_enabled`，并确认 HNSEP 依赖；MCP 不暗中改开关。参数块只是边界布局，创建块本身不等于改变声音，需要同时写对应曲线。

AI 画旋律、气声或张力曲线时，优先用 `contour` 描述关键控制点，不必生成每 5 ms 一个数值。`shape_to_next` 可选 `smooth_step` 或 `linear`，省略时使用平滑 S 曲线。例如，先下行、再滑向高音、最后回落：

```json
{
  "kind": "transform_curve",
  "track_id": "<根轨 ID>",
  "param": "pitch",
  "start_sec": 2.0,
  "end_sec": 2.6,
  "transform": {
    "mode": "contour",
    "points": [
      { "time_sec": 2.0, "value": 60.0 },
      { "time_sec": 2.18, "value": 59.4 },
      { "time_sec": 2.42, "value": 62.2, "shape_to_next": "linear" },
      { "time_sec": 2.6, "value": 60.0 }
    ]
  }
}
```

`start_sec` / `end_sec` 要与首尾控制点时间一致。对 pitch，曲线只写入有声帧，保留无声帧；`include_unvoiced: true` 可显式写入全部帧（默认 false）；气声音量和张力按各自参数单位与范围写入。若算法能力返回 `breath_enabled` 静态参数，先在同一批编辑中以 `set_static` 设为 `1`，再绘制 `breath_gain` 或 `hifigan_tension`。`write_curve` 仍适用于需要逐帧精确值的情况。

试听只产出本地 WAV 文件：`hfs_render_preview` 与 `hfs_compare_preview` **绝不**返回 `audio_base64` 或 MCP `audio/wav` 内容块，`include_audio` 仅因兼容旧客户端而被接受并忽略；传 `true` 会在 `warnings` 中追加 `include_audio_ignored_local_files_only`。输出位置三选一：请求级 `workspace: {directory, request_id?, reel?}`（每次在目录下新建服务端命名的 `job-<request_id|uuid>` 目录，写 `preview.wav` / 分组 `01.wav`… 与 `manifest.json`，`reel: true` 时 compare 还写按请求顺序以 250 ms 静音串接的 `reel.wav`）、显式 `output_wav_path`（绝对 `.wav`，与 `workspace` 互斥；compare 单组用该路径、多组为 `<stem>__<sanitized group_id>.wav`），或两者都不传时落到会话工作区 `previews/`（未配置时为 App 私有输出根，见 `hfs_get_context.workspace.effective_root`）。所有输出必须位于用户授权根目录或 App 私有根内；相对路径、`..`、symlink/reparse、Windows ADS 与保留设备名被拒绝（`MCP_PATH_NOT_ALLOWED`）。响应给出实际绝对 `output_wav_path`/`groups[].path`、`bytes`/`bytes_written`、`sha256`、`frames`、`sample_format: "wav_float32"`、`local_file: true` 与 `manifest_path`；compare 组还有 `reel_start_frame`。已有文件默认拒绝覆盖（`MCP_OVERWRITE_DENIED`）；显式 `overwrite: true` 还需用户开启“允许覆盖已有文件”，并且永远不能覆盖当前工程或源媒体。写入使用同目录临时文件与原子发布。`expected_revision` 不匹配返回 `REVISION_CONFLICT`。旧的内联 2.5 MB 上限已移除。

`hfs_render_preview` / `hfs_compare_preview` 的资源上限：单个预览窗（含留白）最多 30 秒；`hfs_compare_preview.groups` 最多 16 组；渲染 PCM 总量上限 512 MiB（`MCP_RESOURCE_LIMIT`，details 给出 requested/limit）。`hfs_export_audio` 的 WAV 超过 512 MiB PCM 时自动分块流式导出（最终 WAV 不受限）；MP3/FLAC 仍受 512 MiB 预算；`track_ids`/`phrase_ids` 等 ID 数组最多 256 项。

### 会话工作区（`hfs_set_workspace`）

- 每个 MCP 会话在内存中保存一个本机输出目录；`{"path": "E:/work/hfs-session"}` 会创建并规范化（canonicalize）绝对目录，但必须位于已授权文件夹或 App 私有输出根内，否则返回 `MCP_PATH_NOT_ALLOWED`。`{"clear": true}` 只解除绑定、不删除已写文件，两者都省略为读取状态。返回 `ok`、`configured`、`path`（未配置为 `null`）、`effective_root`、`preview_dir`、`waveform_dir`、`undoable: false`、`local_file_only: true`。`hfs_get_context` 也带同一 `workspace` 状态。
- 未配置时 `effective_root` 为 App 的每用户私有数据目录下的 `mcp/workspace`（`hfs_get_context.workspace.effective_root` 返回实际路径），其 `previews/` 与 `waveforms/` 为默认输出目录。会话工作区不影响工程、撤销历史或播放状态。

## 7. 视图、播放、渲染与保存

选中轨道并切到音高面板：

```json
{
  "selected_track_id": "<真实轨道 ID>",
  "active_param": "pitch",
  "tool_mode": "select"
}
```

这是 `hfs_editor_view` 的参数。省略所有字段即读取实际 GUI 状态；窗口未响应返回 `VIEW_UNAVAILABLE`，人工手势期间返回 `VIEW_BUSY`。支持轨道/素材选择、活动参数、参考根轨、`select/draw/line/vibrato` 工具，以及通过 `focus_start_sec` / `focus_end_sec` / `seek_playhead` 将时间线视口与播放头直接聚焦到目标乐句；不提供坐标式鼠标操作。

### 等待栅栏、离线试听自检与记事本移交

1. **等待异步分析或合成完成（`hfs_wait_ready`）**：
   提交导入或曲线修改后，直接调用 `{"targets":["pitch_analysis","clip_render"],"track_ids":["<轨道ID>"],"timeout_ms":8000}`，无需在客户端循环 sleep 轮询。
2. **听觉与声学指标自检（`hfs_render_preview`）**：
   调用 `{"start_sec":1.0,"end_sec":5.0,"track_ids":["<轨道ID>"],"expected_revision":"<revision>","workspace":{"directory":"E:/work/listen","request_id":"phrase1"}}`（或传 `output_wav_path`）离线混音导出局部预览；读取返回的 `output_wav_path`（绝对本地路径）、`sha256`、`frames`、`manifest_path` 在本地试听，并读取 `metrics`（`peak_dbfs`、`rms_dbfs`、`clipped_samples`、`internal_silent_dropout_count`、`boundary_checks[].click_suspect`）客观核验是否存在破音、静音断洞或拼接咔哒声。传 `include_midi_monitor: true` 时会把 App 同款 MIDI 监听合成叠加进预览，并在响应中返回 `include_midi_monitor` 与 `midi_monitor_clip_ids`；默认关闭，且不会影响 `hfs_export_audio` 或工程。
3. **工程记事本协同移交（`hfs_notebook`）**：
   使用 `{"action":{"kind":"upsert_agent_section","section_id":"review-phrase-01","title":"待人工复核音符","markdown_body":"..."}}` 将 OOV、跨 take 拼接说明与时间戳写入工程内置记事本的受控围栏区，不会改动围栏外的人工笔记。

播放使用 `hfs_transport`，例如 `{"action":"play","position_sec":2.0}`，停止为 `{"action":"stop"}`，定位为 `{"action":"seek","position_sec":2.0}`。

查询 `hfs_query` 的 `kind=render` 获取当前 clip 的 Pending/Rendering/Ready/Failed 状态、错误、模型状态和自动后台渲染开关。`NotRequired` 表示不需要合成，`NotObserved` 表示尚无可用结论，不应把它们当作一次 HiFi-GAN 渲染成功。App 自动后台渲染关闭时可通过正常播放触发准备。

`hfs_get_context.gui_revision` 只确认时间线快照被 GUI 采纳；它不证明参数窗口所有异步数据或音频渲染都完成。MCP 修改会触发正常的时间线和参数刷新，人工拖动期间延后采纳快照。

`hfs_save_project` 参数：

```json
{
  "expected_revision": "<最新 revision>",
  "path": "E:/projects/agent-arrangement.hshp"
}
```

它原子写出新的可编辑工程副本，返回 `saved_revision`、`current_revision`、`mode: "snapshot_copy"`、`includes_undo_history: false`、`active_project_path`、`active_project_dirty` 与 `next_action`。**当前是 snapshot_copy**：不切换当前工程路径、不清除当前工程 dirty、不包含撤销历史、不收集/复制源音频；工程使用现有媒体路径。常规保存、另存、媒体收集/打包继续使用 App 原有功能。目标必须在已授权目录内；目标已存在时拒绝覆盖，磁盘错误不会留下伪装成完整工程的半写文件。

工程副本可用 App 正常打开，继续查看素材、轨道设置和曲线；预览音频不替代工程文件。

**真正保存/切换当前工程用 `hfs_project`**（需要 `edit_project`）：

- `{"action":{"kind":"status"}}` 读取当前工程元数据；`new`/`open`/`close` 在工程 dirty 时必须显式传 `discard_unsaved: true`（先向用户确认），否则返回 `PROJECT_DIRTY`。
- `save` 只保存到当前工程已有路径（无路径时提示 `save_as`）；`save_as` 传入授权目录内的绝对路径并切换活动工程（覆盖已有文件还需 `allow_overwrite` 与 `overwrite: true`）。
- `open` 的路径必须已授权；遇到比当前 App 更新的工程文件返回 `REVISION_CONFLICT`，只有用户确认后才可 `force: true`。
- `import` 把另一份 `.hshp` 以一步可撤销的 Agent 来源操作导入当前时间线；不会替换当前工程。
- `hfs_project` 与 `hfs_save_project` 不同：前者操作当前活动工程，后者只写 snapshot copy。

## 8. 拉伸设置与错误处理

读取 `hfs_settings`：`{"change":{"action":"read"}}`。

显式设置工程 override 示例：

```json
{
  "change": {
    "action": "set_project_stretch",
    "expected_revision": "<最新 revision>",
    "algorithm_override": "signalsmith",
    "hifigan_mel_stretch_override": false
  }
}
```

这表示用户明确要求改变工程设置；普通编排不调用此写操作。两个 override 字段是完整目标配置，`null` 表示继承 App 默认；选择包括 signalsmith/soundtouch/linear。此操作与 App 原有设置行为一致，不进入时间线 undo，回复会标明 `undoable=false`。

常见稳定错误码：

- `REVISION_CONFLICT`：读取新状态并重新规划。
- `IDEMPOTENCY_CONFLICT`：同一 key 的内容被改动，应使用新 key。
- `INVALID_ARGUMENT`、`TRACK_NOT_FOUND`、`CLIP_NOT_FOUND`：检查 ID、范围、单位和路径；倍率越界（`playback_rate_out_of_range`）、`normalize` 规格/测量无效、查询缺必填字段等也返回它，按 `details` 修正。参数反序列化失败同样是结构化 `INVALID_ARGUMENT`，`details.field_errors[]` 带 `path`/`message`，并有 `hint`/`retryable:false`。
- `PARAM_NOT_SUPPORTED`、`PARAM_DISABLED`：查询当前算法描述符和依赖。
- `ANALYSIS_PENDING`、`PITCH_UNAVAILABLE`：等待分析或核对音频/模型，不能用零音高补齐。`PITCH_UNAVAILABLE` 的 `details.reason` 是 `no_voiced_source_pitch`，并带 `track_id` / `param` / `start_sec` / `end_sec`；有可修复时给出 `ask_user` remedy，无可修复时 `remedies: []`。
- `EDITOR_BUSY`、`VIEW_BUSY`、`VIEW_UNAVAILABLE`：完成当前交互或恢复 App 窗口后重试。
- `SAVE_FAILED`：检查目录/空间/已有目标，当前工程编辑仍保留。
- `VOICEBANK_SCHEMA_INVALID`、`MEDIA_HASH_MISMATCH`、`MARK_REFERENCE_INVALID`：检查 v1 清单、WAV 字节哈希、层引用与字段路径；校验错误会一次返回全部问题。
- `REVIEW_REQUIRED`：候选尚未确认或 Agent 试图写 `confirmed`/缺少听审记录；读取待审队列或等待制作人确认。
- `INSUFFICIENT_PREROLL`、`NO_STABLE_REGION`、`PLAN_STALE`：调整工程锚点/样本或重新查询、重新规划；计划过期后不要提交旧 `plan_id`；`replace` 的源计划未在本会话成功应用或绑定 clip 已被删除同样返回 `PLAN_STALE`。
- `MCP_READ_ONLY`、`MCP_UI_CONTROL_DISABLED`：当前权限不允许（`details.permission` 指出缺少的开关）。请用户在 **选项 → Agent MCP** 中打开对应权限后，用新 revision 重试。
- `MCP_PATH_NOT_ALLOWED`：路径不在已授权文件夹/App 私有根内，或是相对路径、`..`、symlink/reparse、Windows ADS/保留设备名；`details.allowed_roots` 给出允许的根。
- `MCP_OVERWRITE_DENIED`：目标已存在但没有 `overwrite: true`，用户未开启“允许覆盖已有文件”，或目标是当前工程/源媒体。
- `MCP_RESOURCE_LIMIT`：超出资源预算；`details` 给出 `requested`/`limit`/`scope`，MIDI 相关还带 `details.reason="midi_budget_exceeded"`。
- `MCP_BUSY`、`MCP_CANCELLED`：服务忙或请求被取消（客户端取消/停止 MCP）；确认是否已提交后再决定是否用同 key 重放。
- `SESSION_EXPIRED`：会话空闲超过 TTL（30 分钟）已过期；重新调用 `hfs_get_context` 并重新打开库、重新规划。
- `HUMAN_EDIT_WOULD_BE_UNDONE`：Agent 的 undo/redo 会跨过人类或导入步骤；先向用户确认，再传 `allow_human_undo: true`。
- `PROJECT_DIRTY`：`hfs_project` 的 `new`/`open`/`close` 会丢弃未保存工程；先保存，或在用户明确确认后传 `discard_unsaved: true`。
- `MCP_UNAUTHORIZED`、`MCP_FORBIDDEN`：HTTP 401（仅在开启访问令牌时，缺少/错误 token，带 `WWW-Authenticate: Bearer`）或 403（Host/Origin 等）。这两类 HTTP 响应也有结构化 JSON 错误体。

领域失败用 MCP `isError=true` 和结构化 `ok=false/code/message/details` 返回；工具参数反序列化失败也是同一信封（`INVALID_ARGUMENT`，`details.field_errors[]`、`hint`、`retryable:false`）。HTTP 401/403 同样返回结构化 JSON。不要仅凭 HTTP 200 或“听到原声”判断编辑和调音已经完成。

## 9. 普通 WAV 编排与音源库拼字

### 文件与显式切片

普通单音、连续录音、其他格式的标注以及工程片段引用的原始 WAV 都可直接使用 [`hfs_plan_arrangement`](mcp-api-reference.md#514-hfs_plan_arrangement)。外部标注先换算为文件秒，详见[普通音源与 oto.ini](../skills/hfs-use/voicebank/plain-sources.md)。

```json
{
  "root_track_id": "<root_track_id>",
  "expected_revision": "<revision>",
  "units": [{
    "unit_id": "ka",
    "fragments": [{"path": "D:/audio/ka.wav", "source_window_sec": [0.03, 0.48], "start_sec": 1.87}]
  }]
}
```

先将返回的 `plan_id` 交给 `hfs_compare_preview`。选定后在 `hfs_edit.operations` 传 `{"kind":"apply_arrangement_plan","plan_id":"<plan_id>"}`，核对 `arrangement_plan_units`。原生声库检索与自动拼法使用下方独立入口。

### 音源库（voicebank v1）与拼字

v1 发布库以 `voicebank.json` 为索引，逐句 WAV 与同名 `*.marks.json` 保存 `phones`、`syllables`、`transitions`、`tags`；`review/` 保存来源表、听审记录和可选的 TextGrid 等制作资料。完整字段和语义以需求文档、[`voicebank-marks.schema.json`](schemas/voicebank-marks.schema.json) 与 `backend/hifishifter-mcp/src/voicebank/` 为准。

推荐流程：

1. `hfs_voicebank_open` 传入绝对 `manifest_path`（必须在已授权文件夹内；或 `validate_only: true` 只校验），记录 `library_id` 与 `library_revision`。
2. `hfs_voicebank_query` 按实际读音/元音/前后音/标签/音区筛选，记录候选 `candidate_id`；无歌词库直接按读音/音素查询。
3. `hfs_plan_syllables` 传入 `library_id`、`library_revision`、目标 `root_track_id`、工程 `expected_revision` 或 `expected_scope`，以及每字 `unit_id`、`candidate_id`、`anchor_sec`、`end_sec`；返回 `plan_id`、源/工程窗、重叠、`parts[]`、`handoff`、倍率、冲突与替代项。可用可选 `mode`（`cv`/`vcv`/`cvvc`，配合 `previous_vowel`/`transition_candidate_id`）选择原生拼字模式，并用 `fade_in_sec`/`fade_out_sec`、`seams`、`pitch_contour`、`normalize` 做逐单元细调（详见 API 参考 6.3）。默认只接受已确认项，试拼自动草稿需显式 `allow_unconfirmed_auto: true`，且必须存在与当前 `library_revision` 匹配、覆盖候选时间窗、由可信制作人路径产生的复核 audit（`origin: "producer_ui"`）；否则返回 `REVIEW_REQUIRED` 和受影响句 ID。Agent 自报的 `origin: "agent_self_report"` 记录永不计入解锁条件。
4. `hfs_compare_preview` 用同一工程快照对比参考/现有/候选组（可传 `plan_id` 或显式 `track_ids`），用 `workspace` 一次得到按请求顺序命名的分组 WAV、`manifest.json` 与可选 `reel.wav`（250 ms 间隔），再从返回的 `groups[].path` 本地试听；核验实际参与轨、增益、峰值、削波、接缝和可选响度匹配。响应始终带 `audition_packet`（也可传 `audition_packet` 请求对象补 `change_summary`、`heard_group_ids`、`needs_human_group_ids`）：它把每组标为 `reference`/`existing`/`candidate`，明确 `heard_by_agent` 只是调用者报告，未列已听的分组默认进入 `needs_human_group_ids`。本地 WAV 路径本身不是“已听过”；最终听审仍归人。
5. 通过 `hfs_edit` 原子提交：

```json
{
  "expected_revision": "<最新 revision>",
  "idempotency_key": "voicebank-apply-1",
  "operations": [
    { "kind": "apply_syllable_plan", "plan_id": "<plan_id>", "library_revision": "<library_revision>" }
  ]
}
```

提交前会重新校验库版本、媒体 SHA-256、计划重算和工程版本/作用域；整批操作一次撤销，结果中的 `syllable_plan_units` 给出 `unit_id` 到 `clip_ids` / `take_ids` 的映射，`parts[]` 再把每个 part 映射到 `role`、`part_index`、`client_id`、`clip_id`、`take_id`、源/工程窗、倍率、增益与淡化。

已应用计划的换样用 `replace: {source_plan_id, unit_ids}`：只接受当前 MCP 会话中成功应用且绑定 clip 仍存在的源计划，库/根轨须匹配，`units` 必须恰好包含这些 `unit_id`；候选/细调来自本次请求，`anchor_sec`/`end_sec` 可省略（复用服务器绑定，若给出必须与已应用值一致）。生成的计划先 `remove_clip` 旧片段再导入新片段/曲线，一次 `hfs_edit` 原子提交并可一次 undo；链式换样不需要客户端按查询下标映射，失效绑定返回 `PLAN_STALE`。

### 原生拼字模式（CV / VCV / CVVC）

`SyllablePlanUnit` 可选 `lyric`（回显的歌词文本，不参与选样），并新增可选 `mode`（`cv` 默认 / `vcv` / `cvvc`）、`previous_vowel`、`transition_candidate_id`（规范化 transition 候选 ID；`cvvc` 可跨句使用）。旧的 `transition` 选择器在省略 `mode` 时仍用于旧的自然过渡附加；`vcv`/`cvvc` 未给 `transition_candidate_id` 时也回退到同句的 `transition` 选择器。

- `cv`：目标辅音+元音窗口（原行为）。显式 `mode=cv` 同时传 `transition`/`previous_vowel`/`transition_candidate_id` 报 `MODE_CONFLICTS`。
- `vcv`：需要 `previous_vowel` 与**同一句**中紧邻上一音节到目标音节的 `cross_syllable_vc` 过渡；校验上一元音标签/音素窗、目标辅音/onset 标签、边界与辅音起点/上一元音终点一致（容差约 1 个采样周期）。源窗起点回退到过渡起点（上一元音），上一元音/辅音保持原速，仅拉伸稳定元音核区，不额外生成 transition part。工程起点 = `anchor - (vowel_onset - source_start)`。
- `cvvc`：需要 `previous_vowel` 与过渡候选（`transition_candidate_id` 可来自另一句做跨句 VC）；同样校验边界与音素规则。工程起点按目标音节 `anchor - (vowel_onset - candidate.start)` 计算。生成位于 `parts[]`/`operations[]` 最前的 `vc` 桥接 part：`vc_start = target_project_start - (boundary - left)`，长度 `(boundary - left) + incoming`，`fade_out = incoming`；目标首 part 的 `fade_in = incoming`；VC 的 `fade_in = min(outer_in, (boundary - left)/2)`。`incoming = min(default_internal_fade, right_boundary, (target_onset_end - candidate.start)/2, (anchor - candidate.start)/2)`，必须 ≥ 0.001，否则 `INSUFFICIENT_VC_OVERLAP`。
- `vcv`/`cvvc` 省略 `fade_in_sec`/`fade_out_sec` 时外侧淡化默认 `outer_in = min(0.006, total/8)`、`outer_out = min(0.018, total/6)`（显式字段覆盖）；内部淡化仍由 `fade_sec`/`seams` 控制，VC part 用 `seams.vc`。`cv` 保持旧默认。
- 省略 `mode` 却传 `previous_vowel`/`transition_candidate_id` 报 `MODE_REQUIRED`。过渡候选同样校验审核状态与媒体哈希（`REVIEW_REQUIRED`/`MEDIA_HASH_MISMATCH`）。其余新冲突码（均带 `field_path`）：`PREVIOUS_VOWEL_REQUIRED`、`PREVIOUS_VOWEL_MISMATCH`、`TRANSITION_PHRASE_MISMATCH`、`TRANSITION_NOT_ADJACENT`、`TRANSITION_KIND_MISMATCH`、`TRANSITION_BOUNDARY_INVALID`、`TRANSITION_ONSET_MISMATCH`、`INVALID_TRANSITION_CANDIDATE`、`NO_TARGET_ONSET`、`INSUFFICIENT_VC_OVERLAP`、`INSUFFICIENT_PREROLL`。
- 响应 `units[]` 增加 `mode`、`previous_vowel`、`transition_candidate_id` 与 `handoff: {mode, vowel_anchor_sec, target_start_sec, target_end_sec, boundary_sec, previous_window_sec, previous_vowel, transition_candidate_id, fallback_reason}`。`parts[].role` 新增 `vc`（左邻桥接）；邻接角色 `transition`/`vc` 不进入目标主音高窗。`plan_id_material` 纳入这些新字段；`replace` 继承它们，显式切回 `mode=cv` 会清空继承的过渡字段。

6. 制作人通过 App 校准界面确认标记；Agent 使用 `hfs_voicebank_review` 读取待审队列、提交 auto 来源的草稿/待审修订并写 `audit`/`sources` 记录。Agent 的 audit 固定标记 `origin: "agent_self_report"`，只作记录、不满足听审门禁；制作人 UI 生成的记录为 `origin: "producer_ui"`。`confirmed` 只能由制作人路径写入。
7. 交付用 `hfs_export_audio` 指定显式轨道集合和范围导出固定快照音频（`wav`/`mp3`/`flac`，`format` 与扩展名必须一致）；可传 `quality` 指定位深/抖动/声道/MP3 码率/FLAC 压缩级别，`split_tracks_dir` 分轨、`collect_media_dir` 收集源媒体、`expected_revision` 防止工程已变化；传 `project_copy_path` 可同时写出 `.hshp` 工程副本并让素材指向收集目录（未指定 `collect_media_dir` 时使用 `<工程名>_media/`）。WAV 超 512 MiB 自动流式分块导出；MP3/FLAC 仍受 512 MiB 预算。返回缺失媒体、峰值/削波、末字与快照版本。

计划保存在当前 MCP 会话内存中，绑定 `library_revision`、工程版本/作用域与媒体哈希；文件或工程变化后旧 `plan_id` 返回 `PLAN_STALE`，需要重新规划。

### 参考音高匹配（hfs_plan_reference_pitch）

把一条根轨在窗口内的音高曲线对齐到参考根轨时，先用 `hfs_plan_reference_pitch` 生成只读计划，不要手写逐帧数组。`mode: "contour"` 在目标与参考都有效的帧上逐帧复制参考有效音高（连颤音一起）；`mode: "center"` 对每段连续有声音符只施加中位数偏移，保留目标自己的局部起伏。返回 `plan_id`、`stats`（前后差异与容差内帧数）、`segments[]`、可直接交给 `hfs_edit.operations` 的 `write_curve` 列表，以及可直接放进 `hfs_compare_preview.groups[].plan_id` 的候选组提示。窗口按帧对齐，最大 20,000 帧；只有 compose 打开的根轨可读；范围外帧、其他参数、参考轨与源媒体都不变。计划只写 `write_curve`，不会自动平滑或量化；先用 `hfs_compare_preview` 听三组（`reference`/`existing`/`candidate`）再提交，提交前核对 `stats.difference_after` 与 `acceptance`。

## 10. 当前实现边界

- MCP 直接操作当前 App，不托管素材分析模型，不自动解析 UST 或替 Agent 挑选版本。
- 不提供任意 shell、任意 Tauri 调用、任意全工程 JSON 覆盖或源文件删除能力。
- 本版采用 `hfs_edit.operations` 统一承载轨道/素材/参数动作；独立工具入口以 `tools/list` 为准。
- 参数读窗口最多 20,000 帧，一批最多 256 个操作，曲线读改/恢复的编辑预算为 200,000 个样本；大的工程请按区间分批。
- 资源上限：导出/对比 PCM 512 MiB，compare 最多 16 组，ID 数组最多 256 项；WAV 导出超过 512 MiB PCM 时改为分块流式渲染（最终 WAV 不受该上限；MP3/FLAC 仍受 512 MiB 预算）；MIDI 文件 64 MiB / 256 轨 / 200000 音符 / 1000000 表情事件，单批 MIDI 写入 4096 音符、4096 表情事件、262144 字节。超限返回 `MCP_RESOURCE_LIMIT`，详情见 `details`。
- 并发上限：每个 App 最多 32 个 HTTP MCP 会话、64 个同时 HTTP 请求；最多 64 个活动工具调用、每会话 16 个，同时只允许 1 个渲染/导出调用。超限返回结构化 `MCP_BUSY`（HTTP 层为 429）。空闲会话会在新会话到来时清理，`DELETE /mcp` 会立即释放配额。
- 幂等 ledger 不跨进程重启；持久化的是轮转调用审计（`mcp/calls.jsonl`、`mcp/audit.jsonl`）。没有外部 bundle 注册及专门的音乐意图规划器。Agent 可以用已暴露的原子编辑动作组合完成编排与调音。
- Voicebank 计划、已应用绑定、已打开库注册表与输出工作区只保留在当前 MCP 会话内；库文件与已写出的本地 WAV/波形/清单文件本身是持久化产物。`hfs_export_audio` 的导出混音不修改当前工程；`collect_media_dir`/`project_copy_path` 会复制媒体并只在工程副本中改写引用，当前工程路径、撤销栈与 dirty 状态保持不变。

源码入口：[`hifishifter-mcp`](../backend/hifishifter-mcp/src/lib.rs)、[类型契约](../backend/hifishifter-mcp/src/contract.rs)、[App 编辑适配](../backend/src-tauri/src/mcp/editor.rs)、[GUI 同步](../frontend/src/hooks/useMcpProjectEvents.ts)。
