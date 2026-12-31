# HiFiShifter MCP 接口参考（当前实现合集）

> 快照日期：2026-12-28
> 当前工具数：**29**
> 机器可读 Schema：[`docs/schemas/mcp-tools.schema.json`](schemas/mcp-tools.schema.json)
> 使用流程与设计说明：[`docs/mcp.md`](mcp.md)
> 语言约定：本页规范正文为简体中文；工具名、字段名、错误码、枚举和 JSON 标识保持英文。

本文档按**当前代码实现**汇总 MCP 服务暴露的全部工具、请求字段、通用嵌套类型、主要返回字段与错误码。`tools/list` 返回的 Schema 是运行时权威；本文档与 Schema 快照不一致时，以 `tools/list` / Schema 快照为准。

---

## 1. 连接与调用

- 在独立 App 中打开 **选项 → Agent MCP** 启用服务，默认首选地址为 `http://127.0.0.1:39393/mcp`（可在对话框中改为 `1..65535` 的首选端口，`0` 表示自动选择；首选端口被占用时自动改用空闲回环端口）；启动参数可使用 `--enable-mcp`、`--mcp-port=<端口|auto>`。权限、允许目录、访问令牌开关、首选端口与“启动时自动启用 MCP”保存于 `app_config.json` 的 `ui.mcp`。
- **认证（可选，默认关闭）**：用户可在 **选项 → Agent MCP** 打开“启用访问令牌”（App 与插件高级设置均提供；插件默认同样关闭）。开启后每次启用生成新的 256-bit 随机 token，所有 HTTP 请求必须带 `Authorization: Bearer <token>`；缺失/错误返回 `401` 与 `WWW-Authenticate: Bearer`。关闭时无需 token。Host/Origin 校验始终保留（错误 Host 或任何带 `Origin` 的请求返回结构化 `403` / `MCP_FORBIDDEN`）。token 不进入 URL、日志、审计或 `hfs_get_context`。
- App 在用户私有数据目录 `mcp/instances/<instance_id>.json` 写入受保护的实例租约（PID、endpoint、项目规范路径、更新时间、TTL、握手标识与开启访问令牌时的 token），每 15 秒心跳；过期/PID 不存活/握手指纹不匹配的记录不会被选中。`--mcp-project` 未命中时直接报错，不回退到其他实例。
- 也可通过标准输入输出桥接：App 使用 `HiFiShifter --mcp-stdio`（可选 `--mcp-project=<工程名或路径>`、`--mcp-url=<url>` 或 `--mcp-token-file=<path>`）；插件包自带 `hfs-mcp-bridge --mcp-plugin`（App 的 `HiFiShifter --mcp-stdio --mcp-plugin` 仍兼容），插件 target 用 `--mcp-target=<target_id>`，或 `--mcp-plugin` 跟随唯一插件 target，见 §3.1。桥接从受保护记录读取 token（若有）并自动注入 `Authorization`；支持并发请求、超时与 `notifications/cancelled` 转发，404/410 后重新初始化。通过发现租约解析端点的桥每 2 秒检查租约和绑定 target，租约消失/过期、宿主 PID 不再存活或 target 从 `documents[]` 移除并持续 30 秒宽限期后关闭 stdout 并退出，不再驻留后台（可用 `--mcp-exit-grace=<秒>` 调整，`0` 表示租约一消失就退出）；`--mcp-url` 显式端点没有自己的租约可观察（仅当恰有同 endpoint 的 live 租约时也监视），只在 stdin EOF 时退出。
- **权限**：默认只读。`edit_project`（`hfs_edit`/`hfs_history`/notebook/settings/voicebank review 写入）、`control_ui`（`hfs_editor_view` 写字段、`hfs_transport`）、`allow_overwrite` 与 `file_roots`（允许访问的文件夹）分别在“选项 → Agent MCP”中开启。未开启对应权限返回 `MCP_READ_ONLY` / `MCP_UI_CONTROL_DISABLED` / `MCP_OVERWRITE_DENIED` / `MCP_PATH_NOT_ALLOWED`，且无副作用。
- 所有文件路径必须是绝对路径，并落在用户授权文件夹或 App 私有输出根内；拒绝 `..`、symlink/reparse、Windows ADS、保留设备名。输出使用同目录临时文件 + 原子发布；`overwrite=true` 还需 `allow_overwrite`，且永远不能覆盖当前工程或源媒体。
- 客户端通过 MCP 初始化/版本协商后调用 `tools/list` 和 `tools/call`；本文表格中的字段是 `tools/call.arguments`。
- 工具带 `title`、标准 `annotations` 与通用 `outputSchema`；`resources/list` 提供 `hifishifter://guide/{topic}`、`hifishifter://reference/mcp`、`hifishifter://reference/mcp-api`；`prompts/list` 提供 `inspect-project-readonly`、`fix-vocal-midi`、`tail-fade-and-audition`。`hfs_get_guide(topic)` 返回与资源同源的 Markdown，无需仓库。
- 当前协议回归覆盖 `2025-11-25` 初始化式调用与 `2026-07-28` 每请求元数据调用；`server/discover` 只广告到 `2025-11-25`，避免自动协商客户端落入无会话的 2026 模式而丢失会话级状态。VST3/ARA/CLAP 不启用独立 App 的 MCP 写入通道。

---

## 2. 统一约定

### 2.1 响应

- 成功时通常返回 `{"ok": true, ...}`。
- 领域失败通过 MCP `isError=true` 返回结构化对象，至少包含：

```json
{
  "ok": false,
  "code": "REVISION_CONFLICT",
  "message": "读写时工程已变化，请重新读取并计算",
  "object": "可选出错对象",
  "details": {}
}
```

- 工具参数反序列化/字段不匹配也返回 MCP `isError=true` 的结构化 `INVALID_ARGUMENT`：`details.field_errors[]` 含 `path`/`message`，并带 `hint`、`retryable:false`、`next_action`。不要只凭 HTTP 200 判断成功。
- HTTP 401（仅在开启访问令牌时，缺少/错误 token）与 403（Host/Origin）也返回结构化 JSON 错误体；`WWW-Authenticate: Bearer` 仅在 401 上。
- 失败不产生部分提交的项目编辑；语音库发布失败会清理/恢复临时文件。

### 2.2 并发与幂等

- `hfs_edit` 必须提供 `expected_revision` 或 `expected_scope` 之一。
  - `expected_revision`：整工程 CAS，用于跨根轨、Tempo Map、工程长度等编辑。
  - `expected_scope`：根轨级/独立新轨作用域 CAS，可与真人在其他根轨上的编辑并发。
- `hfs_edit.idempotency_key` 长度为 1..128；丢失响应后可用**完全相同**的请求和 key 重试，会返回 `replayed=true` 的原结果；同 key 改内容报 `IDEMPOTENCY_CONFLICT`。
- 成功结果按 TTL 保留（30 分钟），不再按 128 条数量驱逐；`hfs_query(kind=ledger)` 返回 `idempotency_ledger`（`idempotency_key`/`session_id`/`age_sec`）与持久化审计 `entries`。ledger 不跨进程重启。
- 所有工具调用（含失败与权限拒绝）记录到用户数据目录的 `mcp/calls.jsonl`（8 MB 轮转）；编辑写入 `mcp/audit.jsonl`（8 MB 轮转）。记录不含参数全文、notebook 内容、token 或音频。
- `hfs_history` 默认只能 undo/redo `source=agent` 的步骤；跨人类/导入步骤返回 `HUMAN_EDIT_WOULD_BE_UNDONE`，需显式 `allow_human_undo: true`（先向用户确认）。
- 时间线编辑后可用 `hfs_wait_ready` 代替客户端 sleep 轮询，用 `hfs_render_preview` 做离线声学检查。
- 并发硬上限：每 App 32 个 HTTP MCP 会话、64 个同时 HTTP 请求；最多 64 个活动工具调用、每会话 16 个，同时最多 1 个渲染/导出调用。超限立即返回结构化 `MCP_BUSY`（HTTP 层 429，`details.retryable:true`），不排队。空闲 15 分钟的会话会在新会话到来时清理，`DELETE /mcp` 立即释放配额。

### 2.3 坐标、路径与限制

- 工程位置一律使用**工程绝对秒**；源窗口使用**原文件秒**；参数帧使用 `frame_period_ms`（当前 5 ms）定位。
- `import_clip` 的源窗口不能超出文件；音频路径必须是绝对路径。
- 单批 `hfs_edit.operations` 通常限制 1..256 条；参数读窗口最多 20,000 帧；曲线写/恢复编辑预算 200,000 个样本。
- **资源预算**：`hfs_export_audio` 的 WAV 导出超过 512 MiB PCM 时自动分块流式渲染（最终 WAV 不受 512 MiB 限制）；MP3/FLAC 与 `hfs_compare_preview.groups` 仍受 512 MiB PCM 预算；compare ≤ 16 组；单窗含留白 ≤ 30 秒；ID 数组（`track_ids`/`phrase_ids`/`note_indices` 等）≤ 256 项。超限返回 `MCP_RESOURCE_LIMIT`（`details.requested_frames`/`requested_bytes`/`limit_bytes` 等）。
- **MIDI 预算**：`.mid` 文件 ≤ 64 MiB、≤ 256 轨、每文件 ≤ 200000 音符和 ≤ 1000000 表情事件；单个 `edit_midi_take.ops` 1..64 条；每个 `hfs_edit` 批次音符写入 ≤ 4096、表情事件 ≤ 4096、序列化字节 ≤ 262144；导入/替换也受写入预算限制。超限 `MCP_RESOURCE_LIMIT`，`details.reason="midi_budget_exceeded"` 并带 `scope/requested/limit`。
- MCP 不提供任意 shell、任意 Tauri 调用、源文件删除或整工程 JSON 覆盖能力。
- `hfs_voicebank_*` 的已打开库与计划只保留在当前 MCP 会话内（会话空闲 TTL 30 分钟）；库文件是持久化权威。
- 试听只写本地 WAV 文件：`hfs_render_preview` / `hfs_compare_preview` 永不返回 `audio_base64` 或 MCP `audio/wav` 内容块；`include_audio` 仅为兼容接受并被忽略。
- 预览与波形输出目录按 MCP 会话保存在内存（`hfs_set_workspace`）；目录必须在已授权文件夹或 App 私有输出根内。未配置时回退到 App 每用户私有数据目录下的 `mcp/workspace`（`hfs_get_context.workspace.effective_root`）；清除绑定不删除已写文件，也不影响工程、撤销栈或播放状态。

---

## 3. 工具索引

| # | 工具 | 类别 | 用途 |
| --- | --- | --- | --- |
| 1 | `hfs_get_context` | 工程 | 当前 revision、根轨 scope revision、GUI 同步状态、设置、模型状态、会话 `workspace`、权限、活动摘要、session/guide 元数据与 `preview_transport` |
| 2 | `hfs_set_workspace` | 工程 | 设置/清除/读取会话本地输出工作区（预览与波形）；目录需在授权根内 |
| 3 | `hfs_get_edit_capabilities` | 工程 | 轨道、算法、参数 ID/单位/范围/门禁能力，以及倍率、试听、归一化、MIDI、计划与查询/等待契约；`summary: true` 精简摘要 |
| 4 | `hfs_query` | 查询 | 查询 timeline/tracks/clips（默认本地波形文件）、MIDI Take 元数据、音符与表情、`.mid` 文件摘要（`midi_file`）、曲线、参数块、设置、播放、渲染、历史、记事本、审计与 voicebank 乐句状态 |
| 5 | `hfs_edit` | 编辑 | 原子批量编辑轨道、clip、Take、MIDI 音符与表情、音高来源、`.mid` 导入/替换、监听设置、挂接/烘焙、放置归一化、曲线、Tempo Map、参数块和 `apply_syllable_plan` |
| 6 | `hfs_history` | 编辑 | 通过 App 撤销栈执行 undo/redo；默认只撤销 Agent 步骤，`allow_human_undo` 显式跨人类步骤 |
| 7 | `hfs_transport` | 播放 | 播放、停止、定位当前工程 |
| 8 | `hfs_editor_view` | 视图 | 读取/操作 GUI 选择、活动参数、参考轨、工具模式与视口聚焦 |
| 9 | `hfs_wait_ready` | 等待 | 等待分析、clip 渲染、GUI 视图或 voicebank 乐句就绪 |
| 10 | `hfs_render_preview` | 试听 | 离线局部混音，写本地 float32 WAV 并返回声学指标与文件回执（不返回内联音频） |
| 11 | `hfs_save_project` | 工程 | 保存新的可重新打开 `.hshp` 快照副本（不切换当前工程、不清 dirty） |
| 12 | `hfs_settings` | 设置 | 读取默认/有效拉伸设置或显式设置工程 override |
| 13 | `hfs_notebook` | 协作 | 读取/追加/更新/删除受控 Agent 记事本章节 |
| 14 | `hfs_voicebank_open` | 音源库 | 校验并打开 v1 音源库 |
| 15 | `hfs_voicebank_query` | 音源库 | 按读音/元音/上下文/类别/音区/时长/标签/审核状态查询候选 |
| 16 | `hfs_plan_syllables` | 音源库 | 生成绑定库版本与工程作用域的只读拼字计划；支持细调、归一化与 `replace` |
| 17 | `hfs_compare_preview` | 试听 | 同快照、同时间原点对比参考/现有/候选组，分组写本地 WAV/清单与可选 reel |
| 18 | `hfs_export_audio` | 导出 | 固定快照 WAV/MP3/FLAC（WAV 大文件流式）、分轨、媒体收集与工程副本 |
| 19 | `hfs_voicebank_review` | 音源库 | 读取待审队列/单句标记，或发布审核补丁与 audit/source（Agent audit 固定为 `agent_self_report`） |
| 20 | [`hfs_plan_arrangement`](#514-hfs_plan_arrangement) | 工程 | 用本机 WAV 和源窗生成可试听、可替换的只读编排计划 |
| 21 | [`hfs_get_guide`](#515-hfs_get_guide) | 指南 | 读取内嵌工作流指南（9 个 topic），返回 Markdown、版本与资源 URI |
| 22 | [`hfs_export_midi`](#516-hfs_export_midi) | 导出 | 把 MIDI Take 或选中的全局音符下标导出为 `.mid`/`.midi`（原子写入授权目录） |
| 23 | [`hfs_project`](#517-hfs_project) | 工程 | 活动工程生命周期：status/new/open/save/save_as/import/close；写动作需 `edit_project`，dirty 保护返回 `PROJECT_DIRTY` |
| 24 | `hfs_list_targets` | 目标 | 列出可服务的文档目标（`target_id`、`name`、`kind`、`host_kind`、`view_attached`、`permissions`、`revision`、`document_id`、`capabilities_summary`、`bound_sessions`）；App 一个，插件每个 live 编辑会话一个（ARA 文档或 Capture 会话） |
| 25 | `hfs_use_target` | 目标 | 将本 MCP 会话绑定到 `target_id`（`null` 解绑）；只影响本会话；目标消失返回 `MCP_TARGET_GONE`，绝不自动改绑 |
| 26 | [`hfs_validate`](#518-hfs_validate) | 校验 | 只读校验当前工程或显式 `path` 的 `.hshp`，返回 `ok`/`summary`/`findings[]` |
| 27 | [`hfs_plan_reference_pitch`](#519-hfs_plan_reference_pitch) | 调音 | 生成只读参考音高曲线计划；`contour` 逐帧跟随，`center` 只按中位数对齐并保留目标起伏 |
| 28 | [`hfs_preview_pitch_midi_export`](#520-hfs_preview_pitch_midi_export) | 导出 | 只读音高线 MIDI 导出预览：音频覆盖秒数、GAME 窗口数与逐条覆盖 |
| 29 | [`hfs_export_pitch_midi`](#521-hfs_export_pitch_midi) | 导出 | 把编辑后的音高线按范围导出为 `.mid`/`.midi`（GAME 智能分段，可选经典回退），不修改工程 |

### 3.1 插件版 MCP surface（v1 受控编辑）

插件（VST3/ARA/CLAP）在 DAW 宿主进程内运行**一个进程级 MCP Hub**。启用入口是插件菜单 **选项 → Agent MCP**；默认关闭，访问令牌默认关闭、可在高级设置开启（开启后每次启用轮换），只监听 `127.0.0.1` 的临时端口，禁用、插件模块卸载或宿主退出即停止（模块卸载时同步停止 Hub 并删除发现租约）；令牌偏好保存在共享配置的 `ui.mcp.pluginTokenEnabled`，不读写 App 的 `ui.mcp.tokenEnabled`。

- `hfs_get_context` 返回 `surface: "plugin"`、`target`、`selected_by: "bound" | "sole"`、`revision`（整 target、不透明字符串）、`scope_revisions: null`、`scope_cas: false`、`permissions`、`host_kind`、`host_capabilities`、`state` 与 `tool_availability`。
- 启用后的插件 Hub 会写入 `kind: "plugin-host"` 发现租约（与 App 共用的 `mcp/instances/` 目录，含 `documents[]` 的 target 摘要与 `host`），每 15 秒刷新、禁用时删除；target 出现（Capture 会话在 `capture_stop` 或打开编辑器后创建）或关闭时立即刷新租约。stdio 桥（插件包自带 `hfs-mcp-bridge --mcp-plugin`，兼容入口为 `HiFiShifter --mcp-stdio --mcp-plugin`）用 `--mcp-target=<target_id>` 只解析该 Hub 的租约并注入 token；`initialize` 成功后桥接自动用 `hfs_use_target` 绑定该 MCP 会话，绑定失败则初始化报错且不会转发未绑定请求。`--mcp-plugin` 只匹配 plugin-host 租约：恰有一个 host 且它只有一个 live target 时连接并自动绑定，宿主重启后可重新解析；多 host/多 target/0 target 报错并列出 host、target_id、name、kind，绝不回退 App。未带 `--mcp-target`/`--mcp-plugin` 时只选择 App 租约，目标缺失或已关闭不回退。`--mcp-target`、`--mcp-plugin` 不能与 `--mcp-project`、`--mcp-url`、`--mcp-token-file` 同用，并需要 `Mcp-Session-Id` 有状态会话。stdio 桥通过租约解析端点时监视该租约：App 退出/禁用 Hub 删除租约，插件 target 关闭时 `documents[]` 立即移除该 target；超过 30 秒宽限期仍无匹配租约，桥进程关闭 stdout 并退出。
- 目标选择：未绑定时若只有一个目标会自动绑定并报告 `selected_by: "sole"`；多于一个返回 `MCP_TARGET_REQUIRED`，`details.candidates` 是 `hfs_list_targets` 的子集。已绑定目标关闭后返回 `MCP_TARGET_GONE` 并清除绑定，**不会**自动改绑。
- 权限按 target 授予、默认只读，只存在于宿主进程内存中；`hfs_get_context.permissions` 永不包含 token。`target` 摘要含 `kind`、`document_id`（Capture 为 null）、`capabilities_summary` 与 `bound_sessions`，`target_id` 在当前宿主进程内唯一且不重用：ARA 保持 `doc:{pid}:{document_id}`，Capture 为 `capture:{pid}:{session_serial}`。
- 插件 v1 支持：`hfs_get_context`、`hfs_list_targets`、`hfs_use_target`、`hfs_get_edit_capabilities`（精简摘要）、`hfs_get_guide`、`hfs_wait_ready`（`pitch_analysis` / `clip_render`），以及 `hfs_query` 的 `timeline`、`tracks`、`clips`、`playback`、`settings`、`history`、`render`、`notebook`、`curve`、`static`、`midi_take`。
- 授予 `edit_document` 后，`hfs_edit` 支持 `write_curve`、`restore_curve`、`transform_curve`、`set_static` 和 `patch_track`（ARA 仅 mix/algo 字段；轨道名称与颜色属于宿主；Capture 还允许 `name`/`color`、`set_tempo` 与 `set_param_blocks`，并随 Capture 组件状态持久化）。每次写入必须带 `expected_revision`（整 target 不透明字符串；Capture revision 含 `capture:{session_serial}`）与 1..128 字符的 `idempotency_key`；`expected_scope` 返回 `MCP_UNSUPPORTED_IN_PLUGIN`。同一 key 与同一请求内容重放原结果并标记 `replayed:true`，同一 key 改内容返回 `IDEMPOTENCY_CONFLICT`；幂等 ledger 按 `(session_id,target_id,key)` 隔离，TTL 30 分钟，不跨宿主重启。
- 宿主拥有的几何/片段/轨道结构/MIDI/工程长度操作（Capture 的几何由捕获存储投影，同样不可写；`set_tempo` 仅在 Capture 可用），以及依赖 App-only 服务的操作，会在写入前整批以 `MCP_HOST_CAPABILITY_UNAVAILABLE` 或 `MCP_UNSUPPORTED_IN_PLUGIN` 拒绝，不会半 apply。失败恢复不推进 revision，成功后 revision 单调推进。`hfs_get_context.tool_availability` 与 `hfs_get_edit_capabilities.edit_operations` 按 target kind 计算且与 `operation_support_failure` 一致。
- `hfs_editor_view` 只在目标有已附着编辑器视图时可用（否则 `VIEW_UNAVAILABLE`）；读字段不需要写权限，写字段需要 `control_ui`。`hfs_transport` 同样需要 `control_ui`，且宿主必须 advertise `transportControl`（否则 `MCP_HOST_CAPABILITY_UNAVAILABLE`）；支持 `play`、`stop`、`seek`，排队请求通过 `hfs_query(kind=playback)` 回读落点。
- `hfs_settings` 支持读取有效/项目拉伸设置；`set_project_stretch` 需要 `edit_document` 和 `expected_revision`。`hfs_notebook` 支持读取和带 `edit_document` 的 fenced Agent section upsert/remove（保留人工笔记）；`hfs_history` 在本地历史 target 上支持带来源保护的 undo/redo（Capture 恒为本地历史），默认只撤销/重做 `source: agent` 步骤；DAW 拥有撤销栈时返回 `MCP_HOST_CAPABILITY_UNAVAILABLE`，请使用宿主自己的撤销。
- 插件支持的渲染/导出：`hfs_render_preview`（≤30 秒 WAV；`include_audio` 只产生 warning，不返回内联音频）、`hfs_export_audio`（`wav`/`mp3`/`flac`，必须显式 `track_ids`，`track_selection` 返回 `MCP_UNSUPPORTED_IN_PLUGIN`；`split_tracks_dir`、`collect_media_dir`、`project_copy_path`、`library_id`/`phrase_ids` 返回 `MCP_UNSUPPORTED_IN_PLUGIN`）、`hfs_export_midi`（`.mid`/`.midi`，可按 `note_indices` 选择）以及音高线导出的 `hfs_preview_pitch_midi_export` / `hfs_export_pitch_midi`。范围仅为当前 target 映射的时间线，不是整个 DAW 工程。`hfs_set_workspace` 设置本 MCP 会话输出目录；未配置时在插件私有输出根（每用户本地数据目录下 `mcp-plugin-workspace`）下创建 job 目录。输出必须在当前 target 的 `file_roots` 或该私有根内；`overwrite: true` 还需要 `allow_overwrite: true`，源媒体永不覆盖。预览/导出全进程并发为 1（另一个在跑时 `MCP_BUSY`），随 MCP 请求取消而中止；`expected_revision` 不匹配返回 `REVISION_CONFLICT`。
- 工程生命周期（`hfs_project`、`hfs_save_project`）、voicebank、`hfs_plan_syllables`、`hfs_plan_reference_pitch`、`hfs_plan_arrangement`、`hfs_compare_preview` 等仍为 App-only，在插件里返回 `MCP_UNSUPPORTED_IN_PLUGIN`；宿主能力不足返回 `MCP_HOST_CAPABILITY_UNAVAILABLE`。以 `hfs_get_context.tool_availability` 为准。
- 新增错误码：`MCP_TARGET_REQUIRED`、`MCP_TARGET_GONE`、`MCP_UNSUPPORTED_IN_PLUGIN`、`MCP_HOST_CAPABILITY_UNAVAILABLE`、`MCP_TARGET_LOCKED`。
- 插件调用审计按宿主 PID 写入用户数据目录的 `mcp/plugin-calls-<pid>.jsonl`（8 MB 轮转，保留一份 `plugin-calls-<pid>.1.jsonl`，不与 App 的 `calls.jsonl` 共写；只记录 tool/session/结果元数据，不含参数全文、token 或音频）。
- `hfs_get_guide(topic="start")` 在插件 surface 返回插件专用快速指南（target 选择、权限、受控编辑范围）；`initialize.instructions` 也按 surface 生成。


### 3.2 无头命令行 surface（headless）

`hifs mcp --stdio` 用同一工具契约服务一个文件工程（`McpSurface::Headless`），`hfs_get_context` 返回 `surface: "headless"` 与 `target: {target_id: "headless:active", kind: "headless-project", name: "HiFiShifter headless project"}`。`scope_revisions` 为 `null`，`permissions` 来自进程启动参数（`--allow-edit` / `--allow-overwrite` / `--workspace` / `--allow-read` / `--allow-write`），默认只读。`hfs_get_context.headless` 提供 `project_path`、`session_id`、`temp_dir`、`prepare: "sync"`、`models.status`。

- 工具名、参数 Schema 与错误码与 App MCP 相同（含 `hfs_validate`）。
- `hfs_transport` / `hfs_editor_view` 返回 `MCP_HOST_CAPABILITY_UNAVAILABLE`（`details.surface == "headless"`）；`hfs_wait_ready` 的 `gui_view` 同样不可用，`pitch_analysis` 同步完成。
- `revision` 为内容派生修订号 `hifs1:<16 位十六进制>`，跨进程稳定，可直接作为下一次 `hfs_edit` 的 `expected_revision`。
- 完整命令行与批处理见 [`docs/headless-cli.md`](headless-cli.md)。

---

## 4. 通用结构与枚举

### 4.1 `EditScope`

`hfs_edit` / `hfs_plan_syllables` / `hfs_plan_arrangement` 的作用域 CAS：

```json
// 仅新建独立候选根轨及其子树，要求拍速未变
{ "mode": "isolated_new_tracks", "tempo_revision": "..." }

// 仅修改一个已有根轨子树
{
  "mode": "root_track",
  "root_track_id": "...",
  "track_revision": "...",
  "tempo_revision": "..."
}
```

### 4.2 `hfs_edit.operations` 操作类型（47 种）

| `kind` | 必填/关键字段 | 说明 |
| --- | --- | --- |
| `create_track` | `client_id`, `name` | 新建根轨/子轨；`parent_id`、`index` 可选；可选初始字段 `compose_enabled`、`muted`、`solo`、`volume`、`color`（默认 false / false / false / 1.0 / 调色板） |
| `patch_track` | `track_id`, `patch` | `TrackPatch`：name/color/muted/solo/volume/compose_enabled/algorithm |
| `move_track` | `track_id`, `index` | 调整顺序/父轨 |
| `duplicate_track` | `track_id` | 复制轨道及其子树 |
| `remove_track` | `track_id` | 删除轨道子树（不删除源文件） |
| `import_clip` | `client_id`, `track_id`, `path`, `start_sec` | 可选 `source_start_sec`、`length_sec`、`playback_rate`、`normalize`（`NormalizeSpec`） |
| `import_candidate_takes` | `client_id`, `track_id`, `start_sec`, `candidates` | 1–16 个候选打包为同一 Clip 的多条 Take；每个候选可带 `normalize` |
| `patch_clip` | `clip_id`, `patch` | 裁剪/移动/倍率/增益/静音/倒放/循环/颜色/淡化等 |
| `move_clip` | `clip_id`, `start_sec` | 可同时改 `track_id` |
| `split_clip` | `clip_id`, `at_sec` | 在工程时间点切分 |
| `remove_clip` | `clip_id` | 删除 Clip |
| `set_active_take` | `clip_id`, `take_id` | 切换当前 Take |
| `rename_take` | `clip_id`, `take_id`, `name` | 重命名 Take |
| `duplicate_take` | `clip_id`, `take_id` | 复制 Take |
| `remove_take` | `clip_id`, `take_id` | 删除 Take |
| `pack_takes` | `clip_ids` | 把多个 Clip 合并为多 Take |
| `explode_takes` | `clip_id` | 把 Take 展开为独立 Clip |
| `duplicate_clips` | `clip_ids`, `delta_sec`, `target_track_id?` | 批量复制并平移；`target_track_id` 把副本放到指定轨（跨轨复制） |
| `group_clips` | `clip_ids`, `grouped` | 分组/取消分组 |
| `write_curve` | `track_id`, `param`, `start_frame`, `values` | 按帧连续写入参数值 |
| `restore_curve` | `track_id`, `param`, `start_frame`, `frame_count` | 恢复基线、取消显式编辑 |
| `set_static` | `track_id`, `param`, `value` | 设置静态枚举/数值 |
| `transform_curve` | `track_id`, `param`, `start_sec`, `end_sec`, `transform` | 曲线变换，见 4.3 |
| `set_tempo` | `points` | 更新 Tempo Map；`points[].{position_sec,bpm}`，可选 numerator/denominator/scale/clear_scale |
| `set_project_length` | `seconds` | 设置工程长度 |
| `set_param_blocks` | `track_id`, `layout` | 提交参数块编辑集（需来自最近查询的 revision） |
| `apply_arrangement_plan` | `plan_id` | 原子提交 WAV 编排计划，校验工程与全部素材哈希 |
| `apply_syllable_plan` | `plan_id`, `library_revision` | 提交已生成的拼字计划，仍受工程 CAS 保护 |
| `create_midi_clip` | `client_id`, `track_id`, `start_sec`, `length_sec` | 新建 MIDI Take Clip；可选 `name`、`notes[]`、`expression[]`、`pitch_source`（出现即启用）。`client_id` 进 `created_ids` |
| `edit_midi_take` | `clip_id`, `expected_content_hash`, `ops` | 编辑一个 MIDI Take；`take_id` 省略=active。`ops` 支持 `insert_notes`/`remove_notes`/`update_notes`/`replace_notes`/`set_expression`/`set_length`/`set_name` |
| `set_midi_pitch_source` | `clip_id`, `expected_content_hash` | 至少给出 `enabled`、完整的 `options{channels,flatten,fill_gaps}` 或 `keep_indices` 之一。`keep_indices` 会取消列表内音符的静音，并静音其余音符 |
| `quantize_midi_take` | `clip_id`, `expected_content_hash`, `grid_sec`, `target` | `grid_sec>0`、`target=start|end|both`、可选 `strength`（0..1，默认 1）与 `selection[]` |
| `transpose_midi_take` | `clip_id`, `expected_content_hash`, `semitones` | 半音移调，可选 `selection[]`（全局音符下标） |
| `legato_midi_take` | `clip_id`, `expected_content_hash`, `mode` | `mode={type:"next_note"}` / `{type:"next_note_overlap",overlap_sec}` / `{type:"fixed_length",length_sec}`；可选 `selection[]` |
| `import_midi_take` | `client_id`, `path`, `track_id`, `start_sec`, `as_pitch_source` | 从授权目录内 `.mid`/`.midi` 导入；`as_pitch_source` 必须显式布尔。可选 `track_indices[]`、`merge_tracks`（默认 true）、`note_bpm_mode`（`midi`/`project`/`specified`）、`specified_bpm`、`close_leading_gap`、`name`。返回 `created_ids[client_id]` 与 `midi_receipts[]` |
| `replace_midi_take` | `clip_id`, `expected_content_hash`, `path` | 用新 `.mid` 替换 Take 内容（内容哈希 CAS）；可选 `take_id`、`track_indices[]`、`merge_tracks`、`note_bpm_mode`、`specified_bpm`、`close_leading_gap`、`name`。保留目标 `pitch_source`/`preview` 设置 |
| `set_midi_preview` | `clip_id`, `enabled` | 仅改监听设置；可选 `take_id`、`gain_db`（-60..12）、`timbre`（`triangle`/`saw`/`soft_sine`）、`polyphony`（1..64）、`channels`（通道掩码）。不影响渲染/导出音频 |
| `attach_midi_pitch_source` | `clip_id`（目标音频 Clip）, `source_clip_id` | 把来源 MIDI Take 的音符写入目标 Take 并设为音高来源；可选 `take_id`（源 Take）、`options{channels,flatten,fill_gaps}`。同时设置 `pitch_target` 并关闭目标试听 |
| `bake_midi_pitch_source` | `source_clip_id`, `expected_content_hash` | 把已启用的音高来源烘焙成新 Clip；可选 `take_id`、`target`（`same_track`/`new_track_above`/`new_track_below`，默认 `new_track_below`）、`name`。新建轨道需 `expected_revision`；回执 `created_clip_ids`/`created_track_ids` 给出真实 ID |
| `glue_clips` | `clip_ids`（2..256，必须去重且同轨） | 用 GUI 同款混音胶合为一条新 Clip；跨轨/重复 ID 返回 `INVALID_ARGUMENT` |
| `close_track_gaps` | `track_id`, `from_sec` | 按 App 的移动联动设置闭合该轨从 `from_sec` 起的空隙 |
| `replace_clip_source` | `clip_ids`, `new_source_path` | 替换所选 Clip 的源媒体；路径必须已授权；可选 `replace_same_source` 同时替换引用旧源的同源 Clip |
| `set_clip_take_reversed` | `clip_id`, `take_id`, `reversed` | 单独翻转某条 Take 的播放方向；active Take 会同步内存投影 |
| `set_clip_take_channel_mode` | `clip_id`, `take_id`, `channel_mode` | 0 正常 / 1 交换 / 2 单声道混合 / 3 仅左 / 4 仅右；写入用户声道决定封印 |
| `remove_clip_silence` | `clip_ids`, 可选 `options` | 复用 GUI 静音检测；`options` 字段同 GUI（`method`: rms/peak/note_blocks、`threshold_db`、`adaptive`、`min_silence_ms`、`min_sound_ms`、`padding_ms`、`cut_fade_ms`、`action`: close/keep/split、`delete_silent_clips`、`sync_all_takes`），省略项沿用 App 上次参数；回执 `operation_receipts[]` 给出报告 |
| `scan_fake_stereo` | 可选 `clip_ids`, `dry_run` | 复用 GUI 假立体声扫描；**默认 `dry_run: true` 只报告**，`false` 才把命中的 Take 折叠为 mono mix；`clip_ids` 省略表示全工程（必须 `expected_revision`，不能用 `expected_scope`） |
| `split_midi_clip_tracks` | `clip_id`, 可选 `track_indices[]` | 从原始 `.mid` 的源轨道重建 Clip（首个留在原轨，其余新建根轨）；必须 `expected_revision`；空 `track_indices` 表示全部 |

`TrackPatch` 字段：`name`、`color`、`muted`、`solo`、`volume`、`compose_enabled`、`algorithm`。  
`ClipPatch` 字段：`name`、`start_sec`、`length_sec`、`source_start_sec`、`playback_rate`、`gain`、`item_gain`、`muted`、`reversed`、`loop_enabled`、`color`、`fade_in_sec`、`fade_out_sec`、`auto_fade_in_sec`、`auto_fade_out_sec`、`fade_in_shape`、`fade_out_shape`、`fade_in_dir`、`fade_out_dir`。  
`CandidateTakeSpec` 字段：`path`（必填）、`name`、`source_start_sec`、`length_sec`、`playback_rate`、`gain`、`normalize`。
`NormalizeSpec` 字段：`mode`（`peak` | `rms`，默认 `peak`）、`target_dbfs`（peak 默认 -1 dBFS，rms 默认 -18 dBFS，范围 [-120, 0]）、`max_gain`（(0, 16]，默认且上限 16）、`allow_attenuation`（默认 true）。可用于 `import_clip.normalize`、`import_candidate_takes.candidates[].normalize`、`hfs_plan_syllables.units[].normalize`、`hfs_plan_arrangement.units[].normalize`：导入/候选测量实际放置的源窗；计划单元测量**该 unit 所有 part 源窗的并集**一次（同一文件的重叠/相邻窗先合并，避免 RMS 重复计数；例如整个 k/a 音节的 `head`/`vowel`/`tail` 共享一个增益，而不是逐 part 或整句归一化），并把同一增益应用到所有 part（含 `vc`/`transition`）。显式 `gain` 在归一化之后相乘；只写 clip/take/part 的 gain，不改源文件、不生成持久化归一化副本。结果原因：`normalized`、`silence_no_gain`、`max_gain_clamped`、`attenuation_disabled`。

`playback_rate` 统一使用原生范围 `[0.1, 10.0]`（`PLAYBACK_RATE_MIN..PLAYBACK_RATE_MAX`，`hfs_get_edit_capabilities.playback_rate_range` 返回 `min`/`max`/`source`），`import_clip`、`import_candidate_takes.candidates[]`、`patch_clip`、`hfs_plan_syllables` 与 `hfs_plan_arrangement` 共用该范围且不静默钳制；越界返回 `INVALID_ARGUMENT`，`details` 含 `field`、`requested`、`actual:null`、`min`、`max`、`effective_source`、`range_source`、`reason:"playback_rate_out_of_range"`。显式倍率写入的 `hfs_edit.write_receipts[]` 字段为 `field:"clip.playback_rate"`、`clip_id`、`track_id`、`requested`、`actual`、`matches_request`、`effective_source`、`source_window_sec`、`reason`（`readback_match`/`kernel_clamped_or_missing`）。

`client_id` 是同批操作可引用的别名；响应 `created_ids` 返回别名到真实 ID 的映射。

`MidiNoteSpec`：`start_sec`、`end_sec`（Take 源域秒；`0 <= start < end <= 86400`）、`note`（0..127，可为小数）、`velocity`（0..127）、`channel`（0..15）、可选 `muted`、`release_velocity`（0..127）。`update_notes[]` 的 `note` 是完整替换，不是增量 patch（字段名 `index` + `note`）。
`MidiExpressionEventSpec`：`time_sec` + `kind`（`{type:"control_change",channel,controller,value}`、`pitch_bend`、`program_change`、`channel_aftertouch`、`poly_aftertouch`、`sys_ex{data}`、`meta{kind,data}`、`raw{data}`）。内核会拒绝/丢弃非法通道、控制器或数值，MCP 在适配层先行校验，不静默丢弃。
MIDI 编辑预算：单个 `edit_midi_take.ops` 1..64 条；每个 `hfs_edit` 批次合计写入音符 ≤4096、表情事件 ≤4096 且其 JSON 序列化字节 ≤262144（导入/替换也计入）；`.mid` 文件 ≤64 MiB、≤256 轨、每文件 ≤200000 音符与 ≤1000000 表情事件。超限返回 `MCP_RESOURCE_LIMIT`，`details.reason="midi_budget_exceeded"` 与 `scope/requested/limit`。`expected_content_hash` 必填且必须匹配当前 Take 内容（`content_hash` 从 MIDI 查询结果读取）；不符返回 `MIDI_CONTENT_CONFLICT`。`set_midi_pitch_source`/量化的 `keep_indices`/`selection` 都与查询返回的全局 `index` 同一规范化快照；越界整笔 `INVALID_ARGUMENT`。

`import_midi_take`/`replace_midi_take` 的 `path` 必须是授权根内的绝对 `.mid`/`.midi` 文件，否则 `MCP_PATH_NOT_ALLOWED`。`note_bpm_mode`：`midi` 保留文件速度图（默认），`project` 缩放到工程 BPM，`specified` 需 `specified_bpm > 0`。合并导入保留首条轨道的文件级 tempo map/拍号/调号/PPQ。

### 4.3 `CurveTransform`

| `mode` | 字段 | 语义 |
| --- | --- | --- |
| `set` | `value` | 区间设为固定值 |
| `ramp` | `from`, `to` | 线性斜坡 |
| `hermite_transition` | `from`, `to` | 零斜率平滑 S 曲线 |
| `contour` | `points[]` | 多控制点轮廓；点含 `time_sec`, `value`, 可选 `shape_to_next`（`linear`/`smooth_step`） |
| `shift` | `amount` | 在当前编辑线上加参数单位偏移 |
| `shift_to_note` | `target_midi` | 只对 pitch：把有声音高相对平移，保留起伏 |
| `flatten_to_note` | `target_midi` | 只对 pitch：主要把有声音高拉平，保留无声帧 |
| `vibrato` | `rate_hz`, `depth`, 可选 `attack_sec`/`release_sec`/`phase_deg` | 叠加颤音；`rate_hz` 为 Hz（0.1–30）；`depth` 为参数原生单位：pitch 是 MIDI 半音（1.0 = 100 cents，0–12），其他参数 0–2400；`phase_deg` 为度；`attack_sec`/`release_sec` 为秒 |
| `smooth` | `window_frames`（1..=201） | 对称移动平均去抖 |

`contour` 的 `points` 元素类型为 `CurveAnchor`，每项含 `time_sec`、`value` 与可选 `shape_to_next`；`shape_to_next` 的类型是 `CurveSegmentShape`（`linear`/`smooth_step`）。`set_tempo` 的 `points` 元素类型为 `TempoPoint`（`position_sec`、`bpm`，及可选 `numerator`/`denominator`/`scale`/`clear_scale），`scale` 为 `TempoScaleSpec`（`key`、`name`、`notes`）。

### 4.4 查询/视图/播放枚举

- `QueryKind`：`timeline`、`beat_position`、`tracks`、`clips`、`curve`、`static`、`param_blocks`、`settings`、`playback`、`history`、`render`、`notebook`、`ledger`、`phrases`、`midi_take`、`midi_notes`、`midi_expression`、`midi_file`。
- `WaitTarget`：`pitch_analysis`、`clip_render`、`gui_view`。
- `ViewTool`：`select`、`draw`、`line`、`vibrato`。
- `HistoryAction`：`undo`、`redo`。
- `TransportAction`：`play`、`stop`、`seek`。
- `StretchAlgorithm`：`signalsmith`、`soundtouch`、`linear`。
- `NotebookAction.kind`：`read`、`upsert_agent_section`、`remove_agent_section`。

### 4.5 Voicebank 类型

- `VoicebankQueryKind`：`phrase`、`syllable`、`vowel`、`onset`、`transition`、`cross_syllable_vc`、`intra_syllable_vc`、`vv`。
- `ReviewState`：`auto_draft`、`needs_review`、`confirmed`、`disabled`。
- `MarkProvenance`：`auto`、`manual`。
- `PhoneRole`：`onset`、`nucleus`、`coda`、`silence`、`breath`。
- `TagScope`：`{kind:"phrase"}` / `{kind:"syllable", syllable_id}` / `{kind:"span", start_sec, end_sec}`。
- `TransitionKind`：`cross_syllable_vc`、`intra_syllable_vc`、`vv`。
- `PlanSyllableMode`：`cv`（默认）、`vcv`、`cvvc`。见 6.3。
- `SyllablePlanUnit`：必填 `unit_id`、`candidate_id`；新放置时 `anchor_sec`、`end_sec` 必填，`replace` 时可省略（锁定为已应用几何）。可选 `lyric`（回显的歌词文本，不参与选样）、`stable_vowel_region_sec`（`[start,end]`）、`transition`（旧自然过渡选择器，省略 `mode` 时兼容；`vcv`/`cvvc` 未给 `transition_candidate_id` 时回退同句选择器）、`mode`（`PlanSyllableMode`，默认 `cv`）、`previous_vowel`（`vcv`/`cvvc` 必填的上一元音标签）、`transition_candidate_id`（规范化 transition 候选 ID；`cvvc` 可跨句）、`fade_sec`、`fade_in_sec`（外侧左淡化，覆盖 `fade_sec` 左边）、`fade_out_sec`（外侧右淡化）、`seams`、`pitch_contour`（`CurveAnchor[]`，绝对工程秒，2..512 点严格递增，首/尾须匹配单元主窗边界（容差 1e-3），与 `target_pitch_midi` 互斥）、`normalize`（`NormalizeSpec`）、`gain`、`target_pitch_midi`。
- `SyllablePlanSeams`：`left`/`right`（单元外侧）与 `head`/`vowel`/`tail`/`transition`/`vc`（按 part 角色覆写；`vc` 用于 `cvvc` 的 VC 桥接 part）；每项为 `PlanSeamOverride`，字段可选 `fade_sec`、`fade_in_sec`、`fade_out_sec`、`shape`、`fade_in_shape`、`fade_out_shape`（1.0 为原生线性形状；显式 `fade_in_*`/`fade_out_*` 优先于 `fade_sec`/`shape`）。应用顺序：单元外侧淡化 → `left`/`right` → 角色覆写。
- `PlanHandoff`（`units[].handoff`）：`mode`、`vowel_anchor_sec`、`target_start_sec`、`target_end_sec`、`boundary_sec`、`previous_window_sec`、`previous_vowel`、`transition_candidate_id`、`fallback_reason`（不适用的项省略/为 `null`）。
- `PlanReplaceRequest`：`{source_plan_id, unit_ids[]}`；见 6.3。
- `ComparePreviewGroup`：必填 `group_id`；可选 `label`、`plan_id`、`track_ids`。

Voicebank 标记层对象（用于 `hfs_voicebank_review.patch` 与 marks 文件）：

| 类型 | 字段 |
| --- | --- |
| `PhoneSegment` | `id`、`label`、`role`、`start_sec`、`end_sec`；可选 `provenance`（默认 `auto`）、`confidence` |
| `SyllableSegment` | `id`、`reading`、`start_sec`、`end_sec`；可选/默认字段 `phone_ids`（默认 `[]`）、`vowel_onset_sec`、`stable_vowel_regions_sec`、`f0_median_midi`、`review_state`（默认 `auto_draft`）、`provenance`（默认 `auto`） |
| `TransitionSegment` | `id`、`reading`、`kind`、`start_sec`、`end_sec`、`boundary_sec`、`from_syllable_id`；可选 `to_syllable_id`、`review_state`、`provenance` |
| `ScopedTag` | `tag`、`scope`（`phrase`/`syllable`/`span`）；可选 `provenance`（默认 `auto`） |

---

## 5. 工程与编辑工具

### 5.1 `hfs_get_context`

- 请求：`{}`（无字段）。
- 返回：`ok`、`instance_id`、`revision`、`scope_revisions`（`tempo_revision`/`track_revisions`）、`gui_revision`、`view_sync_pending`、`settings`、`frame_period_ms`、`algorithm_status`、`discovery_dir`、`next_actions`、`workspace`（同 `hfs_set_workspace` 状态）、`preview_transport: "local_wav_files_only"`、`session_id`、`session`（`session_age_sec`/`session_expires_in_sec`/`session_ttl_sec`）、`permissions`（`edit_project`/`control_ui`/`allow_overwrite`/`file_roots`/`private_root`）、`activity`（`connected_sessions`/`active_calls`/`phase`/`last`）、`guide_version`、`guide_root`、`guide_topics`。

```json
{}
```

### 5.2 `hfs_set_workspace`

设置、清除或读取当前 MCP 会话的本机输出工作区（试听 WAV 与波形文件）。仅保存在内存，不改工程、撤销栈或播放状态。

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `path` | string | 否 | 绝对本地目录，必须位于已授权文件夹或 App 私有输出根内（否则 `MCP_PATH_NOT_ALLOWED`）；不存在时创建并规范化（canonicalize） |
| `clear` | boolean | 否 | `true` 仅解除会话绑定，不删除已写文件；与 `path` 互斥 |

`path` 与 `clear` 都省略时只读状态。返回：`ok`、`configured`、`path`（未配置为 `null`）、`effective_root`、`preview_dir`（`<root>/previews`）、`waveform_dir`（`<root>/waveforms`）、`undoable: false`、`local_file_only: true`。未配置时 `effective_root` 为 App 每用户私有数据目录下的 `mcp/workspace`（`hfs_get_context.workspace.effective_root` 为实际路径）。

```json
{ "path": "E:/work/hfs-session" }
```

### 5.3 `hfs_get_edit_capabilities`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `track_id` | string | 否 | 只返回指定轨道；省略时返回全部轨道 |
| `summary` | boolean | 否 | `true` 返回精简摘要（轨道 id/名称/根轨/算法/参数数量、revision、scope revisions、算法列表、workspace、guide_version）；完整契约需省略或 `false` |

返回包含 `revision`、`scope_revisions`、`tracks[]`（算法/有效参数描述符/静态项/禁用原因）、`algorithms`、`track_properties`、`algorithm_status`、`time_unit`、`curve_frame_period_ms`、`settings`，以及契约：

- `playback_rate_range`：`{min: 0.1, max: 10.0, source}`，`import_clip` / `import_candidate_takes.candidates[]` / `patch_clip` / `hfs_plan_syllables` / `hfs_plan_arrangement` 共用。
- `workspace`：当前会话输出工作区状态。
- `preview_contracts`：`transport: "local_wav_files_only"`、`no_inline_audio: true`、`request_fields`（`workspace`/`output_wav_path`/`expected_revision`/`overwrite`）、`workspace_example`、`response_fields`、`notes`（`workspace` 与 `output_wav_path` 互斥；job 目录与 `manifest.json`；`reel=true` 以 250 ms 静音串接 compare 组）。
- `normalize_contract`：允许字段（`import_clip.normalize`、`import_candidate_takes.candidates[].normalize`、`hfs_plan_syllables.units[].normalize`、`hfs_plan_arrangement.units[].normalize`）、`mode`、默认值（peak -1 dBFS、rms -18 dBFS、`max_gain` 16、`allow_attenuation` true）、示例与测量/回执说明；说明计划单元测量该 unit 所有 part 源窗的并集一次（共享同一增益），回执为 `scope:"unit_parts_union"`、`source_windows`、`source_window_sec`。
- `midi_contract` 给出 Take 时间坐标、查询与编辑类型（含 `midi_file` 查询、`import_midi_take`/`replace_midi_take`/`set_midi_preview`/`attach_midi_pitch_source`/`bake_midi_pitch_source`）、内容哈希、音符下标、变换、音高来源、`file_workflow`、`preview_and_pitch_source`、文件/批量预算和请求示例。
- `arrangement_contract` 给出普通 WAV 规划、试听、提交与换样的工具名、坐标和限制。
- `plan_contracts`：细调字段（`fade_sec`/`fade_in_sec`/`fade_out_sec`/`seams`/`pitch_contour`/`normalize`）、`modes`（`field:"mode"`、`values:["cv","vcv","cvvc"]`、`default:"cv"`、`related_fields:["previous_vowel","transition_candidate_id","transition"]` 及语义说明）、`seams` 字段（含 `vc`）与覆写字段、`pitch_contour` 要求、`parts` 字段说明（`transition`/`vc` 邻接角色不进入目标主音高窗）与 `replace` 请求说明。
- `query_contracts`：`beat_position`/`curve`/`static`/`param_blocks`/`phrases`/`clips_projection`/`midi_take`/`midi_notes`/`midi_expression` 的必填字段、别名（`root_track_id` → `track_id`）、示例与 `curve.always_present_response_fields`（`orig`、`edit`、`edited`、`analysis_pending`、`compose_enabled`、`empty_reason`）。
- `wait_contracts`：各等待目标的必填字段、示例与说明（`pitch_analysis` 用 `root_track_id`/`track_ids`，乐句用 `library_id`+`phrase_ids`+`root_track_id`；不接受 `expected_revision`）。

```json
{ "track_id": "<根轨或子轨 ID>" }
```

### 5.4 `hfs_query`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `kind` | `QueryKind` | 是 | 查询类别 |
| `track_id` | string | 否 | 轨道过滤（`tracks`/`clips` 等）；`curve`/`static`/`param_blocks` 的规范字段（也可是子轨 ID） |
| `clip_id` | string | 否 | Clip 过滤；`midi_take`/`midi_notes`/`midi_expression` 的必填目标 |
| `take_id` | string | 否 | MIDI 查询的 Take 选择；省略=active take（`clip_id` 之外独立可选） |
| `path` | string | 否 | `kind=midi_file` 的必填绝对 `.mid`/`.midi` 路径；必须在已授权文件夹或 App 私有根内 |
| `param` | string | 否 | 参数 ID（`curve`/`static`） |
| `start_frame` | integer | 否 | 曲线起始帧 |
| `frame_count` | integer | 否 | 曲线帧数，最多 20,000 |
| `limit` | integer | 否 | 默认 100，通常限制 1..500 |
| `offset` | integer | 否 | 默认 0 |
| `library_id` | string | 否 | `kind=phrases` 时必须提供已打开库 ID |
| `phrase_ids` | string[] | 否 | `kind=phrases` 的乐句 ID 集合；省略为全部 |
| `root_track_id` | string | 否 | `kind=phrases` 的 F0/Compose 检查根轨；`kind=curve/static/param_blocks` 在省略 `track_id` 时作为根轨别名接受（两者都给时 `track_id` 优先） |
| `reference_track_id` | string | 否 | `kind=phrases` 的可选对照根轨 |
| `project_start_sec` | number | 否 | `phrases` 或 `beat_position` 的工程窗口起点 |
| `project_end_sec` | number | 否 | `phrases` 或 `beat_position` 的工程窗口终点 |
| `include_waveform` | boolean | 否 | 仅 `kind=clips`：`true` 才返回旧的内联 `waveform_preview` 浮点数组；省略/false（默认）返回本地波形文件引用 |
| `fields` | string[] | 否 | 仅 `kind=clips`：1..128 个字段名投影；始终保留 `id`，未知字段返回 `INVALID_ARGUMENT`（`details.unknown_fields`/`details.available_fields`） |

返回外层：`ok`、`revision`、`offset`、`limit`、`data`；`kind=clips` 另有顶层 `meta`：`waveform_preview_storage`（`local_file` | `inline`）、`include_waveform`、`waveform_dir`、`notes`。

- `timeline` / `tracks`：分页对象数据。
- `beat_position` 依据工程速度图返回 `start` 和 `end` 的小节、拍位、拍内小数、BPM 和拍号，以及区间的 `quarter_notes`、`whole_notes`。小节和拍从 1 开始，`fraction` 从 0 开始。默认起点为播放头位置，默认终点等于起点。
- `clips`：默认不内联波形数组。有缓存波形的 clip 返回 `waveform_preview: null`，并附 `waveform_preview_file`（本地 SVG 绝对路径）、`waveform_preview_url`（`file://`）、`waveform_preview_json_file`、`waveform_preview_json_url`、`waveform_preview_summary {points, max_abs, mean_abs, rms}`；文件写在会话工作区 `waveforms/`（临时目录回退）并按 clip 内容哈希命名。传 `include_waveform: true` 才返回旧的内联浮点数组（`meta.waveform_preview_storage="inline"`）。`fields` 投影在生成波形文件之后应用，可用字段包括上述 `waveform_preview_*` 名称（完整列表见 `details.available_fields`），未请求的键不返回、指定但缺失的键为 `null`。
- `curve`：`track_id` 为规范字段，省略时 `root_track_id` 可作为根轨别名（`track_id_alias_used` 标识）；响应始终含 `orig`、`edit`、`edited` 三个数组，`edited` 是逐帧显式编辑布尔掩码（Compose 关闭时仍存在但为空数组 `[]`）、`analysis_pending`、`compose_enabled`、`empty_reason`（如 `compose_disabled`、`empty_curve_range`、`pitch_analysis_pending`）、`target_track_id`、`track_id_alias_used`，以及 `root_track_id`、`param`、`frame_period_ms`、`start_frame`、`analysis_progress`、`pitch_edit_user_modified`、`pitch_edit_backend_available` 等。缺 `track_id`/`root_track_id` 或 `param` 返回 `INVALID_ARGUMENT`，`details` 含 `missing_fields`、`target_root_track_id`、`example`。
- `settings` / `playback` / `history` / `render` / `notebook` / `ledger`：对应状态快照。
- `phrases`（P1 扩展）：返回 `library_id`、`library_revision`、`project_window_sec` 与 `phrases[]`；每句包含 `phrase` 原句视图、`lyric`、`instances[]`（clip/track/root、工程窗、源窗、拍位、按音节映射的 `source_vowel_onset_sec` / `project_vowel_onset_sec` / `vowel_onset_offset_sec` / `vowel_deviation_sec`）、`pitch_summary`、`reference_pitch_summary`、`valid_frames`、`f0_summary`、`pending_reasons`、`frame_data_available`。`pending_reasons` 可区分 `compose_disabled`、`audio_silent`、`pitch_analysis_pending`、`pitch_backend_unavailable`、`gui_sync_pending` 等。
- `midi_take`：仅元数据（`clip_id` 必填）：`take_id`、`is_active`、`name`、`content_hash`、`length_sec`、`note_count`、`expression_count`、`pitch_source`、`pitch_target`、`preview`、`expression_round_trip`、`source_bpm`、`ticks_per_beat`、`pitch_bend_ranges`、`source_path`、各类 tempo/拍号/调号计数；**不内联音符/事件数组**。
- `midi_notes` / `midi_expression`：`clip_id` 必填，`offset`/`limit` 分页（默认 100，最大 500）；返回 `data.{clip_id,take_id,content_hash,total,offset,returned,has_more,notes|events}`。每个条目带整份快照全局 `index`（不是页内下标）。`clips` 默认已剥离波形与 MIDI 数组（`midi_take_note_data` / `midi_note_data` 不再内联）。
- `midi_file`：`path` 必填（授权根内的绝对 `.mid`/`.midi`）。返回 `data.{path,file_size_bytes,track_count,note_count,initial_bpm,has_tempo,duration_sec,ticks_per_beat,is_smpte,tempo_event_count,time_signature_event_count,key_signature_event_count,tempo_events_preview,tracks[],notes_omitted}`；`tracks[]` 每项含 `index`/`name`/`note_count`/`min_note`/`max_note`/`channel_mask`/`has_cc`/`has_pitch_bend`/`has_sysex`/`program`/`length_sec` 等，不内联音符。文件大小/轨数/音符数/表情事件超限返回 `MCP_RESOURCE_LIMIT`（`details.reason="midi_budget_exceeded"`）。

```json
{
  "kind": "phrases",
  "library_id": "<library_id>",
  "phrase_ids": ["line01"],
  "root_track_id": "<根轨 ID>",
  "project_start_sec": 0.0,
  "project_end_sec": 8.0
}
```

### 5.5 `hfs_edit`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `expected_revision` | string | 二选一 | 整工程 CAS revision |
| `expected_scope` | `EditScope` | 二选一 | 根轨级/独立新轨作用域 CAS |
| `idempotency_key` | string | 是 | 1..128 字符；重试必须保持请求内容完全一致 |
| `label` | string | 否 | 操作说明 |
| `operations` | `Operation[]` | 是 | 原子操作批次，通常 1..256 条 |

`import_clip.normalize`、`import_candidate_takes.candidates[].normalize` 接受 `NormalizeSpec`（见 4.2）：按实际放置的源窗测量并计算增益，显式 `gain` 在归一化之后相乘；只写 clip/take 的 gain，不改源文件。规格无效或测量失败返回 `INVALID_ARGUMENT`。

返回字段：`ok`、`committed`、`revision`、`scope_revisions`、`created_ids`、`created_track_ids`、`created_clip_ids`、`syllable_plan_units`、`arrangement_plan_units`、`write_receipts`、`midi_receipts`、`normalization_receipts`、`view_sync_pending`、`render_state`、`replayed`。

`midi_receipts[]`：每个 `create_midi_clip` / `edit_midi_take` / `set_midi_pitch_source` / `quantize_midi_take` / `transpose_midi_take` / `legato_midi_take` / `import_midi_take` / `replace_midi_take` / `set_midi_preview` / `attach_midi_pitch_source` / `bake_midi_pitch_source` 一项，字段 `operation_index`、`kind`、`client_id`、`clip_id`、`take_id`、`previous_content_hash`、`content_hash`、`name`、`note_count`、`expression_count`、`length_sec`、`pitch_source`、`pitch_source_note_count`、`preview`、`content_changed`。`import_midi_take` 与 `bake_midi_pitch_source` 的回执另含 `created_clip_ids`，后者还含 `created_track_ids`。只改 `enabled`/`options` 或试听设置时 `content_hash` 可能不变，但项目 `revision`/`committed` 仍推进。

`write_receipts[]`：每个显式写了 `playback_rate` 的 `import_clip` / `import_candidate_takes` / `patch_clip` 一项，字段 `field:"clip.playback_rate"`、`clip_id`、`track_id`、`requested`、`actual`（提交前从候选时间线回读）、`matches_request`、`effective_source`、`source_window_sec`、`reason`（`readback_match` | `kernel_clamped_or_missing`）。

`normalization_receipts[]`：`import_clip` 项为 `{client_id, clip_id, candidate_index: null, applied_gain, details}`；`import_candidate_takes` 项为 `{client_id, clip_id, take_id, candidate_index, applied_gain, requested_gain, details}`。`hifs edit --save-as` 还会附带 load 边界迁移回执 `{kind:"load_boundary_migration", reason:"load_boundary_cleanup"|"already_normalized", cleared_legacy_dense_pitch_edit_curves, removed_legacy_curve_aliases, retained_legacy_curve_aliases, removed_orphan_param_blocks, retained_param_blocks, migrated_legacy_gain_layers, enabled_legacy_breath_separation_tracks, repaired_source_windows}`，计数对应打开后 warning 的差值。`details` 含 `field`、`mode`、`target_dbfs`、`measured_peak_linear`、`measured_peak_dbfs`、`measured_rms_linear`、`measured_rms_dbfs`、`measured_samples`、`sample_rate`、`channels`、`source_window_sec`、`source_windows[]`、`max_gain`、`allow_attenuation`、`gain`、`computed_gain`、`reason`（`normalized`/`silence_no_gain`/`max_gain_clamped`/`attenuation_disabled`）。

`apply_syllable_plan` 的响应 `syllable_plan_units[]` 每项含 `plan_id`、`unit_id`、`candidate_id`、`anchor_sec`、`end_sec`、`clip_ids`、`take_ids`、`parts[]`、`overlaps`、`seams`；`parts[]` 每项映射 `role`（`whole`/`head`/`vowel`/`tail`/`transition`/`vc`）、`part_index`、`client_id`、`clip_id`、`take_id`、`source_start_sec`/`source_end_sec`/`source_window_sec`、`project_start_sec`/`project_end_sec`/`project_window_sec`、`length_sec`、`playback_rate`、`gain`、`fade_in_sec`/`fade_out_sec`、`fade_in_shape`/`fade_out_shape`、`name`。`clip_ids`/`take_ids`/`overlaps`/`seams` 保留兼容；提交前会重验库版本、媒体哈希、计划重算和工程绑定。

```json
{
  "expected_revision": "<最新 revision>",
  "idempotency_key": "edit-001",
  "label": "拼字提交",
  "operations": [
    {
      "kind": "apply_syllable_plan",
      "plan_id": "plan-vb1-...",
      "library_revision": "vb1-..."
    }
  ]
}
```

### 5.6 `hfs_history`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `action` | `undo` \| `redo` | 否 | 历史动作；与 `position` 二选一 |
| `position` | integer | 否 | 绝对历史位置（即 `hfs_query kind=history` 的 `position`）；与 `action` 二选一 |
| `expected_revision` | string | 是 | 当前工程 CAS |
| `allow_human_undo` | boolean | 否 | 默认 false。Agent 默认只能 undo/redo 来源为 `agent` 的步骤；下一步为人类或导入来源时返回 `HUMAN_EDIT_WOULD_BE_UNDONE`，只有用户明确确认后才能传 true |

`action` 与 `position` 必须恰好给一个：同时给或都不给返回 `INVALID_ARGUMENT`（`details.reason: history_selector_required`）。`position` 越界或等于当前位置返回 `HISTORY_POSITION_INVALID`（`details` 带 `target_position`、`current_position`、`record_count`、`reason: out_of_range | already_current`），目标状态没有快照返回 `HISTORY_SNAPSHOT_MISSING`；`position` 跳跃同样受 `allow_human_undo` 来源保护。

返回：`ok`、`revision`、`history`、`undone_step {source, detail_label, at_ms}`。无可撤销/重做项返回 `HISTORY_EMPTY`。GUI 人工撤销不受此限制。

### 5.7 `hfs_transport`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `action` | `play` \| `stop` \| `seek` | 是 | 播放动作 |
| `position_sec` | number | 否 | `play`/`seek` 的工程秒位置，范围 0..86400 |

返回：`ok`、`playing`、`playhead_sec`。

### 5.8 `hfs_editor_view`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `selected_track_id` | string | 否 | 选中轨道 |
| `selected_clip_id` | string | 否 | 选中 Clip |
| `active_param` | string | 否 | 活动参数 ID |
| `reference_root_track_ids` | string[] | 否 | 参考根轨集合 |
| `tool_mode` | `select` \| `draw` \| `line` \| `vibrato` | 否 | 工具模式 |
| `focus_start_sec` | number | 否 | 视口聚焦起点 |
| `focus_end_sec` | number | 否 | 视口聚焦终点 |
| `seek_playhead` | boolean | 否 | 与 `focus_start_sec` 同用，同时移动播放头 |

省略所有字段读取当前 GUI 视图。只改变选择/视图，不修改音频；窗口不可用/忙时返回 `VIEW_UNAVAILABLE` / `VIEW_BUSY`。

### 5.9 `hfs_wait_ready`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `targets` | `WaitTarget[]` | 是 | `pitch_analysis` / `clip_render` / `gui_view` |
| `track_ids` | string[] | 否 | 指定轨道（会映射到根轨分析） |
| `clip_ids` | string[] | 否 | 指定 Clip 渲染 |
| `root_track_id` | string | 否 | 指定根轨（乐句等待/Pitch 分析） |
| `reference_track_id` | string | 否 | 可选对照根轨 |
| `library_id` | string | 否 | 乐句状态检查所用已打开库 |
| `phrase_ids` | string[] | 否 | 乐句 ID；配合 library_id 检查音频/分析/渲染状态 |
| `project_start_sec` | number | 否 | 乐句工程窗口起点 |
| `project_end_sec` | number | 否 | 乐句工程窗口终点 |
| `timeout_ms` | integer | 否 | 0..30000，默认 5000 |
| `trigger_analysis` | boolean | 否 | 默认 true；主动调度缺失的音高分析 |

返回仅含：`ok`、`ready`、`timed_out`、`elapsed_ms`、`revision`、`status`。不接受 `expected_revision`，也不返回 `outcome`/`revision_changed` 等字段。`status` 按目标返回 `pitch_analysis`、`clip_render`、`gui_view`、`phrases` 等状态；其中 `clip_render` 状态含 `ready_clips`、`pending_clips`、`failed_clips`、`auto_background_render`，乐句状态包含 `pitch_summary`、`reference_pitch_summary`、`valid_frames`、`f0_summary`、`pending_reasons`。`pitch_analysis` 使用 `root_track_id` 或 `track_ids`，乐句检查使用 `library_id`、`phrase_ids`、`root_track_id`。

### 5.10 `hfs_render_preview`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `start_sec` | number | 是 | 预览范围起点（工程秒） |
| `end_sec` | number | 是 | 预览范围终点 |
| `expected_revision` | string | 否 | 提供时校验快照 revision，不一致返回 `REVISION_CONFLICT` |
| `sample_rate` | integer | 否 | 8000..96000，默认 44100 |
| `track_ids` | string[] | 否 | 只隔离指定轨道快照 |
| `apply_pitch_edit` | boolean | 否 | 默认 true；false 使用干声编排 |
| `include_audio` | boolean | 否 | 已废弃：仅为兼容接受并忽略；`true` 在 `warnings` 中追加 `include_audio_ignored_local_files_only`。永不返回内联音频或 `audio_base64` |
| `output_wav_path` | string | 否 | 显式绝对 `.wav` 输出路径（与 `workspace` 互斥）；`manifest_path` 此时为 `null` |
| `workspace` | `PreviewWorkspace` | 否 | `{directory（绝对目录，必填）, request_id?, reel?}`；本次在目录下新建服务端命名的 `job-<request_id|uuid>` 目录，原子写 `preview.wav` 与 `manifest.json`；与 `output_wav_path` 互斥。`reel` 仅 `hfs_compare_preview` 使用 |
| `overwrite` | boolean | 否 | 覆盖已有 WAV 时必须为 true |
| `include_midi_monitor` | boolean | 否 | 默认 false；true 时把 App 同款 MIDI 监听合成叠加进本离线预览（只影响预览文件，不修改工程或 `hfs_export_audio`） |

返回：`ok`、`revision`、`start_sec`、`end_sec`、`duration_sec`、`render_elapsed_ms`、`sample_rate`、`channels`、`apply_pitch_edit`、`include_midi_monitor`、`midi_monitor_clip_ids`、`output_wav_path`（始终是实际写入的本地绝对路径）、`bytes_written`、`sha256`、`frames`、`sample_format: "wav_float32"`、`local_file: true`、`manifest_path`（字符串；仅显式 `output_wav_path` 时为 `null`）、`workspace`（`{directory, job_dir, manifest_path, request_id}` 或 `null`）、`warnings`、`cache_stats`、`metrics`。`metrics` 含峰值、RMS、削波、静音断洞和边界接缝检查等声学指标。不返回 `audio_base64` 或 MCP 音频内容块，已无内联 2.5 MB 上限。省略 `workspace` 与 `output_wav_path` 时写到会话工作区 `previews/` 下的新 job 目录（未配置工作区时为 App 私有根 `mcp/workspace` 回退）；默认拒绝覆盖已有文件。

预算：含留白的预览窗最多 30 秒；`hfs_compare_preview.groups` 最多 16 组、总 PCM ≤ 512 MiB（`MCP_RESOURCE_LIMIT`）。输出路径必须在已授权根内（`MCP_PATH_NOT_ALLOWED`）；已有目标返回 `MCP_OVERWRITE_DENIED`，除非 `overwrite:true` 且用户已开 `allow_overwrite`。

### 5.11 `hfs_save_project`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `expected_revision` | string | 是 | 当前工程 revision |
| `path` | string | 是 | 绝对 `.hshp` 路径，目标已存在时拒绝覆盖 |

返回：`ok`、`path`、`saved_revision`、`current_revision`、`mode: "snapshot_copy"`、`includes_undo_history: false`、`active_project_path`、`active_project_dirty`、`next_action`。不切换当前工程路径、不清除 dirty、不复制媒体。`path` 必须在已授权根内；目标已存在拒绝覆盖（`MCP_OVERWRITE_DENIED`）。**这不是当前活动工程的保存/另存**：真正的 `save`/`save_as` 用 5.17 的 `hfs_project`。

### 5.12 `hfs_settings`

请求 `change` 为 `SettingsChange` 联合类型：

```json
{ "change": { "action": "read" } }
```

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

- `algorithm_override`：`signalsmith` / `soundtouch` / `linear` / `null`（继承 App 默认）。
- `hifigan_mel_stretch_override`：boolean / null。
- 返回：`ok`、`revision`、`data`、`undoable: false`。

### 5.13 `hfs_notebook`

`action` 联合类型：

| `kind` | 必填/可选字段 | 说明 |
| --- | --- | --- |
| `read` | — | 读取 `markdown`、`byte_len`、`agent_sections` |
| `upsert_agent_section` | `section_id`, `title`, `markdown_body`；可选 `expected_revision` | 无损插入/更新受控围栏章节 |
| `remove_agent_section` | `section_id`；可选 `expected_revision` | 删除指定 Agent 围栏章节 |

返回：读取为 `ok`、`revision`、`markdown`、`byte_len`、`agent_sections`；更新为 `ok`、`revision`、`section_id`、`byte_len`、`agent_sections`；删除为 `ok`、`removed`、`revision`、`section_id`。

---

### 5.14 `hfs_plan_arrangement`

直接编排本机 WAV。按[普通音源示例](../skills/hfs-use/voicebank/plain-sources.md)提供以下参数。无需打开声库或写标记。

| 层级 | 必填 | 可选 |
| --- | --- | --- |
| 请求 | 已有 `root_track_id`、`expected_revision` 或 `expected_scope`、非空 `units` | `append_from_plan_id` 或 `replace` |
| 单元 | 唯一 `unit_id`、1–128 个 `fragments` | `anchor_sec`、`end_sec`、`gain`、`normalize`、`pitch_contour` 或 `target_pitch_midi`、`expression` |
| 切片 | `path`（绝对 WAV 路径）、`source_window_sec`（文件秒 [左,右)） | `start_sec` 或 `gap_sec`、`playback_rate`、`gain`、`name`、`fade_in_sec`、`fade_out_sec`、`fade_in_shape`、`fade_out_shape` |

- 首片用工程秒 `start_sec` 定位，省略时以单元锚点为起点。后续切片默认贴接，`gap_sec` 相对上片末尾，跨单元时相对上一单元末尾，负值表示重叠。显式时间与间距互斥。倍率默认 1，长度为源窗时长除以倍率。无自动切片与淡化。
- 锚点默认取最早起点，必须位于单元内。结束时间从最晚末端推导，显式传值须匹配。单元共享源窗并集的规格化增益，再乘单元与切片增益。`pitch_contour` 覆盖整个单元，`expression` 按非 pitch 参数 ID 提供单元内的 `CurveAnchor[]`。App 每条曲线 2–256 个递增控制点，使用工程秒。
- 返回 `plan_id`、`plan_ok`、版本或作用域、`units[]`（含 `parts`、`normalization`、`overlaps`、`replaced_clip_ids`）、`operations`、`conflicts`。展开后最多 256 个操作，每片占两项，另计移除和曲线。只读对听用 `hfs_compare_preview.groups[].plan_id`，提交用 `hfs_edit.operations[]` 的 `apply_arrangement_plan`。回执 `arrangement_plan_units[].parts[]` 含实际片段和 Take ID。两类计划不能混用提交操作。
- 同会话、根轨、工程版本或作用域下用 `append_from_plan_id` 追加到未提交的普通计划。用 `replace.source_plan_id` 和 `replace.unit_ids` 引用已提交的绑定，逐个提供同名新单元的完整切片，保持原锚点和末端。试听及提交时复核每个 WAV 的 SHA-256；素材改变返回 `MEDIA_HASH_MISMATCH`，绑定失效返回 `PLAN_STALE`。

### 5.15 `hfs_get_guide`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `topic` | string | 是 | `agent`、`start`、`project-edit`、`midi`、`beat-transcription`、`audition-delivery`、`voicebank`、`voicebank-production`、`computer-use`、`headless`、`cli`、`scripting`（完整清单见 `details.available_topics` / `guide_topics`） |
| `format` | string | 否 | 只支持 `markdown`（也接受 `md`），默认 markdown |

返回：`ok`、`topic`、`title`、`format: "markdown"`、`guide_version`、`guide_root`、`resource_uri`（`hifishifter://guide/<topic>`）、`markdown`、`script_note`。未知 topic 返回 `INVALID_ARGUMENT`（`details.available_topics`）。指南与脚本随 App 安装包分发；相对脚本路径以 `guide_root` 为根。

### 5.16 `hfs_export_midi`

> 只导出 MIDI Take（及选中的音符）；**编辑后的音高线**导出用 [`hfs_export_pitch_midi`](#521-hfs_export_pitch_midi)（预览用 `hfs_preview_pitch_midi_export`）。

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `clip_id` | string | 是 | 目标 MIDI Take 所在 Clip |
| `take_id` | string | 否 | Take 选择；省略=active take |
| `note_indices` | integer[] | 否 | 全局音符下标（同 `midi_notes` 的 `index`）；省略导出全部；最多 256 项且不能为空 |
| `output_path` | string | 是 | 授权根内的绝对 `.mid`/`.midi` 路径 |
| `overwrite` | boolean | 否 | 默认 false；覆盖已有目标需 true 且用户已开 `allow_overwrite` |
| `expected_revision` | string | 否 | 提供时只导出该 revision 的快照，不符返回 `REVISION_CONFLICT` |

返回：`ok`、`snapshot_revision`、`clip_id`、`take_id`、`output_path`、`bytes_written`、`sha256`、`note_count`、`expression_count`、`start_sec`、`end_sec`、`selected_note_indices`。不修改工程、撤销栈或 dirty 状态。文件以原子方式发布；失败不会破坏已有目标。

### 5.17 `hfs_project`

`action` 联合类型（按 `kind` 区分）：

| `kind` | 字段 | 说明 |
| --- | --- | --- |
| `status` | — | 读取当前工程元数据与 revision；只读 |
| `new` | 可选 `discard_unsaved` | 新建空白活动工程；dirty 且未传 `discard_unsaved: true` 返回 `PROJECT_DIRTY` |
| `open` | `path`；可选 `force`、`discard_unsaved` | 打开授权根内工程；更旧版本保护同 `discard_unsaved`；比当前 App 新的工程返回 `REVISION_CONFLICT`，用户确认后才可 `force:true` |
| `save` | — | 保存到当前活动工程已有路径；无路径返回 `INVALID_ARGUMENT` 并提示用 `save_as` |
| `save_as` | `path`；可选 `overwrite` | 保存并切换活动工程；路径必须已授权；覆盖已有文件还需 `allow_overwrite` 且 `overwrite:true` |
| `import` | `path`；可选 `place_at_playhead`、`import_tempo_map` | 把另一份工程以一步可撤销的 Agent 来源操作导入当前时间线，不替换当前工程 |
| `close` | 可选 `discard_unsaved` | 以空白工程关闭当前工程；dirty 保护同 `new` |

写动作（除 `status`）需要 `edit_project`；返回 `ok`、`action`、`revision`、`project` 等。`hfs_project.save/save_as` 与 `hfs_save_project` 的 `snapshot_copy` 语义不同。


### 5.18 `hfs_validate`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `path` | string | 否 | 授权根内的 `.hshp` 路径；省略时校验当前活动工程 |
| `check_media` | boolean | 否 | 探测被引用媒体文件头（存在性与时长），默认 false |
| `check_hashes` | boolean | 否 | 对比记录的源文件指纹与磁盘文件，默认 false |
| `strict` | boolean | 否 | 把 warning 当 error（原始 severity 仍保留），默认 false |
| `for_render` | boolean | 否 | 附加渲染前置条件检查，默认 false |

返回：`ok`、`summary`（`tracks`/`clips`/`takes`/`duration_sec`/`missing_media`/`errors`/`warnings`）、`findings[]`（`severity`/`code`/`message`/`path`，可选 `object_id`/`details`）；传 `path` 时另有 `path`/`sha256`/`missing_files`，并回显 `for_render` 与 `for_render_ready`。findings 稳定排序（tracks → clips → takes → curves → tempo map → project），重复运行字节一致。不修改工程、撤销栈或 dirty 状态。`for_render` 且时间线无 clip 时 `ok=false`、`for_render_ready=false`。未传 `path` 且当前没有活动工程时返回 `INVALID_ARGUMENT`，`details.reason == "no_active_project"` 并附 `details.next_action`。无头命令行（Headless CLI）的 `hifs validate` 与之同源。

### 5.19 `hfs_plan_reference_pitch`

围绕一个根轨窗口生成**只读**参考音高曲线计划：绑定当前 revision、目标根轨与参考根轨，不修改工程或撤销栈。计划属于本 MCP 会话，可直接作为 `hfs_compare_preview.groups[].plan_id` 渲染候选组。

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `target_track_id` | string | 是 | 要被修改音高曲线的**根轨** ID（compose 必须为 true） |
| `reference_track_id` | string | 是 | 提供有效音高曲线的参考根轨 ID（compose 必须为 true） |
| `start_sec` | number | 是 | 窗口起点（秒，按帧对齐） |
| `end_sec` | number | 是 | 窗口终点（秒，按帧对齐）；需大于 `start_sec`，整窗 ≤ 20,000 帧 |
| `mode` | string | 是 | `contour`：在目标与参考都有有效音高的帧上逐帧复制参考有效音高（包含颤音）；`center`：对每段连续有声音符计算目标与参考的中位数，只施加一个中位数偏移，保留目标自己的起伏 |
| `tolerance_cents` | number | 否 | 差异统计的验收容差，默认 1.0；范围 0–1200。只用于报告，不会钳制或量化写入值 |
| `expected_revision` | string | 否 | 提供时拒绝过期快照（`REVISION_CONFLICT`） |

返回 `ok`、`schema: "hifs-reference-pitch-plan/1"`、`plan_id`、`plan_kind: "reference_pitch"`、`revision`、`target_track_id`、`reference_track_id`、`mode`、`frame_period_ms`、`window`（请求窗口与帧对齐窗口）、`tolerance_cents`、`stats`、`center_shifts[]`、`segments[]`、`operations[]`、`unchanged_scope`、`acceptance` 与 `audition`（同窗三组 compare 的请求提示）。`stats` 含前后差异（`difference_before`/`difference_after` 的 mean/median/max 绝对值）、容差内帧数、目标/参考/可比有声帧数以及跳过原因；`segments[]` 给每段连续变更的帧范围与首尾值；`operations[]` 是可直接提交给 `hfs_edit.operations` 的 `write_curve`（`param: "pitch"`）列表。只影响窗口内的 pitch 曲线：窗口外帧、其他参数、其他根轨、参考轨与源媒体都不会改变。`center` 的 `center_shifts[]` 列出每段的参考/目标中位数与 `shift_cents`。`audition` 里的候选组带有这个 `plan_id`。

错误：`INVALID_ARGUMENT`（不是根轨、同一轨、窗口无有效音高重叠帧、`tolerance_cents` 越界）；`PARAM_DISABLED`（compose 关闭）；`ANALYSIS_PENDING`（音高分析未完成，先 `hfs_wait_ready`）；`MCP_RESOURCE_LIMIT`（窗口超过 20,000 帧）；`PLAN_STALE`（compare preview 时计划已过期）。

### 5.20 `hfs_preview_pitch_midi_export`

只读音高线 MIDI 导出预览；与 App「导出为 MIDI」弹窗共用同一份内核规划，不读音频、不跑 FCPE/GAME、不写文件。

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `tracks` | `PitchMidiExportTrack[]` | 是 | 一至 4096 条导出范围；字段见下表 |

`PitchMidiExportTrack`：

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `track_id` | string | 是 | 持有音高曲线的轨道（参数选区时为所选轨道） |
| `root_track_id` | string | 是 | 导出曲线的根轨（Compose 根轨组共享音高） |
| `start_sec` | number | 是 | 工程绝对秒，区间起点（含） |
| `end_sec` | number | 是 | 工程绝对秒，区间终点（不含），必须大于 `start_sec` |
| `name` | string | 否 | MIDI 轨道名；省略时用时间线轨道名 |
| `clip_id` | string | 否 | 非 Compose 轨道作为音高曲线回退的 Clip |

返回：`ok`、`snapshot_revision`、`game_available`、`game_unavailable_reason`、`total_sec`、`audio_covered_sec`、`audio_uncovered_sec`、`game_window_count`、`game_unit_count`、`legacy_unit_count`、`tracks[]`（`name`、`start_sec`、`end_sec`、`audio_covered_sec`、`audio_uncovered_sec`、`game_window_count`）。不修改工程、撤销栈或 dirty 状态。

### 5.21 `hfs_export_pitch_midi`

把**编辑后的音高线**（不是 MIDI Take；MIDI Take 用 `hfs_export_midi`）导出为 `.mid`/`.midi`。与 App 导出弹窗同一内核路径：默认智能分段优先使用 GAME 音符边界，其余区段用经典曲线分段。

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `tracks` | `PitchMidiExportTrack[]` | 是 | 同 `hfs_preview_pitch_midi_export`；一至 4096 条 |
| `output_path` | string | 是 | 授权根内的绝对 `.mid`/`.midi` 路径 |
| `segmentation_mode` | string | 否 | `auto`（默认）：有音频覆盖的区段用 GAME 音符边界，其余用经典曲线分段；`legacy`：不读音频，完全走旧曲线扫描 |
| `export_slides_as_pitch_bend` | boolean | 否 | 默认 `false`；开启后连续滑音保留在一个音符内并用弯音轮表示；关闭时完全不写弯音轮数据（含弯音灵敏度 RPN） |
| `move_export_region_to_start` | boolean | 否 | 默认 `false`；开启后导出范围从 MIDI tick 0 开始，并把区域内生效的 BPM/拍号/音阶变化重定基到该起点 |
| `overwrite` | boolean | 否 | 默认 false；覆盖已有目标需 true 且用户已开 `allow_overwrite` |
| `expected_revision` | string | 否 | 提供时只导出该 revision 的快照，不符返回 `REVISION_CONFLICT` |

返回：`ok`、`snapshot_revision`、`output_path`、`bytes_written`、`sha256`、`note_count`、`game_note_count`、`legacy_note_count`、`game_window_count`、`fallback_range_count`、`warnings[]`（`{code, message}`）、`elapsed_ms`、`segmentation_mode`、`export_slides_as_pitch_bend`、`move_export_region_to_start`。`warnings[].code`：`GAME_MODEL_UNAVAILABLE`、`GAME_ANALYSIS_FAILED`、`GAME_EMPTY_SEGMENTATION`、`GAME_SKIPPED_PITCH_SOURCE`、`GAME_PITCH_RANGE_CLAMPED`。导出是只读操作：不写 `take.syllable_analysis` / `game_block_baseline`，不修改工程、撤销栈或 dirty 状态；文件以原子方式发布。`no_pitch_data` 返回 `PITCH_UNAVAILABLE`；`pitch_midi_export_busy` 返回 `MCP_BUSY`。

## 6. Voicebank 工具（P0/P1/P2）

### 6.1 `hfs_voicebank_open`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `manifest_path` | string | 是 | 绝对 `voicebank.json` 路径 |
| `validate_only` | boolean | 否 | true 时仅校验，不注册到当前会话库表 |

成功返回 `ok`、`library_id`、`library_revision`、`name`、`default_language`、`singer`、`aligner_revision`、`stats`、`pending_review_count`、`manifest_path`、`validate_only`、`issues: []`。校验失败返回 `VOICEBANK_SCHEMA_INVALID` 等错误，`details.issues[]` 一次列出所有问题及 `file`/`phrase_id`/`field_path`/`message`。

```json
{ "manifest_path": "E:/voicebank/demo/voicebank.json", "validate_only": false }
```

### 6.2 `hfs_voicebank_query`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `library_id` | string | 是 | 已打开库 ID |
| `phrase_id` | string | 否 | 读取指定原句并同时返回原句视图 |
| `reading` | string | 否 | 读音精确过滤 |
| `vowel` | string | 否 | 元音过滤 |
| `kind` | `VoicebankQueryKind` | 否 | 候选类别 |
| `previous` | string | 否 | 前一个音素 |
| `next` | string | 否 | 后一个音素 |
| `pitch_min_midi` | number | 否 | F0 下限（MIDI） |
| `pitch_max_midi` | number | 否 | F0 上限 |
| `duration_min_sec` | number | 否 | 时长下限 |
| `duration_max_sec` | number | 否 | 时长上限 |
| `tags` | string[] | 否 | 标签过滤 |
| `target_pitch_midi` | number | 否 | 评分目标音高 |
| `target_duration_sec` | number | 否 | 评分目标时长 |
| `allow_unconfirmed_auto` | boolean | 否 | 是否允许自动草稿；默认 false |
| `limit` | integer | 否 | 分页大小 |
| `offset` | integer | 否 | 分页偏移 |

返回 `ok`、`library_id`、`library_revision`、`total`、`offset`、`limit`、`candidates[]`、`excluded_by_review`；当传 `phrase_id` 时附加 `phrase` 视图；当没有完整 CV 候选时可能返回 `cross_sample_recommendations[]`（两个独立源窗：字头候选 + 元音候选，带复听泄漏提示）。

候选字段包括：`candidate_id`、`phrase_id`、`object_id`、`kind`、`reading`、`lyric`、`language`、`sample_rate`、`wav_rel_path`、`content_sha256`、`start_sec`、`end_sec`、`duration_sec`、`vowel_onset_sec`、`stable_vowel_regions_sec`、`f0_median_midi`、`review_state`、`phrase_review_state`、`effective_review_state`、`provenance`、`phones[]`、`vowel`/`vowels`、`previous_phone`、`next_phone`、`transition_kind`、`from_syllable_id`、`to_syllable_id`、`boundary_sec`、`tags`、`context_window`、`estimated_rate`、`score`、`ranking_reasons`。

### 6.3 `hfs_plan_syllables`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `library_id` | string | 是 | 已打开库 ID |
| `library_revision` | string | 是 | 规划绑定的库版本 |
| `root_track_id` | string | 是 | 目标根轨 ID |
| `expected_revision` | string | 二选一 | 整工程 revision |
| `expected_scope` | `EditScope` | 二选一 | 根轨/独立新轨作用域 |
| `allow_unconfirmed_auto` | boolean | 否 | 是否允许自动草稿试拼；默认 false |
| `replace` | `PlanReplaceRequest` | 否 | `{source_plan_id, unit_ids[]}`：按服务器记录的应用绑定原子换样；见下 |
| `units` | `SyllablePlanUnit[]` | 是 | 每字 `unit_id`、`candidate_id`、`anchor_sec`、`end_sec`（`replace` 时可省略），可选 `lyric`（回显的歌词文本，不参与选样）、`mode`/`previous_vowel`/`transition_candidate_id`、稳定区/过渡/淡化/接缝细调/音高轮廓/归一化/增益/目标音高 |

返回 `plan_id`、`ok`、`plan_ok`、`library_id`、`library_revision`、`root_track_id`、`expected_revision`、`expected_scope`、`replace`、`input_units[]`、`units[]`、`operations[]`、`conflicts[]`、`media_hashes{}`。`units[]` 每项含 `lyric`（若输入提供）、`mode`、`previous_vowel`、`transition_candidate_id`、`handoff`、源/工程窗、`parts[]`、`overlaps`、`alternatives`、`conflicts`、`operation_indices` 等；`parts[]` 含 `role`（`whole`/`head`/`vowel`/`tail`/`transition`/`vc`）、`part_index`、`client_id`、`source_start_sec`/`source_end_sec`/`source_window_sec`、`project_start_sec`/`project_end_sec`/`project_window_sec`、`length_sec`、`playback_rate`、`gain`、`fade_in_sec`/`fade_out_sec`、`fade_in_shape`/`fade_out_shape`、`source_fade_in_sec`/`source_fade_out_sec` 等；apply 后由 `hfs_edit.syllable_plan_units[].parts[]` 补上 `clip_id`/`take_id`。邻接角色 `transition`/`vc` 不进入目标主音高窗。`units[]` 回显 `pitch_contour`、`normalize`、`normalization`（归一化回执：`scope:"unit_parts_union"`、`source_window_sec`（单个合并区间或 `null`）、`source_windows[] [{path,start_sec,end_sec}]`、测量值、`gain`、`reason`、`unit_gain`、`applied_normalization_gain`）与 `replaced_clip_ids`。`operations[].kind` 包含 `import_clip`、`patch_clip`、`transform_curve`、`transform_contour`、`remove_clip`。计划的冲突返回 `ok=false`，完整计划在 `details.plan`，并带受影响 `unit_id`/操作序号/候选序号。

`mode` 原生拼字模式（缺省 `cv`）：

- `cv`：目标辅音+元音窗口（原行为）。显式 `mode="cv"` 同时给 `transition`/`previous_vowel`/`transition_candidate_id` 报 `MODE_CONFLICTS`；省略 `mode` 却给 `previous_vowel`/`transition_candidate_id` 报 `MODE_REQUIRED`；省略 `mode` 只给 `transition` 时保持旧的自然过渡附加。
- `vcv`：需要 `previous_vowel` 与**同一句**中紧邻上一音节到目标音节的 `cross_syllable_vc` 过渡（校验上一元音标签/音素窗、目标辅音/onset 标签、边界≈辅音起点且上一元音终点≈边界，容差约 1 个采样周期）。源窗起点回退到过渡起点（上一元音），上一元音/辅音保持原速，只拉伸稳定元音核区，不额外生成 transition part。工程起点 = `anchor - (vowel_onset - source_start)`。
- `cvvc`：需要 `previous_vowel` 与过渡候选（`transition_candidate_id` 可来自另一句做跨句 VC）；同样校验边界与音素规则。工程起点按目标音节 `anchor - (vowel_onset - candidate.start)` 计算。`incoming = min(default_internal_fade, right_boundary, (target_onset_end - candidate.start)/2, (anchor - candidate.start)/2)`，必须 ≥ 0.001，否则 `INSUFFICIENT_VC_OVERLAP`。VC 桥接 part 位于 `parts[]`/`operations[]` 最前：`vc_start = target_project_start - (boundary - left)`，长度 `(boundary - left) + incoming`，`fade_out = incoming`；目标首 part `fade_in = incoming`；VC `fade_in = min(outer_in, (boundary - left)/2)`；目标 parts 在其后。
- 外侧淡化默认：`vcv`/`cvvc` 省略 `fade_in_sec`/`fade_out_sec` 时 `outer_in = min(0.006, total/8)`、`outer_out = min(0.018, total/6)`（显式字段覆盖）；内部淡化仍由 `fade_sec`/`seams` 控制，VC part 用 `seams.vc`；`cv` 保持旧默认行为。
- `units[].handoff`：`{mode, vowel_anchor_sec, target_start_sec, target_end_sec, boundary_sec, previous_window_sec, previous_vowel, transition_candidate_id, fallback_reason}`（不适用项为 `null`/省略）。

细调字段（均可选，无这些字段时旧计划兼容）：

- `fade_in_sec` / `fade_out_sec`：单元外侧左/右淡化，覆盖 `fade_sec` 对应侧；`fade_sec` 仍是内部/默认淡化。
- `seams`：`{left, right, head, vowel, tail, transition, vc}`，每项 `PlanSeamOverride`（`fade_sec`、`fade_in_sec`、`fade_out_sec`、`shape`、`fade_in_shape`、`fade_out_shape`），按单元外侧/角色覆写接缝宽度与形状；`seams.vc` 覆写 `cvvc` 的 VC 桥接 part。
- `pitch_contour`：`CurveAnchor[]`，绝对工程秒的 F0 控制点（2..512 点、时间严格递增、值在 0..127、首/尾须匹配该单元主窗边界（容差 1e-3））；与 `target_pitch_midi` 互斥。
- `normalize`：`NormalizeSpec`；只测量一次该 unit 所有 part 源窗的并集（同一源文件的重叠/相邻窗先合并避免 RMS 重复计数；例如整个 k/a 音节共享一个增益，而不是逐 part 或整句归一化），同一增益应用到该单元所有 part（含 `vc`/`transition`），再乘以显式 `gain`。回执字段见上。

校验冲突码（顶层错误码通常为 `INVALID_ARGUMENT`；过渡审核/哈希冲突为 `REVIEW_REQUIRED`/`MEDIA_HASH_MISMATCH`；`details.conflicts[]`/`details.plan.units[].conflicts[]` 带 `code`、`field_path`、`message`）：`PITCH_CONTOUR_INVALID`、`PITCH_CONTOUR_RANGE_MISMATCH`、`CONFLICTING_PITCH_TARGETS`、`INVALID_FADE`、`NORMALIZATION_FAILED`；模式/过渡新增 `MODE_CONFLICTS`、`MODE_REQUIRED`、`PREVIOUS_VOWEL_REQUIRED`、`PREVIOUS_VOWEL_MISMATCH`、`TRANSITION_PHRASE_MISMATCH`、`TRANSITION_NOT_ADJACENT`、`TRANSITION_KIND_MISMATCH`、`TRANSITION_BOUNDARY_INVALID`、`TRANSITION_ONSET_MISMATCH`、`INVALID_TRANSITION_CANDIDATE`、`NO_TARGET_ONSET`、`INSUFFICIENT_VC_OVERLAP`、`INSUFFICIENT_PREROLL`。过渡候选同样校验审核状态与媒体哈希（`REVIEW_REQUIRED`/`MEDIA_HASH_MISMATCH`）。

`replace`：`{source_plan_id, unit_ids[]}`。只接受当前 MCP 会话中**已成功应用**且绑定 clip 仍存在于时间线的源计划（否则 `PLAN_STALE`，`details` 给出原因/缺失绑定）；源计划的库与根轨须匹配；`units` 必须恰好包含 `replace.unit_ids` 中的每个 `unit_id`。候选与可选细调字段来自本次请求；`anchor_sec`/`end_sec` 可省略（省略时复用服务器绑定的几何；若提供必须与已应用值一致，否则 `INVALID_ARGUMENT` 且 `details.reason="anchor_locked_on_replace"`/`"end_locked_on_replace"`）。`replace` 继承源计划的 `mode`/`previous_vowel`/`transition_candidate_id`，显式切回 `mode="cv"` 会清空继承的过渡字段；`plan_id_material` 包含 `mode`/`previous_vowel`/`transition_candidate_id` 等新字段。生成的 `operations` 先为旧 clip 生成 `remove_clip`，再生成新单元的导入/曲线操作；由一次 `hfs_edit` 原子提交并可一次 undo。服务端记录 applied `unit → part → clip/take` 绑定，链式 `replace` 无需客户端按查询下标映射；未应用、缺失或 clip 已删除的绑定返回 `PLAN_STALE`。

自动草稿试拼还必须存在当前 `library_revision`、匹配 `object_id` 且覆盖候选时间窗的复核 audit；否则返回 `REVIEW_REQUIRED` 及 `details.affected_phrase_ids`。

### 6.4 `hfs_compare_preview`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `start_sec` | number | 是 | 对比窗口起点 |
| `end_sec` | number | 是 | 对比窗口终点 |
| `padding_before_sec` | number | 否 | 前留白 |
| `padding_after_sec` | number | 否 | 后留白 |
| `reference_track_ids` | string[] | 否 | 参考组轨道 |
| `existing_track_ids` | string[] | 否 | 现有组轨道 |
| `plan_id` | string | 否 | 快捷候选组计划 ID |
| `groups` | `ComparePreviewGroup[]` | 否 | 显式组：`group_id` + `track_ids` 或 `plan_id`；可选 `role`（`reference`/`existing`/`candidate`）用于听审包 |
| `loudness_match` | boolean | 否 | 是否按 RMS 匹配响度 |
| `sample_rate` | integer | 否 | 输出采样率 |
| `expected_revision` | string | 否 | 提供时校验冻结快照 revision，不一致返回 `REVISION_CONFLICT` |
| `include_audio` | boolean | 否 | 已废弃：仅为兼容接受并忽略；`true` 在 `warnings` 中追加 `include_audio_ignored_local_files_only` |
| `output_wav_path` | string | 否 | 显式输出：单组写该绝对 `.wav` 路径；多组写 `<stem>__<sanitized group_id>.wav`；与 `workspace` 互斥 |
| `workspace` | `PreviewWorkspace` | 否 | `{directory（绝对目录，必填）, request_id?, reel?}`；本次新建 `job-<request_id|uuid>` 目录，按请求顺序写分组 `01.wav`、`02.wav`… 与 `manifest.json`；`reel: true` 额外写按请求顺序、组间 250 ms 静音的 `reel.wav`；与 `output_wav_path` 互斥 |
| `overwrite` | boolean | 否 | 覆盖已有输出 |
| `audition_packet` | `AuditionPacketRequest` | 否 | 听审包附带报告：`change_summary?`、`unchanged?[]`、`heard_by_agent?`、`heard_group_ids?[]`、`needs_human_group_ids?[]`、`notes?`；组 ID 必须存在于本次 groups |

返回 `ok`、`revision`、`request_id`、`manifest_path`、`job_dir`、`start_sec`、`end_sec`、`padded_start_sec`、`padded_end_sec`、`sample_rate`、`loudness_match`、`local_file: true`、`reel_path`、`reel_frames`、`reel_gap_ms: 250`、`warnings`、`groups[]`、`audition_packet`；显式 `output_wav_path`（无 job）时 `request_id`/`manifest_path`/`job_dir`/`reel_path`/`reel_frames` 为 `null`，workspace 未传 `request_id` 时 `request_id` 也为 `null`。每组含 `group_id`、`label`、`plan_id`、`track_ids`（实际参与轨）、`duration_sec`、`sample_rate`、`channels`、`frames`、`raw_metrics`、`loudness_match`（目标 RMS、匹配增益、峰值、削波）、`path`（本地绝对 WAV 路径）、`bytes`、`sha256`、`reel_start_frame`（无 reel 时为 `null`）。不返回 `audio_base64` 或音频内容块；`include_audio` 被忽略。已有文件默认拒绝覆盖。渲染使用冻结快照，不改变 GUI 播放头、选择、静音和推子。

**听审包（`audition_packet`，`hifs-audition-packet/1`）**：每次 `hfs_compare_preview` 都返回，并一并写入 `manifest.json`。它声明 `snapshot.same_snapshot`/`same_time_origin`、窗口与采样率、`local_file_only: true`，以及 `versions[]`（`group_id`、`role`、`label`、`plan_id`、`track_ids`、`path`、`sha256`、`frames`、`duration_sec`、`raw_metrics`、`loudness_match`、`pitch_edit_application`、`warnings`）。`role` 按 `groups[].role` 优先，否则按 `group_id`（`reference`/`existing`/`candidate`）推断，其余为 `other`。`heard_by_agent`、`heard_group_ids`、`needs_human_group_ids` 是**调用者报告**（`agent_report_only: true`），不是已核实的听审证据：未提供分组时，未被列为已听的分组进入 `needs_human_group_ids`。没有打开本地 WAV 就不能把 `heard_by_agent` 设为 true；最终判断仍归人。`change_summary`、`unchanged` 与 `notes` 原样回显在包和 `manifest.json` 中。

预算：`groups` 最多 16 组，含留白每组最多 30 秒，总 PCM ≤ 512 MiB；超限返回 `MCP_RESOURCE_LIMIT`（`details.requested_bytes`/`limit_bytes` 等），在渲染前拒绝。

```json
{
  "expected_revision": "<当前 revision>",
  "start_sec": 0.9,
  "end_sec": 1.8,
  "groups": [
    { "group_id": "existing", "track_ids": ["<根轨 ID>"] },
    { "group_id": "candidate", "plan_id": "<plan_id>" }
  ],
  "workspace": {
    "directory": "E:/work/listen",
    "request_id": "line07-round03",
    "reel": true
  }
}
```

### 6.5 `hfs_export_audio`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `output_path` | string | 是 | 绝对 `.wav`/`.mp3`/`.flac` 输出路径（扩展名必须与 `format` 一致） |
| `start_sec` | number | 是 | 目标起点 |
| `end_sec` | number | 是 | 目标终点 |
| `track_ids` | string[] | 否 | 显式参与轨道集合；参考/未选轨道不参与。`track_selection` 为 `all`/`audible` 时可省略；省略 `track_selection` 或 `scope:"ids"` 时必须非空 |
| `track_selection` | object | 否 | `{scope:"ids"|"all"|"audible", include_muted?:boolean}`；`all` 为所有有 clip 的根轨，`audible` 再按 muted/solo 过滤；`scope:"ids"` 使用 `track_ids` |
| `split_tracks_dir` | string | 否 | 导出每轨同格式文件的绝对目录 |
| `sample_rate` | integer | 否 | 输出采样率 |
| `apply_pitch_edit` | boolean | 否 | 默认 true |
| `overwrite` | boolean | 否 | 覆盖已有输出 |
| `collect_media_dir` | string | 否 | 复制源媒体到绝对目录 |
| `expected_revision` | string | 否 | 提供时校验固定快照；变化拒绝导出 |
| `library_id` | string | 否 | 可选用 voicebank 报告末字 |
| `phrase_ids` | string[] | 否 | 可选用 voicebank 报告末字 |
| `project_copy_path` | string | 否 | 绝对 `.hshp` 工程副本路径；副本媒体指向收集目录（未给 `collect_media_dir` 时使用 `<工程名>_media/`） |
| `format` | string | 否 | `wav`/`mp3`/`flac`；省略时从扩展名推断；与扩展名不一致返回 `INVALID_ARGUMENT` |
| `quality` | object | 否 | `{bit_depth?}`（WAV `i16`/`i24`/`f32`，FLAC `i16`/`i24`，MP3 不支持）、`dither?`（`none`/`tpdf`）、`channel_mode?`（`stereo`/`mono`）、`mp3_bitrate?`（`{mode:"cbr",bitrate_kbps}` 或 `{mode:"vbr",quality_index}`）、`flac_compression_level?`（0..8）；与格式不匹配的字段返回 `INVALID_ARGUMENT` |
| `peak_guard_dbfs` | number | 否 | 可选输出电平护栏（`-60.0..=0.0` dBFS）。混音完成后按实测峰值做一次线性衰减（只衰减不提升）；省略时导出与现状逐字节一致。开启后返回 `peak_guard` 回执 |

返回 `ok`、`snapshot_revision`、`start_sec`、`end_sec`、`sample_rate`、`duration_sec`、`output_path`、`format`、`quality`、`participating_tracks`、`split_files[]`、`missing_media[]`、`collected_media[]`、`peak_linear`、`peak_dbfs`、`clipped_samples`、`sample_frames_exported`、`last_word`、`last_clip`、`apply_pitch_edit`、`project_copy`；`peak_guard_dbfs` 开启时另有 `peak_guard` 回执：`target_dbfs`、`peak_before_dbfs`、`peak_after_dbfs`、`applied_gain_db`、`clipped_after`。

MP3 采样率仅支持 8000/11025/12000/16000/22050/24000/32000/44100/48000 Hz；其他值返回 `INVALID_ARGUMENT`（`details.reason="mp3_unsupported_sample_rate"`）。

预算：WAV 导出超过 512 MiB PCM 时自动分块流式渲染（最终 WAV 不受该限制）；MP3/FLAC 导出仍受 512 MiB 预算；`track_ids`/`phrase_ids` 等 ID 数组 ≤ 256 项并去重；超限返回 `MCP_RESOURCE_LIMIT`。`output_path`、`split_tracks_dir`、`collect_media_dir`、`project_copy_path` 都必须在已授权根内；覆盖已有文件需 `overwrite:true` 且用户已开 `allow_overwrite`，当前工程/源媒体永不可覆盖。`project_copy_path` 与 `collect_media_dir` 也遵循同一 `overwrite` 门：`true` 时替换同名文件，`false` 时已存在的 `project_copy_path` 在渲染前立即 `MCP_OVERWRITE_DENIED`，`collect_media_dir` 的同名文件改用 `_1` 后缀并在 `collected_media[].copied_path` 报告实际路径。

### 6.6 `hfs_voicebank_review`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `library_id` | string | 是 | 已打开库 ID |
| `expected_library_revision` | string | 写入时必填 | 待发布库版本 |
| `phrase_id` | string | 单句读取/写入时必填 | 目标乐句 |
| `patch` | `VoicebankReviewPatch` | 写入时必填 | 标记补丁；某层为 `Some` 表示整层替换 |
| `source` | value | 否 | 写入来源记录（对象或对象数组） |
| `audit` | `VoicebankAuditRequest` | Agent 写入时必填 | 听审记录 |
| `pending_only` | boolean | 否 | 读取队列默认 true |
| `limit` / `offset` | integer | 否 | 队列分页 |

`VoicebankReviewPatch` 字段：`review_state`、`language`、`lyric`、`phones[]`、`syllables[]`、`transitions[]`、`tags[]`。  
`VoicebankAuditRequest` 字段：`object_id`（必填）、`time_window_sec`、`source_version`、`method`、`heard_issue`、`change`、`result`、`remaining_doubt`。

- 读取：省略 `patch`；传 `phrase_id` 返回 `phrase`/`marks`/`audit`/`sources`，不传则返回审核队列 `queue`。
- 写入：MCP 固定以 **Agent** 身份写入；可写 `auto_draft`、`needs_review`、`disabled` 等，但不能写 `confirmed`（返回 `REVIEW_REQUIRED`）；Agent 修改保留 `provenance=auto`，已人工/confirmed/disabled 对象会被保留；必须携带 audit。
- Agent 提交的 audit 固定记录 `origin: "agent_self_report"`（即使自填 `method: "model_listening"`、`result: "passed"` 也不解锁门禁）；`allow_unconfirmed_auto: true` 只接受当前 `library_revision`、匹配对象/时间窗且 `origin: "producer_ui"` 的 App 制作人路径 audit。空 patch 的 audit 不会改变门禁。
- 发布结果返回 `library_id`、`library_revision`、`previous_library_revision`、`phrase_id`、`marks`、`changed`、`preserved[]`、`changes[]`、`written_files[]`、`audit[]`。

> `confirmed` 只能由 App 的制作人界面写入；MCP 不再区分其他身份。

---

## 7. 错误码

机器可读列表见 [`docs/schemas/mcp-tools.schema.json`](schemas/mcp-tools.schema.json) 的 `error_codes`。当前域错误码：

- 并发/幂等：`REVISION_CONFLICT`、`IDEMPOTENCY_CONFLICT`
- 参数与查找：`INVALID_ARGUMENT`、`INVALID_HIERARCHY`、`TRACK_NOT_FOUND`、`CLIP_NOT_FOUND`
- 参数与模型：`PARAM_NOT_SUPPORTED`、`PARAM_DISABLED`、`PARAM_BLOCK_INVALID`、`ANALYSIS_PENDING`、`PITCH_UNAVAILABLE`
- 历史/编辑器/视图：`HISTORY_EMPTY`、`EDITOR_BUSY`、`VIEW_BUSY`、`VIEW_UNAVAILABLE`、`VIEW_UPDATE_FAILED`
- 保存/预览/等待：`SAVE_FAILED`、`PREVIEW_RENDER_FAILED`、`WAIT_TIMEOUT`、`SERIALIZATION_FAILED`、`EDITOR_TASK_FAILED`
- MIDI：`TAKE_NOT_FOUND`、`NOT_A_MIDI_TAKE`、`MIDI_CONTENT_CONFLICT`（MIDI 哈希过期/并发修改；`details.current_content_hash`）
- 认证/权限/路径/资源：`MCP_UNAUTHORIZED`（HTTP 401，仅在开启访问令牌时缺少或错误 token）、`MCP_FORBIDDEN`（HTTP 403，Host/Origin）、`MCP_READ_ONLY`、`MCP_UI_CONTROL_DISABLED`、`MCP_PATH_NOT_ALLOWED`、`MCP_OVERWRITE_DENIED`、`MCP_RESOURCE_LIMIT`、`MCP_BUSY`、`MCP_CANCELLED`
- 会话/历史保护：`SESSION_EXPIRED`（会话空闲 TTL 30 分钟）、`HUMAN_EDIT_WOULD_BE_UNDONE`（跨人类/导入步骤，需 `allow_human_undo:true`）
- 工程生命周期：`PROJECT_DIRTY`（`hfs_project` 的 new/open/close 会丢弃未保存工程，需先保存或显式 `discard_unsaved:true`）、`PROJECT_INVALID`（`.hshp` 结构无效）、`PROJECT_VERSION_TOO_NEW`（工程文件版本高于当前构建，需用户确认后 `force`）
- 无头命令行：`MODEL_UNAVAILABLE`（模型目录/权重不可用）、`BATCH_VARIABLE_UNRESOLVED`（批处理占位符无法解析）、`OUTPUT_EXISTS`（默认拒绝覆盖已有输出）、`VALIDATION_FAILED`（`hifs validate` / `hifs verify` 报告失败）、`CLIPPING_UNVERIFIED`（`hifs verify --deep` 无法确认削波，warning 而非失败）、`BATCH_SKIPPED`（fail-fast 未执行的 job）、`BATCH_FAILED`（批处理有 job 失败）、`INTERNAL_ERROR`（未归类的内部错误）
- Voicebank：`VOICEBANK_SCHEMA_INVALID`、`MEDIA_HASH_MISMATCH`、`MARK_REFERENCE_INVALID`、`REVIEW_REQUIRED`、`INSUFFICIENT_PREROLL`、`NO_STABLE_REGION`、`PLAN_STALE`、`PHRASE_NOT_FOUND`、`CANDIDATE_NOT_FOUND`、`IO_ERROR`

补充：`playback_rate` 越界（`details.reason="playback_rate_out_of_range"`）、`normalize` 规格/测量无效、`hfs_query` 缺必填字段或未知投影字段、`workspace` 与 `output_wav_path` 同时给出等均返回 `INVALID_ARGUMENT`；`hfs_plan_syllables` 的细调校验码（`PITCH_CONTOUR_INVALID` 等）位于 `details.conflicts[].code`，顶层仍是 `INVALID_ARGUMENT`。`PLAN_STALE` 语义不变，另用于 `replace` 源计划未在本会话成功应用或绑定 clip 已被删除的情况。

领域失败返回 `ok=false` + `code`/`message`/可选 `object`/`details`；权限/路径拒绝的 `details` 给出缺少的权限或 `allowed_roots`，资源上限给出 `requested`/`limit`。工具参数反序列化失败也返回结构化 `INVALID_ARGUMENT`（`details.field_errors[]`、`hint`、`retryable:false`），HTTP 401/403 也有结构化 JSON。重试前请先读取最新 revision、库 revision 或计划状态，并避免无条件覆盖人工编辑。

---

## 8. 相关文件

- 使用说明与推荐流程：[`docs/mcp.md`](mcp.md)
- voicebank 需求草案：[`docs/plans/2026-12-14-voicebank-mcp-requirements.md`](plans/2026-12-14-voicebank-mcp-requirements.md)
- 工具 Schema 快照：[`docs/schemas/mcp-tools.schema.json`](schemas/mcp-tools.schema.json)
- Voicebank marks/清单 Schema：[`docs/schemas/voicebank-marks.schema.json`](schemas/voicebank-marks.schema.json)
- 类型契约：[`backend/hifishifter-mcp/src/contract.rs`](../backend/hifishifter-mcp/src/contract.rs)
- MCP 服务注册与工具注册：[`backend/hifishifter-mcp/src/server.rs`](../backend/hifishifter-mcp/src/server.rs)
- App 适配器：[`backend/src-tauri/src/mcp/editor.rs`](../backend/src-tauri/src/mcp/editor.rs)
- 本地文件输出与预览：[`backend/src-tauri/src/mcp/preview.rs`](../backend/src-tauri/src/mcp/preview.rs)、[工作区](../backend/src-tauri/src/mcp/workspace.rs)、[波形文件](../backend/src-tauri/src/mcp/waveform.rs)、[放置归一化](../backend/hifishifter-mcp/src/normalize.rs)
