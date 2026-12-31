---
name: hfs-use
description: 使用 HiFiShifter 独立版 App MCP 查询和编辑工程、处理 MIDI Take、对拍扒谱、调音、试听与导出。也用于从人声制作音源库或用已有素材做人力拼接、换样。支持单音 WAV、连续录音和 UTAU oto.ini。适用于实际音乐制作，开发 MCP 或插件时另查仓库工程指南。
---

# 使用 HiFiShifter

> 语言约定：本技能与 MCP 指南的规范正文为简体中文；工具名、字段名、错误码、`automationId` 和资源 URI 保持英文。界面可见标签可能已本地化。请用用户使用的语言回复，并按 `automationId` 或不随语言变化的名称定位控件，不要依赖界面标签文字。

先确定用户要交付的是分析结果、可编辑工程、音频还是音源库。只读对应流程，已有成果直接复用。普通工程编辑、MIDI 和调音都可独立完成，无需声库、逐字选样或 MakeDiffSinger。

| 用户目标 | 按需读取 | 完成依据 |
| --- | --- | --- |
| 查看工程、剪辑音频、切换 Take、修音高或表情 | [工程编辑](project-edit.md) | 轨道、片段或参数帧回读 |
| 查音符和 CC、写旋律、量化、移调、连奏、配置音高来源 | [MIDI Take](midi.md) | 同一 Take 的内容、设置和编辑回执 |
| 把编辑后的音高线导出为 MIDI | [音高线导出 MIDI](midi.md) | 导出的 .mid、音符数、GAME/经典计数与 warnings |
| 测 BPM、对齐参考、扒旋律、给拼字定落点 | [对拍与扒谱](beat-transcription.md) | 速度图、音符表或指定的 MIDI Take |
| 对听、导出混音或分轨、保存工程副本 | [试听与交付](audition-delivery.md) | 实际参与轨道、输出文件与验证结果 |
| 用普通 WAV、UTAU 或声库拼字、换样 | [人力拼接](voicebank/workflow.md) | 可编辑的乐句、接缝与复听结果 |
| 从纯净人声切句、对齐、标记、复核或制库 | [音源制作](voicebank-production/workflow.md) | 逐句听审记录、可检索的库和覆盖统计 |
| 没有打开的 App，或要批处理、后台、CI 离线处理文件工程 | [Headless CLI 无头命令行](headless.md) | `hifs` 命令或 `hifs mcp --stdio` 的结构化结果与输出文件 |

例如“照 MIDI 修现有人声”先读 MIDI，换算到工程秒后只改音频根轨曲线。“从录音扒谱”可以只交音符表。只有要求落轨时才写工程。离线制库直接进入音源制作，脚本路径相对本技能根目录，素材与产物使用用户工作目录中的实际路径。

如果要通过界面自动化操作 HiFiShifter，先读 `hfs_get_guide(topic="computer-use")`：它说明语义树、键盘模型、播报和平台限制，优先用 `hfs_editor_view` / `hfs_transport`，不要按截图坐标猜测。

## 操作工程时

1. 连接用户指定的独立 App 实例。未直连时可用 App 的 Agent MCP 设置中显示的本机 Streamable HTTP 地址（若开启访问令牌则带复制的 Bearer token）或 `HiFiShifter --mcp-stdio`。插件版另有进程级 MCP Hub（菜单「选项 → Agent MCP」启用）：先 `hfs_list_targets`（target 是 live 编辑会话：ARA 文档或 Capture 会话；Capture 在 capture_stop 或打开编辑器后出现，列表不会创建），多个目标必须 `hfs_use_target` 绑定，`hfs_get_context.surface == "plugin"` 时只使用 `tool_availability` 标为支持的工具。插件默认只读；用户为当前 target 开启 `edit_document` 后，`hfs_edit` 支持曲线、静态参数和轨道混音子集（Capture 还支持轨道名称/颜色、`set_tempo` 与 `set_param_blocks`），必须带 `expected_revision` 与 `idempotency_key`（不支持 `expected_scope`）；`hfs_settings`/`hfs_notebook`/本地 `hfs_history` 也可写。`control_ui` 控制 `hfs_editor_view`/`hfs_transport`（还需已附着视图或宿主 transport 能力）。宿主拥有的几何、MIDI、工程长度等会整批返回 `MCP_HOST_CAPABILITY_UNAVAILABLE`（Capture 的几何同样不可写；速度在 Capture 可写）。`hfs_render_preview`（≤30 秒）、`hfs_export_audio`（必须显式 `track_ids`；`wav`/`mp3`/`flac`）、`hfs_export_midi` 以及音高线导出的 `hfs_export_pitch_midi` / `hfs_preview_pitch_midi_export` 在插件可用，但只覆盖当前 target 映射的时间线，不是整个 DAW 工程；输出须落在 `file_roots` 或插件私有 workspace（`hfs_set_workspace`），覆盖还需 `allow_overwrite`。`split_tracks_dir`、`collect_media_dir`、`project_copy_path` 及工程生命周期、voicebank、计划与 compare 工作流仍返回 `MCP_UNSUPPORTED_IN_PLUGIN`。stdio 连接插件 target 用插件包自带的 `hfs-mcp-bridge --mcp-plugin`（兼容入口 `HiFiShifter --mcp-stdio --mcp-plugin`）稳定跟随唯一插件 target（多 host/target 报错不回退，宿主重启后可重新解析），或加 `--mcp-target=<target_id>` 精确选择（初始化后自动 `hfs_use_target` 绑定该会话；绑定失败则连接报错、不回退；未带 target 只匹配 App 租约）。通过租约连接的桥会监视服务端租约：App 退出、禁用 Hub 或 target 关闭并超过 30 秒宽限期后桥进程会自行退出；下一次使用前让 MCP 客户端重新启动桥即可。初始化后按 `tools/list` 和当前实例能力选择操作，缺少能力时说明可做到哪一步。
2. 用 `hfs_get_context` 核对工程路径与 `revision`，用 `hfs_get_edit_capabilities` 查目标轨、算法、参数及相关契约。按需用 `hfs_query` 读 `timeline`、`tracks`、`clips`，按 ID 区分同名对象。查询任务到此按需继续读取，不附带编辑或保存。
3. `hfs_edit` 每批一个撤销步。带唯一 `idempotency_key`，跨根轨、速度图或工程级改动用 `expected_revision`，单根轨也可用 `expected_scope`。批内先创建的 `client_id` 用返回的 `created_ids` 解析。响应丢失时原请求原键重试。版本冲突先重读、保留并发修改，再用新键提交重算结果。
4. 核对 `ok`、`committed`、新版本和相关回执，再查实际目标。报告改动范围、输出路径和未验证项。听感结论须来自实际听到的音频，不能听时交付可复听文件或注明仅做数据核验。

## 权限、撤销与安全

- 若 App 或插件开启了访问令牌（两者默认都关闭，可在各自的高级设置开启），连接配置必须带对应对话框复制的 Bearer token（或用 App 的 `HiFiShifter --mcp-stdio` / 插件的 `hfs-mcp-bridge --mcp-plugin` 桥接自动注入）。默认只读：先读 `hfs_get_context.permissions`。遇到 `MCP_READ_ONLY`、`MCP_UI_CONTROL_DISABLED`、`MCP_PATH_NOT_ALLOWED`、`MCP_OVERWRITE_DENIED` 时按 `details.next_action` 请用户在 **选项 → Agent MCP**（插件为 **选项 → Agent MCP**，按 target 授权）打开对应权限或添加允许文件夹，不要尝试绕过。
- `hfs_history` 默认只撤销/重做 `source: "agent"` 的步骤。返回 `HUMAN_EDIT_WOULD_BE_UNDONE` 时先向用户展示 `details.source`/`detail_label`/`at_ms`，得到明确确认后才可传 `allow_human_undo: true`。人类在 App 中撤销不受此限制。插件版在本地历史 target 上遵循同一来源保护；DAW 拥有撤销栈时返回 `MCP_HOST_CAPABILITY_UNAVAILABLE`，请在 DAW 中撤销。
- 输出只能写到已授权文件夹或对应 App/插件私有根；覆盖已有文件需用户开启“允许覆盖已有文件”并在调用中传 `overwrite: true`。永远不要覆盖当前工程或源媒体。
- 工作区、已打开库、`plan_id` 与已应用绑定只属于当前 MCP 会话（空闲 TTL 30 分钟）。遇到 `SESSION_EXPIRED` 或 `PLAN_STALE` 时重新 `hfs_get_context`、重新打开库并重新规划。幂等 ledger 按 30 分钟 TTL 保留且不跨重启。
- 资源上限（WAV 导出超 512 MiB 自动流式；MP3/FLAC 与对比 PCM 512 MiB、compare 16 组、ID 数组 256 项、MIDI 文件与写入预算）超限时返回 `MCP_RESOURCE_LIMIT`；按 `details` 缩小请求，不要拆成绕过预算的并发请求。
- 并发有硬上限（32 HTTP 会话、64 同时请求、64 活动调用/每会话 16、同时 1 个渲染/导出），超限返回 `MCP_BUSY`。遇到时等待现有调用结束，不要重试风暴。
- 需要保存/切换当前活动工程用 `hfs_project`（`save`/`save_as` 等，需 `edit_project`）；`hfs_save_project` 只是 snapshot copy。未保存工程被 `new`/`open`/`close` 丢弃前会返回 `PROJECT_DIRTY`，必须用户确认后才能传 `discard_unsaved: true`。
