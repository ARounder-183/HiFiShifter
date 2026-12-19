# MCP 编辑与试听链路加固（已实现说明）

**状态**　已实现，待统一验证。本文件记录当前代码实际落地的契约；与[需求提案](2026-12-15-mcp-preview-workspace-requirements.md)或旧草案不一致处，以当前实现、`tools/list` 与[API 参考](../mcp-api-reference.md)为准。

> **后续变更提示（2026-12-17）**：MCP 已追加安全与可用性整改：强制 Bearer token 认证、默认只读权限、授权目录、资源预算、会话 TTL、MIDI 文件读写、嵌入指南与活动/撤销来源等。本文中“免鉴权”“工具数 19/20”“系统临时目录回退”“最近 128 条 ledger”等描述已过时；当前契约以 [MCP 使用说明](../mcp.md)、[API 参考](../mcp-api-reference.md) 与 `tools/list` 为准。

**目标：** 修复倍率写读不一致，统一会话本地输出，并让原生 CV/VCV/CVVC 拼字、按音归一化、查询、试听、拼字细调与原子换样的身份、回执和状态可验证。

**约束：**
- 编辑继续走 `hfs_edit` 原子批次与 App 原生撤销栈；MCP 只做校验、回执与显式参数落盘，不改源文件、人工编辑或音源库。
- `clip.playback_rate` 共用内核范围 `[0.1, 10.0]`，越界拒绝而非静默钳制；老客户端不传新字段时保持兼容。
- 所有领域失败保留 `ok/code/message/details`，请求继续使用严格 schema。
- 试听只写本地 WAV 文件，不返回内联音频或 base64。

## 已实现内容

### 1. 倍率契约与写读回执
- `PLAYBACK_RATE_MIN..MAX`（0.1..10.0）统一用于 `import_clip`、`import_candidate_takes.candidates[]`、`patch_clip` 与 `hfs_plan_syllables`。MCP 原生规划支持 CV、VCV、CVVC 及倍率和接缝细调。
- 越界（如 `0.075757`）返回 `INVALID_ARGUMENT`，`details` 含 `field/requested/actual:null/min/max/effective_source/range_source/reason:"playback_rate_out_of_range"`，不写入也不钳制。
- 合法且显式倍率的写入在 `hfs_edit.write_receipts[]` 返回 `field:"clip.playback_rate"`、`clip_id`、`track_id`、`requested`、`actual`、`matches_request`、`effective_source`、`source_window_sec`、`reason`；`actual` 从候选时间线回读。
- 能力工具暴露 `playback_rate_range`。

### 2. 查询投影、本地波形与曲线语义
- `hfs_query(kind=clips)` 默认不再内联 `waveform_preview`：有缓存波形时返回 `waveform_preview: null` 以及 `waveform_preview_file`（本地 SVG 路径）、`waveform_preview_url`、`waveform_preview_json_file`、`waveform_preview_json_url`、`waveform_preview_summary {points,max_abs,mean_abs,rms}`；文件按内容哈希命名并写在会话工作区 `waveforms/`（临时目录回退）。顶层 `meta` 为 `{waveform_preview_storage:"local_file"|"inline", include_waveform, waveform_dir, notes}`；仅 `include_waveform: true` 才返回旧内联数组。此前 349 条记录、单次约 27.4M 字符的载荷问题因此解决。
- `fields` 投影始终保留 `id`，未知字段返回 `INVALID_ARGUMENT` 并列出可用字段（含新增 `waveform_preview_*` 名称）。
- `kind=curve/static/param_blocks`：`track_id` 规范，省略时 `root_track_id` 作为根轨别名被接受，两者都给时 `track_id` 优先；都缺返回 `INVALID_ARGUMENT`，`details` 含 `missing_fields`/`target_root_track_id`/`example`。`kind=curve` 始终含 `orig`、`edit`、`edited`（Compose 关闭时为 `[]`），并附 `analysis_pending`、`compose_enabled`、`empty_reason`、`target_track_id`、`track_id_alias_used`。
- 能力工具新增 `query_contracts`（必填字段、别名、示例、`always_present_response_fields`）与 `wait_contracts`。`hfs_wait_ready` 保持既有契约：不接受 `expected_revision`，只返回 `{ok, ready, timed_out, elapsed_ms, revision, status}`（`pitch_analysis` 用 `root_track_id`/`track_ids`，乐句用 `library_id`+`phrase_ids`+`root_track_id`）。

### 3. 会话工作区与本地试听文件
- 新工具 `hfs_set_workspace`（`WorkspaceRequest {path?, clear?}`，工具总数 **19**）：按 MCP 会话在内存保存工作区；`path` 创建并规范化（canonicalize）绝对目录，`clear` 只解除绑定、不删除已写文件，两者都省略时读取状态。返回 `ok`、`configured`、`path`（未配置为 `null`）、`effective_root`、`preview_dir`、`waveform_dir`、`undoable:false`、`local_file_only:true`；未配置时默认根为系统临时目录下的 `HiFiShifter-MCP`。`hfs_get_context` 新增 `workspace` 与 `preview_transport:"local_wav_files_only"`。
- `hfs_render_preview` / `hfs_compare_preview` 只写本地 float32 WAV，绝不返回 `audio_base64` 或 MCP `audio/wav` 内容块；`include_audio` 仅为兼容接受并忽略，`true` 时在 `warnings` 追加 `include_audio_ignored_local_files_only`；旧内联 2.5 MB 上限移除。
- 两者支持可选 `expected_revision`（不匹配 `REVISION_CONFLICT`）与 `workspace {directory, request_id?, reel?}`（与 `output_wav_path` 互斥）。请求工作区每次创建新的 `job-<request_id|uuid>` 目录并原子写 `manifest.json`：render 写 `preview.wav`，compare 按请求顺序写 `01.wav`…，`reel=true` 以 250 ms 静音串接为 `reel.wav`。显式输出：render 写指定 `.wav`；compare 单组用该路径、多组为 `<stem>__<sanitized group_id>.wav`。两者都不传时写到会话工作区 `previews/`（临时目录回退）；已有文件默认拒绝覆盖，`overwrite` 语义不变。
- render 响应增加 `sha256`、`frames`、`sample_format:"wav_float32"`、`local_file:true`、`manifest_path`、`workspace`、`warnings`；compare 响应与每组增加绝对 `path`、`bytes`、`sha256`、`frames`、`sample_rate`、`channels`、`reel_start_frame` 等。能力工具新增 `workspace` 与 `preview_contracts`。

### 4. 放置时自动归一化
- `NormalizeSpec {mode:"peak"|"rms", target_dbfs, max_gain, allow_attenuation}`（默认 peak；目标 -1 dBFS / -18 dBFS；`max_gain` 默认且上限 16；`allow_attenuation` 默认 true）用于 `import_clip.normalize`、`import_candidate_takes.candidates[].normalize`、`hfs_plan_syllables.units[].normalize`。
- 导入/候选测量实际放置的源窗。计划单元改为测量**该 unit 所有 part 源窗的并集**一次：同一源文件的重叠/相邻窗先合并，避免 RMS 重复计数；例如整个 k/a 音节（`head`/`vowel`/`tail`）共享一个增益，不再逐 part 独立归一化或整句归一化；同一增益应用到所有 part（含 `vc`/`transition`）；显式 `gain` 在归一化之后相乘。静音 `silence_no_gain`、`max_gain_clamped`、`attenuation_disabled`、`normalized` 均入回执。
- `hfs_edit.normalization_receipts[]` 返回 `{client_id, clip_id, candidate_index, applied_gain, details}`（候选另含 `take_id` 与 `requested_gain`）；计划返回 `units[].normalize` 回显与 `units[].normalization` 回执：`scope:"unit_parts_union"`、`source_windows[] [{path,start_sec,end_sec}]`、`source_window_sec`（单个合并区间或 `null`）、`gain`、`reason`、`unit_gain`、`applied_normalization_gain` 及测量值。只写 clip/take/part 的 gain，不改源文件或音源库，不生成持久化归一化副本、不会重复叠加（需求提案中的独立归一化副本改为放置时增益）。无效规格在 edit 中为 `INVALID_ARGUMENT`，在计划中为 `NORMALIZATION_FAILED` 冲突。能力工具 `normalize_contract` 同步说明并集语义与回执字段。

### 5. 原生拼字模式（CV / VCV / CVVC）、细调与 handoff
- `PlanSyllableMode {cv, vcv, cvvc}`；`SyllablePlanUnit` 新增可选 `mode`（默认 `cv`）、`previous_vowel`、`transition_candidate_id`（规范化 transition 候选 ID；`cvvc` 可跨句）；旧 `transition` 选择器仅在省略 `mode` 时保留用于旧自然过渡附加（`vcv`/`cvvc` 未给 `transition_candidate_id` 时也回退到同句选择器）。`SyllablePlanSeams` 新增 `vc` 覆写（`seams.vc`）。
- `cv`：目标辅音+元音窗口（原行为）。`vcv`：需要 `previous_vowel` + 同句、紧邻上一音节到目标音节的 `cross_syllable_vc` 过渡；源窗起点回退到过渡起点（上一元音），上一元音/辅音保持原速，只拉伸稳定元音核区，不额外生成 transition part；工程起点 = `anchor - (vowel_onset - source_start)`。`cvvc`：需要 `previous_vowel` + 过渡候选（可跨句）；按目标音节 `anchor - (vowel_onset - candidate.start)` 计算起点；`incoming = min(default_internal_fade, right_boundary, (target_onset_end - candidate.start)/2, (anchor - candidate.start)/2)` 需 ≥0.001；最先生成 `vc` 桥接 part（`vc_start = target_project_start - (boundary - left)`、长度 `(boundary - left) + incoming`、`fade_out=incoming`、`fade_in=min(outer_in,(boundary-left)/2)`），目标首 part `fade_in=incoming`。两种模式均校验上一元音标签/音素窗、目标辅音/onset 标签、相邻性与边界（容差约 1 采样周期）。
- `vcv`/`cvvc` 省略 `fade_in_sec`/`fade_out_sec` 时外侧淡化默认 `outer_in=min(0.006,total/8)`、`outer_out=min(0.018,total/6)`，显式字段覆盖；内部淡化仍用 `fade_sec`/`seams`（VC 用 `seams.vc`）。`cv` 保持旧默认。
- 其余细调字段：`fade_sec`/`fade_in_sec`/`fade_out_sec`、`seams {left, right, head, vowel, tail, transition, vc}`（每项 `PlanSeamOverride {fade_sec, fade_in_sec, fade_out_sec, shape, fade_in_shape, fade_out_shape}`）、`pitch_contour`（绝对工程秒的 `CurveAnchor[]`，2..512 点、时间严格递增、值 0..127、首尾与单元主窗差 ≤1e-3，与 `target_pitch_midi` 互斥）、`normalize`（按 unit parts 并集，不生成持久化副本）。
- 校验冲突码：原有 `PITCH_CONTOUR_INVALID`、`PITCH_CONTOUR_RANGE_MISMATCH`、`CONFLICTING_PITCH_TARGETS`、`INVALID_FADE`、`NORMALIZATION_FAILED`；新增 `MODE_CONFLICTS`（`mode=cv` 带过渡字段）、`MODE_REQUIRED`（省略 `mode` 却带 `previous_vowel`/`transition_candidate_id`）、`PREVIOUS_VOWEL_REQUIRED`、`PREVIOUS_VOWEL_MISMATCH`、`TRANSITION_PHRASE_MISMATCH`、`TRANSITION_NOT_ADJACENT`、`TRANSITION_KIND_MISMATCH`、`TRANSITION_BOUNDARY_INVALID`、`TRANSITION_ONSET_MISMATCH`、`INVALID_TRANSITION_CANDIDATE`、`NO_TARGET_ONSET`、`INSUFFICIENT_VC_OVERLAP`、`INSUFFICIENT_PREROLL`，均带 `field_path`（`details.conflicts[].field_path`；顶层通常 `INVALID_ARGUMENT`，过渡审核/哈希冲突为 `REVIEW_REQUIRED`/`MEDIA_HASH_MISMATCH`）。
- 计划 `parts[]` 的 `role` 新增 `vc`（左邻桥接，位于最前）；`parts[]` 提供 `role`、`part_index`、`client_id`、源/工程窗、`playback_rate`、`gain`、`fade_in_sec`/`fade_out_sec` 与形状；邻接角色 `transition`/`vc` 不进入目标主音高窗。计划 `operations[].kind` 含 `transform_contour` 与 `remove_clip`；`units[]` 回显 `mode`、`previous_vowel`、`transition_candidate_id`、`handoff {mode, vowel_anchor_sec, target_start_sec, target_end_sec, boundary_sec, previous_window_sec, previous_vowel, transition_candidate_id, fallback_reason}`、`pitch_contour`/`normalize`/`normalization`/`replaced_clip_ids`。提交后 `hfs_edit.syllable_plan_units[].parts[]` 补全 `clip_id`/`take_id` 等实际值；兼容字段 `clip_ids`/`take_ids`/`overlaps`/`seams` 保留。能力工具 `plan_contracts` 同步 `modes`、`seams.vc` 等说明。

### 6. 原子换样（`replace`）
- `hfs_plan_syllables` 接受 `replace: {source_plan_id, unit_ids}`：仅接受当前 MCP 会话中已成功应用且绑定 clip 仍在时间线的源计划，库/根轨须匹配；`units` 必须恰好包含 `replace.unit_ids`，候选与可选细调取自本次请求；`anchor_sec`/`end_sec` 可选且锁定（给出须与已应用值一致，否则 `INVALID_ARGUMENT`）。`replace` 继承源计划的 `mode`/`previous_vowel`/`transition_candidate_id` 与细调字段，显式切回 `mode="cv"` 会清空继承的过渡字段；`plan_id_material` 纳入这些新字段。未应用、缺失或 clip 已删除的绑定返回 `PLAN_STALE`。
- 计划先为旧 clip 生成 `remove_clip`，再生成新单元的导入与曲线；由一次 `hfs_edit` 原子提交并可一次 undo。服务端记录 applied `unit → part → clip/take` 绑定并更新源计划绑定，链式 `replace` 不需要客户端按查询下标映射。

### 7. 契约聚合与范围说明
- `hfs_get_edit_capabilities` 现包含 `playback_rate_range`、`workspace`、`preview_contracts`、`normalize_contract`、`plan_contracts`、`query_contracts`、`wait_contracts`。工具数 19（新增 `hfs_set_workspace`）；`docs/schemas/mcp-tools.schema.json` 由 lead 单独重新生成。
- 与需求提案的差异/未实现：不做持久化“归一化媒体副本”，改为放置时 `normalize` 写入 clip/take/part gain（计划按 unit 的 parts 源窗并集测量一次）；不返回内联音频，本地 WAV 是唯一试听传输；需求提案 P1 的增量追加、分组缓存优化、异步 job/取消等不在本次范围。旧草案中的等待状态 `expected_revision`/`outcome`、context 快照摘要与内联音频元数据未采用。

## 验证入口

以下命令由 lead 统一串行执行；本文档只列入口，不声称通过或失败：

- `cargo test -p hifishifter-mcp`
- `cargo test -p hifishifter-kernel --lib`（如耗时改用受影响模块测试）
- `cargo test --manifest-path backend/src-tauri/Cargo.toml mcp::`
- `HFS_UPDATE_SCHEMAS=1 cargo test --manifest-path backend/Cargo.toml -p hifishifter-mcp --test schema_snapshot`（重生成 schema，由 lead 执行）后跑 `schema_snapshot` 防漂移
- `python3 scripts/checks/run-fast-gates.py`
- `python3 scripts/checks/verify-changed.py --run`
