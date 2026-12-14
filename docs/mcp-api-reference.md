# HiFiShifter MCP 接口参考（当前实现合集）

> 快照日期：2026-12-14  
> 当前工具数：**18**  
> 机器可读 Schema：[`docs/schemas/mcp-tools.schema.json`](schemas/mcp-tools.schema.json)  
> 使用流程与设计说明：[`docs/mcp.md`](mcp.md)

本文档按**当前代码实现**汇总 MCP 服务暴露的全部工具、请求字段、通用嵌套类型、主要返回字段与错误码。`tools/list` 返回的 Schema 是运行时权威；本文档与 Schema 快照不一致时，以 `tools/list` / Schema 快照为准。

---

## 1. 连接与调用

- 在独立 App 中打开 **选项 → Agent MCP** 启用服务，默认地址为 `http://127.0.0.1:39393/mcp`；启动参数可使用 `--enable-mcp`、`--mcp-port=<端口|auto>`。
- 也可通过标准输入输出桥接：`HiFiShifter --mcp-stdio`（可选 `--mcp-project=<工程名或路径>` 或 `--mcp-url=<url>`）。
- 服务只监听本机回环地址，不做鉴权，但保留 Host/Origin 校验；VST3/ARA/CLAP 不启用独立 App 的 MCP 写入通道。
- 客户端通过 MCP 初始化/版本协商后调用 `tools/list` 和 `tools/call`；本文表格中的字段是 `tools/call.arguments`。
- 当前协议回归覆盖 `2025-11-25` 初始化式调用与 `2026-07-28` 每请求元数据调用。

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

- 工具参数不匹配由 MCP SDK 返回协议/参数错误；不要只凭 HTTP 200 判断成功。
- 失败不产生部分提交的项目编辑；语音库发布失败会清理/恢复临时文件。

### 2.2 并发与幂等

- `hfs_edit` 必须提供 `expected_revision` 或 `expected_scope` 之一。
  - `expected_revision`：整工程 CAS，用于跨根轨、Tempo Map、工程长度等编辑。
  - `expected_scope`：根轨级/独立新轨作用域 CAS，可与真人在其他根轨上的编辑并发。
- `hfs_edit.idempotency_key` 长度为 1..128；丢失响应后可用**完全相同**的请求和 key 重试，会返回 `replayed=true` 的原结果；同 key 改内容报 `IDEMPOTENCY_CONFLICT`。
- `last-idempotency ledger` 仅保留当前进程最近 128 次成功编辑，可通过 `hfs_query(kind=ledger)` 查看。
- 时间线编辑后可用 `hfs_wait_ready` 代替客户端 sleep 轮询，用 `hfs_render_preview` 做离线声学检查。

### 2.3 坐标、路径与限制

- 工程位置一律使用**工程绝对秒**；源窗口使用**原文件秒**；参数帧使用 `frame_period_ms`（当前 5 ms）定位。
- `import_clip` 的源窗口不能超出文件；音频路径必须是绝对路径。
- 单批 `hfs_edit.operations` 通常限制 1..256 条；参数读窗口最多 20,000 帧；曲线写/恢复编辑预算 200,000 个样本。
- MCP 不提供任意 shell、任意 Tauri 调用、源文件删除或整工程 JSON 覆盖能力。
- `hfs_voicebank_*` 的已打开库与计划只保留在当前 MCP 会话内；库文件是持久化权威。

---

## 3. 工具索引

| # | 工具 | 类别 | 用途 |
| --- | --- | --- | --- |
| 1 | `hfs_get_context` | 工程 | 当前 revision、根轨 scope revision、GUI 同步状态、设置与模型状态 |
| 2 | `hfs_get_edit_capabilities` | 工程 | 轨道、算法、参数 ID/单位/范围/门禁能力 |
| 3 | `hfs_query` | 查询 | 查询 timeline/tracks/clips、曲线、参数块、设置、播放、渲染、历史、记事本、审计与 voicebank 乐句状态 |
| 4 | `hfs_edit` | 编辑 | 原子批量编辑轨道、clip、Take、曲线、Tempo Map、参数块和 `apply_syllable_plan` |
| 5 | `hfs_history` | 编辑 | 通过 App 撤销栈执行 undo/redo |
| 6 | `hfs_transport` | 播放 | 播放、停止、定位当前工程 |
| 7 | `hfs_editor_view` | 视图 | 读取/操作 GUI 选择、活动参数、参考轨、工具模式与视口聚焦 |
| 8 | `hfs_wait_ready` | 等待 | 等待分析、clip 渲染、GUI 视图或 voicebank 乐句就绪 |
| 9 | `hfs_render_preview` | 试听 | 离线局部混音并返回声学指标，可选返回 audio/wav |
| 10 | `hfs_save_project` | 工程 | 保存新的可重新打开 `.hshp` 快照副本 |
| 11 | `hfs_settings` | 设置 | 读取默认/有效拉伸设置或显式设置工程 override |
| 12 | `hfs_notebook` | 协作 | 读取/追加/更新/删除受控 Agent 记事本章节 |
| 13 | `hfs_voicebank_open` | 音源库 | 校验并打开 v1 音源库 |
| 14 | `hfs_voicebank_query` | 音源库 | 按读音/元音/上下文/类别/音区/时长/标签/审核状态查询候选 |
| 15 | `hfs_plan_syllables` | 音源库 | 生成绑定库版本与工程作用域的只读拼字计划 |
| 16 | `hfs_compare_preview` | 试听 | 同快照、同时间原点对比参考/现有/候选组 |
| 17 | `hfs_export_audio` | 导出 | 固定快照长 WAV、分轨、媒体收集与工程副本 |
| 18 | `hfs_voicebank_review` | 音源库 | 读取待审队列/单句标记，或发布审核补丁与 audit/source |

---

## 4. 通用结构与枚举

### 4.1 `EditScope`

`hfs_edit` / `hfs_plan_syllables` 的作用域 CAS：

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

### 4.2 `hfs_edit.operations` 操作类型（27 种）

| `kind` | 必填/关键字段 | 说明 |
| --- | --- | --- |
| `create_track` | `client_id`, `name` | 新建根轨/子轨；`parent_id` 可选，`index` 可选 |
| `patch_track` | `track_id`, `patch` | `TrackPatch`：name/color/muted/solo/volume/compose_enabled/algorithm |
| `move_track` | `track_id`, `index` | 调整顺序/父轨 |
| `duplicate_track` | `track_id` | 复制轨道及其子树 |
| `remove_track` | `track_id` | 删除轨道子树（不删除源文件） |
| `import_clip` | `client_id`, `track_id`, `path`, `start_sec` | 可选 `source_start_sec`、`length_sec`、`playback_rate` |
| `import_candidate_takes` | `client_id`, `track_id`, `start_sec`, `candidates` | 1–16 个候选打包为同一 Clip 的多条 Take |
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
| `duplicate_clips` | `clip_ids`, `delta_sec` | 批量复制并平移 |
| `group_clips` | `clip_ids`, `grouped` | 分组/取消分组 |
| `write_curve` | `track_id`, `param`, `start_frame`, `values` | 按帧连续写入参数值 |
| `restore_curve` | `track_id`, `param`, `start_frame`, `frame_count` | 恢复基线、取消显式编辑 |
| `set_static` | `track_id`, `param`, `value` | 设置静态枚举/数值 |
| `transform_curve` | `track_id`, `param`, `start_sec`, `end_sec`, `transform` | 曲线变换，见 4.4 |
| `set_tempo` | `points` | 更新 Tempo Map；`points[].{position_sec,bpm}`，可选 numerator/denominator/scale/clear_scale |
| `set_project_length` | `seconds` | 设置工程长度 |
| `set_param_blocks` | `track_id`, `layout` | 提交参数块编辑集（需来自最近查询的 revision） |
| `apply_syllable_plan` | `plan_id`, `library_revision` | 提交已生成的拼字计划，仍受工程 CAS 保护 |

`TrackPatch` 字段：`name`、`color`、`muted`、`solo`、`volume`、`compose_enabled`、`algorithm`。  
`ClipPatch` 字段：`name`、`start_sec`、`length_sec`、`source_start_sec`、`playback_rate`、`gain`、`item_gain`、`muted`、`reversed`、`loop_enabled`、`color`、`fade_in_sec`、`fade_out_sec`、`auto_fade_in_sec`、`auto_fade_out_sec`、`fade_in_shape`、`fade_out_shape`、`fade_in_dir`、`fade_out_dir`。  
`CandidateTakeSpec` 字段：`path`（必填）、`name`、`source_start_sec`、`length_sec`、`playback_rate`、`gain`。

`client_id` 是同批操作可引用的别名；响应 `created_ids` 返回别名到真实 ID 的映射。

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
| `vibrato` | `rate_hz`, `depth`, 可选 `attack_sec`/`release_sec`/`phase_deg` | 叠加颤音 |
| `smooth` | `window_frames`（1..=201） | 对称移动平均去抖 |

`contour` 的 `points` 元素类型为 `CurveAnchor`，每项含 `time_sec`、`value` 与可选 `shape_to_next`；`shape_to_next` 的类型是 `CurveSegmentShape`（`linear`/`smooth_step`）。`set_tempo` 的 `points` 元素类型为 `TempoPoint`（`position_sec`、`bpm`，及可选 `numerator`/`denominator`/`scale`/`clear_scale），`scale` 为 `TempoScaleSpec`（`key`、`name`、`notes`）。

### 4.4 查询/视图/播放枚举

- `QueryKind`：`timeline`、`tracks`、`clips`、`curve`、`static`、`param_blocks`、`settings`、`playback`、`history`、`render`、`notebook`、`ledger`、`phrases`。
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
- `SyllablePlanUnit`：必填 `unit_id`、`candidate_id`、`anchor_sec`、`end_sec`；可选 `stable_vowel_region_sec`（`[start,end]`）、`transition`、`fade_sec`、`gain`、`target_pitch_midi`。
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
- 返回：`ok`、`instance_id`、`revision`、`scope_revisions`（`tempo_revision`/`track_revisions`）、`gui_revision`、`view_sync_pending`、`settings`、`frame_period_ms`、`algorithm_status`、`discovery_dir`、`next_actions`。

```json
{}
```

### 5.2 `hfs_get_edit_capabilities`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `track_id` | string | 否 | 只返回指定轨道；省略时返回全部轨道 |

返回包含 `revision`、`scope_revisions`、`tracks[]`（算法/有效参数描述符/静态项/禁用原因）、`algorithms`、`track_properties`、`algorithm_status`、`time_unit`、`curve_frame_period_ms`、`settings`。

```json
{ "track_id": "<根轨或子轨 ID>" }
```

### 5.3 `hfs_query`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `kind` | `QueryKind` | 是 | 查询类别 |
| `track_id` | string | 否 | 轨道过滤（`tracks`/`clips` 等） |
| `clip_id` | string | 否 | Clip 过滤 |
| `param` | string | 否 | 参数 ID（`curve`/`static`） |
| `start_frame` | integer | 否 | 曲线起始帧 |
| `frame_count` | integer | 否 | 曲线帧数，最多 20,000 |
| `limit` | integer | 否 | 默认 100，通常限制 1..500 |
| `offset` | integer | 否 | 默认 0 |
| `library_id` | string | 否 | `kind=phrases` 时必须提供已打开库 ID |
| `phrase_ids` | string[] | 否 | `kind=phrases` 的乐句 ID 集合；省略为全部 |
| `root_track_id` | string | 否 | `kind=phrases` 的 F0/Compose 检查根轨 |
| `reference_track_id` | string | 否 | `kind=phrases` 的可选对照根轨 |
| `project_start_sec` | number | 否 | `kind=phrases` 工程窗口起点 |
| `project_end_sec` | number | 否 | `kind=phrases` 工程窗口终点 |

返回外层：`ok`、`revision`、`offset`、`limit`、`data`。

- `timeline` / `tracks` / `clips`：分页对象数据。
- `curve`：参数帧结构，含 `root_track_id`、`param`、`frame_period_ms`、`start_frame`、`orig`、`edit`、`edited`、`analysis_pending`、`analysis_progress`、`pitch_edit_user_modified`、`pitch_edit_backend_available` 等。
- `settings` / `playback` / `history` / `render` / `notebook` / `ledger`：对应状态快照。
- `phrases`（P1 扩展）：返回 `library_id`、`library_revision`、`project_window_sec` 与 `phrases[]`；每句包含 `phrase` 原句视图、`lyric`、`instances[]`（clip/track/root、工程窗、源窗、拍位、按音节映射的 `source_vowel_onset_sec` / `project_vowel_onset_sec` / `vowel_onset_offset_sec` / `vowel_deviation_sec`）、`pitch_summary`、`reference_pitch_summary`、`valid_frames`、`f0_summary`、`pending_reasons`、`frame_data_available`。`pending_reasons` 可区分 `compose_disabled`、`audio_silent`、`pitch_analysis_pending`、`pitch_backend_unavailable`、`gui_sync_pending` 等。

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

### 5.4 `hfs_edit`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `expected_revision` | string | 二选一 | 整工程 CAS revision |
| `expected_scope` | `EditScope` | 二选一 | 根轨级/独立新轨作用域 CAS |
| `idempotency_key` | string | 是 | 1..128 字符；重试必须保持请求内容完全一致 |
| `label` | string | 否 | 操作说明 |
| `operations` | `Operation[]` | 是 | 原子操作批次，通常 1..256 条 |

返回字段：`ok`、`committed`、`revision`、`scope_revisions`、`created_ids`、`created_track_ids`、`created_clip_ids`、`syllable_plan_units`、`view_sync_pending`、`render_state`、`replayed`。

`apply_syllable_plan` 的响应 `syllable_plan_units[]` 每项含 `plan_id`、`unit_id`、`clip_ids`、`take_ids`、`overlaps`、`seams`；提交前会重验库版本、媒体哈希、计划重算和工程绑定。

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

### 5.5 `hfs_history`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `action` | `undo` \| `redo` | 是 | 历史动作 |
| `expected_revision` | string | 是 | 当前工程 CAS |

返回：`ok`、`revision`、`history`。无可撤销/重做项返回 `HISTORY_EMPTY`。

### 5.6 `hfs_transport`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `action` | `play` \| `stop` \| `seek` | 是 | 播放动作 |
| `position_sec` | number | 否 | `play`/`seek` 的工程秒位置，范围 0..86400 |

返回：`ok`、`playing`、`playhead_sec`。

### 5.7 `hfs_editor_view`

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

### 5.8 `hfs_wait_ready`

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

返回：`ok`、`ready`、`timed_out`、`elapsed_ms`、`revision`、`status`。`status` 按目标返回 `pitch_analysis`、`clip_render`、`gui_view`、`phrases` 等状态；乐句状态包含 `pitch_summary`、`reference_pitch_summary`、`valid_frames`、`f0_summary`、`pending_reasons`。

### 5.9 `hfs_render_preview`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `start_sec` | number | 是 | 预览范围起点（工程秒） |
| `end_sec` | number | 是 | 预览范围终点 |
| `sample_rate` | integer | 否 | 8000..96000，默认 44100 |
| `track_ids` | string[] | 否 | 只隔离指定轨道快照 |
| `apply_pitch_edit` | boolean | 否 | 默认 true；false 使用干声编排 |
| `include_audio` | boolean | 否 | 返回内联 `audio/wav` 内容块；短片段上限 2.5 MB |
| `output_wav_path` | string | 否 | 同时保存绝对 `.wav` 路径 |
| `overwrite` | boolean | 否 | 覆盖已有 WAV 时必须为 true |

返回：`ok`、`revision`、`start_sec`、`end_sec`、`duration_sec`、`render_elapsed_ms`、`sample_rate`、`channels`、`apply_pitch_edit`、`output_wav_path`、`bytes_written`、`audio_base64`、`cache_stats`、`metrics`。`metrics` 含峰值、RMS、削波、静音断洞和边界接缝检查等声学指标。

### 5.10 `hfs_save_project`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `expected_revision` | string | 是 | 当前工程 revision |
| `path` | string | 是 | 绝对 `.hshp` 路径，目标已存在时拒绝覆盖 |

返回：`ok`、`path`、`saved_revision`、`current_revision`、`mode: "snapshot_copy"`、`includes_undo_history: false`。不切换当前工程路径、不清除 dirty、不复制媒体。

### 5.11 `hfs_settings`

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

### 5.12 `hfs_notebook`

`action` 联合类型：

| `kind` | 必填/可选字段 | 说明 |
| --- | --- | --- |
| `read` | — | 读取 `markdown`、`byte_len`、`agent_sections` |
| `upsert_agent_section` | `section_id`, `title`, `markdown_body`；可选 `expected_revision` | 无损插入/更新受控围栏章节 |
| `remove_agent_section` | `section_id`；可选 `expected_revision` | 删除指定 Agent 围栏章节 |

返回：读取为 `ok`、`revision`、`markdown`、`byte_len`、`agent_sections`；更新为 `ok`、`revision`、`section_id`、`byte_len`、`agent_sections`；删除为 `ok`、`removed`、`revision`、`section_id`。

---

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
| `units` | `SyllablePlanUnit[]` | 是 | 每字 `unit_id`、`candidate_id`、`anchor_sec`、`end_sec`，可选稳定区/过渡/淡化/增益/目标音高 |

返回 `plan_id`、`ok`、`plan_ok`、`library_id`、`library_revision`、`root_track_id`、`expected_revision`、`expected_scope`、`input_units[]`、`units[]`、`operations[]`、`conflicts[]`、`media_hashes{}`。`units[]` 含源/工程窗、重叠、淡化、倍率、替代项与冲突；冲突计划返回 `ok=false`，`details.plan` 中含完整计划及替代项，并带受影响 `unit_id`/操作序号/候选序号。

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
| `groups` | `ComparePreviewGroup[]` | 否 | 显式组：`group_id` + `track_ids` 或 `plan_id` |
| `loudness_match` | boolean | 否 | 是否按 RMS 匹配响度 |
| `sample_rate` | integer | 否 | 输出采样率 |
| `include_audio` | boolean | 否 | 返回各组内联音频 |
| `output_wav_path` | string | 否 | 保存本地对比 WAV |
| `overwrite` | boolean | 否 | 覆盖已有输出 |

返回 `ok`、`revision`、`start_sec`、`end_sec`、`padded_start_sec`、`padded_end_sec`、`sample_rate`、`loudness_match`、`groups[]`。每组含 `group_id`、`label`、`plan_id`、`track_ids`、`duration_sec`、`raw_metrics`、`loudness_match`（目标 RMS、匹配增益、峰值、削波）及可选 `audio_base64`。渲染使用冻结快照，不改变 GUI 播放头、选择、静音和推子。

```json
{
  "start_sec": 0.9,
  "end_sec": 1.8,
  "groups": [
    { "group_id": "existing", "track_ids": ["<根轨 ID>"] },
    { "group_id": "candidate", "plan_id": "<plan_id>" }
  ],
  "include_audio": false
}
```

### 6.5 `hfs_export_audio`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `output_path` | string | 是 | 绝对 `.wav` 输出路径 |
| `start_sec` | number | 是 | 目标起点 |
| `end_sec` | number | 是 | 目标终点 |
| `track_ids` | string[] | 是 | 显式参与轨道集合；参考/未选轨道不参与 |
| `split_tracks_dir` | string | 否 | 导出每轨 WAV 的绝对目录 |
| `sample_rate` | integer | 否 | 输出采样率 |
| `apply_pitch_edit` | boolean | 否 | 默认 true |
| `overwrite` | boolean | 否 | 覆盖已有输出 |
| `collect_media_dir` | string | 否 | 复制源媒体到绝对目录 |
| `expected_revision` | string | 否 | 提供时校验固定快照；变化拒绝导出 |
| `library_id` | string | 否 | 可选用 voicebank 报告末字 |
| `phrase_ids` | string[] | 否 | 可选用 voicebank 报告末字 |
| `project_copy_path` | string | 否 | 绝对 `.hshp` 工程副本路径；副本媒体指向收集目录（未给 `collect_media_dir` 时使用 `<工程名>_media/`） |

返回 `ok`、`snapshot_revision`、`start_sec`、`end_sec`、`sample_rate`、`duration_sec`、`output_path`、`participating_tracks`、`split_files[]`、`missing_media[]`、`collected_media[]`、`peak_linear`、`peak_dbfs`、`clipped_samples`、`sample_frames_exported`、`last_word`、`last_clip`、`apply_pitch_edit`、`project_copy`。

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
- Voicebank：`VOICEBANK_SCHEMA_INVALID`、`MEDIA_HASH_MISMATCH`、`MARK_REFERENCE_INVALID`、`REVIEW_REQUIRED`、`INSUFFICIENT_PREROLL`、`NO_STABLE_REGION`、`PLAN_STALE`、`PHRASE_NOT_FOUND`、`CANDIDATE_NOT_FOUND`、`IO_ERROR`

领域失败返回 `ok=false` + `code`/`message`/可选 `object`/`details`；重试前请先读取最新 revision、库 revision 或计划状态，并避免无条件覆盖人工编辑。

---

## 8. 相关文件

- 使用说明与推荐流程：[`docs/mcp.md`](mcp.md)
- voicebank 需求草案：[`docs/plans/2026-12-14-voicebank-mcp-requirements.md`](plans/2026-12-14-voicebank-mcp-requirements.md)
- 工具 Schema 快照：[`docs/schemas/mcp-tools.schema.json`](schemas/mcp-tools.schema.json)
- Voicebank marks/清单 Schema：[`docs/schemas/voicebank-marks.schema.json`](schemas/voicebank-marks.schema.json)
- 类型契约：[`backend/hifishifter-mcp/src/contract.rs`](../backend/hifishifter-mcp/src/contract.rs)
- MCP 服务注册与工具注册：[`backend/hifishifter-mcp/src/server.rs`](../backend/hifishifter-mcp/src/server.rs)
- App 适配器：[`backend/src-tauri/src/mcp/editor.rs`](../backend/src-tauri/src/mcp/editor.rs)
