# MIDI Take

先查 `hfs_get_edit_capabilities.midi_contract` 和实例的 `tools/list`。下面的查询都是 `hfs_query` 的 `kind`，编辑都是 `hfs_edit.operations[]` 中的操作。工具名保持不变。

## 读已有旋律或表情

1. 查 `clips` 确认片段、位置、源窗、倍率及活动 Take。列表只含 MIDI 摘要，不能根据没有音符数组判断为空。查 `{"kind":"midi_take","clip_id":"…"}`，需要指定版本时加 `take_id`，省略则选活动 Take。记录 `data.take_id`、`content_hash`、`length_sec`、音符和表情数、`pitch_source`、`pitch_target`、`preview`、`expression_round_trip`。遇到 `NOT_A_MIDI_TAKE` 先核对 Take 类型。
2. 固定这两个 ID，用 `midi_notes` 读 `data.notes`，用 `midi_expression` 读 `data.events`。从 `offset=0` 分页（默认 100，最多 500），按 `returned` 前进到 `has_more=false`。每页核对版本、Take 和哈希，发生变化时重读。用返回的全局零基 `index`，不要用页内序号或跨版本沿用旧下标。
3. **时间换算**。音符起止和事件时间都是 Take 源内秒。普通正放单次片段用 `工程秒 = clip.start_sec + (源秒 − source_start_sec) / 有效倍率`，取与片段可见窗的交集。循环时按内容周期展开，倒放时反向映射两端。改源音符会影响同一 Take 的所有循环，单次重复的改动要先隔离。只读分析可直接交付分声部的音符表。

## 创建与修改

示例在工程第 12 秒开始的片段中写一个音，同通道的 CC 位于工程 12.25 秒。调用前换成实际版本、轨道和本次请求键。只作谱面参考时省略 `pitch_source`，传入规则对象即启用。

```json
{
  "expected_revision": "<工程版本>",
  "idempotency_key": "melody-01-create",
  "operations": [{
    "kind": "create_midi_clip", "client_id": "melody", "track_id": "<轨道 ID>",
    "start_sec": 12, "length_sec": 2, "name": "主旋律",
    "notes": [{"start_sec": 0, "end_sec": 0.5, "note": 64, "velocity": 96, "channel": 0}],
    "expression": [{"time_sec": 0.25, "kind": {"type": "control_change", "channel": 0, "controller": 11, "value": 90}}]
  }]
}
```

已有 Take 的五种编辑都要带 `clip_id`、当前 `expected_content_hash`，建议显式带 `take_id`。外层仍需工程版本或作用域和幂等键。下例仅修改上例第一个音的力度，按实际快照保留其余字段。

```json
{
  "expected_revision": "<新工程版本>",
  "idempotency_key": "melody-01-velocity",
  "operations": [{
    "kind": "edit_midi_take", "clip_id": "<片段 ID>", "take_id": "<Take ID>",
    "expected_content_hash": "<本次快照哈希>",
    "ops": [{"kind": "update_notes", "updates": [{"index": 0, "note": {
      "start_sec": 0, "end_sec": 0.5, "note": 64, "velocity": 104, "channel": 0,
      "muted": false, "release_velocity": 0
    }}]}]
  }]
}
```

- `edit_midi_take.ops[]` 在同一快照上组合 `insert_notes.notes`、`remove_notes.indices`、`update_notes.updates`。更新为整音替换，`index` 放在 `note` 对象外。音高 0–127 可含小数，力度及释放力度 0–127，通道 0–15，源秒满足 `0 ≤ start < end ≤ 86400`。整表 `replace_notes` 与音符增删改互斥。
- 改一个 CC 也要先读全表，保留弯音、其他通道和未知事件，去掉查询附加的 `index` 后用 `set_expression.expression` 整表写回。事件由 `time_sec` 和 `kind` 组成，`kind.type` 支持 `control_change`、`pitch_bend`（−8192…8191）、`program_change`、`channel_aftertouch`、`poly_aftertouch`、`sys_ex`、`meta`、`raw`。无法无损保留或超预算时不要分批覆盖。
- `set_name.name` 改内容名称，`set_length.length_sec` 改内容长度及循环周期。调整时间线上片段的可见长度用 `patch_clip.patch.length_sec`，分别回读两种长度。
- 每个 `ops` 允许 1–64 项，每批写入最多 4096 个音符、4096 个表情事件，表情 JSON 共不超过 262144 字节。超限返回 `MCP_RESOURCE_LIMIT`（`details.reason="midi_budget_exceeded"`）。按实例预算分批，每批重新取快照。

## 批量变换与音高来源

前三项的 `selection` 是要修改的全局音符下标数组，省略作用于全部音符。只改指定声部时先按通道、静音状态和目标时间筛选。

| 操作 | 关键参数与判断 |
| --- | --- |
| `quantize_midi_take` | `grid_sec` 为正数，`target` 选 `start`、`end` 或 `both`，`strength` 为 0–1。网格从 Take 源零点起算。变速或相位不对齐时按工程速度图逐音算目标，再换回源秒用 `update_notes`。复查短音和有意偏拍。 |
| `transpose_midi_take` | `semitones` 为整数，任一音越界整批拒绝。按调式移级或微分音需逐音计算。 |
| `legato_midi_take` | `mode` 可用 `{"type":"next_note"}`、`{"type":"next_note_overlap","overlap_sec":0.01}`、`{"type":"fixed_length","length_sec":0.2}`。下一个起音会参考未选音符，复调时可按声部算尾点再逐音更新。 |
| `set_midi_pitch_source` | 可单独改 `enabled`。改 `options` 时完整传入如 `{"channels":1,"flatten":"highest","fill_gaps":false}`。通道掩码第 i 位对应通道 i，65535 为全通道，复调取 `highest` 或 `lowest`。保留休止时关闭填隙。 |

**慎用 `keep_indices`**。它重写全部音符的静音状态，列表内取消静音，列表外静音。仅筛选通道用 `options.channels`。关闭来源只传 `enabled:false`，保留规则。开启来源前检查已有音高编辑和作用范围。

核对 `midi_receipts[]` 中的 ID、数量、长度、来源状态和哈希，再查实际音符或事件。只改来源设置时内容哈希可能不变，仍要核对 `committed` 和工程版本。一次改动可能重新排序。后续变换用新快照重算选择，遇到 `MIDI_CONTENT_CONFLICT` 也要重新定位，切勿只换哈希再套旧下标。

## MIDI 文件读写

文件路径必须在用户授权文件夹或 App 私有根内（**选项 → Agent MCP → 允许访问的文件夹**）；越界返回 `MCP_PATH_NOT_ALLOWED`。导入/替换是 `hfs_edit` 操作，需要用户开启“允许 Agent 修改当前工程”；`hfs_query(kind=midi_file)` 与 `hfs_export_midi` 还要求该文件夹已授权。

1. **先看文件摘要**：`hfs_query` 传 `{"kind":"midi_file","path":"<绝对 .mid/.midi>"}`。返回轨道列表（`tracks[].index`、名称、音符数、音高范围、通道掩码、长度等）、总音符数、BPM/PPQ/tempo/拍号/调号计数；不内联音符。用摘要中的 `index` 选择 `track_indices`，不要按轨道名猜。
2. **导入**：`import_midi_take` 必填 `client_id`、`path`、`track_id`、`start_sec` 与 **`as_pitch_source`（显式布尔）**。`false` 只导入数据并开启监听；`true` 直接作为音高来源并关闭监听。可选 `track_indices`、`merge_tracks`（默认 true 合并成一条 Take；`false` 时多轨拆成多个 Clip，可能新建根轨，不能用 `root_track` scope）、`note_bpm_mode`（`midi` 默认保留文件速度图 / `project` / `specified` 配 `specified_bpm`）、`close_leading_gap`、`name`。成功看 `created_ids[client_id]`、`created_clip_ids` 与 `midi_receipts[]`；一次导入是一个撤销步。
3. **替换**：`replace_midi_take` 带 `clip_id`、`expected_content_hash`、`path`（可选 `take_id` 与导入选项），用新文件替换内容并保留原 `pitch_source` / `preview` 设置。哈希过期返回 `MIDI_CONTENT_CONFLICT`，不改任何内容；成功后用新哈希。
4. **导出**：独立工具 `hfs_export_midi`，传 `clip_id`、`output_path`，可选 `take_id`、`note_indices`（`midi_notes` 的全局下标）、`expected_revision`、`overwrite`。返回 `bytes_written`/`sha256`/`note_count`/`start_sec`/`end_sec`/`snapshot_revision`。导出不修改工程或撤销栈；已有文件默认 `MCP_OVERWRITE_DENIED`。
5. **按源文件重新分轨**：`split_midi_clip_tracks` 传 `clip_id` 和可选 `track_indices`（省略=全部）；原 Clip 被同源轨道重建的新 Clip 替换，首条留在原轨、其余新建根轨，必须用 `expected_revision`。源路径来自 Take 的 `source_path`，因此仅对从文件导入的 MIDI 有效。
6. **监听与音高来源**：`set_midi_preview` 只改试听开关、增益、音色（`triangle`/`saw`/`soft_sine`）、复音数和通道掩码，不参与渲染/导出。`attach_midi_pitch_source` 把来源 MIDI Take 的音符写入目标音频 Clip 的 active Take、设置 `pitch_target` 并关闭试听；`bake_midi_pitch_source` 需要来源 `expected_content_hash` 与 `target`（`same_track` 可用 root_track scope；`new_track_above`/`new_track_below` 用 `expected_revision`），回执含真实 `created_clip_ids`/`created_track_ids`。挂接或烘焙前先用 `midi_take` 确认来源 `pitch_source.enabled`。

预算：`.mid` 文件 ≤64 MiB、≤256 轨、每文件 ≤200000 音符与 ≤1000000 表情事件；导入/替换还受每批写入预算（4096 音符、4096 表情事件、262144 字节）限制。超限返回 `MCP_RESOURCE_LIMIT`（`details.reason="midi_budget_exceeded"`），在写入前拒绝。

## 音高线导出 MIDI

`hfs_export_midi` 只导出 MIDI Take 的音符；要把**编辑后的音高线**（参数帧）导出成 MIDI，使用独立工具 `hfs_export_pitch_midi`（不是 `hfs_edit` 操作）。两者互不影响。

1. **确定范围**：读 `hfs_query(kind=clips)` / `tracks`，每个 `tracks[]` 项传 `track_id`、`root_track_id`、`start_sec`、`end_sec`（工程绝对秒），可选 `name`、`clip_id`。Compose 根轨按 `root_track_id` 去重（同根轨多段合一条）；非 Compose 轨道带 `clip_id` 作为曲线回退。参数编辑器选区用 `track_id = root_track_id` 且不带 `clip_id`。
2. **先预览**：`hfs_preview_pitch_midi_export` 只读返回 `game_available`、`audio_covered_sec`、`audio_uncovered_sec`、`game_window_count`、`game_unit_count`、`legacy_unit_count` 与逐条 `tracks[]`。不读音频、不跑推理。没有音频覆盖或模型不可用时 `auto` 会走经典曲线分段。
3. **导出**：`hfs_export_pitch_midi` 传 `tracks`、`output_path`（授权根内绝对 `.mid`/`.midi`），可选 `segmentation_mode`（`auto` 默认：有音频处用 GAME 音符边界、其余经典分段；`legacy` 不读音频）、`export_slides_as_pitch_bend`（默认 false；关闭时完全不写弯音轮，含灵敏度 RPN）、`move_export_region_to_start`（默认 false；开启时导出从 tick 0 开始并重定基速度图）、`expected_revision`、`overwrite`。返回 `snapshot_revision`、`bytes_written`、`sha256`、`note_count`、`game_note_count`、`legacy_note_count`、`game_window_count`、`fallback_range_count`、`warnings[]`、`elapsed_ms`。
4. **看警告**：`warnings[].code` 为 `GAME_MODEL_UNAVAILABLE` / `GAME_ANALYSIS_FAILED` / `GAME_EMPTY_SEGMENTATION` / `GAME_SKIPPED_PITCH_SOURCE` / `GAME_PITCH_RANGE_CLAMPED` 时导出仍成功（对应区段回退经典分段）。想强制旧算法或复现旧结果时传 `segmentation_mode: "legacy"`。
5. **只读边界**：导出不写 `take.syllable_analysis` / `game_block_baseline`，不改工程、撤销栈或 dirty 状态；文件原子发布；已有目标默认 `MCP_OVERWRITE_DENIED`。不要用 `hfs_export_midi` 代替（它只读 MIDI Take，会返回 `NOT_A_MIDI_TAKE` 等错误）。

## 什么时候转到其他流程

- 照谱修音频时，按工程秒对应有声段，走[工程编辑](project-edit.md)。`set_midi_pitch_source` 控制本 Take 自己的来源状态；要把另一条 MIDI Clip 的音符挂到音频 Clip 用 `attach_midi_pitch_source`，要生成独立片段用 `bake_midi_pitch_source`。拼字时把主旋律交给[对拍与扒谱](beat-transcription.md)，另核歌词和发音边界。
- 当前仍未提供 MIDI 剪贴板或宿主 MIDI item 操作；这些继续在 App GUI/宿主插件中使用。按源文件分轨已可用 `split_midi_clip_tracks`。
- `hfs_compare_preview` 和 `hfs_export_audio` 不合成 MIDI 监听声；`hfs_render_preview` 可显式传 `include_midi_monitor: true` 把 App 同款监听合成叠加到本地预览（默认关闭，不影响工程与导出，响应有 `include_midi_monitor` / `midi_monitor_clip_ids`）。纯 MIDI 结果先用数据回读验证，听音可用该预览或 App 监听。已有音频的调音成品按[试听与交付](audition-delivery.md)检查。
