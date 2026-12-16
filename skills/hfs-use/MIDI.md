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
- 每个 `ops` 允许 1–64 项，每批写入最多 4096 个音符、4096 个表情事件，表情 JSON 共不超过 262144 字节。按实例预算分批，每批重新取快照。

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

## 什么时候转到其他流程

- 照谱修音频时，按工程秒对应有声段，走[工程编辑](工程编辑.md)。`set_midi_pitch_source` 控制本 Take 的来源状态，不能指定另一条音频片段挂接或烘焙。拼字时把主旋律交给[对拍与扒谱](对拍与扒谱.md)，另核歌词和发音边界。
- 当前 App MCP 未提供原生 `.mid` 文件读写、MIDI 剪贴板、文件分轨导入、宿主 MIDI item 操作、跨片段挂接、烘焙或监听设置写入。可利用已导入的 Take。若用户只需把文件中的旋律落轨，也可在本地解析速度图和音符后创建 Take，说明保留的事件和未迁移的信息。
- `hfs_render_preview`、`hfs_compare_preview` 和 `hfs_export_audio` 不合成 MIDI 监听声。纯 MIDI 结果用数据回读验证，听音使用 App 监听。已有音频的调音成品按[试听与交付](试听与交付.md)检查。
