# 工程编辑与调音

## 定位与剪辑

- 用 `hfs_query` 按需查时间线、轨道父子关系、片段和活动 Take。大量片段用 `kind=clips` 的 `fields` 选字段，按 `offset` 和 `limit` 分页。波形默认返回本地文件引用。需要跟随用户选区时查 `hfs_editor_view`。同名、叠放或多 Take 时先核对实际 ID。
- 用 `create_track`、`patch_track` 管理轨道；`create_track` 可带初始 `compose_enabled` / `muted` / `solo` / `volume` / `color`（默认 false / false / false / 1.0 / 调色板），开启合成的轨不必先建轨再 patch。导入音频用 `import_clip` 和绝对路径，比较同一位置的多份音频可用 `import_candidate_takes`。切换用 `set_active_take`，保留其他版本。MIDI 内容见 [MIDI Take](midi.md)。
- `move_clip.start_sec`、`split_clip.at_sec`、片段位置及长度按工程绝对秒与持续时间。源窗用媒体文件秒。普通正放单次片段中，`源秒 = source_start_sec + (工程秒 − start_sec) × 有效倍率`。循环或倒放按实际播放映射，不能用循环源跨度除以片段长度推算倍率。
- 常用 GUI 剪辑动作也可用 `hfs_edit`：`glue_clips`（同轨≥2 片）、`close_track_gaps`、`replace_clip_source`（新路径需授权）、`set_clip_take_reversed`、`set_clip_take_channel_mode`、`remove_clip_silence`（默认沿用 App 上次静音参数）与 `scan_fake_stereo`（**默认 dry-run 只报告**，显式 `dry_run:false` 才折叠）。
- 用 `patch_clip.patch` 调整边界、倍率、增益或淡化。以 `playback_rate_range` 为准，回读源窗和工程窗，并查 `write_receipts` 的 `requested`、`actual`、`matches_request`。淡化只改包络，交叉淡化还需真实重叠。仅需规格化时按 `normalize_contract` 设导入增益并核对 `normalization_receipts`，保留源文件。
- 只改拍速或扒谱见[对拍与扒谱](beat-transcription.md)。剪辑完成后检查邻片、循环、静音、路由、工程首尾和已画曲线，按需[复听或导出](audition-delivery.md)。

## 只读检查音准

用下文的曲线查询对照旋律。区分原始音高 `orig`、编辑值 `edit` 和逐帧编辑标记 `edited`。只检查时保持 Compose 和来源设置不变。掩码为空时不能据此判断从未编辑。若只有有效的原始帧，明确报告只比对了原始音高。无有效帧时说明受限时段和原因，不把缺失当成跑调。

## 修正已有音频

1. **确定参数归属。** 主音高曲线由根轨持有，时间使用工程帧。按 `hfs_get_edit_capabilities` 确认目标轨、有效算法、Compose、参数 ID、单位和门禁。独立音高的重叠声部需分根轨，子轨差值按能力给出的轨道和单位写。调音需要时用 `patch_track` 开启 `compose_enabled`。
2. **等分析。** 用 `hfs_wait_ready` 传 `targets:["pitch_analysis"]` 和 `root_track_id` 或 `track_ids`。不传 `expected_revision`，核对返回的 `revision`、`ready` 和 `timed_out`。换源、移动、切换 Take 或变速后重新检查分析与手绘线。
3. **读目标区间。** 用 `hfs_query` 传 `kind:"curve"`、`track_id`、`param:"pitch"`、`start_frame` 和 `frame_count`。按返回的 `frame_period_ms` 换算，当前为 5 ms，每帧覆盖左闭右开的时间格。先看 `compose_enabled`、`analysis_pending`、`empty_reason`，再比对 `orig`、`edit`、`edited`。Compose 关闭时掩码可为空。保留目标窗外及无需改动的手绘帧。
4. **按目的写线。** 以实唱或 [MIDI 参考](midi.md) 定位音高、声部和八度。避开无声帧、气口与辅音。保留起伏用 `shift_to_note`，明确要求拉平时用 `flatten_to_note`。滑入、收尾可用 `contour` 的工程秒控制点，颤音按需用 `vibrato`。精确改动用 `write_curve` 分连续帧写，`restore_curve` 会清除选段的显式编辑。音高用 MIDI 半音值，注意区别音分、音阶度数和线性增益。
5. **回读。** 单次读取最多 2 万帧，按实例预算分批。查同一工程帧范围的值和编辑掩码，检查边缘连续性。听感验收再等渲染，按[试听与交付](audition-delivery.md)同窗对听。

例如仅将工程 12.0–12.5 秒内已核实的主唱有声段移至 E4，保留原有起伏。以下为一项 `hfs_edit.operations[]`。

```json
{
  "kind": "transform_curve", "track_id": "<主唱根轨 ID>", "param": "pitch",
  "start_sec": 12.0, "end_sec": 12.5,
  "transform": {"mode": "shift_to_note", "target_midi": 64}
}
```

## 参考音高匹配

要在一段窗口内跟随另一条根轨的音高时，先调用 `hfs_plan_reference_pitch`，不要自己逐帧改数组。传 `target_track_id`、`reference_track_id`、`start_sec`、`end_sec` 与 `mode`：`contour` 在目标和参考都有效的帧上复制参考有效音高（包含颤音）；`center` 对每段连续有声音符只施加一个中位数偏移，保留目标自己的起伏。两条轨都必须是 compose 打开的根轨，窗口按帧对齐且最多 20,000 帧。

返回的 `plan_id` 可直接作为 `hfs_compare_preview.groups[].plan_id`（与 `reference` / `existing` 组同窗对听）；`operations[]` 是可直接提交给 `hfs_edit.operations` 的 `write_curve` 列表。先核对 `stats`、`segments[]`、`acceptance` 与 `unchanged_scope` 再提交，并确认窗口外帧、其他参数、参考轨和源媒体不变。`center` 的 `center_shifts[]` 会列出每段的目标/参考中位数和 `shift_cents`。不要把“计划生成成功”当成听感通过，仍按[试听与交付](audition-delivery.md)复查。
