# 试听与交付

## 离线试听

1. 确定目标、参考、伴奏和时间窗，显式选轨，保留用户的监听状态。调音后用 `hfs_wait_ready` 传 `targets:["clip_render"]`，可带 `clip_ids`，不传 `expected_revision`。查 `ready`、`timed_out`、`revision` 及 `status.clip_render` 中的 `pending_clips`、`failed_clips`。纯 MIDI 监听声默认不进入这些离线音频；只有 `hfs_render_preview` 显式传 `include_midi_monitor: true` 才会叠加 App 同款监听合成。
2. 单窗用 `hfs_render_preview`，传工程秒 `start_sec`、`end_sec`、`track_ids` 和 `expected_revision`；纯 MIDI 可加 `include_midi_monitor: true`（默认关闭，只影响该预览文件）。同窗同采样率用 `apply_pitch_edit=false/true` 比较干声编排和调音版。多组用 `hfs_compare_preview`，按 `groups[].group_id` 标注各组，分别指定 `track_ids` 或计划。显式分组时也写出参考组。含留白单窗最多 30 秒，长段分窗并保留交界。版本变化或媒体改变后重新渲染。
3. 默认写入会话工作区或 App 私有输出根（`hfs_get_context.workspace.effective_root`）。可用 `hfs_set_workspace` 在授权根内设置 `path`，或在请求传 `workspace`（绝对 `directory`、可选唯一 `request_id` 和对听用的 `reel`）。显式 `output_wav_path` 与 `workspace` 互斥，此时 `manifest_path` 为空，多组按组名分文件。路径必须在已授权文件夹或 App 私有根内（否则 `MCP_PATH_NOT_ALLOWED`）；已有文件默认拒绝覆盖（`MCP_OVERWRITE_DENIED`），覆盖需用户开启“允许覆盖已有文件”并传 `overwrite: true`，且永远不能覆盖当前工程或源媒体。
4. 从 `output_wav_path` 或 `groups[].path` 读取本地 WAV，对照 `track_ids`、帧数、摘要、清单和 `warnings`。多组可听 `reel_path` 并按 `reel_start_frame` 定位。返回值只含路径和元数据。等响对听后关闭响度匹配复查实际电平、峰值、削波、断音、接缝和首尾。指标用于定位问题，听感逐项按实听记录。

## 听审包（audition packet）

每次 `hfs_compare_preview` 都会返回 `audition_packet`（`hifs-audition-packet/1`），并写入对应的 `manifest.json`。它把每个版本标为 `reference`、`existing`、`candidate` 或 `other`，附上 `path`、`sha256`、`track_ids`、`raw_metrics` 与同快照/同时间原点声明，避免把不同窗口或不同响度的文件当成对听。要补充说明时在 `hfs_compare_preview` 请求里传 `audition_packet: { change_summary?, unchanged?[], heard_by_agent?, heard_group_ids?[], needs_human_group_ids?[], notes? }`；分组 ID 必须是本次 `groups` 中存在的。

`heard_by_agent` 只是调用者报告（`agent_report_only: true`），不是别人听过的证据：没有实际打开返回的本地 WAV，就不能把它设为 true。只报告自己确实听过的 `heard_group_ids`；没听过或需要人判断的放在 `needs_human_group_ids`。没有提供 `needs_human_group_ids` 时，所有不在 `heard_group_ids` 中的组都会自动列为 `needs_human_group_ids`。最终听审权仍在人；不要把路径存在、指标、检索顺序或自己的摘要当成“听过”。

预算：单窗含留白 ≤30 秒，compare ≤16 组、总 PCM ≤512 MiB，MP3/FLAC 导出 PCM ≤512 MiB；WAV 导出超过 512 MiB PCM 会自动分块流式渲染（最终 WAV 不受该上限）；ID 数组 ≤256 项。超限返回 `MCP_RESOURCE_LIMIT`，按 `details` 缩小范围或分批。

## 按交付物选择工具

- **工程快照**。用 `hfs_save_project` 传 `expected_revision` 和新的绝对 `.hshp` 路径 `path`。核对 `saved_revision`。快照沿用媒体引用，不复制媒体或撤销历史，也不切换当前工程。
- **真正保存当前工程**。用 `hfs_project` 的 `save`（已有路径）或 `save_as`（显式授权路径并切换活动工程）；`new`/`open`/`close` 遇到未保存工程会返回 `PROJECT_DIRTY`，必须用户确认后传 `discard_unsaved: true`。
- **混音或分轨**。用 `hfs_export_audio` 传绝对 `output_path`、`start_sec`、`end_sec`、`track_ids` 和 `expected_revision`，排除参考和重复轨。`format` 可选 `wav`/`mp3`/`flac`（与扩展名一致），`quality` 指定位深/抖动/声道/MP3 码率/FLAC 压缩级别。分轨加 `split_tracks_dir`。核对 `snapshot_revision`、`participating_tracks`、`missing_media`、`split_files`、峰值、削波和末尾是否完整。
- **音高线 MIDI**。用 `hfs_export_pitch_midi`（先 `hfs_preview_pitch_midi_export` 看覆盖与 GAME 窗口数），传 `tracks[]`（`track_id`/`root_track_id`/`start_sec`/`end_sec`，可选 `clip_id`）与 `output_path`；默认智能分段用 GAME 音符边界，`legacy` 全走经典曲线分段；`export_slides_as_pitch_bend` / `move_export_region_to_start` 默认关闭。返回音符数、GAME/经典计数、`warnings[]` 与 `sha256`。纯数据导出，不修改工程或撤销栈。
- **随音频交付可迁移工程**。同次导出给 `project_copy_path` 和按需指定的 `collect_media_dir`，核实 `project_copy`、`collected_media` 和实际文件。保留原始素材，不让临时试听文件成为工程依赖。
