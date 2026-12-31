# 普通音源拼接

先查实例的 `tools/list` 和 `hfs_get_edit_capabilities.arrangement_contract`。有 `hfs_plan_arrangement` 时可直接用本机 WAV 规划、对听、提交和换样。无需 `voicebank.json`、候选 ID 或制库环境。

## 从哪里取样

- **单音文件夹**。按文件名、读音、音区和子目录列候选。比如 `か.wav`、`ka_C4.wav`。保留同音异唱，听过再定源窗。原速时长合适就整片使用。
- **已有其他标注**。先辨别标注的时间单位、原文件、偏移和截尾方向。同一文件可对应多个读音。用标注缩小范围，听前后文再定元音落点和稳定核。UTAU 见下节。
- **连续长录音**。在原录音中记录所需发音的源秒区间。能直接复用连续读音时，保留自然过渡。不要为本次几处取样重切整首或另建库。
- **已有工程片段**。用 `hfs_query(kind=clips)` 查 `takes`、`active_take_id`、`source_path`、源窗和倍率。按[工程编辑](../project-edit.md)把目标时间换成原文件秒。计划引用原 WAV，不自动继承原片的倒放、循环、曲线或增益。需要这些属性时优先直接编辑原片或副本，避免重复播放。

## 读取 UTAU 标注

在技能根目录运行[只读脚本](read_oto.py)，对多音阶库按目标音区选择对应的 `oto.ini`。不传 `--alias` 可列出该文件中的全部别名。要求 Python 3 和可由标准库 `wave` 读取的 WAV。

```sh
python -X utf8 voicebank/read_oto.py "/voicebank/C4/oto.ini" --alias "か"
```

脚本依次尝试 UTF-8 和 CP932，必要时指定 `--encoding`。每个匹配项输出一行 JSON，保留行号。退出码 1 表示无匹配，2 表示有错误，检查标准错误流和已输出的有效行。只把返回的 `fragment` 对象作为一个候选切片。原速整片时可用 `目标元音工程秒 − preutter_sec` 估计片头。复听并修正，尤其注意连读别名和负重叠。

按 [OpenUtau 标注读取](https://github.com/stakira/OpenUtau/blob/master/OpenUtau.Core/Classic/VoicebankLoader.cs)及[边界校验](https://github.com/stakira/OpenUtau/blob/master/OpenUtau.Core/Classic/VoicebankErrorChecker.cs)解释毫秒值。正截尾从文件末尾倒扣，负截尾取偏移起点加绝对长度。`fixed_end_source_sec` 是固定段结束的参考位置，`overlap_sec` 是原标注提示。不要把它们直接当成稳定核起点或工程交叉宽度。

## 规划与对听

以下是 `hfs_plan_arrangement` 的参数示例。假定 /ka/ 的元音在源 0.16 秒出现，需要借另一条 /a/ 延长。第一片原速落在工程 1.87–2.03 秒，元音正好落在 2.00 秒。第二片从 2.02 秒开始，重叠 10 ms，300 ms 的稳定核按 0.6 倍播放至 2.52 秒。

```json
{
  "root_track_id": "<主唱根轨 ID>",
  "expected_revision": "<工程版本>",
  "units": [{
    "unit_id": "ka-01",
    "anchor_sec": 2.0,
    "normalize": {"mode": "peak", "target_dbfs": -3},
    "fragments": [
      {"path": "/voicebank/か.wav", "source_window_sec": [0.03, 0.19],
       "start_sec": 1.87, "fade_out_sec": 0.01},
      {"path": "/voicebank/あ.wav", "source_window_sec": [0.20, 0.50],
       "gap_sec": -0.01, "playback_rate": 0.6, "fade_in_sec": 0.01}
    ]
  }]
}
```

1. 把同一音的片段放入同一个 `unit`。每片给绝对路径、源文件半开秒窗和明确的淡入淡出。工程起点用 `start_sec`，或用相对于上片末尾的 `gap_sec`，二者互斥。正值留空，负值重叠。重叠不会自动产生淡化。按[选样与接缝](sample-selection-and-seams.md)复核发音边界。
2. 核对 `plan_ok`、`units[].parts`、`overlaps` 和共享的 `normalization`。已有明确目标时可用 `target_pitch_midi` 或覆盖整个单元工程窗的 `pitch_contour`，其他可写参数用 `expression`。先确认 Compose 和可用参数。分析未就绪时先核对干声编排，待分析完成再调音。
3. 同版本比较用 `hfs_compare_preview`，每个候选组分别传 `plan_id` 和目标 `track_ids`。从句首听至当前字，见[试听与交付](../audition-delivery.md)。接着拼下一字可传 `append_from_plan_id` 复用尚未提交的前文，只追加新单元。追加结果已经含前文，最终只提交一次。
4. 选定后用 `hfs_edit` 带版本和幂等键，操作为 `{"kind":"apply_arrangement_plan","plan_id":"<胜出计划 ID>"}`。不要再执行计划列出的展开操作。用 `arrangement_plan_units[].parts` 核对真实 clip、Take、源窗、落点和增益。
5. 换样时重新调用 `hfs_plan_arrangement`，用当前版本加 `"replace":{"source_plan_id":"<已提交 ID>","unit_ids":["ka-01"]}`，仅提供对应单元及新的完整切片。锚点和结束时间锁定，按新发音重算片头和时长。先对听，确认后执行一次新计划。遇到 `MEDIA_HASH_MISMATCH` 或 `PLAN_STALE`，重查原件、工程和绑定，保留人工修订。

旧实例没有此工具时，可用 `import_clip`、`patch_clip` 在试验轨或副本中做同样的切片。无法取得共享增益时保留原始相对电平，切勿对同一音的每片分别规格化。
