# 用 App MCP 规划和换样

适用于已经有 v1 标记库的任务。按[选样与接缝](sample-selection-and-seams.md)确定拼法。示例替换成真实 ID、版本与路径。同一会话内保留库、计划和已提交片段的映射。

## 打开库并检查审核状态

用 `hfs_voicebank_open` 传绝对 `manifest_path`，设置 `validate_only=false`。在同一会话保留 `library_id` 和 `library_revision`。用 `hfs_voicebank_query` 按 `vowel`、音区和时长找元音，再结合 `reading` 和前后音素查辅音。合适的元音没有匹配字头时查看 `cross_sample_recommendations`，分别试听后拼回前文，查原元音泄漏。

自动草稿试拼需要在查询和规划中显式传 `allow_unconfirmed_auto=true`。模型整句听审通过后，另查 `hfs_voicebank_review` 的对象记录，要求 `source_version` 匹配当前库版本、`object_id` 对应候选对象且 `time_window_sec` 覆盖候选。遇到 `REVIEW_REQUIRED` 时按 `details.affected_phrase_ids` 回听。整句日志与对象审核用途不同，禁止把整句 ID 当作音节 ID。按实听提交标记修订时见[音源制作](../voicebank-production/workflow.md)。

## 生成候选计划

每轮在同一工程版本和目标根轨调用 `hfs_plan_syllables`。传 `library_id`、`library_revision`、`root_track_id`、`expected_revision` 或 `expected_scope`，以及 `units`。新放置的每个单元填 `unit_id`、`candidate_id`、`anchor_sec`、`end_sec`、`mode` 和 `normalize`，按需指定 `target_pitch_midi`、`stable_vowel_region_sec`、`fade_sec` 和 `gain`。前文尚未落轨时，选 C 就分别生成 AB+C₁、AB+C₂ 的完整计划，保留 AB 的选样和表情，只调整必要接缝。AB 已经在目标轨时，计划里只加当前字。一个试听组使用一份计划，避免重复叠加前文。

### 原速 CV 示例

普通 CV 原速整片的结束时间为 `anchor_sec + (源末端 − 源元音起点)`。以下 /ka/ 源窗为 [0.050,0.480)，元音从 0.120 秒起，放在工程 2.000 秒，原速结束于 2.360 秒。在 `hfs_plan_syllables.units[]` 中的最小示例为 `{"unit_id":"line01_ka","candidate_id":"<ka 候选 ID>","anchor_sec":2.0,"end_sec":2.36,"mode":"cv"}`。时间单位为秒，`anchor_sec` 对齐元音起点。要指定稳定区，从该候选的 `stable_vowel_regions_sec` 选一个已听过的源窗传给 `stable_vowel_region_sec`。

原速整片的完整请求如下。先确认返回 `whole`。外缘淡化按左右邻音调整，规格化按一个音计算。

```json
{
  "library_id": "<已打开的库 ID>",
  "library_revision": "<库版本>",
  "root_track_id": "lead",
  "expected_revision": "<当前工程版本>",
  "units": [{
    "unit_id": "line01_ka",
    "candidate_id": "<ka 候选 ID>",
    "anchor_sec": 2.0,
    "end_sec": 2.36,
    "mode": "cv",
    "fade_in_sec": 0.006,
    "fade_out_sec": 0.015,
    "normalize": {"mode": "peak", "target_dbfs": -1.0, "max_gain": 12.0}
  }]
}
```

- 两片需要交叉淡化时，配对前片淡出和后片淡入。仅在例外拆尾时再核对 `seams.vowel.fade_out_sec` 与 `seams.tail.fade_in_sec`。
- `normalize` 放在 unit 上。示例目标峰值为 −1 dBFS，`max_gain: 12.0` 表示线性增益上限 12 倍。检查 `units[].normalization` 的 `scope: "unit_parts_union"`、`source_windows`、`gain` 和 `reason`。显式 `gain` 再与规格化增益相乘。遇到静音或提升受限，复查原声与目标电平。源库不变，不生成新的音频文件。
- 核对 `units[].parts[]` 的角色、源窗和工程窗。应用后按 `hfs_edit` 返回的 `syllable_plan_units[].parts[]` 保存 `client_id`、`clip_id`、`take_id` 的对应关系。源时长、哈希或审核不符时先修复库引用。

## 结构化谱面与外部候选

`hfs_plan_syllables.units[]` 本身就是最小结构化谱面：`unit_id`、`candidate_id`、`anchor_sec`（元音起点）、`end_sec` 与 `target_pitch_midi` 或 `pitch_contour`（绝对工程秒控制点）都由用户/导入的歌词、音高、时间或谱面显式给出；不要从目标音频猜出后再当作确定输入。整句拼装时一次给出所有 unit，只换一个字时优先用 `replace`。`mode` 要显式选 `cv`/`vcv`/`cvvc`，先保留 CV 基线，不要默认更复杂的上下文。

候选来自外部搜索工具时，用 `hfs_plan_arrangement` 的 `fragments[].path`、`source_window_sec`、`start_sec` 与 `target_pitch_midi`/`pitch_contour` 显式带入，或在 `hfs_plan_syllables.units[].fragments` 里给明确切点；不要重建采样库或音素器。没有 `candidate_id` 的候选走显式片段路径，voicebank 候选才用 `candidate_id`。回执要逐单元核对时间、音高、源窗、倍率与接缝，结构化输入也不会替你决定听感。

## 同窗对听

先查 `plan_ok` 和 `units[].parts[]`，逐字检查拆片数、源窗、过渡倍率、规格化回执与字间留白。自动拆出三片时先按[字内切分原则](sample-selection-and-seams.md)重选或用候选 ID 和 `fragments` 明确切点。冲突时查 `details.plan` 和替代项。用 `hfs_compare_preview` 对比同一窗口的原唱和各版已合成前文。显式指定 groups 时把原唱也写进 groups，候选组明确指定目标轨，避免把正在监听的其他轨混进来。下例为 `hfs_compare_preview` 的 `arguments`。`reel: true` 仅用于多组对听，按请求顺序串接原唱 → ABC₁ → ABC₂，组间插入 250 ms 静音。

```json
{
  "start_sec": 42.0,
  "end_sec": 44.2,
  "sample_rate": 24000,
  "expected_revision": "<当前工程版本>",
  "workspace": {"directory": "E:/HFS/listening", "request_id": "line01-c-01", "reel": true},
  "loudness_match": true,
  "groups": [
    {"group_id": "reference", "track_ids": ["reference_vocal"]},
    {"group_id": "abc1", "plan_id": "plan_abc1", "track_ids": ["lead"]},
    {"group_id": "abc2", "plan_id": "plan_abc2", "track_ids": ["lead"]}
  ]
}
```

按 `group_id` 找到 `groups[].path`，核对各组的 `track_ids`、`bytes`、`sha256`、`frames` 和顶层 `manifest_path`。将本地 WAV 路径交给能听音频的工具，依次听完各组。也可听 `reel_path`，用 `reel_start_frame` 定位各组。单窗 `hfs_render_preview` 读取返回的 `output_wav_path`。写盘成功不代表已经听过。核对原始峰值、RMS 匹配增益与削波，选定前关闭响度匹配再听实际强弱。

选定 C 后保留 ABC 的参数，进入 D 轮。需要裁掉已落轨前字的尾部、换片或试听精细曲线时，先在隔离试验轨或工程副本复核，避免原片叠声。回到正式工程后按当前版本规划、复听整句，只提交胜出计划一次。

## 提交与换样

- **提交前检查时值。** 对照源窗、工程窗和实听边界逐片检查。含过渡的 `whole`、`head`、`tail`、`transition`、`vc` 必须保持 `playback_rate=1`，源窗与工程窗等长。只有完全位于稳定区的 `vowel` 可变速。每轮试听前、提交前和提交后均核对 `0.3 ≤ playback_rate ≤ 2.0`。即使 `plan_ok=true`、实例的 `playback_rate_range` 更宽，也要遵守此限制。越界、过渡变速或稳定区混入咬字时，换样并重新规划，不把倍率硬改到允许范围的边界。
- **提交与回读。** 最好按完整乐句提交。每批含 `idempotency_key` 和 `expected_revision` 或 `expected_scope`。当前上限 256 操作、20 万曲线样本，单次曲线读取最多 2 万帧。将 `{"kind":"apply_syllable_plan","plan_id":"<胜出计划 ID>","library_revision":"<库版本>"}` 放入 `hfs_edit.operations`。确认 `committed`，按 `plan_id`、`unit_id` 和 `syllable_plan_units[].parts[]` 保存真实的 `client_id`、`clip_id`、`take_id` 映射。核对实际源窗、工程窗、倍率、增益、两侧接缝和重叠。检查 `write_receipts` 中倍率的 `requested`、`actual`、`matches_request`。基础导入和候选 Take 的规格化查 `normalization_receipts`，计划单元查 `units[].normalization`。记录每次试音的候选、媒体、曲线、左右渐变及听感。
- **换样。** 在同一会话、同库、同根轨调用 `hfs_plan_syllables`，请求中加入 `"replace":{"source_plan_id":"<已应用计划 ID>","unit_ids":["line01_ka"]}`。`units` 必须与 `replace.unit_ids` 一一对应，保持 `unit_id`，换成新的 `candidate_id`，按需重设接缝、规格化和表情。`anchor_sec` / `end_sec` 可省略，锁定为服务端绑定值。重新试听前后接缝，用一次 `apply_syllable_plan` 原子替换并更新映射。未应用的源计划或已消失的绑定 clip 返回 `PLAN_STALE`。重读工程和库，保留人工改动后重新规划，切换会话后重新打开库。响应丢失时原请求原键重试，冲突后改请求须换键。

乐句状态可用 `hfs_query(kind=phrases)` 配合 `library_id`、`phrase_ids` 和 `root_track_id` 检查。分析、调音和复听见[工程编辑](../project-edit.md)与[试听与交付](../audition-delivery.md)。
