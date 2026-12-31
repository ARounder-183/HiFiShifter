# 音源库 v1 标记与「かた」样例

## 文件与时间

以仓库的两个 JSON Schema 和 Rust 校验为基础。下列发布约束补充了文件一致性与音素语义检查。v1 对象拒绝未知字段，额外诊断留在 review 目录。在 HiFiShifter 源码内查阅 `docs/schemas/voicebank-marks.schema.json` 和 `backend/hifishifter-mcp/src/voicebank/types.rs`。

- `voicebank.json` 对应 `VoicebankManifest`。写入 `schema_version=1`、稳定的 `library_id`、显示名 `name`、`default_language`、`phrases`。可带 `singer`、`aligner_revision`。每条索引可带 `lyric_summary` 和检索标签。
- 每句一个 `PhraseMarks`，单音也按一句处理。句 ID 在库内唯一，层内 ID 在该句稳定且唯一。索引和标记中的 `phrase_id`、`wav_rel_path`、`duration_sec`、`content_sha256`、句级 `review_state` 必须一致。索引另给 `marks_rel_path`。路径从库根解析，禁止越出库根。SHA-256 取完整发布 WAV 文件字节，写 64 位小写十六进制。
- 每句写实际 `sample_rate`、`language`，有可靠文本时写 `lyric`。时长取每声道帧数除以采样率，允许一采样点的换算误差。全部标记以对应 WAV 开头为 0 秒，区间左闭右开，有限且满足 0 ≤ start < end ≤ duration。整曲切片只在导出时换算一次偏移。工程秒、目标拍位和目标音高存入编排。
- 标注来源 `provenance` 仅取 `auto` 或 `manual`。Agent 修改保留 auto 并写听审日志。已有人工修订由 manual 标识。没有可靠置信度或基频时省略相应可选值。

## 四层标记

| 层 | 字段与取值 | 发布检查 |
| --- | --- | --- |
| 音素 phones | id、label、start_sec、end_sec、role，另可写 provenance、confidence。角色为 onset 字头、nucleus 韵核、coda 韵尾、silence 静音、breath 气声 | 时间升序且互不重叠。置信度如有则在 0 到 1。语言和读音字典由库说明固定 |
| 音节 syllables | id、reading、start_sec、end_sec、phone_ids、vowel_onset_sec、stable_vowel_regions_sec、f0_median_midi、review_state、provenance | 引用同句有序音素。元音落点位于对应核内。稳定区为零到多个互不重叠的核内区间，避开起音、滑音、尾颤与收口。原音高取可信有声帧的 MIDI 中位数 |
| 过渡 transitions | id、reading、kind、from_syllable_id、可选 to_syllable_id、start_sec、boundary_sec、end_sec、review_state、provenance | cross_syllable_vc 表示跨音节元音到辅音，vv 表示两元音相接，两者引用相邻音节。intra_syllable_vc 记录本音韵尾。交接点落在窗口内，允许叠在音素层上 |
| 标签 tags | tag、scope、provenance。scope.kind 为 phrase、syllable 或 span，后两种分别带 syllable_id 或起止秒 | 推荐 soft、strong、bright、dark、breathy、phrase_end、bleed 等可解释标签，允许制作人扩展。只给实际适用范围加标签 |

元音锚点表示听者感知的元音开始。/m/、/n/ 和半元音可能先有基频，结合共振峰变化与慢放判定。稳定区表示可拉伸的内部材料。无法确定稳定段时写空数组，仍允许原速截取。无可靠元音的促音、换气等事件按原速保留，省略元音锚点。跨停顿跳过连续过渡。清辅音和鼻音切点均需带上下文复听。

## 贯穿样例「かた」

以下用一秒、44.1 kHz 的假设录音演示两个音节与过渡。哈希为示意值，实际导出时按 WAV 计算。即使省略歌词，读音、音素和时间仍能完成检索。若补充歌词，可在句级加入 `"lyric": "かた"`。

```json
{
  "schema_version": 1, "library_id": "demo-ja", "name": "纯净人声示例", "default_language": "ja",
  "phrases": [{
    "phrase_id": "line01", "wav_rel_path": "phrases/line01.wav",
    "marks_rel_path": "phrases/line01.marks.json", "duration_sec": 1.0,
    "content_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
    "review_state": "auto_draft"
  }]
}
```

```json
{
  "schema_version": 1, "phrase_id": "line01", "wav_rel_path": "phrases/line01.wav",
  "content_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
  "sample_rate": 44100, "duration_sec": 1.0, "language": "ja", "review_state": "auto_draft",
  "phones": [
    {"id":"p1","label":"k","role":"onset","start_sec":0.05,"end_sec":0.12},
    {"id":"p2","label":"a","role":"nucleus","start_sec":0.12,"end_sec":0.48},
    {"id":"p3","label":"t","role":"onset","start_sec":0.48,"end_sec":0.56},
    {"id":"p4","label":"a","role":"nucleus","start_sec":0.56,"end_sec":0.95}
  ],
  "syllables": [
    {"id":"s1","reading":"ka","start_sec":0.05,"end_sec":0.48,"phone_ids":["p1","p2"],
     "vowel_onset_sec":0.12,"stable_vowel_regions_sec":[[0.16,0.42]],"f0_median_midi":62.5,
     "review_state":"auto_draft","provenance":"auto"},
    {"id":"s2","reading":"ta","start_sec":0.48,"end_sec":0.95,"phone_ids":["p3","p4"],
     "vowel_onset_sec":0.56,"stable_vowel_regions_sec":[[0.60,0.89]],"f0_median_midi":64,
     "review_state":"auto_draft","provenance":"auto"}
  ],
  "transitions": [
    {"id":"tr1","reading":"at","kind":"cross_syllable_vc","from_syllable_id":"s1",
     "to_syllable_id":"s2","start_sec":0.39,"boundary_sec":0.48,"end_sec":0.59,
     "review_state":"auto_draft","provenance":"auto"}
  ],
  "tags": [{"tag":"soft","scope":{"kind":"syllable","syllable_id":"s1"},"provenance":"auto"}]
}
```

## 用一套标记支持 CV、VCV 和 CVVC

制库时保留完整的连续原句。对每个可连读的 V₁ → C₂ → V₂，分别检查上一元音的尾部、进入下一辅音的交界 B、下一元音落点 A 和可拉伸区。先听原句，再分别截听连读、VC 和后一个 CV。制作时记录可用的过渡，拼字时按目标上下文选择窗口。

| 拼法 | 「かた」中的候选 | 取材规则 |
| --- | --- | --- |
| CV | ka、ta | 按单个音节起止截取，保留辅音；目标落在该音节的元音锚点 |
| VCV | a ta | 从 s1 的 /a/ 尾部 0.39 秒开始，连续取过 /t/ 到 s2 结束 0.95 秒。新元音锚点为 0.56 秒。前元音、辅音和后元音必须来自同一连续发声 |
| CVVC | ka + at + ta | 保留 tr1 的原速 /a → t/ 过渡，B=0.48 秒。以 s2 的原速 /t/ 接续，允许选另一次相同辅音的 CV。前一个 ka 给 at 让出尾部，两个样本对齐辅音交接点 |

给跨音节过渡写 `kind=cross_syllable_vc`，`reading` 按统一音素表组合，例如 at。起点需落在前核末段，`boundary_sec` 标在辅音开始或闭塞进入处，终点保留足够原声供接缝。过渡两端用实际音素核对，标签拼写相同也要检查连读变体。VCV 通过过渡和目标音节联合取窗，CVVC 通过过渡与另选 CV 组合，两者沿用 v1 已有字段。对 V→V 用 vv，拨音韵尾用 intra_syllable_vc。句首、断气或跨静音处用独立起音。

交付覆盖统计时分别计数可用 CV、连续 VCV、VC 及可配的 CVVC 组合。分别列出缺失的前元音、辅音变体、稳定段和过渡，单音库缺少连读材料时只报告实际覆盖。检查同一过渡换入不同后元音时有没有原元音泄漏。听审记录应包含试过的拼法与接缝问题。
