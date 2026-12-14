# Voicebank v1 制备、校准与断句

这套工具把一次性制备、逐句听审校准和工程中的检索试听分开。产物对齐仓库的 v1 契约：

- 需求与发布约束：[docs/plans/2026-12-14-voicebank-mcp-requirements.md](../../docs/plans/2026-12-14-voicebank-mcp-requirements.md)
- 两个 JSON Schema：[docs/schemas/voicebank-marks.schema.json](../../docs/schemas/voicebank-marks.schema.json) 的 `voicebank_manifest` / `phrase_marks`
- Rust 校验与合并语义：[backend/hifishifter-mcp/src/voicebank.rs](../../backend/hifishifter-mcp/src/voicebank.rs)

`prepare.py` 只读输入素材，不改写原始录音；自动分析结果一律写成 `auto_draft` + `provenance: auto`，不会标成 `confirmed`。额外诊断信息放在 `review/`，不写进 v1 JSON（v1 对象拒绝未知字段）。

## 环境与测试

Python 3.10+，唯一第三方依赖是 `numpy`（见 `requirements.txt`）。在仓库根目录：

```powershell
New-Item -ItemType Directory -Force .\temp\voicebank-tmp | Out-Null
$env:TEMP = (Resolve-Path .\temp\voicebank-tmp).Path
$env:TMP = $env:TEMP
python -m venv .\temp\voicebank-venv
$python = '.\temp\voicebank-venv\Scripts\python.exe'
$env:PYTHONPYCACHEPREFIX = Join-Path (Resolve-Path .\temp) 'pycache'
& $python -m pip install --no-cache-dir -r .\tools\voicebank\requirements.txt
& $python -m unittest discover -s .\tools\voicebank -v
```

## 输出结构（v1 发布库）

```text
bank/
  voicebank.json                 # VoicebankManifest v1
  phrases/line01.wav             # 每句一个发布 WAV，保留原采样率与声道
  phrases/line01.marks.json      # PhraseMarks v1（与 WAV 同名）
  review/sources.json            # 来源表：原录音哈希/采样率/声道/半开采样范围
  review/audit.jsonl             # 复核与迁移记录（每行一个 JSON 对象）
  review/preparation-report.json # 本次运行结果、警告、冲突与迁移差异
  review/source/<...>/           # 保留的原录音副本
  review/archive/                # 旧版 sidecar 归档（发生稳定 ID 迁移时）
```

`voicebank.json` 写入 `schema_version=1`、稳定的 `library_id`、显示名 `name`、`default_language`、`phrases[]`，可选 `singer`、`aligner_revision`。每个索引条目含 `phrase_id`、`wav_rel_path`、`marks_rel_path`、`content_sha256`、`duration_sec`、`review_state`，可选 `lyric_summary`、`tags`。索引与 marks 中的 `phrase_id`、`wav_rel_path`、`content_sha256`、`duration_sec`、句级 `review_state` 保持一致；路径一律使用从库根算起的正斜杠相对路径。`content_sha256` 取发布 WAV 的**完整文件字节**的 64 位小写十六进制 SHA-256。

每个 `*.marks.json` 是 `PhraseMarks v1`：

- 顶层：`schema_version=1`、`phrase_id`、`wav_rel_path`、`content_sha256`、`sample_rate`、`duration_sec`（帧数 / 采样率）、`language`、可选 `lyric`、`review_state`、`phones[]`、`syllables[]`、`transitions[]`、`tags[]`。
- `phones[]`：`id`（`p1…`）、`label`、`role`（`onset/nucleus/coda/silence/breath`）、`start_sec`、`end_sec`、`provenance`，可选 `confidence`。时间升序且互不重叠；没有可靠置信度时省略该字段。
- `syllables[]`：`id`（`s1…`）、`reading`、`start_sec`、`end_sec`、`phone_ids`（按音素顺序引用同句音素）、`vowel_onset_sec`（元音落点，落在韵核内）、`stable_vowel_regions_sec`（零到多个互不重叠的核内区间；无法确定时写 `[]`）、`f0_median_midi`、`review_state`、`provenance`。没有韵核的事件（如促音）省略 `vowel_onset_sec` / `f0_median_midi`。
- `transitions[]`：`id`（`tr1…`）、`reading`（如 `"at"`）、`kind`（`cross_syllable_vc` / `intra_syllable_vc` / `vv`）、`from_syllable_id`、可选 `to_syllable_id`、`start_sec`、`boundary_sec`、`end_sec`、`review_state`、`provenance`。跨音节类型引用相邻音节；`boundary_sec` 落在窗口内。
- `tags[]`：`tag`、`scope`（`{"kind":"phrase"}` / `{"kind":"syllable","syllable_id":...}` / `{"kind":"span","start_sec":...,"end_sec":...}`）、`provenance`。自动草稿默认不加标签，由人工校准添加。

所有时间都是对应发布 WAV 的局部秒（左闭右开区间），有限且满足 `0 <= start < end <= duration_sec`。原录音偏移只记录在 `review/sources.json`，工程秒/拍位/目标音高留在编排侧。

### review/ 资料约定

- `sources.json`：顶层 `schema_version`、`library_id`、`recordings[]`、`phrases[]`。每条 phrase 记录含 `phrase_id`、`wav_rel_path`、`content_sha256`、`source_rel_path`（原录音副本）、`source_id`、`original_sha256`（原录音哈希）、`original_sample_rate`、`channels`、`start_sample`、`end_sample`、`half_open: true`（`[start_sample, end_sample)` 半开采样范围）、`original_frames`、`cut_method`（`full_file` / `split_plan` / `preserved_*`）与 `review_state`。原录音副本位于 `review/source/`，字节与输入原文件一致；来源哈希或元数据不一致会在报告里报错并保留旧版。
- `audit.jsonl`：每行写明 `object_id` / `phrase_id`、`wav_window_sec`、`source_version`、`review_method`、`listened_ranges_sec`、`heard_issues`、`changes`、`outcome`、`remaining_doubts`。本工具**不声称**做过人工听审：自动草稿的 `listened_ranges_sec` 与 `heard_issues` 为空，`review_method` 标明是声学引导还是外部对齐；听审、修改前后值与确认由后续人工/Agent 复核流程追加记录。
- `preparation-report.json`：每次运行的逐句状态（`draft` / `merged` / `preserved` / `preserved_locked` / `preserved_audio_hash_changed` / `preserved_id_migration` / `preserved_legacy_sidecar` 等）、警告、错误与 `migration_diff`。
- `split-plan.json`：`split` 导出时确认过的断句计划副本。

## 从连续音或单音生成草稿

```powershell
& $python .\tools\voicebank\prepare.py prepare `
  '素材文件夹的路径' `
  .\temp\voicebank\prepared `
  --name '连续音音源库'
```

- 输入可以是单个 WAV 或目录（递归发现 `*.wav`，跳过 `review/` 下的原录音副本）。输出目录必须位于输入目录之外，已存在的发布 WAV 不会被覆盖。
- 分析时按声道平均成单声道；发布的每句 WAV 仍保留原始采样率、位宽和声道。源录音的声道数/采样率/帧数记入 `review/sources.json`；发现左右抵消等录音问题时，请先在外部保留清楚的一侧或做预处理后再输入。
- 不传 `--transcripts` 时，文件名去掉头尾 `x` 得到罗马字读音（`xanatanaradoyadex.wav` → `anatanaradoyade`；单音 `ka.wav` → 单音节草稿 `ka`）。
- `--transcripts` 是 JSON 映射（键为相对输入的 WAV 路径或文件名，值可为字符串或 `{"reading":"kata","lyric":"かた"}`）。`--lyrics` 可单独提供显示歌词映射；句级 `lyric` 有可靠文本时才写入。
- 内置 G2P 支持罗马字与常见连写（`shi/chi/tsu`、拗音、拨音和促音）；拨音 `n` 会作为韵尾并入前一音节（`kan` 一个音节，含 `intra_syllable_vc` 过渡），促音保留为无元音锚点的独立事件。非罗马字文本请通过 `--transcripts` 提供实唱读音（罗马字/音素），并用 `--lyrics` 保存原歌词。
- 内置边界定位只基于声能、过零率与频谱变化，产出的是**自动草稿**。报告里会带出 `AUTO_DRAFT_WARNING`；请逐句听审并在校准流程里修改边界、元音落点、稳定区与状态。
- 其他参数：`--library-id`（默认由 name 生成，重跑沿用旧 `voicebank.json` 的值）、`--language`（默认 `ja`）、`--singer`、`--aligner-revision`。

### 外部对齐流程（MakeDiffSinger / TIFA / TextGrid）

若已有外部强制对齐器输出，传 `--alignment-dir`。目录内按以下任一位置放逐句 `.phones.json`：与输入相对路径同名的 `<rel>.phones.json`（如 `phrases/line01.phones.json`）、`<stem>.phones.json` 或 `<phrase_id>.phones.json`。文件是**逐音素**数组，顺序和标签必须与内置 G2P 拆出的音素序列一致：

```json
[
  {"label": "k", "start": 0.10, "end": 0.18},
  {"label": "a", "start": 0.18, "end": 0.58, "confidence": 0.9},
  {"label": "t", "start": 0.58, "end": 0.68},
  {"label": "a", "start": 0.68, "end": 1.28}
]
```

每项支持可选 `role`（`onset/nucleus/coda/silence/breath`）和 `confidence`（0–1，未知则省略）；时间单位为该句 WAV 内的秒。外部对齐同样保存为 `provenance: auto`、`review_state: auto_draft`，并在 `audit.jsonl` 标明 `external_forced_alignment`。

推荐流程（技能 `hfs-voicebank` 的 `references/prepare.md`）：

1. 用 MakeDiffSinger 的 `prepare_mono.py` / `plan_slices.py` / `replay_slices.py` 做声道检查与切句；本工具的 `split` 可作为轻量替代，或保留其切片计划。
2. 用 `transcribe_clips.py`、`match_lyrics.py` 等得到逐句假设，人工核对后用 `--transcripts` / `--lyrics` 录入。
3. 用对应语言的字典、G2P、TIFA 与 `align.py` 生成音素对齐，转换成上述 `.phones.json`；TextGrid 原样保存在 `review/line01.TextGrid`，其余分析工作表也放 `review/`。
4. 运行 `prepare.py prepare ... --alignment-dir ... --aligner-revision <版本>` 发布草稿，再按标记逐句听审。

## 重跑、人工修订与迁移

以内容哈希和稳定 ID（`phrase_id` / `p1…` / `s1…` / `tr1…`）合并：

- 现有 sidecar 中的 `provenance: manual` 音素/音节/过渡、`review_state` 为 `confirmed` 或 `disabled` 的对象、人工标签与已有 `lyric` 会保留；句级 `needs_review` 也会保留。句级 `confirmed` / `disabled` 会整句冻结，不再被自动分析改写。
- 合并结果与现有内容语义相同则**不重写 sidecar**（文件字节不变），只把索引与来源表同步到现有状态。
- 句级：`voicebank.json` 会按最终 marks 同步 `review_state`、`lyric_summary`、`tags`；`name` / `language` / `library_id` 未显式传入时沿用已有库设置。
- 输入音频哈希与已发布 WAV 不一致、已有 sidecar 无效（例如旧 `version/duration/phones[].start` 格式）、或新结果会让旧人工对象 ID 消失/引用断开时：**保留旧版文件不覆盖**，在 `preparation-report.json` 的 `migration_diff` / `errors` 中返回差异并以非零退出。
- 若只是自动对象 ID 变化但人工对象仍可迁移，会在 `review/archive/` 归档旧 sidecar，再写入合并后的新版本并在报告列出差异。
- 旧索引中已存在但本次输入未包含的句子，只要文件仍通过哈希/时长校验就保留。

## 长录音断句（split）

第一步只检测自然停顿候选并写 `phrases.json`，不切写音频；导出确认时才复制原录音到 `review/source/`：

```powershell
& $python .\tools\voicebank\prepare.py split .\input.wav .\temp\voicebank\session
```

打开 `session/phrases.json`，逐句检查 `start` / `end` 秒（并填写罗马字 `text`，可选 `lyric`）。候选同时带有 `phrase_id`、`start_sample`、`end_sample` 供核对；导出以 `start`/`end` 秒为准换算半开采样范围并重算样本字段。确认后导出：

```powershell
& $python .\tools\voicebank\prepare.py split .\input.wav .\temp\voicebank\session --plan .\temp\voicebank\session\phrases.json
& $python .\tools\voicebank\prepare.py prepare .\temp\voicebank\session .\temp\voicebank\prepared --name session
```

`split --plan` 会先校验全部条目再写入，拒绝覆盖已有 `phrases/<phrase_id>.wav` 或同名 marks，导出：

- `phrases/line01.wav`、`phrases/line02.wav` … 按计划顺序编号，字节精确取自原录音的对应采样范围。
- `transcripts.json`（相对 WAV 路径 → `text` 读音）与 `lyrics.json`（可为 `{}`）。
- `review/sources.json`：每句的 `start_sample` / `end_sample` 半开范围、原录音哈希/采样率/声道与 `review_state: auto_draft`；`review/audit.jsonl` 记录 `split_export`。
- `review/split-plan.json` 保存已确认计划。

随后对 session 目录运行 `prepare` 会自动读取 `transcripts.json` / `lyrics.json` 与 `review/sources.json`，沿用 `lineXX` 句 ID 和原录音采样范围，把原录音副本一起带入发布库的 `review/source/`。`prepare` 会跳过 `review/` 下的 WAV，因此不会把原录音误认成句子。

## 单音与标记选样（plan_syllable.py）

旧式单音 WAV（如 `ka.wav`）按一个单音节原句处理，输出同样的 `PhraseMarks v1`。`tools/voicebank/plan_syllable.py` 是技能 `hfs-voicebank/scripts/plan_syllable.py` 的同步副本（技能目录里的版本为上游规范），可把 v1 库里的一个已标音节转成待核对的 `hfs_edit` 操作 JSON（不写文件、不联网）：

```sh
python tools/voicebank/plan_syllable.py bank/voicebank.json \
  --phrase line01 --syllable s1 --track lead --prefix line01_ka \
  --anchor 2.0 --end 2.62 --fade 0.012 --allow-draft
```

默认只接受 `confirmed` 标记；需要试用已听审草稿时显式加 `--allow-draft`。脚本只输出 `operations` 数组，由 Agent 核对源窗、接缝、别名后再提交；完整 CV 原速裁尾、跨样拼接和多音节连读仍需人工规划。制库与选样的详细听审步骤见技能 `hfs-voicebank`（`SKILL.md`、`references/prepare.md`、`references/marks.md`、`references/arrange.md`）。

## 桌面应用 / MCP

音源校准与检索/试听以应用当前实例的 `tools/list` 和界面为准；本工具输出严格遵循 v1 schema 与 Rust 校验，不携带旧式 `library.json`、`version`、`duration`、`phones[].start`、`syllables[].vowelsAnchor` 字段。运行时生成的 `review/` 文件不属于可检索发布库的必需三项（`voicebank.json` + `phrases/*.wav` + `phrases/*.marks.json`），仅用于溯源与重审。
