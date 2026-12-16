# App MCP 使用说明

HiFiShifter 的独立 App 可作为本机 MCP 服务，供 Agent 读取和编辑**当前可视工程**。轨道、素材、音高和其他参数都写入 App 当前状态，人可以继续试听、修改、撤销和保存。

本页描述当前 App MCP 的工具、参数规则和失败处理。实际操作工程可从 [hfs-use](../skills/hfs-use/SKILL.md) 选择流程。

## 1. 启用与连接

1. 启动独立 App，打开需要编辑的工程。
2. 打开 **选项 → Agent MCP**，点击“启用”。
3. 点击“复制连接配置”，添加到支持 **Streamable HTTP** 的 MCP 客户端。
4. 让 Agent 先调用 `hfs_get_context`，再调用 `hfs_get_edit_capabilities`。

连接配置示意如下，实际地址以 App 显示为准。本机使用免鉴权，不需要账号、密码或 token：

```json
{
  "mcpServers": {
    "HiFiShifter": {
      "url": "http://127.0.0.1:39393/mcp"
    }
  }
}
```

如果客户端使用不同配置格式，只填写 HTTP URL 即可。客户端 SDK 负责 MCP 初始化/版本协商，这个 URL 不是普通 REST 接口。

- 默认关闭；可通过菜单手动启用，也可在启动独立 App 时传入 `--enable-mcp`（默认绑定 `127.0.0.1:39393/mcp`）或 `--mcp-port=<端口|auto>`（多开窗口时自动分配空闲回环端口）。
- 每次启用 MCP 时，App 会在本机数据目录 `mcp/instances/<instance_id>.json` 原子写入实例租约（含 PID、端口、`endpoint`、当前工程名与路径），停止或退出时自动清理。
- 只监听 `127.0.0.1`，不做鉴权；保留 Host/Origin 本机请求校验（拒绝任何携带浏览器 `Origin` 的跨站请求）。
- **内置 `stdio` 桥接模式**：针对仅支持 `stdio` 的客户端，可直接配置命令 `HiFiShifter --mcp-stdio`（可选 `--mcp-project=<工程名或路径>` 或 `--mcp-url=<url>`），进程不会拉起第二个 GUI，而是自动寻址本机活跃实例并转发 JSON-RPC。
- 使用官方 Rust SDK `rmcp`。协议回归覆盖 `2025-11-25` 初始化式调用和 `2026-07-28` 每请求元数据调用。
- MCP 入口当前在独立 App 中启用；VST3/ARA/CLAP 不直接启用独立工程写入通道。

## 2. 工具一览

当前共 **20** 个工具。工具的完整机器 JSON Schema 快照位于 [`docs/schemas/mcp-tools.schema.json`](schemas/mcp-tools.schema.json)（由 `schema_snapshot` 测试强制防漂移）；按工具整理的请求字段、嵌套类型与响应说明见 [`docs/mcp-api-reference.md`](mcp-api-reference.md)。以下参数例子是 **`tools/call.arguments`**，不包含客户端 SDK 包装的 JSON-RPC 字段。

| 工具 | 用途 |
| --- | --- |
| `hfs_get_context` | 当前工程全局 `revision`、按根轨分片的 `scope_revisions`、有效设置、模型状态、GUI 同步状态、会话 `workspace` 状态与 `preview_transport: "local_wav_files_only"`、发现目录 |
| `hfs_set_workspace` | 设置/清除/读取当前 MCP 会话的本机输出工作区（试听 WAV 与波形文件）；仅内存绑定，不改工程、撤销栈或播放状态 |
| `hfs_get_edit_capabilities` | 轨道属性、有效调音算法、根轨参数及其单位/范围/门禁（含主音高、子轨虚拟参数与 `track_scope_revision`），以及 `playback_rate_range`、`preview_contracts`、`normalize_contract`、`midi_contract`、`plan_contracts`、`query_contracts`、`wait_contracts` 契约 |
| `hfs_query` | 用 `beat_position` 核对拍位和时值，分页读取 `timeline`/`tracks`/`clips`、`curve`/`static`/`param_blocks`、`settings`、`playback`、`render`、`history`、`notebook`、`ledger`，以及 MIDI Take 的 `midi_take` / `midi_notes` / `midi_expression`；`clips` 默认返回本地波形文件引用而不内联波形或 MIDI 音符数组 |
| `hfs_edit` | 原子批量修改轨道、素材、多候选 Take（`import_candidate_takes`）、曲线（含 `hermite_transition`/`vibrato`/`smooth`）、保留音阶的 Tempo Map、参数块与 MIDI Take（新建/改音符/CC/量化/移调/连奏/音高来源）；支持全局 `expected_revision` 或根轨级 `expected_scope`、放置时 `normalize` 与倍率回执 |
| `hfs_wait_ready` | 服务端就绪等待栅栏：按需触发并等待 `pitch_analysis`、`clip_render`、`gui_view` 就绪或超时返回，替代客户端盲目轮询 |
| `hfs_render_preview` | 离线混音并把单个本地 float32 WAV 写到会话/请求工作区或 `output_wav_path`，返回声学指标、绝对路径、字节数、SHA-256 与 `manifest_path`；不返回内联音频或 base64 |
| `hfs_notebook` | 读取工程记事本，或无损插入/更新/移除带 `<!-- hfs-agent:start:<id> -->` 围栏的 Agent 审校章节（绝不覆盖人工笔记） |
| `hfs_history` | 使用同一个 App 撤销栈执行 undo/redo，并检查预期 revision |
| `hfs_transport` | 播放、停止、定位当前 App 工程 |
| `hfs_settings` | 回读默认/有效拉伸配置，或显式设置工程拉伸 override |
| `hfs_editor_view` | 查询或操作实际 GUI 的轨道/素材选择、活动参数、参考轨道、工具模式与时间窗聚焦（`focus_start_sec`/`focus_end_sec`/`seek_playhead`），等待 GUI 回执 |
| `hfs_save_project` | 无对话框保存可重新打开的 `.hshp` 工程副本；拒绝覆盖已有目标 |
| `hfs_voicebank_open` | 打开并完整校验 v1 音源库（`voicebank.json` + 逐句 WAV / `*.marks.json`），返回 `library_id`、`library_revision`、覆盖/待审统计和全部结构化问题 |
| `hfs_voicebank_query` | 按乐句、读音、元音、类别、前后音、音区、时长、标签与审核状态查询候选，返回锚点/稳定区/F0/上下文试听窗/排序原因 |
| `hfs_plan_arrangement` | 用绝对 WAV 路径与源窗规划切片、共享增益、淡化、音高及表情，支持追加、对听和换样 |
| `hfs_plan_syllables` | 读取目标音节候选，生成绑定库版本与工程版本/作用域的只读拼字计划，支持原生 CV/VCV/CVVC（`mode`/`previous_vowel`/`transition_candidate_id`）、源/工程窗、重叠、淡化/接缝/音高轮廓/按音归一化细调、冲突与替代项；支持 `replace` 按已应用绑定原子换样 |
| `hfs_compare_preview` | 在同一冻结工程快照与时间原点上离线对比参考/现有/候选组，分组写本地 WAV（新 job 目录 + `manifest.json`，可选 `reel.wav`），返回绝对路径、实际参与轨、响度匹配增益、峰值、削波与接缝检查 |
| `hfs_export_audio` | 按显式轨道集合与目标范围导出固定快照长 WAV、可选分轨与媒体收集，报告缺失媒体、峰值、末字与快照版本 |
| `hfs_voicebank_review` | 读取待审队列/单句标记，或原子发布审核补丁与来源/听审记录；Agent 不可写 `confirmed`，需携带听审 audit |

### 配置权威

调音与拉伸使用 App 已有配置。自动编排新轨道默认使用 HiFi-GAN；已有轨道的有效算法由根轨设置决定。MCP 不在曲线请求中另设一份声码器，也不自动覆盖人工选择。

当前代码的调音算法/Compose 属于轨道，合成通常按根轨生效；拉伸 override 属于工程并继承 App 默认。`hfs_settings` 会明确返回 `scope=project/app`，不能把它当作某个 clip 的独立拉伸算法。

## 3. 推荐流程

1. `hfs_get_context` 获取 `revision` 与 `workspace` 状态；需要稳定的本机输出位置时调用 `hfs_set_workspace` 指定绝对目录（可选）。
2. `hfs_get_edit_capabilities` 找到目标轨道和参数、合法值范围、依赖，以及 `playback_rate_range`、`normalize_contract`、`plan_contracts`、`query_contracts` 等契约。
3. 用 `hfs_query` 查询需要修改的对象/区间，不反复读取整份工程；`kind=clips` 的波形默认以本地文件引用返回，需要数组时显式传 `include_waveform: true`。
4. 发送一个带 revision、幂等键和操作列表的 `hfs_edit`；导入素材时用可选 `normalize` 按实际放置源窗自动定电平，响应中的 `write_receipts` / `normalization_receipts` 给出倍率回读与归一化回执。
5. 确认写入成功后，查询 `kind=render` 和 GUI/模型状态；编辑提交不等于声音已渲染。
6. 试听用 `hfs_render_preview` / `hfs_compare_preview`：只写本地 WAV 文件并返回绝对路径，不返回内联音频；用 `workspace`、`output_wav_path` 或会话工作区决定落盘位置，可传 `expected_revision` 拒绝过期快照。
7. 人在同一 App 时间线和参数面板中检查、试听和修改。可用 `hfs_editor_view` 选中目标。

### 原子写入、根轨级并发（`expected_scope`）与幂等重试

`hfs_edit` 支持两种乐观并发控制模式（二选一）：

1. **全局 CAS（`expected_revision`）**：校验整份工程的 `revision`（修改全局 Tempo Map、工程长度或跨多条根轨联动编辑时使用）。
2. **根轨级作用域 CAS（`expected_scope`）**：支持真人与 Agent 在不同轨道组上同时编辑而不互相打断：
   - `{"mode": "isolated_new_tracks", "tempo_revision": "..."}`：仅新建独立候选/实验根轨及其内部素材和曲线；即使真人同时在主唱轨调音，只要拍速未变即可零冲突合并。
   - `{"mode": "root_track", "root_track_id": "...", "track_revision": "...", "tempo_revision": "..."}`：仅修改单个目标根轨子树（子轨、Clip、Take、曲线、参数块），提交时仅将该根轨子树原子拼回实时时间线，完整保留真人同期在其他根轨上的改动。

同一请求的网络重试使用**相同的 `idempotency_key` 和完全相同的请求内容**。请求若已完成，会返回原结果并设置 `replayed=true`。相同 key 搭配不同内容会报 `IDEMPOTENCY_CONFLICT`。缓存保留本进程最近 128 个成功编辑（可通过 `hfs_query(kind="ledger")` 审计），不承诺跨重启去重。

收到 `REVISION_CONFLICT` 时重新读取相关状态，重新计算操作并使用新 key；不要无条件覆盖人工编辑。GUI 正在持有撤销分组时可能返回 `EDITOR_BUSY`。

## 4. 轨道、素材与批处理

下面的例子创建一条轨道并开启合成，算法沿用 App 默认：

```json
{
  "expected_revision": "<hfs_get_context 返回的 revision>",
  "idempotency_key": "create-lead-001",
  "operations": [
    { "kind": "create_track", "client_id": "lead", "name": "Lead" },
    { "kind": "patch_track", "track_id": "lead", "patch": { "compose_enabled": true } }
  ]
}
```

`client_id` 是同一批中后续操作可引用的别名。结果的 `created_ids` 返回别名→真实 ID，`created_track_ids` / `created_clip_ids` 也包含复制、切分等操作新建的对象。

轨道操作：

- `create_track`、`patch_track`、`move_track`、`duplicate_track`、`remove_track`。
- patch 支持名称、颜色、静音、独奏、线性音量、Compose 和调音算法；移轨支持顺序和父轨。
- 轨道层级不能形成环。删除轨道沿用 App 的子树/素材删除语义，只移除工程对象，不删除源文件。

素材操作：

- `import_clip`：现有绝对音频路径、轨道、工程起点、源起点、长度和播放倍率。
- `patch_clip`：裁剪、时长、倍率、增益/Item 增益、静音、倒放、循环、颜色和淡化。
- `move_clip`、`split_clip`、`remove_clip`、`duplicate_clips`、`group_clips`。
- Take 支持 `set_active_take`、`rename_take`、`duplicate_take`、`remove_take`、`pack_takes`、`explode_takes`。可先导入多个版本，再打包为 Take；换样后的几何/调音需按版本边界重新安排。

例如，在已有轨道导入一段单音：

```json
{
  "expected_revision": "<最新 revision>",
  "idempotency_key": "place-note-001",
  "operations": [
    {
      "kind": "import_clip",
      "client_id": "note",
      "track_id": "<真实轨道 ID>",
      "path": "E:/audio/ka.wav",
      "start_sec": 2.0,
      "source_start_sec": 0.02,
      "length_sec": 0.4,
      "playback_rate": 1.0
    }
  ]
}
```

所有位置是**工程绝对秒**，源起点是**原文件秒**，长度是**工程时长**；有效消费速率由 App 的 clip/Take 模型决定。导入时源窗口不能超出文件。单音库文件名/音素/元音边界的推断由外部处理，不由这个导入接口猜测。

### 播放倍率契约与放置时归一化

`import_clip`、`import_candidate_takes.candidates[]`、`patch_clip`、`hfs_plan_arrangement` 以及 `hfs_plan_syllables` 共用原生 `playback_rate` 范围 `[0.1, 10.0]`（见 `hfs_get_edit_capabilities.playback_rate_range`）。越界值（如 `0.075757`）返回 `INVALID_ARGUMENT`，`details` 含 `field/requested/actual:null/min/max/effective_source/range_source/reason: "playback_rate_out_of_range"`，**不会**静默钳制到 `0.1`。合法且显式写了倍率的 `hfs_edit` 在 `write_receipts[]` 中返回 `{field:"clip.playback_rate", clip_id, track_id, requested, actual, matches_request, effective_source, source_window_sec, reason}`，`actual` 是提交前从候选时间线回读的值。

放置时可在 `import_clip`、`import_candidate_takes.candidates[]`、`hfs_plan_arrangement.units[]` 和 `hfs_plan_syllables.units[]` 传可选 `normalize`：

```json
{ "normalize": { "mode": "peak", "target_dbfs": -1.0, "max_gain": 12.0 } }
```

- `mode`：`peak`（默认，目标默认 -1 dBFS）或 `rms`（目标默认 -18 dBFS）；`max_gain` 默认且最大 16；`allow_attenuation` 默认 true。
- 导入/候选只测量**实际放置的源窗**。计划单元测量**该 unit 所有 part 源窗的并集**一次：同一源文件的重叠/相邻窗先合并，避免 RMS 重复计数；例如整个 k/a 音节（`head`/`vowel`/`tail`）共享一个增益，而不是逐 part 归一化或整句归一化。同一增益应用到该 unit 的所有 part（含 `vc`/`transition`），再乘以显式 `gain`。
- 静音不放大：`gain=1`、`reason: "silence_no_gain"`；超过上限为 `max_gain_clamped`；禁止衰减且需要衰减时为 `attenuation_disabled`；正常为 `normalized`。
- 只把增益存进 clip/take/plan part 的 gain，不改源文件与音源库，不生成持久化的归一化媒体副本，也不会重复叠加。`hfs_edit` 在 `normalization_receipts[]` 返回回执；计划在 `units[].normalization` 返回（`scope:"unit_parts_union"`、`source_windows[] [{path,start_sec,end_sec}]`、`source_window_sec`（单个合并区间或 `null`）、`normalize` 回显、`gain`、`reason`、`unit_gain`、`applied_normalization_gain`）。规格无效返回 `INVALID_ARGUMENT`，计划中则是带 `field_path` 的 `NORMALIZATION_FAILED` 冲突。

### 查询 `kind=clips` 的本地波形

`hfs_query(kind="clips")` 默认**不内联** `waveform_preview` 数组：有缓存波形的 clip 返回 `waveform_preview: null`，并给出 `waveform_preview_file`（本地 SVG 绝对路径）、`waveform_preview_url`、`waveform_preview_json_file`、`waveform_preview_json_url` 与 `waveform_preview_summary {points, max_abs, mean_abs, rms}`；顶层 `meta` 为 `{waveform_preview_storage: "local_file"|"inline", include_waveform, waveform_dir, notes}`。文件落在会话工作区的 `waveforms/`（未配置时为临时回退目录），按 clip 内容哈希命名。仅当显式传 `include_waveform: true` 才返回旧的内联浮点数组（`meta.waveform_preview_storage="inline"`）。`fields` 投影始终保留 `id`，拒绝未知字段；可用字段包括上述 `waveform_preview_*` 名称。此前 349 条记录各带 `waveform_preview`、单次响应约 27.4M 字符的问题因此得到解决。

### 元音伸缩与交叉淡化

Agent 可以在一批操作中导入同源的两段 clip，分别设置源窗/倍率，并设置左段淡出、右段淡入。拉伸算法仍由 App 设置决定。

中间必须有真实重叠，两侧 fade 使用同一个**工程秒重叠宽度**，同时检查 auto fade 是否覆盖 manual fade。不是各写一个源域 handle 时长，也不是让两个零间隙片段分别淡出/淡入。

若目标元音的拍线为 `A`，交叉淡化宽度为 `F`，左段源时长为 `Lsrc`，右段源时长为 `Rsrc`，目标音符时长为 `D`，当前实现推荐：

```text
左段起点 = A + F - Lsrc
左段 fade-out = F
右段起点 = A
右段工程时长 = D
右段 playback_rate = Rsrc / D
右段 fade-in = F
```

相邻音符属于同一连续乐句时，可以先缩短前一个元音，使后一个辅音有清晰的进入空间；保留的重叠只用于交叉淡化。若中间存在休止或乐句边界，不要用滑音或淡化跨过休止。

当前 MCP 提供这些可组合编辑原语，不替外部 CLI 自动检测稳定元音、选择同音版本或解析 UST。

### MIDI Take

MIDI clip 是本地 Take 的内容（`midi_take`），不是音频源：可以用 MCP 创建、读取和编辑，但它不参与 `hfs_render_preview` / `hfs_export_audio` 的音频合成（试听合成只在 App GUI 的监听路径里）。

先读 `hfs_query(kind="midi_take", clip_id="...")`（可带 `take_id`；省略 = active take）：返回 `content_hash`、`note_count`、`expression_count`、`length_sec`、`pitch_source`、`pitch_target`、`expression_round_trip` 等元数据。`midi_notes` / `midi_expression` 各自按 `offset` / `limit`（默认 100，最大 500）分页；每条 `notes[].index` / `events[].index` 都是按内核规范化排序后的**整份快照全局下标**（不是页内下标）。`kind=clips` 现在会剥掉 `midi_note_data` / `midi_take_note_data`，请用这两个分页查询读音符/CC。

创建一个 MIDI Clip（与同一批里其他操作一样只占一个 undo 步）：

```json
{
  "expected_revision": "<revision>",
  "idempotency_key": "create-midi-1",
  "operations": [{
    "kind": "create_midi_clip",
    "client_id": "lead-midi",
    "track_id": "<track_id>",
    "start_sec": 0.0,
    "length_sec": 4.0,
    "name": "Lead",
    "notes": [
      {"start_sec": 0.0, "end_sec": 0.5, "note": 60.0, "velocity": 100, "channel": 0}
    ],
    "expression": [
      {"time_sec": 0.25, "kind": {"type": "control_change", "channel": 0, "controller": 64, "value": 127}}
    ],
    "pitch_source": {"channels": 65535, "flatten": "highest", "fill_gaps": false}
  }]
}
```

`pitch_source` 出现即启用并采用给定规则；省略则是普通 MIDI 内容（试听默认开）。`client_id` 映射到 `created_ids`；响应的 `midi_receipts[]` 给出每个 MIDI 操作后的 `clip_id`/`take_id`/`content_hash`/`note_count`/`expression_count`/`length_sec`/`pitch_source`。

编辑一个 Take（`expected_content_hash` 必须来自上面的查询）：

```json
{
  "kind": "edit_midi_take",
  "clip_id": "<clip_id>",
  "take_id": "<optional_take_id>",
  "expected_content_hash": "<content_hash>",
  "ops": [
    {"kind": "insert_notes", "notes": [{"start_sec": 1.0, "end_sec": 1.5, "note": 62.0, "velocity": 100, "channel": 0}]},
    {"kind": "update_notes", "updates": [{"index": 0, "note": {"start_sec": 0.0, "end_sec": 0.4, "note": 61.0, "velocity": 110, "channel": 0}}]},
    {"kind": "set_length", "length_sec": 4.0},
    {"kind": "set_name", "name": "Lead"}
  ]
}
```

- `ops.kind` 支持 `insert_notes` / `remove_notes` / `update_notes` / `replace_notes` / `set_expression` / `set_length` / `set_name`；`update_notes` 是**整条音符替换**，`replace_notes` 与其它音符增删改互斥。`set_expression` 是整表替换（先读 `midi_expression`）。
- **时间域**：音符、表情、`length_sec` 全是 Take **源域秒**，不是工程秒；`clip.start_sec` 是放置位置，`clip.length_sec` 是片段矩形。改片段宽度用 `patch_clip`；改内容长度不会移动片段。
- 下标相对 `expected_content_hash` 对应同一份规范化快照；过期哈希返回 `MIDI_CONTENT_CONFLICT`（`details.current_content_hash`）且整批不写。缺 Clip/Take、非 MIDI Take 分别是 `CLIP_NOT_FOUND` / `TAKE_NOT_FOUND` / `NOT_A_MIDI_TAKE`。

下例只调整音高来源的开关与规则，保留音符的静音状态。关闭来源时可单独传 `enabled: false` 保留规则。

```json
{
  "kind": "set_midi_pitch_source",
  "clip_id": "<clip_id>",
  "expected_content_hash": "<content_hash>",
  "enabled": true,
  "options": {"channels": 1, "flatten": "lowest", "fill_gaps": true}
}
```

`channels` 的 bit i 对应 channel i（`0xFFFF` = 全部）；可选的 `keep_indices` 会重写整份音符的静音状态，列表内取消静音，列表外静音，状态改变时 `content_hash` 随之变化。下标越界整笔拒绝。只改 `enabled`/`options` 时内容哈希可不变，但项目 `revision` 与 `committed` 仍会推进（fingerprint 覆盖 MIDI 状态，不只看内容哈希）。

量化 / 移调 / 连奏是独立的原子操作，每次取最新的 `expected_content_hash` 和全局下标。`selection` 省略时处理全部音符。下面是三种可单独放入 `operations` 的示例，量化网格从 Take 源零点起算。

```jsonl
{"kind": "quantize_midi_take", "clip_id": "...", "expected_content_hash": "...", "grid_sec": 0.125, "target": "both", "strength": 0.8, "selection": [0, 1]}
{"kind": "transpose_midi_take", "clip_id": "...", "expected_content_hash": "...", "semitones": 2}
{"kind": "legato_midi_take", "clip_id": "...", "expected_content_hash": "...", "mode": {"type": "fixed_length", "length_sec": 0.2}}
```

预算：每个 `edit_midi_take.ops` 1..64 条；每个 `hfs_edit` 批次合计 MIDI 音符写入最多 4096 条、表情事件 4096 条且序列化字节最多 262144；查询页上限 500。越界整批 `INVALID_ARGUMENT`（`details.reason="midi_budget_exceeded"`）。当前 MCP **不**提供 `.mid` 文件导入/导出、宿主 MIDI item 读写和试听合成——这些仍在 App GUI/宿主插件中。

## 5. 参数曲线、调音与参数块

查询区间曲线：

```json
{
  "kind": "curve",
  "track_id": "<真实轨道 ID>",
  "param": "pitch",
  "start_frame": 400,
  "frame_count": 100
}
```

`track_id` 是规范字段；`kind=curve/static/param_blocks` 在省略 `track_id` 时也接受 `root_track_id` 作为根轨别名（仅根轨），两者都给时以 `track_id` 为准。两者都缺返回 `INVALID_ARGUMENT`，`details` 含 `missing_fields`、`target_root_track_id` 与 `example`。`hfs_wait_ready` 仍使用 `root_track_id`（音高分析）或 `track_ids`。

以返回的 `frame_period_ms` 为准；当前为 5 ms，因此 frame 400 对应工程 2 秒。响应始终包含 `orig`、`edit`、`edited` 三个数组：`orig` 是原线，`edit` 是解析后的编辑线，`edited` 是逐帧显式编辑掩码（Compose 关闭时也存在但为空数组 `[]`，不是布尔值）。另含 `analysis_pending`、`compose_enabled`、`empty_reason`（如 `compose_disabled`、`empty_curve_range`）、`target_track_id`、`track_id_alias_used`。观察 `analysis_pending` 和模型状态，缺少音高分析时先等待 App 分析。

参数包括主音高、`volume/pan/dyn`、当前算法的共振峰/气声/张力/怒音等曲线、静态枚举，以及子轨音分差、音阶度数差、共振峰差。通过能力工具读取完整 ID 和单位，尤其不要混淆 MIDI 半音、cents、scale steps、线性增益和绝对动态电平。

编辑操作：

| operation.kind | 语义 |
| --- | --- |
| `import_candidate_takes` | 一步导入 1–16 个排序候选窗口并自动打包为同一 Clip 的多条命名 Take（第 1 项为当前激活 Take，供人工按 `T`/`Shift+T` 原位盲听切换） |
| `write_curve` | 从 `start_frame` 连续写 values，区间之外保持原状 |
| `restore_curve` | 指定帧区间恢复基线，取消显式编辑 |
| `set_static` | 设置描述符中列出的静态枚举值 |
| `transform_curve` | 指定工程秒区间，应用 `contour` 多控制点曲线、`hermite_transition`、`ramp`、`shift`、`shift_to_note`、`flatten_to_note`、`vibrato` 或 `smooth`；`contour` 默认以平滑 S 曲线连接锚点，也可逐段指定直线 |
| `set_tempo` | 更新 Tempo Map；省略 `scale` 时自动继承同位置既有音阶（不会冲掉子轨度数差所需的音阶），也可显式传 `scale` 或 `clear_scale: true` |
| `set_param_blocks` | 以查询得到的 schema 替换根轨参数块布局；与曲线写入可放在同一事务 |

参数块使用当前 App 的 `ParamBlockEditSet` v2 契约。先查询：

```json
{
  "kind": "param_blocks",
  "track_id": "<根轨或子轨 ID>"
}
```

返回的 `layout` 是可写权威，核心结构为：

```json
{
  "schemaVersion": 2,
  "revision": 3,
  "blocks": []
}
```

`view` 是由当前时间线与 `layout` 派生出的只读显示结果，不能作为写回值。修改时提交完整 `layout`；`revision` 必须来自最近一次查询，MCP 会在事务中生成下一 revision。块中的 Take 成员使用源域时间，不能写成固定的工程绝对帧，具体字段以 `hfs_query(kind=param_blocks)` 的实时返回为准。

例如，把 2.0–2.4 秒的有声音高拉平到 C4：

```json
{
  "expected_revision": "<最新 revision>",
  "idempotency_key": "tune-note-001",
  "operations": [
    {
      "kind": "transform_curve",
      "track_id": "<真实轨道 ID>",
      "param": "pitch",
      "start_sec": 2.0,
      "end_sec": 2.4,
      "transform": { "mode": "flatten_to_note", "target_midi": 60.0 }
    }
  ]
}
```

`shift_to_note` 根据该区间原线的有声音高中位数移到目标音高，保留起伏；`shift` 在当前编辑线上加参数单位的 amount（pitch 的 1.0 为半音）。拉平/平移音高会保留无声帧；缺少可靠原线返回 `ANALYSIS_PENDING` 或 `PITCH_UNAVAILABLE`。

曲线属于根轨，不是独立 clip 效果。同根下多个 clip 的重叠会共享一份目标线；不同目标音高需要分配独立根轨，不能靠两个子轨获得两份独立主音高曲线。子轨差值参数则通过其专用 ID 操作。

Compose 和分离开关等门禁会在能力工具中给出 `disabled_reason`。例如，需要气声/张力时先显式启用 `breath_enabled`，并确认 HNSEP 依赖；MCP 不暗中改开关。参数块只是边界布局，创建块本身不等于改变声音，需要同时写对应曲线。

AI 画旋律、气声或张力曲线时，优先用 `contour` 描述关键控制点，不必生成每 5 ms 一个数值。`shape_to_next` 可选 `smooth_step` 或 `linear`，省略时使用平滑 S 曲线。例如，先下行、再滑向高音、最后回落：

```json
{
  "kind": "transform_curve",
  "track_id": "<根轨 ID>",
  "param": "pitch",
  "start_sec": 2.0,
  "end_sec": 2.6,
  "transform": {
    "mode": "contour",
    "points": [
      { "time_sec": 2.0, "value": 60.0 },
      { "time_sec": 2.18, "value": 59.4 },
      { "time_sec": 2.42, "value": 62.2, "shape_to_next": "linear" },
      { "time_sec": 2.6, "value": 60.0 }
    ]
  }
}
```

`start_sec` / `end_sec` 要与首尾控制点时间一致。对 pitch，曲线只写入有声帧，保留无声帧；气声音量和张力按各自参数单位与范围写入。若算法能力返回 `breath_enabled` 静态参数，先在同一批编辑中以 `set_static` 设为 `1`，再绘制 `breath_gain` 或 `hifigan_tension`。`write_curve` 仍适用于需要逐帧精确值的情况。

试听只产出本地 WAV 文件：`hfs_render_preview` 与 `hfs_compare_preview` **绝不**返回 `audio_base64` 或 MCP `audio/wav` 内容块，`include_audio` 仅因兼容旧客户端而被接受并忽略；传 `true` 会在 `warnings` 中追加 `include_audio_ignored_local_files_only`。输出位置三选一：请求级 `workspace: {directory, request_id?, reel?}`（每次在目录下新建服务端命名的 `job-<request_id|uuid>` 目录，写 `preview.wav` / 分组 `01.wav`… 与 `manifest.json`，`reel: true` 时 compare 还写按请求顺序以 250 ms 静音串接的 `reel.wav`）、显式 `output_wav_path`（绝对 `.wav`，与 `workspace` 互斥；compare 单组用该路径、多组为 `<stem>__<sanitized group_id>.wav`），或两者都不传时落到会话工作区 `previews/`（未配置时为系统临时目录 `HiFiShifter-MCP`）。响应给出实际绝对 `output_wav_path`/`groups[].path`、`bytes`/`bytes_written`、`sha256`、`frames`、`sample_format: "wav_float32"`、`local_file: true` 与 `manifest_path`；compare 组还有 `reel_start_frame`。已有文件默认拒绝覆盖，显式输出需 `overwrite: true`。`expected_revision` 不匹配返回 `REVISION_CONFLICT`。旧的内联 2.5 MB 上限已移除。

### 会话工作区（`hfs_set_workspace`）

- 每个 MCP 会话在内存中保存一个本机输出目录；`{"path": "E:/work/hfs-session"}` 会创建并规范化（canonicalize）绝对目录，`{"clear": true}` 只解除绑定、不删除已写文件，两者都省略为读取状态。返回 `ok`、`configured`、`path`（未配置为 `null`）、`effective_root`、`preview_dir`、`waveform_dir`、`undoable: false`、`local_file_only: true`。`hfs_get_context` 也带同一 `workspace` 状态。
- 未配置时 `effective_root` 为系统临时目录下的 `HiFiShifter-MCP`，其 `previews/` 与 `waveforms/` 为默认输出目录。会话工作区不影响工程、撤销历史或播放状态。

## 6. 视图、播放、渲染与保存

选中轨道并切到音高面板：

```json
{
  "selected_track_id": "<真实轨道 ID>",
  "active_param": "pitch",
  "tool_mode": "select"
}
```

这是 `hfs_editor_view` 的参数。省略所有字段即读取实际 GUI 状态；窗口未响应返回 `VIEW_UNAVAILABLE`，人工手势期间返回 `VIEW_BUSY`。支持轨道/素材选择、活动参数、参考根轨、`select/draw/line/vibrato` 工具，以及通过 `focus_start_sec` / `focus_end_sec` / `seek_playhead` 将时间线视口与播放头直接聚焦到目标乐句；不提供坐标式鼠标操作。

### 等待栅栏、离线试听自检与记事本移交

1. **等待异步分析或合成完成（`hfs_wait_ready`）**：
   提交导入或曲线修改后，直接调用 `{"targets":["pitch_analysis","clip_render"],"track_ids":["<轨道ID>"],"timeout_ms":8000}`，无需在客户端循环 sleep 轮询。
2. **听觉与声学指标自检（`hfs_render_preview`）**：
   调用 `{"start_sec":1.0,"end_sec":5.0,"track_ids":["<轨道ID>"],"expected_revision":"<revision>","workspace":{"directory":"E:/work/listen","request_id":"phrase1"}}`（或传 `output_wav_path`）离线混音导出局部预览；读取返回的 `output_wav_path`（绝对本地路径）、`sha256`、`frames`、`manifest_path` 在本地试听，并读取 `metrics`（`peak_dbfs`、`rms_dbfs`、`clipped_samples`、`internal_silent_dropout_count`、`boundary_checks[].click_suspect`）客观核验是否存在破音、静音断洞或拼接咔哒声。
3. **工程记事本协同移交（`hfs_notebook`）**：
   使用 `{"action":{"kind":"upsert_agent_section","section_id":"review-phrase-01","title":"待人工复核音符","markdown_body":"..."}}` 将 OOV、跨 take 拼接说明与时间戳写入工程内置记事本的受控围栏区，不会改动围栏外的人工笔记。

播放使用 `hfs_transport`，例如 `{"action":"play","position_sec":2.0}`，停止为 `{"action":"stop"}`，定位为 `{"action":"seek","position_sec":2.0}`。

查询 `hfs_query` 的 `kind=render` 获取当前 clip 的 Pending/Rendering/Ready/Failed 状态、错误、模型状态和自动后台渲染开关。`NotRequired` 表示不需要合成，`NotObserved` 表示尚无可用结论，不应把它们当作一次 HiFi-GAN 渲染成功。App 自动后台渲染关闭时可通过正常播放触发准备。

`hfs_get_context.gui_revision` 只确认时间线快照被 GUI 采纳；它不证明参数窗口所有异步数据或音频渲染都完成。MCP 修改会触发正常的时间线和参数刷新，人工拖动期间延后采纳快照。

`hfs_save_project` 参数：

```json
{
  "expected_revision": "<最新 revision>",
  "path": "E:/projects/agent-arrangement.hshp"
}
```

它原子写出新的可编辑工程副本，返回 `saved_revision`。**当前是 snapshot_copy**：不切换当前工程路径、不清除当前工程 dirty、不包含撤销历史、不收集/复制源音频；工程使用现有媒体路径。常规保存、另存、媒体收集/打包继续使用 App 原有功能。目标已存在时拒绝覆盖，磁盘错误不会留下伪装成完整工程的半写文件。

工程副本可用 App 正常打开，继续查看素材、轨道设置和曲线；预览音频不替代工程文件。

## 7. 拉伸设置与错误处理

读取 `hfs_settings`：`{"change":{"action":"read"}}`。

显式设置工程 override 示例：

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

这表示用户明确要求改变工程设置；普通编排不调用此写操作。两个 override 字段是完整目标配置，`null` 表示继承 App 默认；选择包括 signalsmith/soundtouch/linear。此操作与 App 原有设置行为一致，不进入时间线 undo，回复会标明 `undoable=false`。

常见稳定错误码：

- `REVISION_CONFLICT`：读取新状态并重新规划。
- `IDEMPOTENCY_CONFLICT`：同一 key 的内容被改动，应使用新 key。
- `INVALID_ARGUMENT`、`TRACK_NOT_FOUND`、`CLIP_NOT_FOUND`：检查 ID、范围、单位和路径；倍率越界（`playback_rate_out_of_range`）、`normalize` 规格/测量无效、查询缺必填字段等也返回它，按 `details` 修正。
- `PARAM_NOT_SUPPORTED`、`PARAM_DISABLED`：查询当前算法描述符和依赖。
- `ANALYSIS_PENDING`、`PITCH_UNAVAILABLE`：等待分析或核对音频/模型，不能用零音高补齐。
- `EDITOR_BUSY`、`VIEW_BUSY`、`VIEW_UNAVAILABLE`：完成当前交互或恢复 App 窗口后重试。
- `SAVE_FAILED`：检查目录/空间/已有目标，当前工程编辑仍保留。
- `VOICEBANK_SCHEMA_INVALID`、`MEDIA_HASH_MISMATCH`、`MARK_REFERENCE_INVALID`：检查 v1 清单、WAV 字节哈希、层引用与字段路径；校验错误会一次返回全部问题。
- `REVIEW_REQUIRED`：候选尚未确认或 Agent 试图写 `confirmed`/缺少听审记录；读取待审队列或等待制作人确认。
- `INSUFFICIENT_PREROLL`、`NO_STABLE_REGION`、`PLAN_STALE`：调整工程锚点/样本或重新查询、重新规划；计划过期后不要提交旧 `plan_id`；`replace` 的源计划未在本会话成功应用或绑定 clip 已被删除同样返回 `PLAN_STALE`。

领域失败用 MCP `isError=true` 和结构化 `ok=false/code/message` 返回。工具参数不匹配由 SDK 返回协议/参数错误。不要仅凭 HTTP 200 或“听到原声”判断编辑和调音已经完成。

## 8. 普通 WAV 编排与音源库拼字

### 文件与显式切片

普通单音、连续录音、其他格式的标注以及工程片段引用的原始 WAV 都可直接使用 [`hfs_plan_arrangement`](mcp-api-reference.md#514-hfs_plan_arrangement)。外部标注先换算为文件秒，详见[普通音源与 oto.ini](../skills/hfs-use/人力拼接/普通音源.md)。

```json
{
  "root_track_id": "<root_track_id>",
  "expected_revision": "<revision>",
  "units": [{
    "unit_id": "ka",
    "fragments": [{"path": "D:/audio/ka.wav", "source_window_sec": [0.03, 0.48], "start_sec": 1.87}]
  }]
}
```

先将返回的 `plan_id` 交给 `hfs_compare_preview`。选定后在 `hfs_edit.operations` 传 `{"kind":"apply_arrangement_plan","plan_id":"<plan_id>"}`，核对 `arrangement_plan_units`。原生声库检索与自动拼法使用下方独立入口。

### 音源库（voicebank v1）与拼字

v1 发布库以 `voicebank.json` 为索引，逐句 WAV 与同名 `*.marks.json` 保存 `phones`、`syllables`、`transitions`、`tags`；`review/` 保存来源表、听审记录和可选的 TextGrid 等制作资料。完整字段和语义以需求文档、[`voicebank-marks.schema.json`](schemas/voicebank-marks.schema.json) 与 `backend/hifishifter-mcp/src/voicebank/` 为准。

推荐流程：

1. `hfs_voicebank_open` 传入绝对 `manifest_path`（或 `validate_only: true` 只校验），记录 `library_id` 与 `library_revision`。
2. `hfs_voicebank_query` 按实际读音/元音/前后音/标签/音区筛选，记录候选 `candidate_id`；无歌词库直接按读音/音素查询。
3. `hfs_plan_syllables` 传入 `library_id`、`library_revision`、目标 `root_track_id`、工程 `expected_revision` 或 `expected_scope`，以及每字 `unit_id`、`candidate_id`、`anchor_sec`、`end_sec`；返回 `plan_id`、源/工程窗、重叠、`parts[]`、`handoff`、倍率、冲突与替代项。可用可选 `mode`（`cv`/`vcv`/`cvvc`，配合 `previous_vowel`/`transition_candidate_id`）选择原生拼字模式，并用 `fade_in_sec`/`fade_out_sec`、`seams`、`pitch_contour`、`normalize` 做逐单元细调（详见 API 参考 6.3）。默认只接受已确认项，试拼自动草稿需显式 `allow_unconfirmed_auto: true`，且必须存在与当前 `library_revision` 匹配、覆盖候选时间窗的复核 audit；否则返回 `REVIEW_REQUIRED` 和受影响句 ID。
4. `hfs_compare_preview` 用同一工程快照对比参考/现有/候选组（可传 `plan_id` 或显式 `track_ids`），用 `workspace` 一次得到按请求顺序命名的分组 WAV、`manifest.json` 与可选 `reel.wav`（250 ms 间隔），再从返回的 `groups[].path` 本地试听；核验实际参与轨、增益、峰值、削波、接缝和可选响度匹配。
5. 通过 `hfs_edit` 原子提交：

```json
{
  "expected_revision": "<最新 revision>",
  "idempotency_key": "voicebank-apply-1",
  "operations": [
    { "kind": "apply_syllable_plan", "plan_id": "<plan_id>", "library_revision": "<library_revision>" }
  ]
}
```

提交前会重新校验库版本、媒体 SHA-256、计划重算和工程版本/作用域；整批操作一次撤销，结果中的 `syllable_plan_units` 给出 `unit_id` 到 `clip_ids` / `take_ids` 的映射，`parts[]` 再把每个 part 映射到 `role`、`part_index`、`client_id`、`clip_id`、`take_id`、源/工程窗、倍率、增益与淡化。

已应用计划的换样用 `replace: {source_plan_id, unit_ids}`：只接受当前 MCP 会话中成功应用且绑定 clip 仍存在的源计划，库/根轨须匹配，`units` 必须恰好包含这些 `unit_id`；候选/细调来自本次请求，`anchor_sec`/`end_sec` 可省略（复用服务器绑定，若给出必须与已应用值一致）。生成的计划先 `remove_clip` 旧片段再导入新片段/曲线，一次 `hfs_edit` 原子提交并可一次 undo；链式换样不需要客户端按查询下标映射，失效绑定返回 `PLAN_STALE`。

### 原生拼字模式（CV / VCV / CVVC）

`SyllablePlanUnit` 新增可选 `mode`（`cv` 默认 / `vcv` / `cvvc`）、`previous_vowel`、`transition_candidate_id`（规范化 transition 候选 ID；`cvvc` 可跨句使用）。旧的 `transition` 选择器在省略 `mode` 时仍用于旧的自然过渡附加；`vcv`/`cvvc` 未给 `transition_candidate_id` 时也回退到同句的 `transition` 选择器。

- `cv`：目标辅音+元音窗口（原行为）。显式 `mode=cv` 同时传 `transition`/`previous_vowel`/`transition_candidate_id` 报 `MODE_CONFLICTS`。
- `vcv`：需要 `previous_vowel` 与**同一句**中紧邻上一音节到目标音节的 `cross_syllable_vc` 过渡；校验上一元音标签/音素窗、目标辅音/onset 标签、边界与辅音起点/上一元音终点一致（容差约 1 个采样周期）。源窗起点回退到过渡起点（上一元音），上一元音/辅音保持原速，仅拉伸稳定元音核区，不额外生成 transition part。工程起点 = `anchor - (vowel_onset - source_start)`。
- `cvvc`：需要 `previous_vowel` 与过渡候选（`transition_candidate_id` 可来自另一句做跨句 VC）；同样校验边界与音素规则。工程起点按目标音节 `anchor - (vowel_onset - candidate.start)` 计算。生成位于 `parts[]`/`operations[]` 最前的 `vc` 桥接 part：`vc_start = target_project_start - (boundary - left)`，长度 `(boundary - left) + incoming`，`fade_out = incoming`；目标首 part 的 `fade_in = incoming`；VC 的 `fade_in = min(outer_in, (boundary - left)/2)`。`incoming = min(default_internal_fade, right_boundary, (target_onset_end - candidate.start)/2, (anchor - candidate.start)/2)`，必须 ≥ 0.001，否则 `INSUFFICIENT_VC_OVERLAP`。
- `vcv`/`cvvc` 省略 `fade_in_sec`/`fade_out_sec` 时外侧淡化默认 `outer_in = min(0.006, total/8)`、`outer_out = min(0.018, total/6)`（显式字段覆盖）；内部淡化仍由 `fade_sec`/`seams` 控制，VC part 用 `seams.vc`。`cv` 保持旧默认。
- 省略 `mode` 却传 `previous_vowel`/`transition_candidate_id` 报 `MODE_REQUIRED`。过渡候选同样校验审核状态与媒体哈希（`REVIEW_REQUIRED`/`MEDIA_HASH_MISMATCH`）。其余新冲突码（均带 `field_path`）：`PREVIOUS_VOWEL_REQUIRED`、`PREVIOUS_VOWEL_MISMATCH`、`TRANSITION_PHRASE_MISMATCH`、`TRANSITION_NOT_ADJACENT`、`TRANSITION_KIND_MISMATCH`、`TRANSITION_BOUNDARY_INVALID`、`TRANSITION_ONSET_MISMATCH`、`INVALID_TRANSITION_CANDIDATE`、`NO_TARGET_ONSET`、`INSUFFICIENT_VC_OVERLAP`、`INSUFFICIENT_PREROLL`。
- 响应 `units[]` 增加 `mode`、`previous_vowel`、`transition_candidate_id` 与 `handoff: {mode, vowel_anchor_sec, target_start_sec, target_end_sec, boundary_sec, previous_window_sec, previous_vowel, transition_candidate_id, fallback_reason}`。`parts[].role` 新增 `vc`（左邻桥接）；邻接角色 `transition`/`vc` 不进入目标主音高窗。`plan_id_material` 纳入这些新字段；`replace` 继承它们，显式切回 `mode=cv` 会清空继承的过渡字段。

6. 制作人通过 App 校准界面确认标记；Agent 使用 `hfs_voicebank_review` 读取待审队列、提交 auto 来源的草稿/待审修订并写 `audit`/`sources` 记录。`confirmed` 只能由制作人路径写入。
7. 交付用 `hfs_export_audio` 指定显式轨道集合和范围导出固定快照 WAV；可传 `split_tracks_dir` 分轨、`collect_media_dir` 收集源媒体、`expected_revision` 防止工程已变化；传 `project_copy_path` 可同时写出 `.hshp` 工程副本并让素材指向收集目录（未指定 `collect_media_dir` 时使用 `<工程名>_media/`）。返回缺失媒体、峰值/削波、末字与快照版本。

计划保存在当前 MCP 会话内存中，绑定 `library_revision`、工程版本/作用域与媒体哈希；文件或工程变化后旧 `plan_id` 返回 `PLAN_STALE`，需要重新规划。

## 9. 当前实现边界

- MCP 直接操作当前 App，不托管素材分析模型，不自动解析 UST 或替 Agent 挑选版本。
- 不提供任意 shell、任意 Tauri 调用、任意全工程 JSON 覆盖或源文件删除能力。
- 本版采用 `hfs_edit.operations` 统一承载轨道/素材/参数动作；独立工具入口以 `tools/list` 为准。
- 参数读窗口最多 20,000 帧，一批最多 256 个操作，曲线读改/恢复的编辑预算为 200,000 个样本；大的工程请按区间分批。
- 目前没有持久化业务任务/跨重启幂等日志、外部 bundle 注册及专门的音乐意图规划器。Agent 可以用已暴露的原子编辑动作组合完成编排与调音。
- Voicebank 计划、已应用绑定、已打开库注册表与输出工作区只保留在当前 MCP 会话内；库文件与已写出的本地 WAV/波形/清单文件本身是持久化产物。`hfs_export_audio` 的导出混音不修改当前工程；`collect_media_dir`/`project_copy_path` 会复制媒体并只在工程副本中改写引用，当前工程路径、撤销栈与 dirty 状态保持不变。

源码入口：[`hifishifter-mcp`](../backend/hifishifter-mcp/src/lib.rs)、[类型契约](../backend/hifishifter-mcp/src/contract.rs)、[App 编辑适配](../backend/src-tauri/src/mcp/editor.rs)、[GUI 同步](../frontend/src/hooks/useMcpProjectEvents.ts)。
