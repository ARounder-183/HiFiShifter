# 真机探针

这些脚本用来验证**只能在真实宿主里验证**的假设。它们不是自动化测试：需要一台装了
REAPER 的机器、一次人工运行、以及一份贴回来的日志。

## 为什么必须真机

插件侧有两条链路，代码写得再干净也无法在 CI 里证明：

1. **MIDI 写回**（`host/reaper/midi.rs`）依赖 `MIDI_GetProjTimeFromPPQPos` 与
   item 的 `D_POSITION` / `D_STARTOFFS` / `D_PLAYRATE` 之间的换算；
2. **item state chunk 写回**在某些放置位置会被宿主**拒绝**（挂着在线 ARA FX 的
   item），只能靠 `SetItemStateChunk` 的真实返回值判定。

两者出错都不会抛异常：前者表现为音符整体偏移，后者表现为"改了没反应"。

## reaper-midi-probe.lua

覆盖 `docs/plans/2026-11-29-midi-editor-and-midi-completion-design.md` 的 P0.1–P0.5，
以及 `docs/plans/2026-11-30-midi-editor-reaper-native-interaction-and-ara-reliability.md`
的 P0.6–P0.9（ARA 放置、单 MIDI 工程、REAPER 侧编辑、take FX 写回）。

| 段落      | 验证什么                                                                                                                     | 通过判据                                                                                    |
| --------- | ---------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| P0.1      | PPQ ↔ 工程秒 与 POSITION / SOFFS / PLAYRATE 的组合                                                                           | 音符工程时间误差 < 1ms；往返 PPQ 一致                                                       |
| P0.2      | `MIDI_GetHash` / `MIDI_SetNote` / undo block                                                                                 | hash 变化；读回力度等于写入；撤销栈有一步                                                   |
| P0.3      | `TrackFX_GetInstrument`                                                                                                      | 无 VSTi 时返回 `-1`                                                                         |
| P0.4/P0.5 | 空 MIDI take 与 chunk 写回                                                                                                   | `TakeIsMIDI` 为 true；`SetItemStateChunk` 原样写回被接受                                    |
| P0.6      | ARA 放置位置下的 take 字段（`TakeIsMIDI` / `MIDI_GetHash` / `D_PLAYRATE` / `D_STARTOFFS` / `D_LENGTH` / 源文件名 / section） | MIDI take 的 `D_PLAYRATE` 可读且非 0；有 hash                                               |
| P0.7      | **单 MIDI 工程**连续播放 15 秒                                                                                               | 状态栏**不出现** `No audio reached the renderer for 10 s`；日志只有 `render.silence`        |
| P0.8      | REAPER 侧编辑（宿主里改一个音符）                                                                                            | 2 秒内插件日志出现新的 `midi_hash`、`ui_geometry_revision` 递增；插件里的 MIDI 块显示新力度 |
| P0.9      | take FX 上的 ARA + MIDI 写回                                                                                                 | 插件报 `midi_write = true` / `midi_create = false`；插件里改音符后 take 的 hash 变化        |

### 运行

1. 新建一个空工程（脚本会建轨、建 item，不清理）。
2. `Actions → Show action list → New action → Load ReaScript...`，选本目录的
   `reaper-midi-probe.lua`，然后 `Run`。
3. 控制台与脚本同目录的 `reaper-midi-probe.log` 会给出逐项 PASS/FAIL。
4. 把整份日志贴进 issue / PR，并注明 REAPER 版本与放置位置（轨道 FX / take FX）。

### P0.7–P0.9 的跑法

P0.1–P0.6 是同步的：脚本一跑就出结论。P0.7 开始需要**真实播放与人工观察**，
因此脚本会自己按播放、等满 15 秒再停下来继续（期间请让 REAPER 保持前台）：

1. 先确认 P0.1–P0.6 全绿；
2. 让脚本播完 15 秒，**盯住插件状态栏**（这是 P0.7 的唯一证据来源）；
3. 脚本随后自动做 P0.8（在宿主里改一个音符）与 P0.9（挂 take FX）；
4. 需要人工对比插件侧读数时，脚本会把当前 hash 打出来，改完再看 `[PASS]` / `[INFO]` 行；
5. 把整份日志贴进 issue / PR，并注明：REAPER 版本、ARA 放置位置、工程采样率。

### 读日志时注意

- **P0.1 的"留白"那一行**是判断写回锚点对不对的关键：如果插件按"最早音符"而不是
  "窗口起点"算 project_start，这里会显示一个非零偏移，且导入后音符整体前移。
- **P0.5 的 chunk 写回**在轨道 FX 下应为 `true`，在 take FX 下可能为 `false` ——
  那正是插件走宿主动作（`host_action.rs`）而不是写 chunk 的原因。
- 脚本只改力度、不改几何：即使某项 FAIL，工程里的音符位置也不会被破坏。

## reaper-midi-roundtrip.lua

覆盖 2026-12-11 计划 I606 / I643：**宿主事件表**的六条事实。它证明的不是"插件能编辑"，
而是"插件读写的那张表，与宿主里的那张表是同一张"。

| 段落 | 验证什么 | 通过判据 |
| --- | --- | --- |
| R1 | 空 take 是不是"空" | `TakeIsMIDI` 为 true；`MIDI_CountEvts` 的三个计数为 0（REAPER 7.85 的返回值本身可为 `false`）；`MIDI_GetAllEvts` 是 0 字节**或**恰好一条 12 字节 all-notes-off |
| R2 | 空内容写回 | `MIDI_SetAllEvts(take, "")` 被接受；写回后事件表是 **0 字节，或只剩宿主补的一条 all-notes-off**；仍然是 MIDI take 且没有音符 |
| R3 | mute 是 flags 位 | note-on 事件的 `flags == 2`，且音符**仍然在**事件表里 |
| R4 | SysEx / Meta 无损 | 经 `MIDI_SetAllEvts` 写入的 text 与 sysex 读回逐字节一致；整表原样写回后逐字节相同（`MIDI_InsertTextSysexEvt` 在 7.85 里是 no-op，不能用来测） |
| R5 | 哈希稳定 | 原样写回后 `MIDI_GetHash` 不变；插入音符后变化 |
| R6 | tick 不被缩放 | 音符起点 tick 等于写入值；音高与力度一致 |

跑法：空工程 → `Actions → Load ReaScript…` → 选本文件 → Run → 日志在脚本同目录的
`reaper-midi-roundtrip.log`。断言器：

```text
node scripts/checks/verify-reaper-midi-probe.mjs --roundtrip docs/probes/reaper-midi-roundtrip.log
```

## reaper-host-midi-nonara.lua

覆盖 2026-12-11 计划 I625 / I643：**非 ARA**（普通 VST3 / CLAP 插入）的宿主 MIDI。

这条链路被切成两半，因为 ReaScript 读不到插件的 JS 状态：

1. **宿主那一半**（本脚本）：确认 REAPER 以 `HIFISHIFTER_NO_ARA=1` 启动、找得到挂着
   HiFiShifter 的轨道、在同一条轨上建出**只有 1 枚音符**的 MIDI item，并把 item / 轨道
   GUID 写进 `hfs-nonara-probe.json`（交接文件）。
2. **插件那一半**（断言器，经 CDP）：`get_timeline_state` 里有这条 clip 且
   `midi_take_note_count = 1`；清空全部音符后为 **0 且 `ok:true`**；`set_midi_pitch_source`
   之后 `pitch_source.enabled = true`。

跑法：

```text
# 1. 用普通插入形态启动 REAPER，并在目标轨上插入 HiFiShifter（VST3）
# 2. Run 本脚本（Actions → Load ReaScript…）
# 3. 让插件的 WebView 可调试（HIFISHIFTER_WEBVIEW_DEBUG=1 或 --remote-debugging-port=9222）
node scripts/checks/verify-reaper-midi-probe.mjs --nonara docs/probes/reaper-host-midi-nonara.log
```

`--cdp <url>` 可以改调试端口（默认 `http://127.0.0.1:9222`）。

【真机实测补充】REAPER 7.85 把"没有事件"表示成一张恰好 12 字节的表：末尾一条
`B0 7B 00`（all-notes-off）。它是宿主的复位标记，不是用户内容；产品的读路径会丢掉
末尾这一条（见 `strip_host_all_notes_off`），所以"清空全部音符"之后插件里仍然是空的。
## reaper-multi-item-ara.lua

覆盖 2026-12-12 计划 §7.4 的**多 region 插入**读数。REAPER 的 ARA2 实现为每个
playback region 建一个独立的插件实例：插入一次轨道 FX 就是 N 次实例初始化 + N 次
prepare，而 `TrackFX_AddByName` 是宿主 UI 线程上的同步调用 —— 插件在里面等多久，
用户就卡多久。

| 指标 | 判据 |
| --- | --- |
| `TrackFX_AddByName` 耗时 | ≤ 1.5 s |
| 进程 WorkingSet 峰值 | ≤ 1 200 MB |
| PrivateBytes 峰值 | ≤ 1 500 MB |
| 线程数 | ≤ 基线宿主 + 8 |
| 首快照未就绪日志（旧文案 `the first snapshot did not finish`） | ≤ 52 行 / 10 s |
| `PANIC` | 0 |
| 空闲 60 s 的 `mixdown` | ≤ 实例数 × 2 |
| 空闲 60 s 的日志行数 | ≤ 600 |
| `render PCM budget exceeded` | 0 |

跑法：打开夹具工程（单轨 + 52 个 item + 全部 item 引用同一份长源）→
`Actions → Load ReaScript…` → 选本文件 → Run。脚本只写同目录的
`reaper-multi-item-ara.log`，不关工程、不改工程内容；内存 / 线程 / 句柄要另开一个
进程外采样器（每 500 ms 记一次）才有读数。

【真机实测】本机（REAPER 7.85、52 item、180 s 立体声源、当前树基于
`10b1441ff`）：插入 0.130 s、WS 峰值 585.9 MB、Private 峰值 955.3 MB、线程 79
（基线宿主 50）、首快照未就绪日志 0 行、`PANIC` 0、空闲 60 s 的 `mixdown` 52 次、
插入后稳态日志 34 行 / 60 s、预算错误 0。线程数仍未落到「基线 + 8」以内（+29）：
准备池峰值 8 / 稳态 4，其余是 ONNX/DirectML 会话与固定 worker；见该计划 §7.7。

## 尚未覆盖

- **离线渲染**（"预览不进入 Render / Save live output"）：需要真实渲染一段音频再
  比对，脚本无法自证；请在渲染后用耳朵与频谱确认没有 MIDI 试听音。
- **多实例 / 多 take 的清单作用域**：需要手工搭出"同一轨两个 take FX 实例"，脚本
  只覆盖单实例。
- **旧工程夹具**：见 `backend/hifishifter-kernel` 的工程版本测试。
