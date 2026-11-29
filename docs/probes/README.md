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

覆盖 `docs/plans/2026-11-29-midi-editor-and-midi-completion-design.md` 的 P0.1–P0.5。

| 段落 | 验证什么 | 通过判据 |
|---|---|---|
| P0.1 | PPQ ↔ 工程秒 与 POSITION / SOFFS / PLAYRATE 的组合 | 音符工程时间误差 < 1ms；往返 PPQ 一致 |
| P0.2 | `MIDI_GetHash` / `MIDI_SetNote` / undo block | hash 变化；读回力度等于写入；撤销栈有一步 |
| P0.3 | `TrackFX_GetInstrument` | 无 VSTi 时返回 `-1` |
| P0.4/P0.5 | 空 MIDI take 与 chunk 写回 | `TakeIsMIDI` 为 true；`SetItemStateChunk` 原样写回被接受 |

### 运行

1. 新建一个空工程（脚本会建轨、建 item，不清理）。
2. `Actions → Show action list → New action → Load ReaScript...`，选本目录的
   `reaper-midi-probe.lua`，然后 `Run`。
3. 控制台与脚本同目录的 `reaper-midi-probe.log` 会给出逐项 PASS/FAIL。
4. 把整份日志贴进 issue / PR，并注明 REAPER 版本与放置位置（轨道 FX / take FX）。

### 读日志时注意

- **P0.1 的"留白"那一行**是判断写回锚点对不对的关键：如果插件按"最早音符"而不是
  "窗口起点"算 project_start，这里会显示一个非零偏移，且导入后音符整体前移。
- **P0.5 的 chunk 写回**在轨道 FX 下应为 `true`，在 take FX 下可能为 `false` ——
  那正是插件走宿主动作（`host_action.rs`）而不是写 chunk 的原因。
- 脚本只改力度、不改几何：即使某项 FAIL，工程里的音符位置也不会被破坏。

## 尚未覆盖

- **离线渲染**（P0.4 的"预览不进入 Render / Save live output"）：需要真实渲染
  一段音频再比对，脚本无法自证；请在渲染后用耳朵与频谱确认没有 MIDI 试听音。
- **多 take / take FX**：需要手工搭出场景；脚本只覆盖单 take 与空 take。
- **旧工程夹具**（P0.6）：见 `backend/hifishifter-kernel` 的工程版本测试。
