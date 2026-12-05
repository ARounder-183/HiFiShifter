/**
 * 工具条右簇的**选区读数槽**。
 *
 * # 为什么它与状态片是两件事
 *
 * 状态片承载**结论**（错误 / 只读 / 角色），读数承载**事实**（选中几枚、主音符是什么、
 * 落在哪、多长）。把它们塞进同一枚 chip 会得到两个后果：状态出现时读数消失（用户正
 * 需要的那一半没了），以及 chip 宽度随选中数跳变（右簇因此每次点击都抖一下）。
 *
 * # 为什么它独占"内容事实"
 *
 * 音符数、选中数、主音符、位置、长度只在这里出现一次。工具条状态片（`collectStatuses`）
 * 因此**不写任何数字** —— 两处显示同一个数时，用户读到的不是强调，是"哪个才是真的"
 * （S-08）。循环圈数也不在这里：它已经是标尺上一个可拖的对象（`×K`）。
 *
 * # 为什么它是纯文本而不是 chip
 *
 * chip 是"需要被注意到"的语义（背景 + 语义色）。读数是一个**读数**：等宽数字、
 * 弱化色、没有背景。这样它在视觉上退到状态片之后，但读起来仍然对齐（tabular-nums）。
 *
 * # 为什么全部走模板键
 *
 * 分隔符与标点各语系不同（英文 `·`、中文全角、日文全角括号），拼接会在翻译时
 * 全部塌掉。位置与长度走 `readoutPosition` / `readoutDuration` —— 与标尺、
 * 指针读数同一个格式化器，因此不会出现"读数里是裸秒、标尺上是小节"。
 */
import { midiToLabel } from "../pianoRoll/utils";
import type { MidiToolbarModel } from "./midiModelFacades";

export function MidiSelectionReadout({ toolbar }: { toolbar: MidiToolbarModel }) {
    const { tVars, selectedCount, noteCount, selectedNotes, grid } = toolbar;
    const primary = selectedNotes[0] ?? null;
    const text = primary
        ? tVars("midi_readout_selection", {
              selected: selectedCount,
              total: noteCount,
              pitch: midiToLabel(Math.round(primary.note)),
              position: toolbar.readoutPosition(primary.startSec),
              length: toolbar.readoutDuration(primary.endSec - primary.startSec),
          })
        : tVars("midi_readout_all", {
              // 名词短语走 `midi_note_count`：各语言对"枚 / notes / 音"的计数词
              // 不同，拼接会在翻译时塌掉（与 `midi_detail_pair` 同一条纪律）。
              notes: tVars("midi_note_count", { n: noteCount }),
              grid,
          });
    /*
     * 剪贴板枚数进 tooltip：它解释"为什么粘贴是灰的"，但不该占用常驻宽度。
     */
    const clipboard = toolbar.noteClipboard.length;
    return (
        <span
            data-hs-midi-selection-readout
            data-tooltip={
                clipboard > 0 ? tVars("midi_readout_clipboard", { count: clipboard }) : undefined
            }
            className="shrink-0 truncate text-qt-xs tabular-nums text-qt-text-muted"
            // 读数是最先让位的槽位（tier 1），截断时不能把状态片挤出去。
            style={{ maxWidth: 240 }}
        >
            {text}
        </span>
    );
}
