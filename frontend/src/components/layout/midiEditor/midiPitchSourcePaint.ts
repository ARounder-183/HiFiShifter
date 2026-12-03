/**
 * 派生音高线的**几何**（纯函数，可单测）。
 *
 * # 为什么派生线要单独一层
 *
 * 音高来源是内容的一个**函数**：改一枚音符，参考线立刻跟着变。如果用户看不见
 * 那条线，他只能靠"关掉来源再听一遍"来推断自己在改什么 —— 而那正是旧模型
 * （把参考复制成另一个片段）最糟的地方：两份数据，改一份另一份不动。
 *
 * # 为什么是"台阶"而不是折线
 *
 * 派生行是**逐段常量**（每一段里挑出的那一枚音符的音高），不是插值。画成折线会
 * 让人以为两个音高之间存在滑音；实际那里是一个瞬时切换。因此每一段画水平线，
 * 相邻两段不同音高时在边界画一条竖线 —— 与卷帘里的音符块边缘严格对齐。
 *
 * # 为什么越界段要单独给出
 *
 * 落在片段窗口之外的派生段**不参与**装配（时间轴不会画它），但它们仍在内容里。
 * 画成 1px 虚线而不是直接丢掉：用户需要知道"我改的那枚音符在窗口外，所以它不影响
 * 任何声音"。这与音符层的越界斜线是同一条语义（见 `midiItemBounds`）。
 */
import type { MidiNote } from "../../../features/midiEditor/types";
import { secToX, yOfPitch, type MidiViewport } from "./midiViewport";

/** 一段线（两端点）。 */
export interface MidiPitchSourceSegment {
    readonly x1: number;
    readonly y1: number;
    readonly x2: number;
    readonly y2: number;
}

export interface MidiPitchSourceLine {
    /** 落在片段窗口内的派生段（实线）。 */
    readonly segments: readonly MidiPitchSourceSegment[];
    /** 落在窗口之外的派生段（虚线：不参与装配）。 */
    readonly excluded: readonly MidiPitchSourceSegment[];
}

/** 时间容差：与内核 `flatten_with` 的 `1e-6` 同一量级。 */
const EPSILON_SEC = 1e-6;

/**
 * 把派生行投影成可绘制的线段。
 *
 * `windowStartSec` / `windowEndSec` 是片段窗口（源域）；`notes` 已经按起点升序
 * （内核 `flatten_with` 的输出顺序）。
 */
export function planPitchSourceLine(args: {
    readonly view: MidiViewport;
    readonly notes: readonly MidiNote[];
    readonly windowStartSec: number;
    readonly windowEndSec: number;
}): MidiPitchSourceLine {
    const { view, notes, windowStartSec, windowEndSec } = args;
    const segments: MidiPitchSourceSegment[] = [];
    const excluded: MidiPitchSourceSegment[] = [];
    /** 上一段（仅窗口内）的右端点：竖线连接只在窗口内画。 */
    let previous: { readonly x: number; readonly y: number } | null = null;

    for (const note of notes) {
        const x1 = secToX(view, note.startSec);
        const x2 = secToX(view, note.endSec);
        const y = yOfPitch(view, note.note);
        if (x2 < 0 || x1 > view.viewportWidthPx) {
            previous = null;
            continue;
        }
        const inside =
            note.startSec >= windowStartSec - EPSILON_SEC &&
            note.endSec <= windowEndSec + EPSILON_SEC;
        (inside ? segments : excluded).push({ x1, y1: y, x2, y2: y });
        if (!inside) {
            previous = null;
            continue;
        }
        if (previous && Math.abs(previous.y - y) > 0.5) {
            segments.push({ x1: previous.x, y1: previous.y, x2: x1, y2: y });
        }
        previous = { x: x2, y };
    }

    return { segments, excluded };
}
