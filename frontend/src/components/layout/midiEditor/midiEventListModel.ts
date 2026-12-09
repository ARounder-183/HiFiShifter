/**
 * 事件列表的**纯模型**：行序 + 窗口化算术。
 *
 * 【为什么窗口化要单独成函数】"1000 行只画 20 行"是一条可断言的**算术**，不是一段
 * DOM 代码。写成纯函数之后，测试直接给"1000 行 / 滚到第 400 行 / 视口 480px"
 * 就能算出该画哪几行 —— 不必挂一个真实滚动容器再量它的高度。
 *
 * 【为什么有兜底视口高度】jsdom 里 `clientHeight` 恒为 0。真按 0 算就是"一行都不
 * 画"，于是所有 DOM 断言都会变成"看起来正常但其实什么都没渲染"。兜底取 20 行：
 * 它既是测试里可预期的数，也是右轨一个合理的一半高度。
 */
import type { MidiNote } from "../../../features/midiEditor/types";

/** 一行的高度（CSS px）。表格用同一个数排版与算窗口 —— 两处不一致就是错行。 */
export const MIDI_EVENT_ROW_PX = 24;

/** 量不到视口高度时假定的大小（20 行）。 */
export const MIDI_EVENT_VIEWPORT_FALLBACK_PX = MIDI_EVENT_ROW_PX * 20;

/** 视口上下各多画几行（滚动时不会看到空白边缘）。 */
export const MIDI_EVENT_OVERSCAN_ROWS = 2;

/** 一条列表行：音符 + 它在原表里的下标（点击要按下标选中）。 */
export interface MidiEventRow {
    readonly note: MidiNote;
    readonly index: number;
}

/**
 * 行序：起点 → 音高 → 原下标。
 *
 * 【为什么同起点要按音高排】同起点的和弦在卷帘上是从下往上一叠，列表按音高排
 * 才是同一个阅读顺序；按原下标排会让"和弦"这一列看起来是随机的。
 */
export function midiEventRows(notes: readonly MidiNote[]): MidiEventRow[] {
    return notes
        .map((note, index) => ({ note, index }))
        .sort((a, b) => {
            if (a.note.startSec !== b.note.startSec) return a.note.startSec - b.note.startSec;
            if (a.note.note !== b.note.note) return a.note.note - b.note.note;
            return a.index - b.index;
        });
}

/** 一段窗口：`[start, end)` 是要画的行，上下各留一条撑高的空白。 */
export interface MidiEventWindow {
    readonly start: number;
    readonly end: number;
    readonly padTopPx: number;
    readonly padBottomPx: number;
}

/**
 * 算一段窗口。
 *
 * 【为什么 `end` 用 `ceil` 算可见行数】视口高 25px 时第一行只露出 1px —— 它仍然
 * 在屏幕上，因此仍然要画。用 `floor` 会让"刚露出一点点"的那一行消失。
 */
export function midiEventListWindow(args: {
    readonly rowCount: number;
    readonly scrollTopPx: number;
    readonly viewportHeightPx: number;
    readonly overscanRows?: number;
}): MidiEventWindow {
    const overscan = Math.max(0, Math.trunc(args.overscanRows ?? MIDI_EVENT_OVERSCAN_ROWS));
    const height =
        args.viewportHeightPx > 0 ? args.viewportHeightPx : MIDI_EVENT_VIEWPORT_FALLBACK_PX;
    const visible = Math.max(1, Math.ceil(height / MIDI_EVENT_ROW_PX));
    const first = Math.max(0, Math.floor(Math.max(0, args.scrollTopPx) / MIDI_EVENT_ROW_PX));
    const start = Math.max(0, Math.min(args.rowCount, first - overscan));
    const end = Math.max(start, Math.min(args.rowCount, first + visible + overscan));
    return {
        start,
        end,
        padTopPx: start * MIDI_EVENT_ROW_PX,
        padBottomPx: (args.rowCount - end) * MIDI_EVENT_ROW_PX,
    };
}
