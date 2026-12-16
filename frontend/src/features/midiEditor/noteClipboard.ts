/**
 * 应用内的**音符剪贴板**（模块级单例，跨面板共享）。
 *
 * # 为什么不是面板 state
 *
 * 旧实现是 `useMidiEditorModel` 里的一个 `useState<MidiNote[]>`：两块 MIDI 面板各有
 * 一份（A 复制、B 粘贴无效），面板卸载即丢失（切布局就没了）。而剪贴板天然是
 * **进程内唯一**的东西 —— 与时间轴的片段剪贴板、系统的 SMF 剪贴板并列，三层各管一件事。
 *
 * # 三层剪贴板互不覆盖
 *
 * | 层 | 载体 | 用途 |
 * |---|---|---|
 * | 音符剪贴板 | 本模块（进程内） | Ctrl+C / Ctrl+V，跨面板 |
 * | 系统剪贴板（SMF） | OS | 「复制为 SMF」/「从 SMF 粘贴」，跨应用 |
 * | 时间轴剪贴板 | Redux / 后端 | 片段复制粘贴，与 MIDI 无关 |
 *
 * `copy` 只写第一层，`copySmf` 只写第二层 —— 两条命令不共用任何状态。
 *
 * # 为什么带 `sourceTakeId`
 *
 * 跨 take 粘贴时**保留通道与力度**（粘贴的是音符，不是模板），但工具条读数要能说
 * 「剪贴板来自另一条 take」。它不参与落点计算。
 */
import type { MidiNote } from "./types";

export interface MidiNoteClipboard {
    /** 以选区最早起点为 0 的相对快照（见 `copyNotesRelative`）。 */
    readonly notes: readonly MidiNote[];
    /** 复制时所在的 take（可为空：无绑定时的只读面板也能复制）。 */
    readonly sourceTakeId: string | null;
}

const EMPTY: readonly MidiNote[] = [];

let current: MidiNoteClipboard | null = null;
const listeners = new Set<() => void>();

function notify(): void {
    for (const listener of listeners) listener();
}

/** 当前剪贴板内容（`null` = 空的）。 */
export function readNoteClipboard(): MidiNoteClipboard | null {
    return current;
}

/** 当前剪贴板里的音符（空剪贴板 = 空数组；粘贴路径用它，省一次判空）。 */
export function readNoteClipboardNotes(): readonly MidiNote[] {
    return current?.notes ?? EMPTY;
}

/** 写入剪贴板（覆盖）。空数组等于清空 —— 「复制了 0 枚」不该让上一次的粘贴变成有效。 */
export function writeNoteClipboard(entry: MidiNoteClipboard): void {
    if (entry.notes.length === 0) {
        clearNoteClipboard();
        return;
    }
    current = { notes: [...entry.notes], sourceTakeId: entry.sourceTakeId };
    notify();
}

/** 清空（测试与「剪切后粘贴」的边界用）。 */
export function clearNoteClipboard(): void {
    if (current === null) return;
    current = null;
    notify();
}

/** 订阅变化（`useSyncExternalStore` 的入参）。 */
export function subscribeNoteClipboard(listener: () => void): () => void {
    listeners.add(listener);
    return () => {
        listeners.delete(listener);
    };
}
