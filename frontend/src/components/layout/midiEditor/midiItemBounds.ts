/**
 * 片段边界（**时间域的唯一一条线**）。
 *
 * # 三个区域
 *
 * | 区域 | 区间 | 语义 |
 * |---|---|---|
 * | 片段内 | `[0, L]` | 会被播放、会被写回宿主 |
 * | 尾部余量 | `(L, max(L, maxEnd) + 1 bar]` | 只为了让用户看见边界、能把拖到边上的音符拉回来 |
 * | 源窗之外 | `consumeWindow` 之外 | 已有语义：压暗 |
 *
 * "MIDI 区域以外"= 片段范围 `[0, L]`（`length_sec`），**不是**画布可视区 —— DAW 从不在
 * 画布边缘截断音符，画布只是窗口。
 *
 * # 为什么夹取在这里、而不是在各手势里
 *
 * 四条写入路径（绘制 / 拉伸 / 移动 / 粘贴）都要回答同一个问题："目标越界时停在
 * 哪里"。写在四处就是四份稍有差别的算术 —— 用户看到的是"有时候截、有时候不截"。
 * 这里给出唯一一份，纯函数、可单测。
 */

import type { MidiNote } from "../../../features/midiEditor/types";

/** 浮点容差：1ms 以下视为同一点（与内核的取整口径一致）。 */
export const MIDI_BOUNDS_EPS_SEC = 1e-6;

/** 一枚音符在片段边界上处于什么状态。 */
export interface MidiBeyondItem {
    /** 起点在片段之前（< 0）。 */
    readonly start: boolean;
    /** 终点在片段之后（> L）。 */
    readonly end: boolean;
}

/**
 * 这枚音符是否越界（只回答事实，不改数据）。
 *
 * 【为什么越界不删除】导入的 SMF / 宿主里已有的越界音符是**用户的素材**。
 * 它们不发声，但可能在别的片段里被用到；静默删掉比显示错位置糟糕得多。
 */
export function isBeyondItem(
    note: MidiNote,
    endSec: number,
    eps: number = MIDI_BOUNDS_EPS_SEC,
): MidiBeyondItem {
    return {
        start: note.startSec < -eps,
        end: note.endSec > Math.max(0, endSec) + eps,
    };
}

/**
 * 把一枚**新建**音符夹进片段。
 *
 * @returns 夹取后的音符；起点已经在片段之外（或夹完长度为 0）时返回 `null`。
 */
export function clampNoteToBounds(
    note: MidiNote,
    endSec: number,
    minLengthSec: number,
): MidiNote | null {
    const upper = Math.max(0, endSec);
    if (!(upper > 0)) return null;
    if (note.startSec < -MIDI_BOUNDS_EPS_SEC) return null;
    if (note.startSec >= upper - MIDI_BOUNDS_EPS_SEC) return null;
    const min = Math.max(1e-6, minLengthSec);
    const startSec = Math.max(0, Math.min(note.startSec, upper - Math.min(min, upper)));
    const room = Math.max(0, upper - startSec);
    const end = Math.max(
        startSec + Math.min(min, room),
        Math.min(note.endSec, upper),
    );
    if (!(end > startSec + 1e-9)) return null;
    return { ...note, startSec, endSec: end };
}

/**
 * 夹取整组音符（粘贴 / 复制移动 / 变换之后）。
 *
 * 越界部分被丢弃，界内部分被截到末端 —— 与手画完全一致。
 */
export function clampNotesToBounds(
    notes: readonly MidiNote[],
    endSec: number,
    minLengthSec: number,
): MidiNote[] {
    const out: MidiNote[] = [];
    for (const note of notes) {
        const clamped = clampNoteToBounds(note, endSec, minLengthSec);
        if (clamped) out.push(clamped);
    }
    return out;
}

/**
 * 两组音符是否因为夹取而不同（用来决定要不要给"已截断"提示）。
 */
export function boundsChanged(
    before: readonly MidiNote[],
    after: readonly MidiNote[],
): boolean {
    if (before.length !== after.length) return true;
    for (let index = 0; index < before.length; index += 1) {
        const a = before[index]!;
        const b = after[index]!;
        if (Math.abs(a.startSec - b.startSec) > MIDI_BOUNDS_EPS_SEC) return true;
        if (Math.abs(a.endSec - b.endSec) > MIDI_BOUNDS_EPS_SEC) return true;
    }
    return false;
}
