/**
 * MIDI 编辑器会话缓存（模块级 LRU 8）。
 *
 * # 为什么必须有
 *
 * 旧实现把“打开哪一个片段”等同于“这一次面板生命周期”：绑定一变就整页重载、
 * 视口重置、选区清空。用户于是看到：切到时间轴看一眼再切回来，滚动位置回到
 * 中间、刚选的十个音符没了、“正在载入 MIDI”又闪一次。
 *
 * 缓存让“打开过的片段”保留三件事：**快照 / 选区 / 视口**。绑定切换只换读哪一份，
 * 不换编辑器本身。
 *
 * # 为什么是模块级而不是 React state
 *
 * 面板会被卸载（关闭停靠标签、切换工作区），React state 随之消失；而“我刚才编辑
 * 到哪”是跨面板生命周期的用户意图。模块级 Map 在进程内即可满足，且天然共享给
 * 同时打开的两个面板实例（同一片段两个视图会看到同一份缓存 —— 这正是期望的）。
 *
 * # 为什么是 LRU 8
 *
 * 一份快照包含整份音符表（1000 音符 ≈ 数十 KB）。8 份足够覆盖“在几个片段之间来回”
 * 的工作集，又不会因为播放一整张专辑而无限增长。
 */

import type { MidiTakeSnapshot } from "../../../features/midiEditor/types";

/** 可恢复的视口几何（不含派生值）。 */
export interface MidiEditorSessionViewport {
    readonly pxPerSec: number;
    readonly rowHeightPx: number;
    readonly scrollLeftPx: number;
    readonly scrollTopPx: number;
}

/** 一条会话。 */
export interface MidiEditorSessionState {
    readonly bindingKey: string;
    snapshot: MidiTakeSnapshot | null;
    selection: ReadonlySet<string>;
    viewport: MidiEditorSessionViewport | null;
    lastContentHash: string | null;
    lastUsedAt: number;
}

/** 缓存的会话上限。 */
export const MIDI_SESSION_CACHE_LIMIT = 8;

const sessions = new Map<string, MidiEditorSessionState>();

/** 绑定键：clipId + takeId。空绑定用空串。 */
export function midiSessionBindingKey(clipId: string | null, takeId: string | null): string {
    if (!clipId) return "";
    return clipId + "|" + (takeId ?? "");
}

/** 读一条会话（命中即刷新 LRU 顺序）。 */
export function readMidiSession(bindingKey: string): MidiEditorSessionState | null {
    if (!bindingKey) return null;
    const entry = sessions.get(bindingKey);
    if (!entry) return null;
    // 重新插入到末尾 = 最近使用。
    sessions.delete(bindingKey);
    entry.lastUsedAt = Date.now();
    sessions.set(bindingKey, entry);
    return entry;
}

/**
 * 写入（合并）一条会话。
 *
 * 【为什么是合并而不是替换】调用点只知道“我这一部分变了”（视口 / 选区 / 快照）。
 * 替换式写入会让“保存视口”顺手把选区清空 —— 那正是这类缓存最常见的丢数据方式。
 */
export function writeMidiSession(
    bindingKey: string,
    patch: Partial<Omit<MidiEditorSessionState, "bindingKey">>,
): MidiEditorSessionState | null {
    if (!bindingKey) return null;
    const previous = sessions.get(bindingKey) ?? {
        bindingKey,
        snapshot: null,
        selection: new Set<string>(),
        viewport: null,
        lastContentHash: null,
        lastUsedAt: 0,
    };
    const next: MidiEditorSessionState = {
        bindingKey,
        snapshot: patch.snapshot !== undefined ? patch.snapshot : previous.snapshot,
        selection: patch.selection ?? previous.selection,
        viewport: patch.viewport !== undefined ? patch.viewport : previous.viewport,
        lastContentHash:
            patch.lastContentHash !== undefined ? patch.lastContentHash : previous.lastContentHash,
        lastUsedAt: Date.now(),
    };
    sessions.delete(bindingKey);
    sessions.set(bindingKey, next);
    while (sessions.size > MIDI_SESSION_CACHE_LIMIT) {
        const oldest = sessions.keys().next();
        if (oldest.done) break;
        sessions.delete(oldest.value);
    }
    return next;
}

/** 当前缓存的绑定键（最近使用在后）。 */
export function midiSessionKeys(): string[] {
    return [...sessions.keys()];
}

/** 丢弃一条会话（“重新载入”时用）。 */
export function dropMidiSession(bindingKey: string): void {
    sessions.delete(bindingKey);
}

/** 清空（测试 / 切换工程）。 */
export function clearMidiSessions(): void {
    sessions.clear();
}
