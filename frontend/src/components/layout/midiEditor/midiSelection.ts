/**
 * MIDI 音符的**选择语义**（纯函数，node 可测）。
 *
 * # 为什么直接复用 Clip 的那一套
 *
 * 时间轴的音频块选择已经有一套被用户学会的语言：
 * - `modifier.clipMultiSelectToggle`（默认 Ctrl / ⌘）点击 = **切换**单块；
 * - `modifier.clipRangeSelect`（默认 Shift）点击 = 从锚点**范围选择**；
 * - 两者互斥（同时按 = 普通单选），物理 Alt 旁路；
 * - 拖拽起手时，如果多选是“动作填充”（粘贴/导入/全选）而不是用户显式选择，
 *   抓住其中一个拖动只移动它（`shouldCollapseStaleSelectionOnDrag`）。
 *
 * 旧 MIDI 实现把 noteMultiSelect 与 noteRangeSelect **都**默认绑到 Shift，于是
 * 两个布尔同时为真、互相覆盖；没有锚点、没有范围矩形、没有拖拽收敛。用户不需要
 * 学第二套选择语言 —— 这里直接把同一套语义接过来。
 *
 * # 点击 vs 拖拽
 *
 * 与 Clip 一致：修饰键在**点击**与**拖拽**上是两种语义。
 * - Ctrl 点击 = 切换；Ctrl 拖拽 = 复制；
 * - Shift 点击 = 范围；Shift 拖拽 = 免吸附。
 *
 * 因此 pointerdown 只记录“按下时的修饰键状态与内容点”，真正决定语义的是
 * “松开前有没有越过 4px 阈值”。本模块只提供两端的纯判定，阈值判定在输入内核里。
 */

import { resolveClipSelectionModifiers } from "../../../features/keybindings/clipSelectionModifiers";
import type { Keybinding } from "../../../features/keybindings/types";
import { noteKey } from "./midiEditorState";
import type { MidiNote } from "../../../features/midiEditor/types";

/** 点击选择时需要的修饰键状态（与 Clip 同构）。 */
export interface MidiSelectionModifierState {
    readonly altKeyDown: boolean;
    readonly multiSelectToggleRaw: boolean;
    readonly rangeSelectRaw: boolean;
    readonly multiSelectToggleActive: boolean;
    readonly rangeSelectActive: boolean;
    readonly shouldPrimeSelection: boolean;
}

/** 解析修饰键（直接复用 Clip 的实现，只换两个 Keybinding）。 */
export function resolveMidiSelectionModifiers(input: {
    event: {
        ctrlKey: boolean;
        shiftKey: boolean;
        altKey: boolean;
        metaKey?: boolean;
        nativeEvent?: { getModifierState?: (key: string) => boolean };
    };
    multiSelectKb: Keybinding;
    rangeSelectKb: Keybinding;
}): MidiSelectionModifierState {
    return resolveClipSelectionModifiers({
        event: input.event,
        multiSelectToggleKb: input.multiSelectKb,
        rangeSelectKb: input.rangeSelectKb,
    });
}

/** 范围选择的锚点：上一次点击的音符（可能没有）+ 点击处的内容点。 */
export interface MidiSelectionAnchor {
    readonly key: string | null;
    readonly sec: number;
    readonly pitch: number;
}

/** 由“点击某个音符”产出新锚点。 */
export function anchorFromNote(
    notes: readonly MidiNote[],
    index: number,
    sec: number,
    pitch: number,
): MidiSelectionAnchor {
    return { key: notes[index] ? noteKey(notes, index) : null, sec, pitch };
}

/** 由“点击空白”产出锚点（只有内容点）。 */
export function anchorFromPoint(sec: number, pitch: number): MidiSelectionAnchor {
    return { key: null, sec, pitch };
}

/**
 * 普通点击 / Ctrl 点击的选择结果。
 *
 * - Ctrl：切换该音符（在集合里就去掉，不在就加入）；
 * - 普通：若点中的音符**已在**多选里，保留整组（准备整组拖动）；否则只选它。
 *
 * 【为什么普通点击不总是收敛为单选】DAW 的“抓住多选里的一个拖动整组”必须成立。
 * 收敛发生在**拖拽真的开始**时（见 shouldCollapseSelectionOnDrag），而不是按下时。
 */
export function applyClickSelection(args: {
    readonly notes: readonly MidiNote[];
    readonly selection: ReadonlySet<string>;
    readonly index: number;
    readonly mods: MidiSelectionModifierState;
}): { selection: Set<string>; intentional: boolean } {
    const key = noteKey(args.notes, args.index);
    const next = new Set(args.selection);
    if (args.mods.multiSelectToggleActive) {
        if (next.has(key)) next.delete(key);
        else next.add(key);
        return { selection: next, intentional: true };
    }
    if (next.has(key)) return { selection: next, intentional: true };
    return { selection: new Set([key]), intentional: false };
}

/**
 * Shift 点击 / Shift 拖拽起点的**范围选择**。
 *
 * 矩形 = “时间 × 音高”，对应 Clip 的“时间 × 轨道”。结果**替换**当前选择
 * （与 Clip 的 Shift 范围选择一致，不是追加）。
 */
export function applyRangeSelection(args: {
    readonly notes: readonly MidiNote[];
    readonly anchor: MidiSelectionAnchor;
    readonly targetSec: number;
    readonly targetPitch: number;
}): { selection: Set<string>; indices: number[] } {
    const startSec = Math.min(args.anchor.sec, args.targetSec);
    const endSec = Math.max(args.anchor.sec, args.targetSec);
    const lowPitch = Math.min(args.anchor.pitch, args.targetPitch);
    const highPitch = Math.max(args.anchor.pitch, args.targetPitch);
    const indices: number[] = [];
    for (let index = 0; index < args.notes.length; index += 1) {
        const note = args.notes[index]!;
        if (note.endSec < startSec || note.startSec > endSec) continue;
        if (note.note + 1 <= lowPitch || note.note >= highPitch) continue;
        indices.push(index);
    }
    const selection = new Set<string>();
    for (const index of indices) selection.add(noteKey(args.notes, index));
    return { selection, indices };
}

/**
 * 拖拽起手是否要把“陈旧多选”收敛成只拖抓住的那一枚。
 *
 * 判据与 Clip 的 `shouldCollapseStaleSelectionOnDrag` 同构：
 * - 选区 > 1；
 * - 拖动是**用户显式**选择产生的（Ctrl / 框选）时保留整组；
 * - 由动作填充（粘贴 / 导入 / 全选）产生的多选，抓住其中一个拖动只移动它；
 * - 按住复制修饰键时一律保留整组（用户明确要复制这一批）。
 */
export function shouldCollapseSelectionOnDrag(args: {
    readonly selectionSize: number;
    readonly intentional: boolean;
    readonly anchorInSelection: boolean;
    readonly copyModifier: boolean;
}): boolean {
    if (args.selectionSize <= 1) return false;
    if (args.copyModifier) return false;
    if (!args.anchorInSelection) return true;
    return !args.intentional;
}

/**
 * 把“旧的选区键集合”映射到“新音符表”上（撤销/重读之后用）。
 *
 * 按值键 + 序号重新计算：新表里存在同名键才保留。被撤销删掉的音符因此自然掉出
 * 选区，而不是把选区指向别的音符。
 */
export function remapSelection(
    notes: readonly MidiNote[],
    selection: ReadonlySet<string>,
): Set<string> {
    if (selection.size === 0) return new Set<string>();
    const present = new Set<string>();
    for (let index = 0; index < notes.length; index += 1) present.add(noteKey(notes, index));
    const out = new Set<string>();
    for (const key of selection) if (present.has(key)) out.add(key);
    return out;
}

/**
 * 框选提交时的选区合并（replace / add / toggle）。
 *
 * 【为什么单独成函数】它是框选唯一有语义的部分：预览只算下标，松手时把下标转成
 * key 再按修饰键合并。把它写成纯函数，三种模式就能直接用单测钉住，而不是靠
 * 手点（旧实现的 toggle 在"先加后删"顺序上有过两次来回）。
 */
export function mergeMarqueeSelection(args: {
    readonly originSelection: ReadonlySet<string>;
    readonly hitKeys: ReadonlySet<string>;
    readonly mode: "replace" | "add" | "toggle";
}): Set<string> {
    if (args.mode === "replace") return new Set(args.hitKeys);
    const next = new Set(args.originSelection);
    if (args.mode === "add") {
        for (const key of args.hitKeys) next.add(key);
        return next;
    }
    for (const key of args.hitKeys) {
        if (next.has(key)) next.delete(key);
        else next.add(key);
    }
    return next;
}
