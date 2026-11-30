/**
 * MIDI 音符编辑器的手势状态机（纯逻辑，node 可测）。
 *
 * # 这一层为什么不碰 React
 *
 * "拖动 30 像素之后音符应该在哪"是一个**纯函数问题**：给定手势起点时的快照、
 * 选中的下标、指针位移与网格，答案唯一。把它写成纯函数之后：
 * - 手势中途的每一帧都只是重算一次，不需要维护增量状态（增量状态是"累积误差"
 *   与"取消后回不到原样"的根源）；
 * - 取消（Esc / pointercancel / 失焦）只需要丢弃 draft，不需要"撤销刚才那些增量"；
 * - 单测可以逐条钉住"和弦不变形""整组停而不是逐个夹紧"这类语义。
 *
 * # 三条语义（都有单测）
 *
 * 1. **吸附作用在主音符上**。多选拖动时若每个音符各自吸附，和弦会被压扁
 *    （不同起点吸附到不同格点）。这里只对**主音符**（选区里最早开始的那一枚）
 *    求吸附后的位移，其余音符沿用同一个位移。
 * 2. **边界是"整组停"**。任一音符越界时整组停在该方向上，而不是逐个夹到边上 ——
 *    后者会让和弦变形，且用户无法理解"为什么这个音没动"。
 * 3. **写入路径整数化**。`note` 只在这里被 `Math.round`，读取侧一律保留连续值
 *    （见 midiViewport 的说明）。
 */

import {
    clampPitch,
    fromBackendNote,
    toBackendNote,
    type MidiEditOp,
    type MidiNote,
} from "../../../features/midiEditor/types";
import { snapSec } from "../../../features/midiEditor/midiEditorModel";

/** lane 类型：**同一时刻只有一条**（三条叠起来正是"吃掉半个面板"的来源之一）。 */
export type MidiLaneKind = "none" | "velocity" | "expression";

/** lane 清单（运行时常量）。 */
export const MIDI_LANE_KINDS: readonly MidiLaneKind[] = ["none", "velocity", "expression"];

/** 一次拖动要改哪些字段：时间位移与音高位移。 */
export interface MidiDragPlan {
    readonly notes: MidiNote[];
    readonly deltaSec: number;
    readonly deltaPitch: number;
}

/**
 * 音符的最小长度。
 *
 * `max(5ms, gridSec / 8)`：5ms 保证 1px 也能拖出可见长度，`gridSec / 8`
 * 保证在高缩放下细网格（1/64）不会因为浮点抖动而反复被判成"零长度"。
 */
export function minNoteLengthSec(gridSec: number): number {
    const grid = Number.isFinite(gridSec) && gridSec > 0 ? gridSec : 0;
    return Math.max(0.005, grid / 8);
}

/** 把一组下标归一为去重、升序、只含合法下标的数组。 */
export function normalizeIndices(indices: readonly number[], length: number): number[] {
    const out: number[] = [];
    const seen = new Set<number>();
    for (const index of indices) {
        if (!Number.isInteger(index) || index < 0 || index >= length) continue;
        if (seen.has(index)) continue;
        seen.add(index);
        out.push(index);
    }
    out.sort((a, b) => a - b);
    return out;
}

/**
 * 音符的**值键**：起点 + 终点 + 音高 + 通道（不含序号）。
 *
 * 它单独存在只为两件事：判断“两枚音符是否逐字段相同”，以及作为 noteKey 的前缀。
 * **不要**直接拿它当选区身份 —— 完全重复的两枚音符会共用一个键（见 noteKey）。
 */
export function noteId(note: {
    readonly startSec: number;
    readonly endSec: number;
    readonly note: number;
    readonly channel: number;
}): string {
    const fixed = (value: number) => (Number.isFinite(value) ? value.toFixed(6) : "0.000000");
    return `${fixed(note.startSec)}:${fixed(note.endSec)}:${Math.round(note.note)}:${Math.round(note.channel)}`;
}

/**
 * 音符的**选区身份键**：值键 + 同值出现序号。
 *
 * # 为什么需要序号
 *
 * 旧实现直接用值键当身份。两枚**逐字段相同**的音符（同一网格位置叠了两笔）因此
 * 共用一个键，于是“选中其中一枚”看起来像两枚都被选中，删除时按身份找到的也是
 * 第一枚 —— 用户根本无法单独处理第二枚。
 *
 * 序号 = “在排序后的音符表里，这个值键第几次出现”。它满足三条要求：
 * 1. **稳定**：同一份音符表里，同一个下标永远得到同一个键；
 * 2. **可区分**：同值音符按出现顺序拿到 #0 / #1 / …；
 * 3. **无需协议变更**：后端编辑 op 仍按下标，工程文件与插件状态都不受影响。
 *
 * # 交换律的边界
 *
 * 删除 #0 之后 #1 会变成 #0 —— 这正是“值 + 序号”语义的必然结果：剩下的那一枚
 * 现在就是该值的第一枚。选区按“值 + 序号”收敛时因此不会指错（它指的仍是
 * “这个值的第 0 枚”，而不是某个具体对象）。
 *
 * @param notes 已按 (起点, 音高, 通道) 稳定排序的音符表。
 * @param index 目标音符在表里的下标。
 */
export function noteKey(notes: readonly MidiNote[], index: number): string {
    const target = notes[index];
    if (!target) return "";
    const base = noteId(target);
    let occurrence = 0;
    for (let i = 0; i < index; i += 1) {
        const other = notes[i];
        if (other && noteId(other) === base) occurrence += 1;
    }
    return base + "#" + String(occurrence);
}

/** 建立"身份键 → 下标"的映射（每次快照刷新重建）。 */
export function buildNoteIndex(notes: readonly MidiNote[]): Map<string, number> {
    const map = new Map<string, number>();
    notes.forEach((_note, index) => {
        // noteKey 已按“值 + 同值序号”区分重复音符，因此这里不再需要“保留第一个”。
        map.set(noteKey(notes, index), index);
    });
    return map;
}

/** 选区（身份键集合）→ 下标数组（升序、已过滤失效项）。 */
export function selectionToIndices(
    notes: readonly MidiNote[],
    selection: ReadonlySet<string>,
): number[] {
    if (selection.size === 0) return [];
    const out: number[] = [];
    for (let index = 0; index < notes.length; index += 1) {
        if (selection.has(noteKey(notes, index))) out.push(index);
    }
    return out;
}

/** 下标数组 → 选区（身份键集合）。 */
export function indicesToSelection(
    notes: readonly MidiNote[],
    indices: readonly number[],
): Set<string> {
    const out = new Set<string>();
    for (const index of indices) {
        if (notes[index]) out.add(noteKey(notes, index));
    }
    return out;
}

/** 主音符：选区里最早开始的那一枚（同起点时取下标最小者）。 */
export function primaryIndexOf(notes: readonly MidiNote[], indices: readonly number[]): number {
    let best = -1;
    for (const index of indices) {
        const note = notes[index];
        if (!note) continue;
        if (best < 0) {
            best = index;
            continue;
        }
        const current = notes[best]!;
        if (note.startSec < current.startSec - 1e-9) best = index;
    }
    return best >= 0 ? best : (indices[0] ?? -1);
}

/** 一组音符的纵向范围（用于"整组停"的边界夹紧）。 */
function pitchRange(
    notes: readonly MidiNote[],
    indices: readonly number[],
): { min: number; max: number } {
    let min = Infinity;
    let max = -Infinity;
    for (const index of indices) {
        const note = notes[index];
        if (!note) continue;
        min = Math.min(min, note.note);
        max = Math.max(max, note.note);
    }
    return { min: Number.isFinite(min) ? min : 0, max: Number.isFinite(max) ? max : 0 };
}

/** 一组音符里最早的起点（用于"整组停"的边界夹紧）。 */
function earliestStart(notes: readonly MidiNote[], indices: readonly number[]): number {
    let min = Infinity;
    for (const index of indices) {
        const note = notes[index];
        if (note) min = Math.min(min, note.startSec);
    }
    return Number.isFinite(min) ? min : 0;
}

/**
 * 拖动（移动）的落点。
 *
 * @returns 新数组；没有可移动的音符时返回 `null`。
 */
export function planMoveNotes(args: {
    readonly base: readonly MidiNote[];
    readonly indices: readonly number[];
    readonly primaryIndex: number;
    readonly dxPx: number;
    readonly dyPx: number;
    readonly pxPerSec: number;
    readonly rowHeightPx: number;
    readonly gridSec: number;
    readonly snapEnabled: boolean;
}): MidiDragPlan | null {
    const indices = normalizeIndices(args.indices, args.base.length);
    if (indices.length === 0) return null;
    const primary = args.base[args.primaryIndex] ?? args.base[indices[0]!]!;
    const pxPerSec = Number.isFinite(args.pxPerSec) && args.pxPerSec > 0 ? args.pxPerSec : 1;
    const rowHeight =
        Number.isFinite(args.rowHeightPx) && args.rowHeightPx > 0 ? args.rowHeightPx : 1;

    const rawSec = (Number.isFinite(args.dxPx) ? args.dxPx : 0) / pxPerSec;
    const targetStart = primary.startSec + rawSec;
    const snapped =
        args.snapEnabled && args.gridSec > 1e-9 ? snapSec(targetStart, args.gridSec) : targetStart;
    let deltaSec = snapped - primary.startSec;
    // 整组停：任一音符越界就整体停在边界上（不逐个夹紧）。
    const minStart = earliestStart(args.base, indices);
    if (minStart + deltaSec < 0) deltaSec = -minStart;

    const rawPitch = -(Number.isFinite(args.dyPx) ? args.dyPx : 0) / rowHeight;
    let deltaPitch = Math.round(rawPitch);
    const range = pitchRange(args.base, indices);
    if (range.max + deltaPitch > 127) deltaPitch = 127 - range.max;
    if (range.min + deltaPitch < 0) deltaPitch = -range.min;

    const selected = new Set(indices);
    const notes = args.base.map((note, index) => {
        if (!selected.has(index)) return note;
        const startSec = Math.max(0, note.startSec + deltaSec);
        return {
            ...note,
            startSec,
            endSec: Math.max(startSec + 1e-4, note.endSec + deltaSec),
            note: clampPitch(Math.round(note.note + deltaPitch)),
        };
    });
    return { notes, deltaSec, deltaPitch };
}

/**
 * 边缘拉伸的落点。
 *
 * 多选时只按**主音符**的位移拉伸整组（批量"各自拉伸到不同长度"是另一个命令，
 * 不在 MVP 内）；每个音符各自夹到最小长度，避免负长度。
 */
export function planResizeNotes(args: {
    readonly base: readonly MidiNote[];
    readonly indices: readonly number[];
    readonly primaryIndex: number;
    readonly edge: "left" | "right";
    readonly dxPx: number;
    readonly pxPerSec: number;
    readonly gridSec: number;
    readonly snapEnabled: boolean;
}): MidiDragPlan | null {
    const indices = normalizeIndices(args.indices, args.base.length);
    if (indices.length === 0) return null;
    const primary = args.base[args.primaryIndex] ?? args.base[indices[0]!]!;
    const pxPerSec = Number.isFinite(args.pxPerSec) && args.pxPerSec > 0 ? args.pxPerSec : 1;
    const rawSec = (Number.isFinite(args.dxPx) ? args.dxPx : 0) / pxPerSec;
    const edgeSec = args.edge === "left" ? primary.startSec : primary.endSec;
    const target = edgeSec + rawSec;
    const snapped =
        args.snapEnabled && args.gridSec > 1e-9 ? snapSec(target, args.gridSec) : target;
    const deltaSec = snapped - edgeSec;
    const minLength = minNoteLengthSec(args.gridSec);

    const selected = new Set(indices);
    const notes = args.base.map((note, index) => {
        if (!selected.has(index)) return note;
        if (args.edge === "left") {
            const startSec = Math.max(
                0,
                Math.min(note.endSec - minLength, note.startSec + deltaSec),
            );
            return { ...note, startSec };
        }
        const endSec = Math.max(note.startSec + minLength, note.endSec + deltaSec);
        return { ...note, endSec };
    });
    return { notes, deltaSec, deltaPitch: 0 };
}

/** 绘制工具的落点（长度默认一个网格步长）。 */
export function planDrawNote(args: {
    readonly startSec: number;
    readonly endSec?: number;
    readonly pitch: number;
    readonly gridSec: number;
    readonly velocity: number;
    readonly channel: number;
    readonly snapEnabled: boolean;
}): MidiNote {
    const grid = Number.isFinite(args.gridSec) && args.gridSec > 0 ? args.gridSec : 0.25;
    const snap = (value: number) =>
        args.snapEnabled ? snapSec(value, grid) : Math.max(0, Number.isFinite(value) ? value : 0);
    const startSec = snap(args.startSec);
    const rawEnd = args.endSec == null ? startSec + grid : snap(args.endSec);
    const endSec = Math.max(startSec + minNoteLengthSec(grid), rawEnd);
    return {
        startSec,
        endSec,
        note: clampPitch(Math.round(Number.isFinite(args.pitch) ? args.pitch : 60)),
        velocity: Math.max(0, Math.min(127, Math.round(args.velocity))),
        channel: Math.max(0, Math.min(15, Math.round(args.channel))),
        muted: false,
        releaseVelocity: 0,
    };
}

/** 绘制工具拖长时的落点（起点不变，只改终点）。 */
export function planDrawResize(
    note: MidiNote,
    endSec: number,
    gridSec: number,
    snapEnabled: boolean,
): MidiNote {
    const grid = Number.isFinite(gridSec) && gridSec > 0 ? gridSec : 0.25;
    const target = snapEnabled ? snapSec(endSec, grid) : Math.max(0, endSec);
    return { ...note, endSec: Math.max(note.startSec + minNoteLengthSec(grid), target) };
}

/**
 * 力度改动。
 *
 * `relative` = true 时按**相对增量**同步整组（保持原来的力度差），否则整组设为同值。
 */
export function planVelocity(args: {
    readonly base: readonly MidiNote[];
    readonly indices: readonly number[];
    readonly primaryIndex: number;
    readonly value: number;
    readonly relative: boolean;
}): MidiNote[] {
    const indices = normalizeIndices(args.indices, args.base.length);
    if (indices.length === 0) return args.base.slice();
    const target = Math.max(0, Math.min(127, Math.round(args.value)));
    const primary = args.base[args.primaryIndex] ?? args.base[indices[0]!]!;
    const delta = args.relative ? target - primary.velocity : 0;
    const selected = new Set(indices);
    return args.base.map((note, index) => {
        if (!selected.has(index)) return note;
        const velocity = args.relative
            ? Math.max(0, Math.min(127, Math.round(note.velocity + delta)))
            : target;
        return note.velocity === velocity ? note : { ...note, velocity };
    });
}

/**
 * 擦除：把一个下标加进"已删除"集合。
 *
 * 去重是必需的 —— 指针在同一个音符上抖动会连续触发多次 move，
 * 不去重就会把同一个下标塞进去好几次（提交时内核会拒绝重复删除）。
 *
 * @returns 集合是否发生变化（`false` = 已经删过，调用方可以跳过重绘）。
 */
export function addErasedIndex(target: Set<number>, index: number): boolean {
    if (!Number.isInteger(index) || index < 0) return false;
    if (target.has(index)) return false;
    target.add(index);
    return true;
}

/** 复制拖动：返回"要插入的副本"（原音符保持不动）。 */
export function planCopyMoveNotes(args: {
    readonly base: readonly MidiNote[];
    readonly indices: readonly number[];
    readonly primaryIndex: number;
    readonly dxPx: number;
    readonly dyPx: number;
    readonly pxPerSec: number;
    readonly rowHeightPx: number;
    readonly gridSec: number;
    readonly snapEnabled: boolean;
}): MidiNote[] {
    const plan = planMoveNotes(args);
    if (!plan) return [];
    const out: MidiNote[] = [];
    for (const index of normalizeIndices(args.indices, args.base.length)) {
        out.push(plan.notes[index]!);
    }
    return out;
}

/**
 * 框选矩形在**内容坐标**里的归一化。
 *
 * 【为什么不是像素】框选的锚点属于内容：滚动只改变它的屏幕投影，不改变它指向的
 * 那一刻。旧实现存视口坐标，于是“拖到边缘自动滚屏”时锚点留在屏幕上不动，框看
 * 起来不跟时间轴走（见计划 §1.6）。
 */
export function normalizeContentRect(
    a: { readonly sec: number; readonly pitch: number },
    b: { readonly sec: number; readonly pitch: number },
): { startSec: number; endSec: number; lowPitch: number; highPitch: number } {
    return {
        startSec: Math.min(a.sec, b.sec),
        endSec: Math.max(a.sec, b.sec),
        lowPitch: Math.min(a.pitch, b.pitch),
        highPitch: Math.max(a.pitch, b.pitch),
    };
}

/**
 * 把"改完之后的编辑补丁"在本地套用一遍（乐观层用）。
 *
 * 【为什么需要】手势松手到 IPC ack 之间，画布必须画**改完之后**的样子。若只有
 * ops、没有本地结果，就只能先清掉草稿回到旧快照 —— 用户看到的正是"先闪回原位、
 * 再跳到新位置"（见计划 §1.4）。
 *
 * 返回 null = 含未知 op（本地不敢猜）。调用方应当退回“等 ack 再重读”，
 * 而不是画一个猜出来的结果。
 */
export function applyMidiOpsLocally(
    base: readonly MidiNote[],
    ops: readonly MidiEditOp[],
): MidiNote[] | null {
    let notes: MidiNote[] = [...base];
    for (const op of ops) {
        switch (op.type) {
            case "replace_notes":
                notes = op.notes.map(fromBackendNote);
                break;
            case "update_notes": {
                const next = [...notes];
                for (const update of op.updates) {
                    if (update.index < 0 || update.index >= next.length) return null;
                    next[update.index] = fromBackendNote(update.note);
                }
                notes = next;
                break;
            }
            case "insert_notes":
                notes = [...notes, ...op.notes.map(fromBackendNote)];
                break;
            case "remove_notes": {
                const drop = new Set(op.indices);
                notes = notes.filter((_note, index) => !drop.has(index));
                break;
            }
            case "set_length":
                break;
            default:
                return null;
        }
    }
    return notes;
}

/** 两枚音符是否在"会写进后端"的字段上不同。 */
export function notesDiffer(a: MidiNote | undefined, b: MidiNote | undefined): boolean {
    if (!a || !b) return a !== b;
    return (
        Math.abs(a.startSec - b.startSec) > 1e-9 ||
        Math.abs(a.endSec - b.endSec) > 1e-9 ||
        Math.round(a.note) !== Math.round(b.note) ||
        Math.round(a.velocity) !== Math.round(b.velocity) ||
        Math.round(a.channel) !== Math.round(b.channel) ||
        a.muted !== b.muted ||
        Math.round(a.releaseVelocity) !== Math.round(b.releaseVelocity)
    );
}

/** 变更过的音符（`update_notes` 的载荷）。 */
export function diffNoteUpdates(
    base: readonly MidiNote[],
    next: readonly MidiNote[],
): Array<{ index: number; note: MidiNote }> {
    const updates: Array<{ index: number; note: MidiNote }> = [];
    const count = Math.min(base.length, next.length);
    for (let index = 0; index < count; index += 1) {
        if (notesDiffer(base[index], next[index])) {
            updates.push({ index, note: next[index]! });
        }
    }
    return updates;
}

/**
 * 把"改完之后的整份音符表"翻译成**最小**编辑补丁。
 *
 * 【为什么不能一律 replace_notes】1000 个音符时一次提交要序列化 1000 个对象，
 * 而实际改动常常只有一两个。长度不变时只发改动过的 `update_notes`；
 * 只有长度真的变了（插入 / 删除 / 合并）才退回 `replace_notes`。
 */
export function buildOpsForNextNotes(
    base: readonly MidiNote[],
    next: readonly MidiNote[],
): MidiEditOp[] {
    if (next.length !== base.length) {
        return [{ type: "replace_notes", notes: next.map(toBackendNote) }];
    }
    const updates = diffNoteUpdates(base, next);
    if (updates.length === 0) return [];
    return [
        {
            type: "update_notes",
            updates: updates.map((entry) => ({
                index: entry.index,
                note: toBackendNote(entry.note),
            })),
        },
    ];
}
