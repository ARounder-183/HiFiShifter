import type { ClipInfo } from "../session/sessionTypes";
import { clampPitch, type MidiNote } from "./types";
import { resolveMidiClipWindow, projectToSource as windowProjectToSource } from "./itemWindow";
import type { MidiMusicalGrid } from "./musicalGrid";

/**
 * 量化（起点 / 终点 / 两端），带强度。
 *
 * 【为什么收一个网格而不是一个步长】Swing 与 Tempo Map 下"最近的格"不是
 * `round(sec / gridSec) * gridSec`。量化必须与显示网格、拖拽吸附同一份（I18），
 * 否则"看着在格上、量化完跑掉"。
 */
export function quantizeNotesLocal(args: {
    notes: readonly MidiNote[];
    indices: readonly number[];
    grid: MidiMusicalGrid;
    strength: number;
    target: "start" | "end" | "both";
}): MidiNote[] {
    const selected = new Set(args.indices);
    const strength = Math.max(0, Math.min(1, args.strength));
    return args.notes.map((note, index) => {
        if (!selected.has(index)) return note;
        const start =
            args.target === "end"
                ? note.startSec
                : note.startSec + (args.grid.snapSec(note.startSec) - note.startSec) * strength;
        const end =
            args.target === "start"
                ? note.endSec
                : note.endSec + (args.grid.snapSec(note.endSec) - note.endSec) * strength;
        return {
            ...note,
            startSec: Math.max(0, start),
            endSec: Math.max(Math.max(0, start) + 1e-4, end),
        };
    });
}

export function transposeNotesLocal(
    notes: readonly MidiNote[],
    indices: readonly number[],
    semitones: number,
): MidiNote[] | null {
    const selected = new Set(indices);
    for (const index of selected) {
        const value = notes[index]!.note + semitones;
        if (value < 0 || value > 127) return null;
    }
    return notes.map((note, index) =>
        selected.has(index) ? { ...note, note: note.note + semitones } : note,
    );
}

export function legatoNotesLocal(args: {
    notes: readonly MidiNote[];
    indices: readonly number[];
    mode: "next" | "overlap" | "fixed";
    overlapSec: number;
    fixedSec: number;
}): MidiNote[] {
    const starts = args.notes.map((note) => note.startSec).sort((a, b) => a - b);
    const selected = new Set(args.indices);
    return args.notes.map((note, index) => {
        if (!selected.has(index)) return note;
        if (args.mode === "fixed")
            return { ...note, endSec: note.startSec + Math.max(1e-3, args.fixedSec) };
        const next = starts.find((value) => value > note.startSec + 1e-9);
        if (next == null) return note;
        const end = args.mode === "overlap" ? next + Math.max(0, args.overlapSec) : next;
        return { ...note, endSec: Math.max(note.startSec + 1e-4, end) };
    });
}

/**
 * @deprecated 用 `itemWindow.resolveMidiClipWindow`。保留这个薄包装只为让没有消费
 * 窗口的旧调用点在迁移期继续编译；产品代码不得新增调用。
 */
export function clipSourceWindow(clip: ClipInfo): { startSec: number; endSec: number } {
    const window = resolveMidiClipWindow(clip);
    return { startSec: window.sourceStartSec, endSec: window.sourceEndSec };
}

/** 工程时间 → 源域时间（走唯一窗口翻译层）。 */
export function projectToSource(clip: ClipInfo, projectSec: number): number | null {
    return windowProjectToSource(resolveMidiClipWindow(clip), projectSec);
}

/** 选中音符 → 以最早起点为 0 的剪贴板快照（跨片段粘贴时保持内部相对位置）。 */
export function copyNotesRelative(
    notes: readonly MidiNote[],
    indices: readonly number[],
): MidiNote[] {
    const picked = [...new Set(indices)]
        .sort((a, b) => a - b)
        .map((index) => notes[index])
        .filter((note): note is MidiNote => note != null);
    if (picked.length === 0) return [];
    const base = Math.min(...picked.map((note) => note.startSec));
    return picked.map((note) => ({
        ...note,
        startSec: note.startSec - base,
        endSec: note.endSec - base,
    }));
}

/** 剪贴板快照 → 落到时间轴 atSec 处的一组新音符。 */
export function pasteNotesRelative(clipboard: readonly MidiNote[], atSec: number): MidiNote[] {
    const base = Number.isFinite(atSec) ? Math.max(0, atSec) : 0;
    return clipboard.map((note) => ({
        ...note,
        startSec: note.startSec + base,
        endSec: note.endSec + base,
    }));
}

/** 复制选中音符并整体后移 offsetSec（少于 1ms 时按 1ms 处理）。 */
export function duplicateNotes(
    notes: readonly MidiNote[],
    indices: readonly number[],
    offsetSec: number,
): MidiNote[] {
    const offset = Math.max(1e-3, Number.isFinite(offsetSec) ? offsetSec : 0);
    // 【为什么不复用 copyNotesRelative】那条路会把最早起点归零（跨片段粘贴需要），
    // 而"重复"必须保留原件的时间位置 —— 归零后再平移会把整批副本拖回片段开头。
    return [...new Set(indices)]
        .sort((a, b) => a - b)
        .map((index) => notes[index])
        .filter((note): note is MidiNote => note != null)
        .map((note) => ({
            ...note,
            startSec: note.startSec + offset,
            endSec: note.endSec + offset,
        }));
}

/**
 * 选中集合整体微移：时间按 deltaSec、音高按 deltaPitch（半音）。
 *
 * 任一枚音符移出 0..127 时返回 null —— 调用方据此拒绝整批操作，
 * 而不是把越界的那一枚夹到边上（那会让和弦变形）。
 */
export function nudgeNotes(
    notes: readonly MidiNote[],
    indices: readonly number[],
    deltaSec: number,
    deltaPitch: number,
): MidiNote[] | null {
    const selected = new Set(indices);
    const step = Number.isFinite(deltaSec) ? deltaSec : 0;
    const pitchStep = Number.isFinite(deltaPitch) ? deltaPitch : 0;
    for (const index of selected) {
        const note = notes[index];
        if (!note) continue;
        const pitch = note.note + pitchStep;
        if (pitch < 0 || pitch > 127) return null;
    }
    return notes.map((note, index) => {
        if (!selected.has(index)) return note;
        const start = Math.max(0, note.startSec + step);
        return {
            ...note,
            startSec: start,
            endSec: Math.max(start + 1e-4, note.endSec + step),
            note: clampPitch(note.note + pitchStep),
        };
    });
}

/**
 * 在 `atSec` 处切开选中的音符（跨越切点的那些）。
 *
 * 只切**真正被跨过**的音符：起点早于切点、终点晚于切点。正好落在切点上或
 * 完全不跨的保持原样 —— 否则一次"在播放头处分割"会把整段都切成零长度碎片。
 */
export function splitNotesAt(
    notes: readonly MidiNote[],
    indices: readonly number[],
    atSec: number,
): { updates: Array<{ index: number; note: MidiNote }>; inserts: MidiNote[] } {
    const selected = new Set(indices);
    const updates: Array<{ index: number; note: MidiNote }> = [];
    const inserts: MidiNote[] = [];
    if (!Number.isFinite(atSec)) return { updates, inserts };
    notes.forEach((note, index) => {
        if (!selected.has(index)) return;
        if (!(atSec > note.startSec + 1e-4 && atSec < note.endSec - 1e-4)) return;
        updates.push({ index, note: { ...note, endSec: atSec } });
        inserts.push({ ...note, startSec: atSec });
    });
    return { updates, inserts };
}

/**
 * 把选中的同音高音符并成一枚（覆盖它们合起来的时间跨度）。
 *
 * 【为什么要求同音高】合并不同音高会把两个音压成一个 —— 那不是在"合并"，
 * 是在**丢音**。跨音高的合并返回 null，由调用方给出明确的拒绝。
 */
export function joinNotes(
    notes: readonly MidiNote[],
    indices: readonly number[],
): { notes: MidiNote[]; selection: number[] } | null {
    const picked = [...new Set(indices)]
        .filter((index) => notes[index] != null)
        .sort((a, b) => a - b);
    if (picked.length < 2) return null;
    const pitches = new Set(picked.map((index) => Math.round(notes[index]!.note)));
    if (pitches.size > 1) return null;
    const keep = picked[0]!;
    const start = Math.min(...picked.map((index) => notes[index]!.startSec));
    const end = Math.max(...picked.map((index) => notes[index]!.endSec));
    const merged: MidiNote = { ...notes[keep]!, startSec: start, endSec: end };
    const removed = new Set(picked.slice(1));
    const out: MidiNote[] = [];
    notes.forEach((note, index) => {
        if (index === keep) {
            out.push(merged);
            return;
        }
        if (removed.has(index)) return;
        out.push(note);
    });
    // 被删掉的下标都大于 keep（picked 已排序），所以合并后的音符仍停在 keep 位。
    return { notes: out, selection: [keep] };
}
