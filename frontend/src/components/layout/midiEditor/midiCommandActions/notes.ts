/**
 * 音符编辑：剪贴板、结构（拆分 / 合并）、导入、微移、长度工具。
 *
 * 这一族改的是**音符表本身**，因此它们全部经由 `commitNotes` 提交，一次操作 = 一个撤销步。
 */
import { writeNoteClipboard } from "../../../../features/midiEditor/noteClipboard";
import { coreApi } from "../../../../services/api/core";
import { paramsApi } from "../../../../services/api/params";
import {
    copyNotesRelative,
    duplicateNotes,
    joinNotes,
    nudgeNotes,
    pasteNotesRelative,
    splitNotesAt,
} from "../../../../features/midiEditor/midiEditorModel";
import { projectToSourceInClip } from "../../../../features/timeline/clipConsumption";
import {
    normalizeMidiTakeSnapshot,
    toBackendNote,
    type MidiEditOp,
    type MidiNote,
} from "../../../../features/midiEditor/types";
import {
    applyMidiOpsLocally,
    lengthToNextNote,
    minNoteLengthSec,
    planDrawNote,
} from "../midiEditorState";
import { selectableIndices } from "../../../../features/midiEditor/selectionScope";
import { handleAt, type MidiNoteHandle } from "../midiNoteIdentity";
import { latchSnap, type MidiSnapLatch } from "../midiSnapLatch";
import { stretchNotes, type MidiTimeStretchAnchor } from "../midiTimeStretch";
import { midiNoteNavigationOrder, nextMidiNavigationIndex } from "../midiNoteNavigation";
import { pitchToY } from "../midiViewport";

import { commitNotes, insertNotesAt, pasteAnchorSec, type MidiCommandContext } from "./context";

export async function deleteSelected(ctx: MidiCommandContext) {
    const { commitOps, selectedIndices } = ctx;
    const indices = selectedIndices();
    if (indices.length === 0) return;
    await commitOps([{ type: "remove_notes", indices }], new Set());
}

export function copySelected(ctx: MidiCommandContext) {
    const { baseNotes, selectedIndices, showNotice, snapshotRef, t } = ctx;
    const clipboard = copyNotesRelative(baseNotes(), selectedIndices());
    if (clipboard.length === 0) return;
    /*
     * 【为什么写到模块级单例】剪贴板天然是进程内唯一的：两块 MIDI 面板必须共享，
     * 面板卸载也不该丢（见 `features/midiEditor/noteClipboard`）。
     */
    writeNoteClipboard({ notes: clipboard, sourceTakeId: snapshotRef.current?.takeId ?? null });
    showNotice(t("midi_copied"));
}

export async function cutSelected(ctx: MidiCommandContext) {
    const { commitOps, selectedIndices } = ctx;
    const indices = selectedIndices();
    if (indices.length === 0) return;
    copySelected(ctx);
    await commitOps([{ type: "remove_notes", indices }], new Set());
}

/**
 * 重复的两种落点（I310 的五条交互之一）。
 *
 * - `grid`：按**网格**走一格 —— 连按 Ctrl+D 建出一串等距音符，"等距"是网格；
 * - `span`：按**选区跨度**走 —— 复刻一段节奏型时它才是对的那个。
 *
 * 【为什么默认是 grid】旧实现只有 span：选区不必正好一小节时，连按 Ctrl+D 会
 * 越走越偏（每一份都按"我第一次选多宽"错开）。菜单里的「重复」也走 grid ——
 * 用户不会为了"复制到下一格"先去把选区拉成一整格。
 */
export type MidiDuplicateMode = "grid" | "span";

export async function duplicateSelected(ctx: MidiCommandContext, mode: MidiDuplicateMode = "grid") {
    const { baseNotes, grid, selectedIndices } = ctx;
    const indices = selectedIndices();
    if (indices.length === 0) return;
    const base = baseNotes();
    const picked = indices
        .map((index) => base[index])
        .filter((note): note is MidiNote => note != null);
    if (picked.length === 0) return;
    const first = Math.min(...picked.map((note) => note.startSec));
    /*
     * 步长取**选区起点那一秒**的网格：Tempo Map 与 Swing 下"一格"是逐段不同的，
     * 用 0 秒处的步长会让 4 秒之后的副本落在半格上。
     */
    const step = grid.stepSecAt(first);
    const span = Math.max(...picked.map((note) => note.endSec)) - first;
    // 零跨度选区（同一时刻的几枚音符）按一格后移，格来自音乐网格而不是秒数常量。
    await insertNotesAt(
        ctx,
        duplicateNotes(base, indices, mode === "span" && span > 1e-6 ? span : step),
    );
}

export async function stretchSelection(
    ctx: MidiCommandContext,
    percent: number,
    anchor: MidiTimeStretchAnchor,
) {
    const { baseNotes, grid, selectedIndices } = ctx;
    const indices = selectedIndices();
    if (indices.length === 0) return;
    const base = baseNotes();
    /*
     * 【最小长度按**选区起点**取，不是按 0 秒取】网格步长在 Tempo Map 下是位置的
     * 函数：4 秒处的一次变速之后，1/16 已经不是同一个秒数。用 0 秒处的步长去夹
     * 后段的音符，会把它们压到一段不该有的短长度上。
     */
    const anchorSec = indices.reduce(
        (min, index) => Math.min(min, base[index]?.startSec ?? Number.POSITIVE_INFINITY),
        Number.POSITIVE_INFINITY,
    );
    const next = stretchNotes({
        notes: base,
        indices,
        factor: percent / 100,
        anchor,
        gridSec: grid.minStepSecAt(Number.isFinite(anchorSec) ? anchorSec : 0),
        // 最小长度按**锚点**取：Tempo Map 下同一音乐时值在前后段长度不同。
        minLengthSecAt: (atSec) => minNoteLengthSec(grid.minStepSecAt(atSec)),
    });
    if (!next) return;
    await commitNotes(ctx, next, indices, "transform");
}

export async function nudgeSelected(ctx: MidiCommandContext, deltaSec: number, deltaPitch: number) {
    const { baseNotes, selectedIndices, showError, snapPitch, t } = ctx;
    const indices = selectedIndices();
    if (indices.length === 0) return;
    const base = baseNotes();
    /*
     * 音阶吸附也覆盖 ↑/↓ 的 nudge。
     *
     * 【为什么只处理 ±1 半音】八度 nudge（±12）永远是 ±12：音阶里的八度
     * 就是 12 个半音，把它"吸到音级"只会让它变成 11 或 13。而 ±1 半音
     * 的 nudge 在开启音阶吸附后应当落到**相邻音级**上 —— 否则用户看到的是
     * "吸附开了，但键盘仍然把它移到半音上"。
     *
     * 【为什么按主音符算位移】与拖动同一条规则：整组沿用同一个位移，
     * 和弦形状不变（见 `planMoveNotes` 的 `snapPitch`）。
     */
    let pitchDelta = deltaPitch;
    if (Math.abs(deltaPitch) === 1) {
        const primary = base[indices[0]!];
        if (primary) {
            const from = Math.round(primary.note);
            const to = Math.round(snapPitch(from + deltaPitch));
            pitchDelta = to - from;
        }
    }
    const next = nudgeNotes(base, indices, deltaSec, pitchDelta);
    if (!next) {
        showError(t("midi_transpose_out_of_range"));
        return;
    }
    await commitNotes(ctx, next, indices);
}

export async function splitAtPlayhead(ctx: MidiCommandContext) {
    const { baseNotes, commitOps, consumption, playheadSecRef, selectedIndices, snapshotRef } = ctx;
    const indices = selectedIndices();
    const current = snapshotRef.current;
    if (indices.length === 0 || !current) return;
    const placement = projectToSourceInClip(consumption, playheadSecRef.current);
    // 播放头不在本片段的播放窗口内 = 这个命令此刻无意义。菜单里它已经是灰的，
    // 快捷键走到这里则**静默不动** —— 不弹一句解释，也不遮挡画布。
    if (!placement) return;
    const at = placement.sourceSec;
    const base = baseNotes();
    const { updates, inserts } = splitNotesAt(base, indices, at);
    if (updates.length === 0) return;
    const ops: MidiEditOp[] = [
        {
            type: "update_notes",
            updates: updates.map((entry) => ({
                index: entry.index,
                note: toBackendNote(entry.note),
            })),
        },
    ];
    if (inserts.length > 0) {
        ops.push({ type: "insert_notes", notes: inserts.map(toBackendNote) });
    }
    const keep = new Set<MidiNoteHandle>();
    for (const entry of updates) {
        const after = applyMidiOpsLocally(base, [
            {
                type: "update_notes",
                updates: [{ index: entry.index, note: toBackendNote(entry.note) }],
            },
        ]);
        if (after) {
            const handle = handleAt(after, entry.index);
            if (handle) keep.add(handle);
        }
    }
    await commitOps(ops, keep);
}

export async function joinSelected(ctx: MidiCommandContext) {
    const { baseNotes, commitOps, selectedIndices } = ctx;
    const indices = selectedIndices();
    if (indices.length < 2) return;
    const merged = joinNotes(baseNotes(), indices);
    // 同上：选区里音高不一致时“连接音符”无意义，菜单里灰着，快捷键静默不动。
    if (!merged) return;
    const first = merged.selection[0]!;
    await commitOps(
        [{ type: "replace_notes", notes: merged.notes.map(toBackendNote) }],
        new Set(
            [handleAt(merged.notes, first)].filter(
                (entry): entry is MidiNoteHandle => entry != null,
            ),
        ),
    );
}

export function createNoteAt(
    ctx: MidiCommandContext,
    sec: number,
    pitch: number,
    endSec?: number,
    /** 按下时冻结的吸附判定；缺省时按当前设置现取（菜单 / 双击路径）。 */ latch?: MidiSnapLatch,
) {
    const { grid, midiSettings, noteLengthGrid, snapEnabled } = ctx;
    const anchorLatch = latch ?? latchSnap({ grid, snapEnabled, noSnapModifier: false });
    return planDrawNote({
        anchorSec: sec,
        anchorLatch,
        endSec,
        endLatch: anchorLatch,
        pitch,
        grid,
        lengthGrid: noteLengthGrid,
        velocity: midiSettings.defaultVelocity,
        channel: midiSettings.defaultChannel,
        snapPitch: ctx.snapPitch,
    });
}

export function selectAdjacentNote(ctx: MidiCommandContext, direction: 1 | -1) {
    const { applySelectionIndices, baseNotes, readViewport, selectedIndices, viewportRef } = ctx;
    const base = baseNotes();
    if (base.length === 0) return;
    const order = midiNoteNavigationOrder(base);
    const index = nextMidiNavigationIndex(order, new Set(selectedIndices()), direction);
    if (index == null) return;
    applySelectionIndices([index], true);
    const view = readViewport();
    const note = base[index]!;
    const targetX = note.startSec * view.pxPerSec;
    const margin = Math.min(48, view.viewportWidthPx * 0.1);
    if (
        targetX < view.scrollLeftPx + margin ||
        targetX > view.scrollLeftPx + view.viewportWidthPx - margin
    ) {
        viewportRef.current.scrollToPx(Math.max(0, targetX - margin), view.scrollTopPx);
    }
    const targetY = pitchToY(view, note.note);
    if (targetY < 0 || targetY > view.viewportHeightPx) {
        viewportRef.current.centerOnPitch(note.note);
    }
}

export async function pasteFromSmf(ctx: MidiCommandContext) {
    const { clip, editorBpm, showError, showNotice, t, takeId } = ctx;
    const result = await paramsApi.pasteMidiNotes(editorBpm);
    if (!result?.ok || !result.data) {
        if (result?.error === "midi_smf_empty") showNotice(t("midi_smf_empty"));
        else if (result?.error) showError(t("midi_smf_empty"), result.error);
        return;
    }
    const snapshot = normalizeMidiTakeSnapshot({
        clipId: clip?.id ?? "",
        takeId,
        contentHash: "",
        data: result.data,
    });
    await insertNotesAt(ctx, pasteNotesRelative(snapshot.data.notes, pasteAnchorSec(ctx)));
}

/**
 * 从文件导入 MIDI 到**当前 take**（M-03）。
 *
 * 【为什么与 `pasteFromSmf` 分开】后者读的是系统剪贴板里的 SMF blob，要求用户先在
 * 别处"复制为 MIDI 文件"。而"把这个 .mid 的第二段并进来"没有入口 —— 而它恰恰是
 * 编曲里最常见的动作。
 *
 * 【为什么落点是指针】与"粘贴"同一条锚点规则（I22）：菜单里的命令锚定指针。
 */
export async function importMidiFile(ctx: MidiCommandContext) {
    const { clip, editorBpm, showError, showNotice, t, takeId } = ctx;
    const picked = await coreApi.openMidiDialog();
    if (!picked.ok || picked.canceled || !picked.path) return;
    const result = await paramsApi.readMidiFileNotes(picked.path, editorBpm);
    if (!result?.ok || !result.data) {
        if (result?.error === "midi_smf_empty") showNotice(t("midi_smf_empty"));
        else showError(t("midi_import_failed"), String(result?.error ?? ""));
        return;
    }
    const snapshot = normalizeMidiTakeSnapshot({
        clipId: clip?.id ?? "",
        takeId,
        contentHash: "",
        data: result.data,
    });
    if (snapshot.data.notes.length === 0) {
        showNotice(t("midi_smf_empty"));
        return;
    }
    await insertNotesAt(ctx, pasteNotesRelative(snapshot.data.notes, pasteAnchorSec(ctx)));
    showNotice(t("midi_imported"));
}

/**
 * 长度工具（M-03）：把选区的终点延到**同通道下一个音符**或**片段末端**。
 *
 * 作用域与其它变换命令一致：有选区用选区，无选区用**可见**音符（隐藏通道不参与，
 * 见 `selectionScope`）。
 */
function lengthToolScope(ctx: MidiCommandContext): readonly number[] {
    const selected = ctx.selectedIndices();
    if (selected.length > 0) return selected;
    return selectableIndices(ctx.baseNotes(), ctx.midiSettings.visibleChannels);
}

export function lengthToNext(ctx: MidiCommandContext): void {
    const base = ctx.baseNotes();
    const indices = lengthToolScope(ctx);
    if (indices.length === 0) return;
    const next = lengthToNextNote({
        notes: base,
        indices,
        minLengthSec: minNoteLengthSec(ctx.grid.minStepSecAt(ctx.consumption.passStartSec)),
        contentEndSec: ctx.takeLengthSec,
    });
    void commitNotes(ctx, next, indices, "transform");
}
