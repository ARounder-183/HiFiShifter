/**
 * 变换：量化、移调、连奏、人性化、反序、去重叠、时间伸缩、和弦印章、长度工具。
 *
 * 它们共享同一件东西：读一组参数 → 调一个纯函数 → 提交**一条**补丁。
 */
import type { MidiCommandSpec, MidiEditCommand } from "../midiCommandSpecs";
import type { MidiNote } from "../../../../features/midiEditor/types";
import { noSelection, writeOnly } from "./common";
import { removeOverlaps, reverseNotes } from "../midiEditorState";
import { commitNotes, lengthToNext } from "../midiCommandActions";

/** 这一族的条目。键集合由 `Partial` 约束：拼错一条命令名编译不过。 */
export const transformCommands = {
    // ── 变换 ────────────────────────────────────────────────────
    quantize: {
        group: "transform",
        labelKey: "midi_quantize",
        actionId: "midiEditor.quantize",
        surfaces: ["noteMenu"],
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("quantize", { target: "grid" }),
    },
    /*
     * 音高对齐到音阶（旧名"量化音高到音阶"）。
     *
     * 【为什么改名】"量化"在同一个菜单里已经指**时间**量化。两个不同的操作共用
     * 一个词，用户只能靠"音高"两个字猜（S-08）。
     */
    alignPitchToScale: {
        group: "transform",
        labelKey: "midi_align_pitch_to_scale",
        surfaces: ["noteMenu"],
        submenu: "transform",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("quantize", { target: "scale" }),
    },
    transpose: {
        group: "transform",
        labelKey: "midi_transpose",
        actionId: "midiEditor.transpose",
        surfaces: ["noteMenu"],
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("transpose"),
    },
    legato: {
        group: "transform",
        labelKey: "midi_legato",
        actionId: "midiEditor.legato",
        surfaces: ["noteMenu"],
        submenu: "transform",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("legato"),
    },
    humanize: {
        group: "transform",
        labelKey: "midi_humanize",
        surfaces: ["noteMenu"],
        submenu: "transform",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("humanize"),
    },
    reverse: {
        group: "transform",
        labelKey: "midi_reverse",
        surfaces: ["noteMenu"],
        submenu: "transform",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => {
            const base = ctx.baseNotes();
            const indices = ctx.selectedIndices();
            if (indices.length === 0) return;
            const picked = indices
                .map((index) => base[index])
                .filter((note): note is MidiNote => note != null);
            if (picked.length === 0) return;
            const next = reverseNotes(base, indices, {
                startSec: Math.min(...picked.map((note) => note.startSec)),
                endSec: Math.max(...picked.map((note) => note.endSec)),
            });
            void commitNotes(ctx, next, indices, "transform");
        },
    },
    removeOverlaps: {
        group: "transform",
        labelKey: "midi_remove_overlaps",
        surfaces: ["noteMenu"],
        submenu: "transform",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => {
            const base = ctx.baseNotes();
            const indices = ctx.selectedIndices();
            if (indices.length === 0) return;
            void commitNotes(ctx, removeOverlaps(base, indices), indices, "transform");
        },
    },
    timeStretch: {
        group: "transform",
        labelKey: "midi_time_stretch",
        surfaces: ["noteMenu"],
        submenu: "transform",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("timeStretch"),
    },
    /*
     * 和弦印章：对选中的音符叠出和弦音。
     *
     * 【它此前住在哪里】齿轮按钮的右键菜单里 —— 与"设置"无关，只是"没别处可去"。
     * 它是一次**音符变换**（读选区、写音符），因此归「变换」盒子。
     *
     * 【为什么没有选中时只禁用、不消失】"为什么点不了"比"这里什么都没有"更容易
     * 理解；而它确实是一个存在的动作，只是现在没有对象。
     */
    chordStamp: {
        group: "transform",
        labelKey: "midi_chord_stamp",
        surfaces: ["noteMenu"],
        submenu: "transform",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("chord"),
    },
    lengthToNext: {
        group: "transform",
        labelKey: "midi_length_to_next",
        surfaces: ["noteMenu"],
        submenu: "transform",
        visible: writeOnly,
        disabled: (state) => state.noteCount === 0,
        run: (ctx) => lengthToNext(ctx),
    },
} as const satisfies Partial<Record<MidiEditCommand, MidiCommandSpec>>;
