/**
 * 变换：量化、移调、连奏、人性化、反序、去重叠、时间伸缩、和弦印章、长度工具。
 *
 * 它们共享同一件东西：读一组参数 → 调一个纯函数 → 提交**一条**补丁。
 */
import type { MidiCommandSpec, MidiEditCommand } from "../midiCommandSpecs";
import type { MidiNote } from "../../../../features/midiEditor/types";
import { noSelection, writeOnly } from "./common";
import { removeOverlaps, reverseNotes } from "../midiEditorState";
import { commitNotes } from "../midiCommandActions";

/** 这一族的条目。键集合由 `Partial` 约束：拼错一条命令名编译不过。 */
export const transformCommands = {
    // ── 变换 ────────────────────────────────────────────────────
    quantize: {
        group: "transform",
        scope: "note",
        labelKey: "midi_quantize",
        actionId: "midiEditor.quantize",
        surfaces: ["noteMenu"],
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("quantize", { target: "grid" }),
    },
    transpose: {
        group: "transform",
        scope: "note",
        labelKey: "midi_transpose",
        actionId: "midiEditor.transpose",
        surfaces: ["noteMenu"],
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("transpose"),
    },
    legato: {
        group: "transform",
        scope: "note",
        labelKey: "midi_legato",
        actionId: "midiEditor.legato",
        /*
         * 【为什么它平铺在音符菜单顶层】连奏与量化 / 移调 / 人性化是同一频次的四条
         * "套一条规则"的动词。把它们压进「变换 ▸」等于让最高频的四次操作各多一次
         * 悬停 —— 而「变换」盒子装的是**结构性**变换（反转 / 去重叠 / 时间伸缩 /
         * 和弦印章），那是另一类问题（改音符之间的关系，不是改一个参数）。
         */
        surfaces: ["noteMenu"],
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("legato"),
    },
    humanize: {
        group: "transform",
        scope: "note",
        labelKey: "midi_humanize",
        // 同上：与量化 / 移调 / 连奏同频，平铺。
        surfaces: ["noteMenu"],
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("humanize"),
    },
    reverse: {
        group: "transform",
        scope: "note",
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
        scope: "note",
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
        scope: "note",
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
        scope: "note",
        labelKey: "midi_chord_stamp",
        surfaces: ["noteMenu"],
        submenu: "transform",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("chord"),
    },
} as const satisfies Partial<Record<MidiEditCommand, MidiCommandSpec>>;
