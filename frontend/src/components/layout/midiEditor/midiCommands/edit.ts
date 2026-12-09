/**
 * 编辑：剪贴板与结构（剪切 / 复制 / 粘贴 / 复制一份 / 删除 / 在指针处新建 / 拆分 / 合并）。
 *
 * 这一族是**每分钟都用**的那几个动作，也是菜单顶层的第一个盒子。
 */
import type { MidiCommandSpec, MidiEditCommand } from "../midiCommandSpecs";
import { noSelection, writeOnly } from "./common";
import { readNoteClipboardNotes } from "../../../../features/midiEditor/noteClipboard";
import { pasteNotesRelative } from "../../../../features/midiEditor/midiEditorModel";
import {
    copySelected,
    createNoteAt,
    isLaneScope,
    laneDeleteNotes,
    cutSelected,
    deleteSelected,
    duplicateSelected,
    insertNotesAt,
    joinSelected,
    pasteAnchorSec,
    splitAtPlayhead,
} from "../midiCommandActions";

/** 这一族的条目。键集合由 `Partial` 约束：拼错一条命令名编译不过。 */
export const editCommands = {
    // ── 编辑（剪贴板 / 结构 / 新建）──────────────────────────────
    cut: {
        group: "edit",
        labelKey: "midi_cut",
        actionId: "midiEditor.cut",
        surfaces: ["noteMenu"],
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => {
            void cutSelected(ctx);
        },
    },
    copy: {
        group: "edit",
        labelKey: "midi_copy",
        actionId: "midiEditor.copy",
        surfaces: ["noteMenu"],
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => {
            copySelected(ctx);
        },
    },
    /*
     * 粘贴：**一条命令，两个锚点**（I22）。
     *
     * 【为什么合并】旧实现是两条命令、两个锚点、同一个词：音符菜单的"粘贴"贴到
     * **播放头**，空白菜单的"粘贴到指针处"贴到**指针**。用户右键点在 6 秒处、
     * 播放头在 0 秒处，点"粘贴"——音符出现在 0 秒。他刚刚指着 6 秒。
     *
     * 现在锚点由**入口**决定：菜单里锚定指针，快捷键里锚定播放头。标签也跟着
     * 入口走（快捷键是"粘贴到播放头"），因此不存在"同一个词、两个意思"。
     */
    paste: {
        group: "edit",
        labelKey: "midi_paste_here",
        actionId: "midiEditor.paste",
        surfaces: ["noteMenu", "emptyMenu"],
        /* 右键菜单锚定指针，而 Ctrl+V 锚定播放头；两处语义不同，不显示键位。 */
        shortcutSurfaces: [],
        visible: writeOnly,
        disabled: (state) => state.clipboardCount === 0,
        run: (ctx) => {
            void insertNotesAt(
                ctx,
                pasteNotesRelative(readNoteClipboardNotes(), pasteAnchorSec(ctx)),
            );
        },
    },
    duplicate: {
        group: "edit",
        labelKey: "midi_duplicate",
        actionId: "midiEditor.duplicate",
        surfaces: ["noteMenu"],
        visible: writeOnly,
        disabled: noSelection,
        // 默认按**网格**走一格（见 `MidiDuplicateMode`）。
        run: (ctx) => {
            void duplicateSelected(ctx, "grid");
        },
    },
    /*
     * 按**选区跨度**重复：只有键位（`Ctrl+Shift+D`），不进菜单。
     *
     * 【为什么它是第二条命令而不是 `duplicate` 的一个参数】注册表里一条命令只有
     * 一个 `actionId`，而两条键位必须映射到两个不同的动作。菜单里也**不该**有
     * 两条"重复" —— 那条差异只对键盘用户有意义（他要按很多次）。
     */
    duplicateSpan: {
        group: "edit",
        labelKey: "midi_duplicate_span",
        actionId: "midiEditor.duplicateSpan",
        surfaces: [],
        excludedReason: "快捷键专用：与「重复」是同一个动作，只是落点按选区跨度",
        run: (ctx) => {
            void duplicateSelected(ctx, "span");
        },
    },
    /*
     * 删除：**一个动词，两个作用域**。
     *
     * 音符菜单里删选区；力度行里删命中的那几根柱（空白处仍删选区 —— 否则"删除"
     * 在空白右键里是一条点了没反应的空命令）。判据只有一处：`isLaneScope`。
     */
    delete: {
        group: "edit",
        labelKey: "midi_delete",
        actionId: "midiEditor.delete",
        surfaces: ["noteMenu", "laneVelocityBar", "laneVelocityEmpty"],
        danger: true,
        visible: writeOnly,
        disabled: (state) => state.selectionCount === 0 && state.laneValue == null,
        run: (ctx) => {
            if (isLaneScope(ctx)) laneDeleteNotes(ctx);
            else void deleteSelected(ctx);
        },
    },
    newNoteHere: {
        group: "edit",
        labelKey: "midi_new_note_here",
        surfaces: ["emptyMenu"],
        visible: writeOnly,
        run: (ctx) => {
            /*
             * 【为什么这里没有守卫】它曾经有一条"起点必须在编辑域内"的检查，而那个
             * 编辑域是**画布长度**（max(内容, 工程, 4 小节) + 1 小节）—— 用户从没设过
             * 它。右键点在一个"画布之外"的时刻，菜单给出的回答是「超出可编辑范围」，
             * 而那正是用户想去的地方（把内容接长）。
             */
            const { menuPointerRef } = ctx;
            const created = createNoteAt(
                ctx,
                menuPointerRef.current.sec,
                menuPointerRef.current.pitch,
            );
            void insertNotesAt(ctx, [created]);
        },
    },

    // ── 结构（分割 / 合并）──────────────────────────────────────
    split: {
        group: "structure",
        labelKey: "midi_split_at_playhead",
        actionId: "midiEditor.split",
        surfaces: ["noteMenu"],
        visible: writeOnly,
        disabled: (state) => state.selectionCount === 0 || !state.playheadInClip,
        run: (ctx) => {
            void splitAtPlayhead(ctx);
        },
    },
    join: {
        group: "structure",
        labelKey: "midi_join_notes",
        actionId: "midiEditor.join",
        surfaces: ["noteMenu"],
        visible: writeOnly,
        /*
         * 合并要求"至少两枚、且同音高"。只做汇总的入口拿不到"是否混着不同音高"
         * （`MidiEditorUiState` 只有计数），因此它只判数量 —— 与旧实现一致。
         */
        disabled: (state) =>
            state.selectionCount < 2 || (state.noteCount !== null && state.selectionMixed.pitch),
        run: (ctx) => {
            void joinSelected(ctx);
        },
    },
} as const satisfies Partial<Record<MidiEditCommand, MidiCommandSpec>>;
