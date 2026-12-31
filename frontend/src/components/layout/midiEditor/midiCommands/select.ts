/**
 * 选择：全选 / 取消 / 按音高 / 按通道 / 反选 / 前后一枚。
 *
 * 七条命令共享同一份作用域判据（见 `selectionScope`），因此「选中了哪些」只有一个答案。
 *
 * # 为什么它们**不在**音符右键里（D14）
 *
 * 「全选 / 反选 / 选同类」的主语是**画布**，不是被点中的那几枚音符。右键点在一枚
 * 音符上，菜单该回答"对这一枚做什么"；把"全选"摆在那一行旁边，等于在一个关于
 * 选区的菜单里放一条与选区无关的命令 —— 而它的效果会**替换**掉用户刚指着的那一枚。
 * 它们的家是空白右键的「选择 ▸」与快捷键。
 */
import type { MidiCommandSpec, MidiEditCommand } from "../midiCommandSpecs";
import { noSelection } from "./common";
import {
    invertScopedSelection,
    scopedSelection,
    selectableIndices,
} from "../../../../features/midiEditor/selectionScope";
import { indicesByChannel, indicesByPitch } from "../midiEditorState";
import {
    isLaneScope,
    laneSelectChannelNotes,
    laneSelectNotes,
    selectAdjacentNote,
} from "../midiCommandActions";

/** 这一族的条目。键集合由 `Partial` 约束：拼错一条命令名编译不过。 */
export const selectCommands = {
    // ── 选择 ────────────────────────────────────────────────────
    /*
     * 全选：**一个动词，两个作用域**。
     *
     * 力度行上"全选"= 选这一行命中的那几根柱（`laneSelectNotes`）；画布上 = 选全部。
     * 旧实现有两条命令（`selectAll` / `laneSelectNotes`），用户在两个菜单里看到
     * 同一个词，点下去却是两件不同的事 —— 而"哪一件"只能靠试。
     */
    selectAll: {
        group: "select",
        scope: "canvas",
        labelKey: "midi_select_all",
        actionId: "midiEditor.selectAll",
        surfaces: ["emptyMenu", "laneVelocityBar", "laneVelocityEmpty"],
        submenu: "select",
        run: (ctx) => {
            if (isLaneScope(ctx)) {
                laneSelectNotes(ctx);
                return;
            }
            /*
             * 【为什么不算"用户显式选择"】全选是动作填充：抓住其中一个拖动
             * 应当只移动它（与 Clip 的 shouldCollapseStaleSelectionOnDrag 同判据）。
             */
            // 隐藏的通道不参与全选：判据只有一份，见 `selectableIndices`。
            ctx.applySelectionIndices(
                selectableIndices(ctx.baseNotes(), ctx.midiSettings.visibleChannels),
                false,
            );
        },
    },
    deselect: {
        group: "select",
        scope: "canvas",
        labelKey: "midi_deselect_all",
        actionId: "midiEditor.deselect",
        surfaces: ["emptyMenu"],
        submenu: "select",
        disabled: noSelection,
        run: (ctx) => ctx.applySelectionIndices([], false),
    },
    selectSamePitch: {
        group: "select",
        scope: "canvas",
        labelKey: "midi_select_same_pitch",
        surfaces: ["emptyMenu"],
        submenu: "select",
        disabled: noSelection,
        run: (ctx) => {
            const base = ctx.baseNotes();
            const indices = ctx.selectedIndices();
            if (indices.length === 0) return;
            const pitches = new Set(indices.map((index) => base[index]!.note));
            ctx.applySelectionIndices(
                scopedSelection(
                    base,
                    ctx.midiSettings.visibleChannels,
                    indicesByPitch(base, pitches),
                ),
                true,
            );
        },
    },
    /*
     * 选同通道：**一个动词，两个作用域**。
     *
     * 音符菜单按**选区**里的通道选；力度行空白处按**用户刚点中的那根柱**的通道选
     * （行上下文里的通道身份，不在选区里）。两者同名不同源，但都叫"选同通道" ——
     * 分成两条命令时，用户读到的是两个名字里都有一个"通道"，却不知道差别在哪。
     */
    selectChannel: {
        group: "select",
        scope: "canvas",
        labelKey: "midi_select_same_channel",
        surfaces: ["emptyMenu", "laneVelocityEmpty"],
        submenu: "select",
        disabled: (state) => state.selectionCount === 0 && state.laneValue == null,
        run: (ctx) => {
            if (isLaneScope(ctx)) {
                laneSelectChannelNotes(ctx);
                return;
            }
            const base = ctx.baseNotes();
            const indices = ctx.selectedIndices();
            if (indices.length === 0) return;
            const channels = new Set(indices.map((index) => base[index]!.channel));
            ctx.applySelectionIndices(
                scopedSelection(
                    base,
                    ctx.midiSettings.visibleChannels,
                    indicesByChannel(base, channels),
                ),
                true,
            );
        },
    },
    /*
     * 【这里曾经还有「选同力度」「选同长度」两条】它们与 `selectSamePitch` /
     * `selectChannel` 同族，但"同族"不等于"同频"：实际使用率极低，而它们各自
     * 占掉一行菜单（音符右键与空白右键两处）。同族只留两条 —— 按音高（和弦的
     * 直觉）与按通道（分轨的直觉）—— 才是这个盒子该有的密度。
     */
    invertSelection: {
        group: "select",
        scope: "canvas",
        labelKey: "midi_invert_selection",
        surfaces: ["emptyMenu", "laneVelocityEmpty"],
        submenu: "select",
        disabled: (state) => state.noteCount === 0,
        run: (ctx) => {
            const base = ctx.baseNotes();
            ctx.applySelectionIndices(
                invertScopedSelection(
                    base,
                    ctx.midiSettings.visibleChannels,
                    ctx.selectedIndices(),
                ),
                true,
            );
        },
    },
    selectPreviousNote: {
        group: "select",
        scope: "canvas",
        labelKey: "midi_select_previous_note",
        actionId: "midiEditor.selectPreviousNote",
        surfaces: ["emptyMenu"],
        submenu: "select",
        disabled: (state) => state.noteCount === 0,
        run: (ctx) => selectAdjacentNote(ctx, -1),
    },
    selectNextNote: {
        group: "select",
        scope: "canvas",
        labelKey: "midi_select_next_note",
        actionId: "midiEditor.selectNextNote",
        surfaces: ["emptyMenu"],
        submenu: "select",
        disabled: (state) => state.noteCount === 0,
        run: (ctx) => selectAdjacentNote(ctx, 1),
    },
} as const satisfies Partial<Record<MidiEditCommand, MidiCommandSpec>>;
