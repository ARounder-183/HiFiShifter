/**
 * 选择：全选 / 取消 / 按音高 / 按通道 / 按力度 / 按长度 / 反选 / 前后一枚。
 *
 * 九条命令共享同一份作用域判据（见 `selectionScope`），因此「选中了哪些」只有一个答案。
 */
import type { MidiCommandSpec, MidiEditCommand } from "../midiCommandSpecs";
import { noSelection } from "./common";
import {
    invertScopedSelection,
    scopedSelection,
    selectableIndices,
} from "../../../../features/midiEditor/selectionScope";
import {
    indicesByChannel,
    indicesByLength,
    indicesByPitch,
    indicesByVelocity,
} from "../midiEditorState";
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
        labelKey: "midi_select_all",
        actionId: "midiEditor.selectAll",
        surfaces: ["noteMenu", "emptyMenu", "laneVelocityBar", "laneVelocityEmpty"],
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
        labelKey: "midi_deselect_all",
        actionId: "midiEditor.deselect",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "select",
        disabled: noSelection,
        run: (ctx) => ctx.applySelectionIndices([], false),
    },
    selectSamePitch: {
        group: "select",
        labelKey: "midi_select_same_pitch",
        surfaces: ["noteMenu", "emptyMenu"],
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
        labelKey: "midi_select_same_channel",
        surfaces: ["noteMenu", "emptyMenu", "laneVelocityEmpty"],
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
     * 「选择相同力度 / 相同长度」是与 selectSamePitch / selectChannel 对称的两条。
     *
     * 【为什么值得有】用户最常做的一批操作是"把这一撮同样力度的高亮出来一起调"
     * 和"把同样时值的挑出来一起拉伸"。手点 20 枚音符不是选择，是体力活。
     */
    selectSameVelocity: {
        group: "select",
        labelKey: "midi_select_same_velocity",
        // 与 selectSamePitch / selectChannel 同一套表面：音符右键菜单。
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "select",
        disabled: noSelection,
        run: (ctx) => {
            const base = ctx.baseNotes();
            const indices = ctx.selectedIndices();
            if (indices.length === 0) return;
            const velocities = new Set(indices.map((index) => base[index]!.velocity));
            ctx.applySelectionIndices(
                scopedSelection(
                    base,
                    ctx.midiSettings.visibleChannels,
                    indicesByVelocity(base, velocities),
                ),
                true,
            );
        },
    },
    selectSameLength: {
        group: "select",
        labelKey: "midi_select_same_length",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "select",
        disabled: noSelection,
        run: (ctx) => {
            const base = ctx.baseNotes();
            const indices = ctx.selectedIndices();
            if (indices.length === 0) return;
            const lengths = new Set(
                indices.map((index) => {
                    const note = base[index]!;
                    return Math.max(0, note.endSec - note.startSec);
                }),
            );
            ctx.applySelectionIndices(
                scopedSelection(
                    base,
                    ctx.midiSettings.visibleChannels,
                    indicesByLength(base, lengths),
                ),
                true,
            );
        },
    },
    invertSelection: {
        group: "select",
        labelKey: "midi_invert_selection",
        surfaces: ["noteMenu", "emptyMenu", "laneVelocityEmpty"],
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
        labelKey: "midi_select_previous_note",
        actionId: "midiEditor.selectPreviousNote",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "select",
        disabled: (state) => state.noteCount === 0,
        run: (ctx) => selectAdjacentNote(ctx, -1),
    },
    selectNextNote: {
        group: "select",
        labelKey: "midi_select_next_note",
        actionId: "midiEditor.selectNextNote",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "select",
        disabled: (state) => state.noteCount === 0,
        run: (ctx) => selectAdjacentNote(ctx, 1),
    },
} as const satisfies Partial<Record<MidiEditCommand, MidiCommandSpec>>;
