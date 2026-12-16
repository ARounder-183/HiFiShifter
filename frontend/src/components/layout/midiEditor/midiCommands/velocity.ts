/**
 * 值域与属性：力度五条、通道、静音、音符属性、微移、网格与吸附开关。
 *
 * 这些命令要么改**一个数值**（力度 / 通道 / 位置），要么改**一个开关**（静音 / 网格）。
 */
import type { MidiCommandSpec, MidiEditCommand } from "../midiCommandSpecs";
import type { GridSize } from "../../../../features/session/sessionTypes";
import { noSelection, writeOnly } from "./common";
import {
    MIDI_ARROW_SCROLL_PX,
    changeVelocity,
    commitNotes,
    isLaneScope,
    laneMenuBarIndices,
    laneMuteNotes,
    nudgeSelected,
    nudgeStepSec,
    patchMidiSettings,
    toggleMuteSelected,
} from "../midiCommandActions";

/** 这一族的条目。键集合由 `Partial` 约束：拼错一条命令名编译不过。 */
export const velocityCommands = {
    // ── 力度与通道 ──────────────────────────────────────────────
    velocityUp: {
        group: "value",
        scope: "note",
        labelKey: "midi_velocity_up",
        actionId: "midiEditor.velocityUp",
        surfaces: ["noteMenu", "laneVelocityBar"],
        submenu: "velocity",
        visible: writeOnly,
        disabled: (state) => state.selectionCount === 0 && state.laneValue == null,
        run: (ctx) => {
            if (isLaneScope(ctx)) void changeVelocity(ctx, 10, laneMenuBarIndices(ctx));
            else void changeVelocity(ctx, 10);
        },
    },
    velocityDown: {
        group: "value",
        scope: "note",
        labelKey: "midi_velocity_down",
        actionId: "midiEditor.velocityDown",
        surfaces: ["noteMenu", "laneVelocityBar"],
        submenu: "velocity",
        visible: writeOnly,
        disabled: (state) => state.selectionCount === 0 && state.laneValue == null,
        run: (ctx) => {
            if (isLaneScope(ctx)) void changeVelocity(ctx, -10, laneMenuBarIndices(ctx));
            else void changeVelocity(ctx, -10);
        },
    },
    /*
     * 力度：**一个动词，三种形态，一个对话框**。
     *
     * 【为什么三条合成一条】赋值 / 缩放 / 渐变打开的是**同一个对话框**，只差一个
     * `mode` 预设；对话框内部本来就有三段切换。三条命令的代价是三份"有家"检查、
     * 三条键位（其中两条没人绑），以及一个用户要读三遍才发现"它们是同一件事"的
     * 菜单。合成之后**切换形态不丢参数**，因为参数本来就在同一份草稿里。
     *
     * 【为什么不再预设 mode】记忆表会带回用户上次用的形态 —— 那正是他要的。真正
     * 需要预设的只有一处：力度行上预填命中的那根柱的值（用户看到最高的那根柱，
     * 对话框里就该是它）。
     */
    velocity: {
        group: "value",
        scope: "note",
        labelKey: "midi_velocity_dialog",
        surfaces: ["noteMenu", "laneVelocityBar"],
        submenu: "velocity",
        visible: writeOnly,
        disabled: (state) => state.selectionCount === 0 && state.laneValue == null,
        run: (ctx) =>
            ctx.dialogs.open(
                "velocity",
                isLaneScope(ctx) && ctx.laneMenuRef.current?.value != null
                    ? { mode: "set", value: ctx.laneMenuRef.current.value }
                    : {},
            ),
    },
    setChannel: {
        group: "value",
        scope: "note",
        labelKey: "midi_note_channel",
        surfaces: ["noteMenu"],
        submenu: "channel",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx, payload) => {
            const channel = typeof payload === "number" ? payload : Number(payload);
            if (!Number.isInteger(channel)) return;
            const indices = ctx.selectedIndices();
            if (indices.length === 0) return;
            const base = ctx.baseNotes();
            const next = base.map((note, index) =>
                indices.includes(index) ? { ...note, channel } : note,
            );
            void commitNotes(ctx, next, indices);
        },
    },

    // ── 音符属性 ────────────────────────────────────────────────
    /*
     * 静音：**一个动词，两个作用域**（力度行 = 命中的那几根柱）。
     */
    mute: {
        group: "property",
        scope: "note",
        labelKey: "midi_mute_notes",
        actionId: "midiEditor.mute",
        surfaces: ["noteMenu", "laneVelocityBar"],
        /*
         * 静音是**写入**（它改音符、进撤销栈）。旧实现只 `disabled`，于是只读 take
         * 上编辑族整族消失、静音项独自灰着 —— 用户读到的是"这个功能坏了"，
         * 而不是"这里不能写"（F-06 / I8）。
         */
        visible: writeOnly,
        disabled: (state) => state.selectionCount === 0 && state.laneValue == null,
        // 勾选问的是"整批都静音了吗"，不是"唯一那一枚静音了吗"（F-21）；
        // mixed 与 common 矛盾时以 mixed 为准（见 midiMenuModel 的通道勾选）。
        checked: (state) => state.common?.muted === true && !state.selectionMixed.muted,
        run: (ctx) => {
            if (isLaneScope(ctx)) laneMuteNotes(ctx);
            else void toggleMuteSelected(ctx);
        },
    },
    /*
     * 音符属性：**一个对话框**，七枚字段一次提交（D3）。
     *
     * 【为什么载荷是"第一枚音符的七枚字段"】多选时对话框只开放可批量字段，音高与
     * 起止会禁用并标 `—`；草稿里仍然带着第一枚的值，因为"用户想改哪一枚"没有别的
     * 答案 —— 而禁用之后那个值不会被写回去。
     */
    noteProperties: {
        group: "property",
        scope: "note",
        labelKey: "midi_note_properties",
        actionId: "midiEditor.noteProperties",
        surfaces: ["noteMenu"],
        disabled: noSelection,
        run: (ctx) => {
            const indices = ctx.selectedIndices();
            const first = indices.length > 0 ? ctx.baseNotes()[indices[0]!] : undefined;
            if (!first) return;
            ctx.dialogs.openWith({
                kind: "noteProperties",
                draft: {
                    note: first.note,
                    startSec: first.startSec,
                    endSec: first.endSec,
                    velocity: first.velocity,
                    releaseVelocity: first.releaseVelocity,
                    channel: first.channel,
                    muted: first.muted,
                },
            });
        },
    },
    /*
     * 内容长度：**数值入口**（D4）。
     *
     * 【为什么它属于「片段」而不是「音符」】它改的是这条 take 自己的时间事实，
     * 与哪几枚音符被选中无关。入口是标尺上那根手柄的右键菜单 —— 用户要精确输入时
     * 已经把手放在那个数上了。
     */
    takeLengthEdit: {
        group: "property",
        scope: "clip",
        labelKey: "midi_take_length_edit",
        surfaces: ["handwrittenMenu"],
        visible: writeOnly,
        run: (ctx) =>
            ctx.dialogs.openWith({
                kind: "takeLength",
                seconds: ctx.draftTakeLengthSec ?? ctx.takeLengthSec,
            }),
    },

    // ── 微移（只有键位，没有菜单）───────────────────────────────
    nudgeLeft: {
        group: "value",
        scope: "note",
        labelKey: "kb_midi_editor_nudge_left",
        actionId: "midiEditor.nudgeLeft",
        surfaces: [],
        excludedReason: "方向键专用：六条微移进菜单会把右键菜单撑长两倍",
        run: (ctx) => {
            /*
             * 方向键：**有选区 = 微移音符，无选区 = 滚动视图**。
             *
             * 全局 window keydown 捕获先命中 midiEditor.nudge* 并 stopPropagation，
             * 滚动容器的 onKeyDown 永远收不到方向键 —— "无选区时滚动"必须由命令自己完成。
             */
            if (ctx.selectionRef.current.size === 0) {
                ctx.viewportRef.current.scrollBy(-MIDI_ARROW_SCROLL_PX, 0);
                return;
            }
            void nudgeSelected(ctx, -nudgeStepSec(ctx), 0);
        },
    },
    nudgeRight: {
        group: "value",
        scope: "note",
        labelKey: "kb_midi_editor_nudge_right",
        actionId: "midiEditor.nudgeRight",
        surfaces: [],
        excludedReason: "方向键专用：与左移同一条理由（六条微移会把菜单撑长两倍）",
        run: (ctx) => {
            if (ctx.selectionRef.current.size === 0) {
                ctx.viewportRef.current.scrollBy(MIDI_ARROW_SCROLL_PX, 0);
                return;
            }
            void nudgeSelected(ctx, nudgeStepSec(ctx), 0);
        },
    },
    nudgeUp: {
        group: "value",
        scope: "note",
        labelKey: "kb_midi_editor_nudge_up",
        actionId: "midiEditor.nudgeUp",
        surfaces: [],
        excludedReason: "方向键专用：与左移同一条理由（六条微移会把菜单撑长两倍）",
        run: (ctx) => {
            if (ctx.selectionRef.current.size === 0) {
                ctx.viewportRef.current.scrollBy(0, -MIDI_ARROW_SCROLL_PX);
                return;
            }
            void nudgeSelected(ctx, 0, 1);
        },
    },
    nudgeDown: {
        group: "value",
        scope: "note",
        labelKey: "kb_midi_editor_nudge_down",
        actionId: "midiEditor.nudgeDown",
        surfaces: [],
        excludedReason: "方向键专用：与左移同一条理由（六条微移会把菜单撑长两倍）",
        run: (ctx) => {
            if (ctx.selectionRef.current.size === 0) {
                ctx.viewportRef.current.scrollBy(0, MIDI_ARROW_SCROLL_PX);
                return;
            }
            void nudgeSelected(ctx, 0, -1);
        },
    },
    nudgeOctaveUp: {
        group: "value",
        scope: "note",
        labelKey: "kb_midi_editor_nudge_octave_up",
        actionId: "midiEditor.nudgeOctaveUp",
        surfaces: [],
        excludedReason: "方向键专用：八度是 ±12，不受音阶影响，因此只有键位",
        run: (ctx) => {
            if (ctx.selectionRef.current.size === 0) return;
            void nudgeSelected(ctx, 0, 12);
        },
    },
    nudgeOctaveDown: {
        group: "value",
        scope: "note",
        labelKey: "kb_midi_editor_nudge_octave_down",
        actionId: "midiEditor.nudgeOctaveDown",
        surfaces: [],
        excludedReason: "方向键专用：八度是 ±12，不受音阶影响，因此只有键位",
        run: (ctx) => {
            if (ctx.selectionRef.current.size === 0) return;
            void nudgeSelected(ctx, 0, -12);
        },
    },

    // ── 工具条（常驻控件，不进任何菜单）─────────────────────────
    setGrid: {
        group: "toolbar",
        scope: "canvas",
        labelKey: "midi_toolbar_grid",
        surfaces: ["toolbarOverflow"],
        run: (ctx, payload) => {
            // 【写本地设置，不写全局 session.grid】改 MIDI 网格不该改时间轴网格。
            if (typeof payload === "string") {
                patchMidiSettings(ctx, { grid: payload as GridSize });
            }
        },
    },
    toggleMidiSnap: {
        group: "toolbar",
        scope: "canvas",
        labelKey: "midi_snap",
        surfaces: ["toolbarOverflow"],
        checked: (state) => state.midiSnapEnabled,
        run: (ctx) => patchMidiSettings(ctx, { snapEnabled: !ctx.snapEnabled }),
    },
} as const satisfies Partial<Record<MidiEditCommand, MidiCommandSpec>>;
