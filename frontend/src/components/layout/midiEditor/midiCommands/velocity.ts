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
     * 设为力度：**一个动词，两个作用域**。
     *
     * 力度行上预填命中的那根柱的值（用户看到最高的那根柱，对话框里就是它）；
     * 音符菜单上按选区走对话框自己的默认。旧实现在力度行上是一个五档子菜单
     * （`velocityValue`），点一下直接落值 —— 同一个词，两种交互，而"能不能
     * 精确输入"只在其中一边有。
     */
    velocityFixed: {
        group: "value",
        labelKey: "midi_velocity_fixed",
        surfaces: ["noteMenu", "laneVelocityBar"],
        submenu: "velocity",
        visible: writeOnly,
        disabled: (state) => state.selectionCount === 0 && state.laneValue == null,
        run: (ctx) =>
            ctx.dialogs.open(
                "velocity",
                isLaneScope(ctx) && ctx.laneMenuRef.current?.value != null
                    ? { mode: "set", value: ctx.laneMenuRef.current.value }
                    : { mode: "set" },
            ),
    },
    velocityScale: {
        group: "value",
        labelKey: "midi_velocity_scale",
        surfaces: ["noteMenu"],
        submenu: "velocity",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("velocity", { mode: "scale" }),
    },
    velocityRamp: {
        group: "value",
        labelKey: "midi_velocity_ramp",
        surfaces: ["noteMenu"],
        submenu: "velocity",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("velocity", { mode: "ramp" }),
    },
    setChannel: {
        group: "value",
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
    noteProperties: {
        group: "property",
        labelKey: "midi_note_properties",
        actionId: "midiEditor.noteProperties",
        surfaces: ["noteMenu"],
        disabled: noSelection,
        run: (ctx) => ctx.openInspector("note"),
    },

    // ── 微移（只有键位，没有菜单）───────────────────────────────
    nudgeLeft: {
        group: "value",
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
        labelKey: "midi_snap",
        surfaces: ["toolbarOverflow"],
        checked: (state) => state.midiSnapEnabled,
        run: (ctx) => patchMidiSettings(ctx, { snapEnabled: !ctx.snapEnabled }),
    },
} as const satisfies Partial<Record<MidiEditCommand, MidiCommandSpec>>;
