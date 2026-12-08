/**
 * 控制器行：力度行与表达式行的菜单动作。
 *
 * 这些命令只在控制器行的表面上出现（`laneVelocity*` / `laneExpr*`），因此它们的 `surfaces` 里没有右键菜单。
 */
import type { MidiCommandSpec, MidiEditCommand } from "../midiCommandSpecs";
import {
    changeVelocity,
    laneClearController,
    laneDeleteNotes,
    laneSelectNotes,
    laneDeletePoint,
    laneInsertPoint,
    laneMuteNotes,
    laneSetPointValue,
    laneMenuBarIndices,
    laneSetVelocity,
    laneSnapPoint,
    laneSelectChannelNotes,
} from "../midiCommandActions";

/** 这一族的条目。键集合由 `Partial` 约束：拼错一条命令名编译不过。 */
export const laneCommands = {
    /*
     * 【这里为什么没有试听开关 / 试听设置】它们曾经各是一条命令，声明
     * `surfaces: ["toolbarOverflow"]` —— 但工具条从来只调 `patchPreview`
     * 与 `openDialog("preview")`。注册表里那两条的 `run` 是 **IPC 往返**
     * （`paramsApi.setMidiPreview(...).then(refreshTake)`），与工具条的乐观写
     * 语义不同：一个是"先改屏幕再发请求"，一个是"发完请求再重读"。
     *
     * 同一个开关两份实现，其中一份永远不跑。删掉的是**注册表里那份**，因为工具条
     * 那一份才是用户看得见的行为（乐观写 = 按下去立刻变色）。
     */

    // ── 控制器行（右键菜单）────────────────────────────────────
    /*
     * 控制器行的**四个表面**（F-03）。
     *
     * 【为什么不再是 `laneMenu` 一个表面】四个落点（力度柱 / 力度行空白 /
     * 控制器点 / 控制器行空白）能做的事本来就不同：力度行没有"插入点"这个概念
     * （力度属于音符，不能凭空存在），而控制器行空白没有"删除这个点"。
     * 拆成四个表面之后，条目仍然只有注册表一份，但每个落点只列出它真的能做的事。
     *
     * 【为什么顺序就是语义】组内按本文件声明顺序铺开；`separatorBefore` 决定分段，
     * 因此同一份声明在四个表面上得到四段不同长度、但**同构**的菜单。
     */
    laneSetVelocity: {
        group: "lane",
        labelKey: "midi_lane_set_velocity",
        surfaces: ["laneVelocityBar", "laneVelocityEmpty"],
        submenu: "velocityValue",
        /*
         * 力度柱命中时改这几根柱；空白处右键时改**选中**的音符 —— 否则"设为力度"
         * 在空白处是一条点了没反应的空命令。
         */
        disabled: (state) => state.selectionCount === 0 && state.laneValue == null,
        run: (ctx, payload) => laneSetVelocity(ctx, payload),
    },
    laneVelocityUp: {
        group: "lane",
        labelKey: "midi_lane_velocity_up",
        surfaces: ["laneVelocityBar"],
        run: (ctx) => {
            void changeVelocity(ctx, 10, laneMenuBarIndices(ctx));
        },
    },
    laneVelocityDown: {
        group: "lane",
        labelKey: "midi_lane_velocity_down",
        surfaces: ["laneVelocityBar"],
        run: (ctx) => {
            void changeVelocity(ctx, -10, laneMenuBarIndices(ctx));
        },
    },
    laneMuteNotes: {
        group: "lane",
        labelKey: "midi_lane_mute",
        surfaces: ["laneVelocityBar"],
        separatorBefore: true,
        disabled: (state) => state.laneValue == null,
        run: (ctx) => laneMuteNotes(ctx),
    },
    laneSelectNotes: {
        group: "lane",
        labelKey: "midi_lane_select_notes",
        surfaces: ["laneVelocityBar"],
        separatorBefore: true,
        run: (ctx) => laneSelectNotes(ctx),
    },
    laneDeleteNotes: {
        group: "lane",
        labelKey: "midi_lane_delete_notes",
        surfaces: ["laneVelocityBar", "laneVelocityEmpty"],
        danger: true,
        disabled: (state) => state.selectionCount === 0 && state.laneValue == null,
        run: (ctx) => laneDeleteNotes(ctx),
    },
    /*
     * 选中与**命中的那根力度柱**同通道的音符。
     *
     * 【为什么这一条**不**复用 `selectChannel`】音符菜单里的 `selectChannel` 按
     * **当前选中音符**的通道选；而这一条按"用户刚刚点中的那根柱子"的通道选 ——
     * 通道身份在行上下文里，不在选区里。两者同名不同义，合并会让"点柱子 → 选同
     * 通道"变成"选我上一次选中的那批的通道"，而那是另一件事。
     */
    laneSelectChannelNotes: {
        group: "lane",
        labelKey: "midi_lane_select_channel",
        surfaces: ["laneVelocityEmpty"],
        run: (ctx) => laneSelectChannelNotes(ctx),
    },
    laneInsertPoint: {
        group: "lane",
        labelKey: "midi_lane_insert_point",
        surfaces: ["laneExprEmpty"],
        run: (ctx) => laneInsertPoint(ctx),
    },
    laneSetPointValue: {
        group: "lane",
        labelKey: "midi_lane_set_point_value",
        surfaces: ["laneExprPoint"],
        submenu: "controllerValue",
        run: (ctx, payload) => laneSetPointValue(ctx, payload),
    },
    laneDeletePoint: {
        group: "lane",
        labelKey: "midi_lane_delete_point",
        surfaces: ["laneExprPoint"],
        danger: true,
        run: (ctx) => laneDeletePoint(ctx),
    },
    laneSnapPoint: {
        group: "lane",
        labelKey: "midi_lane_snap_point",
        surfaces: ["laneExprPoint"],
        separatorBefore: true,
        /*
         * 【关闭吸附时这条命令不可用】它调的是 `snapExpressionTime`，而那个函数
         * 在 `snapEnabled === false` 时**原样返回**。菜单项看起来可用、点下去
         * 什么都不发生 —— 一个"存在但永远是空操作"的入口比没有更糟。
         */
        disabled: (state) => !state.midiSnapEnabled,
        run: (ctx) => laneSnapPoint(ctx),
    },
    laneClearController: {
        group: "lane",
        labelKey: "midi_lane_clear_controller",
        surfaces: ["laneExprPoint", "laneExprEmpty"],
        danger: true,
        separatorBefore: true,
        run: (ctx) => laneClearController(ctx),
    },
} as const satisfies Partial<Record<MidiEditCommand, MidiCommandSpec>>;
