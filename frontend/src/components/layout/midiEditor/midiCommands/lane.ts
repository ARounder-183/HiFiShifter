/**
 * 控制器行：**控制器专属**的那五条动作。
 *
 * # 为什么只有五条
 *
 * 这一族曾经有十二条：力度行的"全选 / 删除 / 静音 / 加十 / 减十 / 设为值"与音符
 * 菜单里的同名命令各写一份，只差"作用于哪几枚"。同一件事两条命令、两个撤销标签、
 * 两处要一起改 —— 而用户在两个菜单里看到的是**同一个词**。
 *
 * 现在力度行的通用动词复用音符命令（作用域由 `laneMenuRef` 决定），这里只留
 * **控制器事件专属**的五条：插入点 / 设点值 / 删点 / 吸附点 / 清空控制器。
 * 它们没有音符世界的对应物，因此必须有自己的名字。
 */
import type { MidiCommandSpec, MidiEditCommand } from "../midiCommandSpecs";
import {
    laneClearController,
    laneDeletePoint,
    laneInsertPoint,
    laneSetPointValue,
    laneSnapPoint,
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
    laneInsertPoint: {
        group: "lane",
        scope: "clip",
        labelKey: "midi_lane_insert_point",
        surfaces: ["laneExprEmpty"],
        run: (ctx) => laneInsertPoint(ctx),
    },
    laneSetPointValue: {
        group: "lane",
        scope: "clip",
        labelKey: "midi_lane_set_point_value",
        surfaces: ["laneExprPoint"],
        submenu: "controllerValue",
        run: (ctx, payload) => laneSetPointValue(ctx, payload),
    },
    laneDeletePoint: {
        group: "lane",
        scope: "clip",
        labelKey: "midi_lane_delete_point",
        surfaces: ["laneExprPoint"],
        danger: true,
        run: (ctx) => laneDeletePoint(ctx),
    },
    laneSnapPoint: {
        group: "lane",
        scope: "clip",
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
        scope: "clip",
        labelKey: "midi_lane_clear_controller",
        surfaces: ["laneExprPoint", "laneExprEmpty"],
        danger: true,
        separatorBefore: true,
        run: (ctx) => laneClearController(ctx),
    },
} as const satisfies Partial<Record<MidiEditCommand, MidiCommandSpec>>;
