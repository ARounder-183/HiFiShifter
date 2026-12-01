/**
 * 手势状态：**一次指针交互的全部可变事实**。
 *
 * # 为什么单独成模块
 *
 * 这四张表被三处共享 —— 画布手势（`useMidiEditorGestures`）、控制器行手势
 * （`useMidiEditorLaneGestures`）、选区（`useMidiEditorSelection` 的框选预览）。
 * 放在任何一个 hook 里，另外两个就得反向依赖它；放在这里，三者只依赖**类型**。
 *
 * # 为什么字段这么多、而不是几个小对象
 *
 * 手势期间每一帧都要读它们（`handleGestureMove` 是 120Hz 路径）。拆成嵌套对象
 * 会让每个 move 多几次属性跳转，也会让"按下时冻结的事实"与"拖动中改写的事实"
 * 混在同一个袋子里 —— 而现在 `readonly` 恰好标出了前者：`startLatch`、`downMods`、
 * `base`、`originSelection` 在手势期间**永不改变**，`kind`、`indices`、`dragging`
 * 是手势中途唯一允许改写的东西。
 */

import type { MidiExpressionEvent, MidiNote } from "../../../features/midiEditor/types";
import type { MidiNoteHandle } from "./midiNoteIdentity";
import type { MidiSelectionModifierState } from "./midiSelection";
import type { MidiSnapLatch } from "./midiSnapLatch";

/** 内容坐标点（秒, 音高）。手势的唯一真相。 */
export interface MidiContentPoint {
    readonly sec: number;
    readonly pitch: number;
}

/** 手势类型。 */
export type GestureKind =
    | "empty"
    | "move"
    | "resize-left"
    | "resize-right"
    | "copy-move"
    | "draw"
    | "erase"
    | "marquee"
    | "velocity"
    | "velocity-ramp"
    | "velocity-paint"
    | "pan"
    | "menu";

/**
 * 卷帘上的手势状态。
 *
 * 【为什么 `kind` 可写】空手势（`empty`）在指针越过 4px 阈值的那一刻**升级**为
 * `draw`：单击与拖拽不是两个手势，而是同一个手势的两种结局。升级只发生一次，
 * 之后的 move 都走 drawing 分支。
 */
export interface GestureState {
    /** 手势类型（`empty` 可升级为 `draw`，见上）。 */
    kind: GestureKind;
    readonly pointerId: number;
    /** 按下时的视口坐标（只用于 4px 阈值判定）。 */
    readonly startX: number;
    readonly startY: number;
    /** 按下时的修饰键状态。拖拽语义只看它，不看中途变化。 */
    readonly downMods: MidiSelectionModifierState;
    /** 按下处的内容点（框选/绘制的锚点）。 */
    readonly anchorPoint: MidiContentPoint;
    /** 按下前的选区（框选模式用）。 */
    readonly originSelection: ReadonlySet<MidiNoteHandle>;
    /** 按下那一刻冻结的吸附判定（起点锁死、终点实时）。 */
    readonly startLatch: MidiSnapLatch;
    /** 手势开始时的音符表（confirmed / pending 视图）。 */
    readonly base: readonly MidiNote[];
    /** 手势作用的音符下标（empty → draw 升级时改写为新建的那一枚）。 */
    indices: readonly number[];
    primaryIndex: number;
    /** draw 用：新建的音符在 draft 末尾的下标（-1 = 还没有创建）。 */
    drawIndex: number;
    /** erase 用：已删除的下标集合。 */
    readonly erased: Set<number>;
    /** 力度 lane 用：lane 顶边在客户端坐标中的位置（其余手势为 0）。 */
    readonly laneTop: number;
    readonly laneHeight: number;
    /** 平移用：按下时的滚动位置与客户端坐标。 */
    readonly panLeft: number;
    readonly panTop: number;
    /** 是否已越过 4px 阈值（可变：手势期间由 move 升级）。 */
    dragging: boolean;
    /** 最近一次指针的内容点。 */
    lastPoint: MidiContentPoint;
    /** 最近一次指针的视口坐标（读数气泡用）。 */
    lastX: number;
    lastY: number;
}

/**
 * 控制器行的手势状态（与音符手势**分开**一份）。
 *
 * 【为什么不塞进 GestureState】音符手势的字段（选区、下标、草稿音符表）在这里
 * 一个都用不上；硬塞进去会让每个 `switch (gesture.kind)` 多一条永远不会命中的分支，
 * 也会让"音符手势"与"控制器手势"共享一个 `gestureRef` —— 两边同时只允许一个手势
 * 这条不变量反而更难保证。
 */
export interface ExpressionGestureState {
    readonly pointerId: number;
    readonly mode: "stroke" | "move" | "erase";
    readonly canvas: HTMLCanvasElement;
    readonly base: readonly MidiExpressionEvent[];
    /** 新点写进哪个通道（`expressionChannel` 为空时的默认通道）。 */
    readonly channel: number;
    /** stroke 的采样（同一个 x 会被覆盖，见 applyStroke）。 */
    readonly stroke: { timeSec: number; value: number }[];
    readonly pointIndex: number;
    readonly erased: Set<number>;
    lastX: number;
}
