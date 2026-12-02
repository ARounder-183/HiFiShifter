/**
 * 手势状态：**一次指针交互的全部可变事实**（可辨识联合）。
 *
 * # 为什么是联合而不是"一个袋子"
 *
 * 旧形状是一个二十多字段的接口：`drawIndex` 只有绘制用、`erased` 只有擦除用、
 * `indices` 只有移动 / 力度用。读代码的人必须先看完整个手势机才知道"这个字段在
 * 哪种手势里是活的"，而写代码的人可以把任意两个不相关的字段混着用。
 *
 * 现在**种类决定字段**：`kind: "draw"` 才带 `drawIndex`，`kind: "erase"` 才带
 * `erased`。新增一种手势 = 在联合里加一支 + 在手势表里加一条，TypeScript 会强制
 * 两处都写（`satisfies` 对键做穷尽检查）。
 *
 * # 哪些字段在基础里
 *
 * 基础字段全部是"按下那一刻就确定、整个手势期间不改"的事实：指针 id、按下坐标、
 * 按下时的修饰键、锚点、原选区、冻结的吸附判定、手势开始时的音符表。唯一可变的
 * 是 `dragging` / `lastPoint` / `lastX` / `lastY`（每帧更新，120Hz 路径）。
 *
 * # 为什么还有 ExpressionGestureState
 *
 * 控制器行的手势（描点 / 拖点 / 擦点）与音符手势不共享任何字段，也不共享
 * `gestureRef`：它们各自持有"同一时刻只允许一个手势"的守卫。合成一个联合只会让
 * 每个 `switch` 多出永远不会命中的分支。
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

/** 手势类型（联合的判别式）。 */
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

/** 所有手势共享的、按下那一刻就冻结的事实。 */
export interface MidiGestureBase {
    readonly pointerId: number;
    /**
     * 手势按下时捕获指针的那块画布。
     *
     * 【为什么必须记下来】收尾时要把光标复位（平移结束后不能停在 grabbing）。
     * 旧实现在收尾时传 `null`，而 `applyCursor` 对 null 直接返回 —— 等于没复位，
     * 用户看到的是"松手后光标还是抓取状"（D-03）。
     */
    readonly captureTarget: HTMLCanvasElement | null;
    /** 按下时的视口坐标（只用于 4px 阈值判定）。 */
    readonly startX: number;
    readonly startY: number;
    /** 按下时的修饰键状态。拖拽语义只看它，不看中途变化。 */
    readonly downMods: MidiSelectionModifierState;
    /** 按下处的内容点（框选 / 绘制的锚点）。 */
    readonly anchorPoint: MidiContentPoint;
    /** 按下前的选区（框选模式用）。 */
    readonly originSelection: ReadonlySet<MidiNoteHandle>;
    /** 按下那一刻冻结的吸附判定（起点锁死、终点实时）。 */
    readonly startLatch: MidiSnapLatch;
    /** 手势开始时的音符表（confirmed / pending 视图）。 */
    readonly base: readonly MidiNote[];
    /** 力度 lane 用：lane 顶边在客户端坐标中的位置（其余手势为 0）。 */
    readonly laneTop: number;
    readonly laneHeight: number;
    /** 是否已越过 4px 阈值（手势期间由 move 升级）。 */
    dragging: boolean;
    /** 最近一次指针的内容点。 */
    lastPoint: MidiContentPoint;
    /** 最近一次指针的视口坐标（读数气泡用）。 */
    lastX: number;
    lastY: number;
}

/**
 * 一次卷帘手势。
 *
 * 【为什么 `indices` 在力度手势里也有】力度手势同样"作用在这几枚音符上"：
 * 收尾时选区要保持在它们身上（与移动完全一致）。`draw` 也带它，因为绘制结束后
 * 新建的那一枚要被选中 —— 那时它就是"下标集合只有一项"。
 */
export type MidiGesture =
    | (MidiGestureBase & { kind: "empty" })
    | (MidiGestureBase & {
          kind: "draw";
          drawIndex: number;
          indices: number[];
          primaryIndex: number;
      })
    | (MidiGestureBase & { kind: "move"; indices: readonly number[]; primaryIndex: number })
    | (MidiGestureBase & { kind: "resize-left"; indices: readonly number[]; primaryIndex: number })
    | (MidiGestureBase & { kind: "resize-right"; indices: readonly number[]; primaryIndex: number })
    | (MidiGestureBase & { kind: "copy-move"; indices: readonly number[]; primaryIndex: number })
    | (MidiGestureBase & { kind: "velocity"; indices: number[]; primaryIndex: number })
    | (MidiGestureBase & { kind: "velocity-ramp"; indices: number[]; primaryIndex: number })
    | (MidiGestureBase & { kind: "velocity-paint"; indices: number[]; primaryIndex: number })
    | (MidiGestureBase & { kind: "erase"; erased: Set<number> })
    | (MidiGestureBase & { kind: "marquee" })
    | (MidiGestureBase & { kind: "menu" })
    | (MidiGestureBase & { kind: "pan"; panLeft: number; panTop: number });

/** 某种手势的具体类型（手势表里每一条的参数类型）。 */
export type MidiGestureOf<K extends GestureKind> = Extract<MidiGesture, { kind: K }>;

/**
 * 构造一种手势：基础字段 + 这一支独有的字段。
 *
 * 【为什么需要它】判别式经常是**算出来的**（"按住复制键就是 copy-move，否则看命中
 * 的是边缘还是主体"）。直接写对象字面量时 `kind` 的类型是一个联合，TypeScript
 * 无法把它归到联合的某一支；这个函数把"归位"收在一处（唯一的断言），调用点仍然
 * 逐字段检查。
 */
export function makeGesture<K extends GestureKind>(
    base: MidiGestureBase,
    kind: K,
    extra: Omit<MidiGestureOf<K>, keyof MidiGestureBase | "kind">,
): MidiGestureOf<K> {
    return { ...base, kind, ...extra } as MidiGestureOf<K>;
}

/**
 * 控制器行的手势状态（与音符手势**分开**一份）。
 *
 * 【为什么不塞进 MidiGesture】音符手势的字段（选区、下标、草稿音符表）在这里
 * 一个都用不上；硬塞进去会让每个分支多一条永远不会命中的路径，也会让
 * "同一时刻只允许一个手势"这条不变量更难保证。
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
