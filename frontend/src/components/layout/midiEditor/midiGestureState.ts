/**
 * 手势状态：**一次指针交互的全部可变事实**（两个可辨识联合）。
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
 * # 为什么是**两个**联合
 *
 * 卷帘手势与控制器行手势作用在两种不同的数据上（音符表 vs 事件表），共享的只有
 * "按下那一刻冻结的事实"。合成一个联合会让两张表都出现永远命中的分支：卷帘的
 * 收尾表里要写"力度手势怎么办"，而那一支根本到不了。
 *
 * 它们共享的是 **`gestureRef`**（"同一时刻只允许一个手势"）与 `gestureEndRef`
 * （Esc 取消）：两个机器各自穷尽自己的表，守卫只有一个。
 *
 * # 哪些字段在基础里
 *
 * 基础字段全部是"按下那一刻就确定、整个手势期间不改"的事实：指针 id、按下坐标、
 * 按下时的修饰键、锚点、原选区、冻结的吸附判定、手势开始时的音符表。唯一可变的
 * 是 `dragging` / `lastPoint` / `lastX` / `lastY`（每帧更新，120Hz 路径）。
 */

import type { MidiExpressionEvent, MidiNote } from "../../../features/midiEditor/types";
import type { MidiExpressionSource } from "../../../features/midiEditor/lanes";
import type { MidiNoteHandle } from "./midiNoteIdentity";
import type { MidiSelectionModifierState } from "./midiSelection";
import type { MidiSnapLatch } from "./midiSnapLatch";
import type { MarqueeMode } from "../../../features/selection/marqueeMode";

/** 内容坐标点（秒, 音高）。手势的唯一真相。 */
export interface MidiContentPoint {
    readonly sec: number;
    readonly pitch: number;
}

/**
 * 框选：**矩形与命中预览是同一个对象**。
 *
 * 【为什么必须合成一个】旧实现有两个 ref —— `marqueeRef`（画布读它画框）与
 * `previewSelectionRef`（选区读它高亮）。松手时只清了后者，于是选择框**永久留在
 * 画布上**，直到下一次快照到达触发 `clearTransient`。分成两个字段之后，"矩形消失
 * 但预览还在"这类分叉在类型上就写不出来。
 *
 * `hits` 是命中下标（不是 handle）：手势期间每个 move 都要算一次，为几百枚命中
 * 各拼一次身份字符串是这条 120Hz 路径上的主要分配来源。下标在松手那一刻才转 key。
 */
export interface MidiMarquee {
    readonly anchor: MidiContentPoint;
    readonly current: MidiContentPoint;
    /** 本次框选的临时模式（每次手势从 normal 开始）。 */
    readonly mode: MarqueeMode;
    /** 命中下标；`null` = 还没算过。 */
    readonly hits: ReadonlySet<number> | null;
    /**
     * **当前有效选择**：`merge(origin, hits, mode)` 的结果。
     *
     * 【为什么它与 hits 必须分开】命中集只是中间量。Ctrl 框选的最终结果是
     * "旧集合与命中集的对称差"，Shift 框选是"替换" —— 两者都不是 hits。
     * 画布 / 力度行 / 控制器行读的是它，因此**框选期间看到的就是松手后的结果**。
     */
    readonly effective: ReadonlySet<number>;
}

/**
 * 卷帘手势的种类（联合的判别式）。
 *
 * 【为什么没有 `marquee`】左键在空白处**只有一种**语义（绘制），框选**只有**右键
 * 一种到达方式（`menu` 越过 4px 阈值之后就是框选）。曾经存在过一个 `marquee`
 * 种类：判定函数从不返回它，表里那一条永远执行不到 —— 一个"看起来有、实际没有"
 * 的分支比缺一条更坏，因为它让人以为左键也能框选。
 */
export type MidiGestureKind =
    | "empty"
    | "move"
    | "resize-left"
    | "resize-right"
    /**
     * **时间伸缩**：`Alt` + 拖音符右缘（与片段边缘的时间伸缩同一条语言）。
     *
     * 【为什么它不是一个"模式开关"】DAW 的主路径是拖边缘：按住一个修饰键、
     * 拖那条边、松手。开一个"时间伸缩工具"意味着用户要先离开音符、点工具、
     * 再回来 —— 而他要改的正是刚才那枚音符。
     */
    | "stretch"
    | "copy-move"
    | "draw"
    | "erase"
    | "menu";

/**
 * 控制器行手势的种类。
 *
 * 【为什么是一条常量元组】它是"哪些种类属于行栈"的唯一清单：类型守卫
 * `isMidiLaneGesture` 由它推导，门禁拿它与手势表的键对比（表少一条 = 测试红）。
 */
export const MIDI_LANE_GESTURE_KINDS = [
    "velocity",
    "velocity-ramp",
    "velocity-paint",
    /*
     * 控制器行的四种手势与卷帘音符**同一套语法**：
     * 空白按下 = 还没决定（`expression-empty`），越过 4px 才升级成绘制；
     * 按在点上 = 选中（`expression-point`），拖动才移动；
     * Alt = 擦除（`expression-erase`），按下命中就立刻删草稿。
     *
     * 【为什么空白要单独一支】旧实现在按下的一瞬间就造点，于是"单击空白"
     * 会写事件、"双击空白"会先建后删。留一支"还没决定"的状态，才能让
     * 单击 = 定位、拖动 = 绘制、双击 = 插入这三件事各自成立。
     */
    "expression-empty",
    "expression-stroke",
    "expression-point",
    "expression-erase",
] as const;

export type MidiLaneGestureKind = (typeof MIDI_LANE_GESTURE_KINDS)[number];

/**
 * 两张手势表的键的**并集**。
 *
 * 【为什么要有这个名字】有几条判据对两个手势机都要成立 —— "会不会把内容推到
 * 文档末端之外"（`midiGestureExtendsTime`）、"会不会自己产生指针读数"
 * （`midiGestureShowsReadout`）。让每个判据各拼一遍联合，就等于让"新增一种手势"
 * 变成"在 N 个地方各补一行"，而漏掉的那一处不会有任何报错。
 */
export type MidiAnyGestureKind = MidiGestureKind | MidiLaneGestureKind;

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
    /**
     * lane 的高度（力度手势把 y 位移换算成力度增量）。
     *
     * 【为什么只有高度，没有"顶边"】顶边曾经也在这里（`laneTop`），用途是把
     * `event.clientY` 换算成"画布相对 y"。而 `startY` / `lastY` **本来就是**
     * 画布相对坐标（按下与每次移动都算好了），顶边只是把同一件事再说一遍 ——
     * 一个字段就是一条"两套坐标系"的裂缝：只要有一处忘了减它，指针与值就错开
     * 一整个面板的高度。
     */
    readonly laneHeight: number;
    /** 是否已越过 4px 阈值（手势期间由 move 升级）。 */
    dragging: boolean;
    /** 最近一次指针的内容点。 */
    lastPoint: MidiContentPoint;
    /** 最近一次指针的视口坐标（读数气泡用）。 */
    lastX: number;
    lastY: number;
    /**
     * 拖动中的**方向约束**（约束循环器写它）。
     *
     * `free` = 两轴都动；`x` = 只允许改时间；`y` = 只允许改音高。缺省按 `free`。
     * 它必须**在吸附之前**生效：先吸附再清零会让竖直拖动被水平格点拉走。
     */
    axisConstraint?: "free" | "x" | "y";
}

/**
 * 一次卷帘手势。
 *
 * 【为什么 `indices` 在绘制手势里也有】绘制结束后新建的那一枚要被选中 ——
 * 那时它就是"下标集合只有一项"。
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
    | (MidiGestureBase & { kind: "stretch"; indices: readonly number[]; primaryIndex: number })
    | (MidiGestureBase & { kind: "copy-move"; indices: readonly number[]; primaryIndex: number })
    | (MidiGestureBase & { kind: "erase"; erased: Set<number> })
    | (MidiGestureBase & { kind: "menu"; marqueeMode: MarqueeMode });

/** 控制器行手势的公共部分：一条曲线、一个写入通道、一份事件表。 */
export interface MidiLaneGestureBase extends MidiGestureBase {
    /** 这条行是谁（草稿按它归属：只有正在拖的那一行读草稿）。 */
    readonly laneId: string;
    /** 这条行画的是哪条曲线（弯音 / 某个 CC）。 */
    readonly source: MidiExpressionSource;
    /** 新点写进哪个通道（显示过滤为空时的默认通道）。 */
    readonly channel: number;
    /** 手势开始时的**事件**表（与 `base` 的音符表是两回事）。 */
    readonly baseEvents: readonly MidiExpressionEvent[];
}

/**
 * 一次控制器行手势。
 *
 * 【为什么力度手势也在这里】它们作用在音符表上，但**只**在行栈里发生：卷帘的
 * 收尾表不该有一条永远到不了的 `velocity` 分支。
 */
export type MidiLaneGesture =
    | (MidiGestureBase & { kind: "velocity"; indices: number[]; primaryIndex: number })
    | (MidiGestureBase & { kind: "velocity-ramp"; indices: number[]; primaryIndex: number })
    | (MidiGestureBase & { kind: "velocity-paint"; indices: number[]; primaryIndex: number })
    | (MidiLaneGestureBase & {
          kind: "expression-empty";
          /**
           * 按下点的吸附后时间与值。
           *
           * 【为什么现在就存下来】越过阈值时它要成为这一笔的**第一个采样**。
           * 到那时再按指针位置重算一次，会把起点挪到"第一个 move 事件"的位置 ——
           * 一笔曲线因此总比手画的短一截。
           */
          readonly anchorTimeSec: number;
          readonly anchorValue: number;
      })
    | (MidiLaneGestureBase & {
          kind: "expression-stroke";
          /** 采样：同一个 x 会被覆盖（见 applyStroke）。 */
          stroke: MidiExpressionSample[];
          /**
           * **上一个采样**落在哪个 x（CSS px）。
           *
           * 【为什么不能用 `lastX`】那个字段是"指针现在在哪"，它在派发之前就被
           * 写成了当前 x。拿它当采样间隔的基准，差值恒为 0 —— 每一帧都覆盖同一个
           * 采样，一笔自由画最终只有一个点。
           */
          lastSampleX: number;
      })
    | (MidiLaneGestureBase & { kind: "expression-point"; pointIndex: number })
    | (MidiLaneGestureBase & { kind: "expression-erase"; erased: Set<number> });

/**
 * 控制器行里"当前选中的那一个点"。
 *
 * 【为什么是 (laneId, index) 而不是一个全局下标】每条行画的是不同的曲线，同一个
 * 下标在两条行里是两个不同的点。带上 laneId 之后，"选中的点属于哪条行"在类型上
 * 就写全了 —— 换行时不需要记得先清空。
 *
 * 【为什么它住在手势层】选中由按下产生、由手势提交或撤销失效；它不参与 React
 * 渲染（画布读 ref 并 requestFrame），与"手势期间不碰 React"同一条纪律。
 */
export interface MidiLanePointSelection {
    readonly laneId: string;
    readonly index: number;
}

/** 一个采样点（描点手势的中间产物）。 */
export interface MidiExpressionSample {
    timeSec: number;
    value: number;
}

/** 任意一次手势（`gestureRef` 的类型）。 */
export type MidiAnyGesture = MidiGesture | MidiLaneGesture;

/** 某种卷帘手势的具体类型（卷帘手势表里每一条的参数类型）。 */
export type MidiGestureOf<K extends MidiGestureKind> = Extract<MidiGesture, { kind: K }>;

/** 某种行栈手势的具体类型（行栈手势表里每一条的参数类型）。 */
export type MidiLaneGestureOf<K extends MidiLaneGestureKind> = Extract<
    MidiLaneGesture,
    { kind: K }
>;

const MIDI_LANE_GESTURE_KIND_SET: ReadonlySet<string> = new Set(MIDI_LANE_GESTURE_KINDS);

/** 这次手势属于行栈吗（唯一的类型守卫，两个手势机共用）。 */
export function isMidiLaneGesture(gesture: MidiAnyGesture): gesture is MidiLaneGesture {
    return MIDI_LANE_GESTURE_KIND_SET.has(gesture.kind);
}

/**
 * 构造一种卷帘手势：基础字段 + 这一支独有的字段。
 *
 * 【为什么需要它】判别式经常是**算出来的**（"按住复制键就是 copy-move，否则看命中
 * 的是边缘还是主体"）。直接写对象字面量时 `kind` 的类型是一个联合，TypeScript
 * 无法把它归到联合的某一支；这个函数把"归位"收在一处（唯一的断言），调用点仍然
 * 逐字段检查。
 */
export function makeGesture<K extends MidiGestureKind>(
    base: MidiGestureBase,
    kind: K,
    extra: Omit<MidiGestureOf<K>, keyof MidiGestureBase | "kind">,
): MidiGestureOf<K> {
    return { ...base, kind, ...extra } as MidiGestureOf<K>;
}

/** 构造一种行栈手势（同上）。 */
export function makeLaneGesture<K extends MidiLaneGestureKind>(
    base: MidiGestureBase,
    kind: K,
    extra: Omit<MidiLaneGestureOf<K>, keyof MidiGestureBase | "kind">,
): MidiLaneGestureOf<K> {
    return { ...base, kind, ...extra } as MidiLaneGestureOf<K>;
}
