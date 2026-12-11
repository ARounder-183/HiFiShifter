/**
 * 手势状态：一次指针交互的全部可变事实、判定与几何。
 *
 * 这一份合并了原来的 `midiGesturePlanner`（按下之后到底发生了什么）、
 * `midiGestureSnap`（这一次移动吸附到哪张网格）与 `midiGestureStretch`
 * （时间伸缩的比例换算）。它们都只回答"这一帧的纯数据是什么"，与手势表
 * （"每种手势做什么"）和收尾（"松手提交什么"）分开。
 *
 * # 为什么状态与判定在一起
 *
 * 判定的输入是 `MidiGestureBase`，输出是手势种类 / 是否升级 / 松手结局 ——
 * 全部是状态机自己的词汇。把它们拆开时，读的人要在两份文件之间来回确认
 * "这个字段在哪一支里是活的"。
 */

import type { MidiExpressionEvent, MidiNote } from "../../../features/midiEditor/types";
import type { MidiExpressionSource } from "../../../features/midiEditor/lanes";
import type { MidiNoteHandle } from "./midiNoteIdentity";
import type { MidiSelectionModifierState } from "./midiSelection";
import type { MidiSnapLatch } from "./midiSnapLatch";
import type { MarqueeMode } from "../../../features/selection/marqueeMode";
import { isModifierActive } from "../../../features/keybindings/keybindingsSlice";
import { withMidiSnapTargets } from "../../../features/midiEditor/snapTargets";
import type { MidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import type { MidiGestureContext } from "./midiGestureTable";
import { stretchNotes } from "./midiTimeStretch";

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

/** 点击 vs 拖拽的分界（CSS px）。与 Clip 的 4px 同一口径。 */
export const MIDI_GESTURE_DRAG_THRESHOLD_PX = 4;

/**
 * 空手势越过阈值时的结局。
 *
 * 【为什么**只有两态**】这里曾经有第三态 `ignored-beyond-item`：按下点在"片段末端"
 * 之后就不创建音符，并弹一句「超出可编辑范围」。而那个"末端"是**画布长度**
 * （max(内容, 工程, 4 小节) + 1 小节）—— 用户从没设过它，它还会跟着工程里别的片段
 * 变长。于是"把内容接长"这个最正常的动作被一个派生的数拒绝了。
 *
 * 上界只剩 `MIDI_TIME_MAX_SEC`（24 小时，物理），而它由 planner 自己夹，不需要
 * 在手势判定里再判一次。
 */
export type MidiEmptyUpgrade = "draw" | "ignored-readonly";

/**
 * 空手势要不要在这一帧升级成绘制。
 *
 * @param args.canWrite 当前 take 是否可写。只读不是"不能移动播放头"，
 *   但确实不能创建音符 —— 手势本身继续存在，只是永远不升级。
 */
export function planEmptyGestureUpgrade(args: { readonly canWrite: boolean }): MidiEmptyUpgrade {
    if (!args.canWrite) return "ignored-readonly";
    return "draw";
}

/**
 * 按下时的**手势种类判定**（纯函数）。
 *
 * # 为什么单独抽出来
 *
 * 它是"按了什么 → 开哪种手势"的唯一真源，而它有三条**顺序**规则，写在一串 `if`
 * 里时只能靠读代码确认：
 *
 * 1. **右键优先于左键**：右键永远是菜单 / 框选，绝不移动音符；
 * 2. **中键不进入手势表**：中键平移由共享的 `middlePan` 原语独立管理；
 * 3. **擦除修饰键旁路选择修饰键**：按住 Alt 时即使同时按着多选键，也是擦除。
 *
 * 这三条在 `midiGesturePlanner.test.ts` 里各有一条顺序单测。
 *
 * @returns 手势种类；`null` = 这个按键不开始任何手势（侧键 / 第四键）。
 */
export function resolveMidiGestureKind(args: {
    /** `PointerEvent.button`：0 左、1 中、2 右。 */
    readonly button: number;
    /** 按下时是否按着「擦除」修饰键（`modifier.noteErase`）。 */
    readonly eraseModifier: boolean;
    /** 按下时是否按着「复制拖动」修饰键（`modifier.noteCopyDrag`）。 */
    readonly copyModifier: boolean;
    /** 命中的音符（含命中的边缘）；`null` = 空白。 */
    readonly hit: { readonly edge: "left" | "right" | null } | null;
}):
    | "menu"
    | "erase"
    | "empty"
    | "draw"
    | "copy-move"
    | "resize-left"
    | "resize-right"
    | "stretch"
    | "move"
    | null {
    if (args.button === 1) return null;
    if (args.button === 2) return "menu";
    if (args.button !== 0) return null;
    /*
     * 【Alt 在右缘上是伸缩，不是擦除】两个动作共用一个修饰键是刻意的：
     * "我要改这一枚的音符"（擦掉）与"我要改这一段的时间"（拉伸）都是**按住 Alt
     * 再动**，区别只在按下的位置 —— 边缘是伸缩，主体是擦除。
     */
    if (args.eraseModifier) return args.hit?.edge === "right" ? "stretch" : "erase";
    if (args.hit == null) return "empty";
    if (args.copyModifier) return "copy-move";
    if (args.hit.edge === "left") return "resize-left";
    if (args.hit.edge === "right") return "resize-right";
    return "move";
}

/**
 * 这一种手势**会不会把内容推到文档末端之外**。
 *
 * 【为什么必须是一门判据，而不是"每处都调一下"】手势期间内核把可滚上限临时推远
 * （见 `extendContentTo`），好让边缘自动滚屏真的能继续走。而"推远"这件事只有
 * **会产生更远内容**的手势才需要：
 *
 * - 绘制 / 移动 / 拉伸 / 复制拖动：内容可能被推到右缘之外 ⇒ 需要；
 * - 描点 / 拖点：控制器点可能被画 / 拖到右缘之外 ⇒ 需要；
 * - 擦除：删除只会让内容变短 ⇒ 不需要；
 * - 右键框选：选择不产生内容 ⇒ 不需要；
 * - 力度（柱 / 斜坡 / 涂抹）：只改纵向值，时间一点不动 ⇒ **完全不需要**；
 * - 空白按下（还没决定）：决定之后再升级 ⇒ 不需要。
 *
 * 旧实现在每一次 move 里无条件调用它，于是"拖力度柱"这种纯纵向手势也会把可滚
 * 上限推来推去。上限本身不进滚动条几何（那是文档宽的事），但"推了又放"会让
 * 原生 spacer 每一帧改一次宽度 —— 那是可见的抖动来源。
 */
export function midiGestureExtendsTime(kind: MidiAnyGestureKind): boolean {
    switch (kind) {
        case "draw":
        case "move":
        case "resize-left":
        case "resize-right":
        case "stretch":
        case "copy-move":
        case "expression-stroke":
        case "expression-point":
            return true;
        default:
            return false;
    }
}

/**
 * 这一种手势**会不会自己产生指针读数**。
 *
 * 【为什么需要这条判据】读数气泡只有一个，悬停与手势共用（见 `midiReadoutOwner`）。
 * 按下的一刻，屏上那枚悬停读数描述的**正是**指针下这一枚东西，而手势读数要到第一次
 * 移动才产生。于是"按下"必须二选一：
 *
 * - **有读数** ⇒ 把悬停读数原地**移交**给手势（不藏、不动内容），第一次移动再换成
 *   手势读数。若在这里先藏掉，用户看到的就是"按住鼠标读数消失、一动又回来"。
 * - **没有读数** ⇒ 立刻藏掉。擦除要删的那一枚、右键框选与空白按下都不会产生读数，
 *   把悬停读数留在屏上等于让一枚已经不存在的东西继续说话。
 *
 * 【为什么是穷尽的 Record 而不是一串 case】新增一种手势时必须回答这个问题；写成
 * switch + default 的话，漏掉的那一种会静默地归入"没有读数"。
 */
const MIDI_GESTURE_SHOWS_READOUT: Record<MidiAnyGestureKind, boolean> = {
    // 空白按下：升级成绘制之后才有读数（那时它已经是 `draw`）。
    empty: false,
    move: true,
    "resize-left": true,
    "resize-right": true,
    stretch: true,
    "copy-move": true,
    draw: true,
    // 擦除：读数要描述的那一枚正被删掉 ⇒ 没有读数。
    erase: false,
    // 右键：菜单 / 框选都不产生读数。
    menu: false,
    velocity: true,
    "velocity-ramp": true,
    "velocity-paint": true,
    // 空白起笔：按下点这一刻的曲线值就是读数（升级成描点之前也成立）。
    "expression-empty": true,
    "expression-stroke": true,
    "expression-point": true,
    // 擦点：同 `erase`。
    "expression-erase": false,
};

/** 这一次手势会不会自己产生指针读数（见上）。 */
export function midiGestureShowsReadout(kind: MidiAnyGestureKind): boolean {
    return MIDI_GESTURE_SHOWS_READOUT[kind];
}

/** 松手时的结局。 */
export type MidiGestureRelease = "seek" | "commit-draw" | "commit-edit" | "discard";

/**
 * 松手该做什么。
 *
 * - 空手势且未越过阈值 ⇒ `seek`（只移动播放光标）；
 * - 绘制且真的有一枚草稿 ⇒ `commit-draw`；
 * - 其他越过了阈值的手势 ⇒ `commit-edit`（移动 / 拉伸 / 擦除各自收尾）；
 * - 空手势却越过了阈值（只读）⇒ `discard`：既不 seek 也不创建。
 */
export function planMidiGestureRelease(args: {
    readonly kind: "empty" | "draw" | "other";
    readonly dragging: boolean;
    readonly hasDraftNote: boolean;
}): MidiGestureRelease {
    if (args.kind === "empty") {
        if (args.dragging) return "discard";
        return "seek";
    }
    if (args.kind === "draw") {
        return args.dragging && args.hasDraftNote ? "commit-draw" : "discard";
    }
    return args.dragging ? "commit-edit" : "discard";
}

/** 这一次移动是否"免吸附"（按下时按住 Alt 的那一路永不吸附，与绘制同一条）。 */
export function noSnapFor(
    gesture: MidiGestureBase,
    ctx: MidiGestureContext,
    event: globalThis.PointerEvent,
): boolean {
    return gesture.downMods.altKeyDown ? false : isModifierActive(ctx.kbNoSnap, event);
}

/**
 * 带**目标集合**的吸附网格（见 `features/midiEditor/snapTargets`）。
 *
 * 网格本身不带目标；这一层装饰器让"拖到内容末端"变成一次**吸附**而不是"顶住了"。
 * 三个 planner 仍然只认识 `grid.snapSec(sec)` —— 它们不需要知道这里发生了什么。
 *
 * 【为什么只有一个末端】这条 take 只有一个用户定义过的末端：**内容长度**
 * （= 循环点）。旧实现还喂进来一个"片段边界"，而那其实是**画布长度**
 * （max(内容, 工程, 4 小节) + 1 小节）—— 一个用户没设过、还会随工程里别的片段
 * 变化的派生数。吸到它，等于让音符自己跳到一个没人画过的地方。
 */
export function snapGridFor(gesture: MidiGestureBase, ctx: MidiGestureContext): MidiMusicalGrid {
    return withMidiSnapTargets(ctx.grid, {
        contentEndSec: ctx.takeLengthSec,
        /*
         * 播放头与音符吸附默认关（见 `DEFAULT_MIDI_SNAP_TARGETS`）；关着时
         * `withMidiSnapTargets` 不看这个字段，所以取值本身没有成本。
         */
        playheadSourceSec: ctx.readPlayheadSourceSec(),
        notes: gesture.base,
        targets: ctx.midiSettings.snapTargets,
        pxPerSec: ctx.readViewport().pxPerSec,
    });
}

/**
 * 时间伸缩：把"拖到哪一秒"换算成**比例**，整组按比例缩放（锚点 = 选区起点）。
 *
 * 【为什么按比例而不是按像素】伸缩的定义就是"变快 / 变慢"：拖到一半长，
 * 每个音符都该短一半。按像素加会让长音符变、短音符不变 —— 那不是伸缩，是变形。
 *
 * 【为什么锚点是选区起点】它与对话框里的「锚点 = 起点」是同一条规则；右键菜单 /
 * 对话框 / 拖拽三条入口因此说同一句话。
 */
export function stretchMove(
    gesture: MidiGestureOf<"stretch">,
    ctx: MidiGestureContext,
    event: globalThis.PointerEvent,
): void {
    const base = gesture.base;
    let minStart = Number.POSITIVE_INFINITY;
    let maxEnd = Number.NEGATIVE_INFINITY;
    for (const index of gesture.indices) {
        const note = base[index];
        if (!note) continue;
        minStart = Math.min(minStart, note.startSec);
        maxEnd = Math.max(maxEnd, note.endSec);
    }
    if (!Number.isFinite(minStart) || !Number.isFinite(maxEnd)) return;
    const originalSpan = maxEnd - minStart;
    if (originalSpan <= 1e-6) return;
    /* 落点先过吸附网格：伸缩到"下一格"是最常见的用法，而吸附关掉时它原样返回。 */
    const rawEnd = Math.max(minStart, gesture.lastPoint.sec);
    const endSec =
        ctx.snapEnabled && !noSnapFor(gesture, ctx, event)
            ? snapGridFor(gesture, ctx).snapSec(rawEnd)
            : rawEnd;
    const factor = Math.min(4, Math.max(0.1, (endSec - minStart) / originalSpan));
    const next = stretchNotes({
        notes: base,
        indices: gesture.indices,
        factor,
        anchor: "start",
        gridSec: ctx.grid.minStepSecAt(minStart),
    });
    if (!next) return;
    ctx.draftRef.current = next;
    const primary = next[gesture.primaryIndex];
    ctx.snapGuideRef.current = { startSec: null, endSec: primary?.endSec ?? null };
    if (primary) {
        ctx.readout.showPointer(event, [
            ctx.readoutPosition(primary.endSec),
            ctx.tVars("midi_readout_length_value", {
                label: ctx.t("midi_readout_length"),
                value: ctx.readoutDuration(primary.endSec - primary.startSec),
            }),
        ]);
    }
    ctx.repaint();
}
