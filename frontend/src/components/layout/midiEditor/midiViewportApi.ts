/**
 * 卷帘视口的**公开形状**：入参、React 侧状态、以及面板各处拿到的那张 API。
 *
 * # 为什么单独一份
 *
 * 这些类型有四十多个消费者（画布、标尺、滚动条、手势、模型门面…），而它们的实现
 * 只有一个（`useMidiViewportState`）。把类型与实现放在一起时，任何一个只想引用
 * "视口能做什么"的模块都会 import 到那份一千行的 hook —— 于是"谁依赖谁"彻底看不清。
 *
 * 【为什么 API 是一张平表而不是几个子对象】调用点是命令式绘图代码，每个消费者只用
 * 三五个字段；分包会强迫它们先记住"这个在哪个包里"。
 */
import type React from "react";

import type { AutoScrollMode } from "../../../utils/autoFollowScroll";
import type { GridSize } from "../../../features/session/sessionTypes";
import type { TempoMap } from "../../../utils/tempoMap";
import type { TimelineTick } from "../timeline/runtime/buildTimelineTicks";
import type { MidiWheelBindings, MidiWheelSurface } from "./midiWheelMatrix";
import type { MidiEditorSessionViewport } from "./midiEditorSessionCache";
import type { MidiViewport } from "./midiViewport";
import type { MidiFrame, MidiViewportKernel } from "./midiViewportKernel";
import type { MidiViewportBus } from "./midiViewportBus";
import type { TimeUnit, TimeUnitChoice } from "../timeline/timeFormat";

/** 卷帘的实时视口（绘制读它，不经过 React）。 */
export type MidiLiveViewport = MidiFrame;

export interface MidiViewportStateArgs {
    /** 片段长度（源域秒），用于内容宽度。 */
    readonly lengthSec: number;
    readonly primaryUnit: TimeUnit;
    readonly secondaryUnit: TimeUnitChoice;
    readonly bpm: number;
    readonly beatsPerBar: number;
    readonly grid: GridSize;
    readonly minLabelSpacingPx: number;
    readonly minGridSpacingPx: number;
    readonly swingPercent: number;
    readonly tempoMap: TempoMap | null;
    /** 滚轮语义的修饰键绑定（来自键位设置，见 midiWheelMatrix）。 */
    readonly wheelBindings: MidiWheelBindings;
    /** 打开绑定时要恢复的视口（会话缓存）。 */
    readonly initialViewport?: MidiEditorSessionViewport | null;
    /** 只在"换了一条绑定"时恢复一次。 */
    readonly restoreKey?: string;
    /**
     * 会话里的「基于播放光标缩放」（与时间轴 / 参数编辑器同一个字段）。
     *
     * 【为什么 MIDI 必须读它】它是工具条上的一个开关。旧实现只在时间轴与参数编辑器
     * 里生效 —— 用户在 MIDI 面板打开它，滚轮缩放仍然锚在指针上。
     */
    readonly playheadZoomEnabled: boolean;
    /**
     * 播放头在**源域**的位置；null = 播放头不在片段内。
     *
     * 【为什么是一个读取器而不是一个数】播放头由传输层的驱动逐帧写入 ref，
     * 不经过 React 渲染。传一个数会在下一次渲染之前一直是旧的。
     */
    readonly readPlayheadSourceSec: () => number | null;
    /**
     * 面板根节点（判断"本实例是不是活跃的 MIDI 面板"）。
     *
     * 【为什么必须判活跃】面板可以开多个实例。不判的话，一次工具条缩放会把所有
     * MIDI 面板一起缩放 —— 而用户点的那一个只是其中一个。
     */
    readonly rootRef: React.RefObject<HTMLElement | null>;
}

/**
 * React 侧的视口状态。
 *
 * 四个字段各有唯一写者：前两个由**事务**写（一次不可中断的提交），后两个由内核的
 * 量化通知写。**没有任何字段被两处写过** —— 这是 I1 在类型上可读的那一半。
 */
export interface MidiViewportReactState {
    /** 精确值（事务写）。 */
    readonly pxPerSec: number;
    /** 精确值（事务写）。 */
    readonly rowHeightPx: number;
    /** 量化到 256px，**只**服务刻度窗口化。 */
    readonly scrollLeftAnchorPx: number;
    /** 量化到 64px，只服务纵向窗口化。 */
    readonly scrollTopAnchorPx: number;
}

export interface MidiEditorViewportApi {
    /** 视口内核（唯一真值；滚动条、网格总线、帧日志都读它）。 */
    readonly kernel: MidiViewportKernel;
    /**
     * 视口总线：内核每帧提交一次投影，sticky 图层（网格 / 片段边界）注册在它上面。
     *
     * 【为什么图层必须走总线】内容变化（选区 / 草稿）走 `subscribePaint`；
     * 视口变化必须让**每一层**都在同一帧里按同一投影重画 —— 少一层就是可
     * 见的错位（网格停在旧偏移正是这么来的）。两条通道不重叠，见总线头注。
     */
    readonly bus: MidiViewportBus;
    /** React 侧的视口：`pxPerSec` / `rowHeightPx` 是精确值，滚动位置是量化锚点。 */
    readonly viewport: MidiViewport;
    readonly canvasWidthPx: number;
    readonly canvasHeightPx: number;
    readonly pxPerSec: number;
    readonly rowHeightPx: number;
    readonly timelineTicks: readonly TimelineTick[];
    readonly scrollerRef: React.RefObject<HTMLDivElement | null>;
    readonly spacerRef: React.RefObject<HTMLDivElement | null>;
    /** 挂载原生 scroller（同时通知内核）。 */
    readonly setScroller: (element: HTMLDivElement | null) => void;
    /** 挂载 spacer（同时通知内核）。 */
    readonly setSpacer: (element: HTMLDivElement | null) => void;
    readonly rulerContentRef: React.RefObject<HTMLDivElement | null>;
    readonly hScrollbarThumbRef: React.RefObject<HTMLDivElement | null>;
    readonly vScrollbarThumbRef: React.RefObject<HTMLDivElement | null>;
    readonly hScrollbarTrackRef: React.RefObject<HTMLDivElement | null>;
    readonly vScrollbarTrackRef: React.RefObject<HTMLDivElement | null>;
    /** 读取**精确**视口（绘制、命中、读数都用它）。 */
    readonly readViewport: () => MidiLiveViewport;
    /** 读取精确滚动位置（标尺的 `scrollLeftLive`）。 */
    readonly readScrollLeft: () => number;
    /** 订阅"视口变了"（滚动 / 缩放 / 尺寸变化）。 */
    readonly subscribe: (listener: () => void) => () => void;
    /** 画布上报自己的 CSS 尺寸（与滚动容器同尺寸，正常路径由 ResizeObserver 量）。 */
    readonly reportCanvasSize: (widthPx: number, heightPx: number) => void;
    readonly onScroll: () => void;
    readonly handleSurfaceWheel: (
        surface: MidiWheelSurface,
        event: WheelEvent,
        scrollbarZone?: "horizontal" | "vertical" | null,
    ) => void;
    readonly handleRulerWheel: (event: WheelEvent) => void;
    readonly handleRollWheel: (event: WheelEvent) => void;
    readonly handleScrollbarWheel: (zone: "horizontal" | "vertical", event: WheelEvent) => void;
    /** 水平缩放（一次事务）。 */
    readonly zoomBy: (factor: number, anchorClientX?: number | null) => void;
    /** 纵向缩放（一次事务）。 */
    readonly zoomVerticalBy: (factor: number, anchorClientY?: number | null) => void;
    readonly zoomToRange: (startSec: number, endSec: number) => void;
    readonly zoomToPitchRange: (lowPitch: number, highPitch: number) => void;
    readonly scrollToSec: (sec: number) => void;
    readonly autoScrollTo: (sec: number, mode: AutoScrollMode) => void;
    readonly centerOnPitch: (pitch: number) => void;
    readonly scrollBy: (deltaLeftPx: number, deltaTopPx: number) => void;
    readonly scrollToPx: (leftPx: number, topPx: number) => void;
    readonly captureViewport: () => MidiEditorSessionViewport;
    readonly applyViewport: (state: MidiEditorSessionViewport) => void;
    /**
     * 手势期间把**可滚上限**临时推到这一秒。
     *
     * 三条语义，缺一条就会回到用户报告的问题：
     * 1. **只增不减**（同一次手势里往回拉无效）；
     * 2. **绝不小于文档**（否则就是把文档改短，滚动条 thumb 当场变长）；
     * 3. **只改可滚上限，不改文档宽**（滚动条几何一个像素都不动）。
     *
     * 【为什么是命令式】它每帧被调用一次，而调用它的地方（手势派发）已经在"不碰
     * React"的纪律里。走 state 就是每个 pointermove 一次全树重渲染 —— 而那正是
     * 音符拖动最贵的一帧。
     *
     * 【为什么需要它】墙拆掉之后还剩一个**物理**约束：视口只能滚到
     * `canvasLengthSec`。把音符拖到右缘时，边缘自动滚屏会撞在这个上限上 ——
     * 于是"能拖多远"仍然取决于**拖动前**的画布长度。
     */
    readonly extendContentTo: (sec: number) => void;
    /**
     * 手势结束：**交还**临时可滚上限。
     *
     * 不是立刻缩回旧文档，而是登记"待交还"：这一次提交若真的改了内容长度，等新
     * 长度写进内核后再交还；没改则下一帧交还。见实现处那段注释。
     */
    readonly releaseContentExtension: () => void;
}
