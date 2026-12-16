/**
 * MIDI 卷帘视口的**运行时**：公开形状（API）、帧总线与内核。
 *
 * 投影与变更计划是纯函数，住在 `midiViewport.ts`；这一份只做"把目标写进 DOM、
 * 把一帧广播给图层"。
 */
import type React from "react";

import type { AutoScrollMode } from "../../../utils/autoFollowScroll";
import type { GridSize } from "../../../features/session/sessionTypes";
import type { TempoMap } from "../../../utils/tempoMap";
import type { TimelineTick } from "../timeline/runtime/buildTimelineTicks";
import type { MidiWheelBindings, MidiWheelSurface } from "./midiWheelMatrix";
import type { MidiEditorSessionViewport } from "./midiEditorSessionCache";
import type { TimeUnit, TimeUnitChoice } from "../timeline/timeFormat";
import { frontendLog } from "../../../services/frontendLog";
import { createTimelineAxis, type TimelineAxis } from "../renderKernel/timelineAxis";
import { createViewportBus, type ViewportBus } from "../timeline/runtime/viewportBus";
import { isMirrorEcho } from "../timeline/scrollEcho";
import { quantizeTickAnchor } from "../timeline/runtime/tickAxis";
import {
    clampPxPerSec,
    clampRowHeightPx,
    clampScrollLeftToPx,
    clampScrollTopPx,
    contentHeightPx,
    midiContentWidthPx,
    midiMinPxPerSec,
    midiScrollRange,
    MIDI_DEFAULT_PX_PER_SEC,
    MIDI_DEFAULT_ROW_HEIGHT_PX,
    scrollTopForTopPitch,
    topPitchOf,
    type MidiViewport,
    type MidiViewportCommit,
    type MidiViewportReason,
} from "./midiViewport";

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
    /** 播放头在源域的位置；读取器逐帧写 ref，不走 React 渲染。 */
    readonly readPlayheadSourceSec: () => number | null;
    /** 面板根节点；多实例时只有活跃面板响应工具条缩放。 */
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
     * 手势期间把**可滚上限**临时推到这一秒（只增不减、绝不小于文档、只改可滚上限）。
     * 命令式：它每帧被手势派发调用，走 state 就是每个 pointermove 一次全树重渲染。
     */
    readonly extendContentTo: (sec: number) => void;
    /** 手势结束：登记"待交还"临时可滚上限，等新长度写进内核后再交还。 */
    readonly releaseContentExtension: () => void;
}

/** MIDI 视口总线（在通用总线之上多一个显式释放）。 */
export interface MidiViewportBus extends ViewportBus {
    /** 摘掉内核订阅。重复调用无副作用。 */
    dispose(): void;
}

/**
 * 把一帧内核快照投影成时间轴 axis。
 *
 * 【为什么就是直接搬字段】MIDI 的时间域与时间轴同为"源域秒 → px"，没有任何
 * 偏移或缩放补偿；抄一遍字段比让消费方各自拼一个对象更不容易分叉。
 *
 * @param frame 内核的 live 帧。
 */
export function axisOfFrame(frame: MidiFrame): TimelineAxis {
    return createTimelineAxis({
        pxPerSec: frame.pxPerSec,
        scrollLeftPx: frame.scrollLeftPx,
        scrollTopPx: frame.scrollTopPx,
        viewportWidthPx: frame.viewportWidthPx,
        dpr: frame.dpr,
    });
}

/**
 * 创建 MIDI 视口总线。
 *
 * @param kernel 视口内核（唯一时钟）。
 * @returns 总线实例；内核每帧通知一次，总线同步提交一次投影。
 */
export function createMidiViewportBus(kernel: MidiViewportKernel): MidiViewportBus {
    const bus = createViewportBus(axisOfFrame(kernel.read()));
    let disposed = false;
    const unsubscribe = kernel.subscribe(() => {
        if (disposed) return;
        try {
            bus.commit(axisOfFrame(kernel.read()));
        } catch (error) {
            // 一个图层的绘制异常不该让整帧停摆（与 timelineFrameCommitter 同一纪律）。
            frontendLog("error", "[midiViewportBus] commit failed", error);
        }
    });
    return {
        ...bus,
        dispose() {
            if (disposed) return;
            disposed = true;
            unsubscribe();
        },
    };
}

/** 竖直锚点的量化步长（CSS px）：只为让"内容层跟随"不逐像素重渲。 */
export const MIDI_VERTICAL_ANCHOR_STEP_PX = 64;

/** 一帧的完整视口快照（`MidiViewport` 的超集：投影函数可直接吃它）。 */
export interface MidiFrame extends MidiViewport {
    /** 视口宽高的别名（与 `viewportWidthPx` / `viewportHeightPx` 同值）。 */
    readonly widthPx: number;
    readonly heightPx: number;
    readonly dpr: number;
    readonly frameId: number;
    /**
     * 这一帧是**一次显式缩放提交**的产物时，记下当时提交的缩放。
     *
     * 【为什么需要它】门禁要能回答"这一帧的刻度几何与绘制偏移是不是同一次提交"。
     * 纯滚动帧没有这个字段（它们不改变缩放，也就不可能产生混合帧）。
     */
    readonly committedPxPerSec?: number;
    /** 这一帧的写入原因（诊断用；生产逻辑不读它）。 */
    readonly reason?: MidiViewportReason;
    /**
     * 视口上缘的连续音高（**竖向真值**）。
     *
     * 只作为 dev 调试出口写进 scroller 的 dataset：验收脚本要按"指针在哪个音高"
     * 反算音符中心，读 scrollTop 会在"面板高度变化只改看见多少"的路径上失配。
     */
    readonly topPitch: number;
}

/** 一个参与统一帧提交的图层。 */
export interface MidiFrameLayer {
    readonly name: string;
    paint(frame: MidiFrame): void;
}

/** dev 下的帧日志条目（`window.__midiFrameLog`，环形 240 条）。 */
export interface MidiFrameLogEntry {
    frameId: number;
    scrollLeft: number;
    pxPerSec: number;
    /** 网格本帧实际使用的绘制偏移（必须恒等于 `scrollLeft`）。 */
    gridScrollLeft?: number;
    /** 这一帧是一次缩放事务的产物时，记下提交的缩放（门禁 B12 读它）。 */
    committedPxPerSec?: number;
    reason?: MidiViewportReason;
    phase?: string;
}

export interface MidiViewportKernel {
    /** 挂上原生 scroller 与 spacer（`null` = 卸载）。 */
    attach(parts: { scroller: HTMLDivElement | null; spacer: HTMLDivElement | null }): void;
    /** 绘制 / 命中 / 标尺 / 播放头的唯一来源。 */
    read(): MidiFrame;
    /** 片段长度（秒）：内容宽度由它派生。 */
    setLengthSec(lengthSec: number): void;
    /** 手势期间的临时可滚范围（秒）；只推远可滚上限，不改文档宽。 */
    setGestureScrollExtentSec(sec: number): void;
    /** 视口尺寸（CSS px）：由**滚动容器**量测，不由画布量。 */
    setSize(widthPx: number, heightPx: number): void;
    /** 唯一的视口写入入口：策略在 `midiViewport.ts`，事务在 hook，这里只写 DOM。 */
    commit(target: MidiViewportCommit): MidiFrame;
    /** 原生 `scroll` 事件入口（内含回声判据）。 */
    onNativeScroll(): void;
    /** 注册一个图层；返回注销函数。 */
    subscribeFrame(layer: MidiFrameLayer): () => void;
    /** 订阅"视口变了"（React 侧量化锚点用）。 */
    subscribe(listener: () => void): () => void;
    /** 合并到下一帧。 */
    requestFrame(): void;
    /** 用户手势内同步提交（绝不晚一帧）。 */
    paintNow(): void;
    /** 会话缓存。 */
    capture(): { pxPerSec: number; rowHeightPx: number; scrollLeftPx: number; scrollTopPx: number };
    restore(state: {
        pxPerSec: number;
        rowHeightPx: number;
        scrollLeftPx: number;
        scrollTopPx: number;
    }): void;
    /** dev 帧日志：网格上报本帧实际绘制偏移。 */
    recordGridOffset(scrollLeftPx: number): void;
    /** dev 帧日志：会话阶段。 */
    setPhase(phase: string): void;
    /** dev 帧日志（只读快照）。 */
    frameLog(): readonly MidiFrameLogEntry[];
}

/** dev 帧日志的环形长度。 */
const FRAME_LOG_LIMIT = 240;

function readDpr(): number {
    const value = (globalThis as { devicePixelRatio?: number }).devicePixelRatio;
    return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : 1;
}

/**
 * 创建视口内核。
 *
 * @param args 初始长度与（可选的）会话视口。
 */
export function createMidiViewportKernel(args: {
    lengthSec: number;
    initial?: {
        pxPerSec: number;
        rowHeightPx: number;
        scrollLeftPx: number;
        scrollTopPx: number;
    } | null;
}): MidiViewportKernel {
    let lengthSec = args.lengthSec;
    let pxPerSec = clampPxPerSec(args.initial?.pxPerSec ?? MIDI_DEFAULT_PX_PER_SEC);
    let rowHeightPx = clampRowHeightPx(args.initial?.rowHeightPx ?? MIDI_DEFAULT_ROW_HEIGHT_PX);
    let scrollLeftPx = Math.max(0, args.initial?.scrollLeftPx ?? 0);
    let scrollTopPx = Math.max(0, args.initial?.scrollTopPx ?? 0);
    /**
     * **竖向真值**：视口上缘的连续音高（128 = 顶部）。
     *
     * 【为什么不是 scrollTop】见 `midiViewport.topPitchOf` 与方案 §3.4：
     * `scrollTop` 是派生量，视口一改高就要重新夹取，夹取点就是漂移发生的地方。
     * 存音高之后，"面板变高"只是多看见几行，上缘一个像素都不动。
     */
    let topPitch = topPitchOf({ scrollTopPx, rowHeightPx });
    /**
     * **手势期间**的临时可滚范围（秒）。0 = 没有扩展。
     *
     * 【为什么它与 lengthSec 分开】`lengthSec` 是**文档**：它一变，滚动条的 thumb
     * 长度就变。手势只是想把"能滚多远"临时推远，不该让用户看到总长度在拖动时抖动。
     */
    let gestureScrollSec = 0;
    let widthPx = 1;
    let heightPx = 1;
    let frameId = 0;
    let phase = "idle";
    /** 这一次写入的缩放（只有显式提交缩放时才有值；见 `MidiFrame.committedPxPerSec`）。 */
    let commitPxPerSec: number | undefined;
    /** 这一次写入的原因。 */
    let commitReason: MidiViewportReason | undefined;

    let scroller: HTMLDivElement | null = null;
    let spacer: HTMLDivElement | null = null;

    /** 上次**写进**原生 scroller 的值：回声判据的唯一基准。 */
    let mirroredLeft = Number.NaN;
    let mirroredTop = Number.NaN;

    let frameHandle: number | null = null;
    const layers: MidiFrameLayer[] = [];
    const listeners = new Set<() => void>();
    const log: MidiFrameLogEntry[] = [];
    // 【dev 下把帧日志挂到 window】B10 的判据（"每一帧的网格偏移 === live
    // scrollLeft"）只能在真浏览器里量：它问的是**绘制顺序**，而 jsdom 没有布局引擎，
    // 量到的每个数都是 0。挂的是同一个数组引用，所以它始终是最新的一份；生产构建里
    // 这段被 `import.meta.env.DEV` 整个摇掉，不留任何全局。
    if (import.meta.env.DEV && typeof window !== "undefined") {
        (window as unknown as { __midiFrameLog?: MidiFrameLogEntry[] }).__midiFrameLog = log;
    }

    const viewportOf = (): MidiViewport => {
        // 文档宽只由长度决定：手势永远改不到它。
        const documentWidthPx = midiContentWidthPx(pxPerSec, lengthSec);
        // 可滚上限由 max(文档长度, 手势扩展) 决定。
        const effectiveLengthSec = Math.max(lengthSec, gestureScrollSec);
        const range = midiScrollRange(pxPerSec, effectiveLengthSec, widthPx);
        return {
            pxPerSec,
            scrollLeftPx,
            scrollTopPx,
            documentWidthPx,
            contentWidthPx: range.maxScrollLeft,
            paddedContentWidthPx: range.paddedContentWidth,
            rowHeightPx,
            viewportWidthPx: Math.max(1, widthPx),
            viewportHeightPx: Math.max(1, heightPx),
        };
    };

    const read = (): MidiFrame => {
        const view = viewportOf();
        return {
            ...view,
            topPitch,
            widthPx: view.viewportWidthPx,
            heightPx: view.viewportHeightPx,
            dpr: readDpr(),
            frameId,
            ...(commitPxPerSec != null ? { committedPxPerSec: commitPxPerSec } : {}),
            ...(commitReason != null ? { reason: commitReason } : {}),
        };
    };

    const notify = () => {
        for (const listener of listeners) listener();
    };

    const record = (frame: MidiFrame) => {
        if (log.length >= FRAME_LOG_LIMIT) log.shift();
        log.push({
            frameId: frame.frameId,
            scrollLeft: frame.scrollLeftPx,
            pxPerSec: frame.pxPerSec,
            ...(frame.committedPxPerSec != null
                ? { committedPxPerSec: frame.committedPxPerSec }
                : {}),
            ...(frame.reason != null ? { reason: frame.reason } : {}),
            phase,
        });
    };

    const paint = () => {
        const frame = read();
        record(frame);
        for (const layer of layers) {
            try {
                layer.paint(frame);
            } catch (error) {
                // 一个图层坏掉不该让整块卷帘停画（与 timelineFrameCommitter 同一纪律）。
                // 走 frontendLog（全仓唯一日志出口），生产构建里 console.* 是门禁禁止的。
                frontendLog("error", `[midiFrame] layer "${layer.name}" paint failed`, error);
            }
        }
    };

    const paintNow = () => {
        frameId += 1;
        paint();
    };

    const requestFrame = () => {
        if (frameHandle != null) return;
        const raf = (globalThis as { requestAnimationFrame?: (cb: () => void) => number })
            .requestAnimationFrame;
        if (typeof raf !== "function") {
            paintNow();
            return;
        }
        frameHandle = raf(() => {
            frameHandle = null;
            paintNow();
        });
    };

    /**
     * 写**内容盒**（spacer 的宽高）：它决定原生 scroller 的可滚范围。
     *
     * 【为什么单独成函数】它曾经只活在 `writePosition` 里，而 `writePosition` 只被
     * `commit` 调用。于是打开面板后到第一次提交（第一次缩放 / 滚动）之前，spacer
     * 没有任何尺寸：`scrollHeight === clientHeight`，浏览器认为容器不可滚。
     * 所有依赖原生滚动范围的路径（触控板惯性、scrollIntoView、首次 scrollTop 写入）
     * 因此静默失效 —— 而本应用用的是**自绘**滚动条（它走 commit），所以手工验收
     * 看不出来。
     *
     * 调用点有四个，缺一不可：`attach`（挂上 spacer 的那一刻）、`setSize`（视口高变了）、
     * `setLengthSec`（内容宽变了）、`commit`（缩放变了）。
     */
    const writeContentBox = () => {
        if (!spacer) return;
        const view = viewportOf();
        // 内容**外层**宽：原生滚动范围要能覆盖到"内容末端贴左缘"那个位置。
        spacer.style.width = view.paddedContentWidthPx + "px";
        spacer.style.height = Math.max(0, contentHeightPx(view) - view.viewportHeightPx) + "px";
    };

    /**
     * 写入位置：**滚动位置 → 镜像基准 → live**。
     *
     * 不写内容盒（见 `writeContentBox`）、不通知、不重绘 —— 那是 `commit` 的事。
     */
    const writePosition = (left: number, top: number) => {
        const view = viewportOf();
        // 上限读**当前**可滚范围（手势期间可能比文档更远）。
        const nextLeft = clampScrollLeftToPx(view.contentWidthPx, left);
        const nextTop = clampScrollTopPx(view, top);
        if (scroller) {
            if (Math.abs(scroller.scrollLeft - nextLeft) >= 0.5) scroller.scrollLeft = nextLeft;
            if (Math.abs(scroller.scrollTop - nextTop) >= 0.5) scroller.scrollTop = nextTop;
            // ③ 记录镜像基准（回声判据）。
            mirroredLeft = scroller.scrollLeft;
            mirroredTop = scroller.scrollTop;
            scrollLeftPx = mirroredLeft;
            scrollTopPx = mirroredTop;
        } else {
            scrollLeftPx = nextLeft;
            scrollTopPx = nextTop;
            mirroredLeft = nextLeft;
            mirroredTop = nextTop;
        }
        // 位置一落地就刷新竖向真值：之后任何一次高度变化都从它重算，而不是从像素。
        topPitch = topPitchOf({ scrollTopPx, rowHeightPx });
    };

    /**
     * **唯一**的视口写入：改缩放（可选）→ 写位置 → 通知 → 同步重绘。
     *
     * 【为什么缩放与位置必须在这一次调用里一起落地】缩放会改变内容宽度，而位置是
     * 按**新**宽度算出来的。分两次写就会有一帧"新缩放 + 旧位置"（或反之），那正是
     * 用户看到的"缩放时画面先跳一下再被纠正"。
     *
     * 【为什么这里是同步 `paint()` 而不是 `requestFrame()`】调用方（事务的 layout
     * effect）已经保证此刻 React 侧的刻度几何刚刚提交完毕；再等一帧就会让内核的
     * 绘制落后于 DOM 一帧，混合帧重新出现。
     */
    const commit = (target: MidiViewportCommit): MidiFrame => {
        const previousPxPerSec = pxPerSec;
        if (target.pxPerSec != null) {
            /*
             * 下限与规划层**同一个**（`midiMinPxPerSec`）。若这里用绝对下限，规划出来
             * 的 0.4px/s 会被抬到 1px/s —— React 侧提交的是前者、内核写的是后者，
             * 同一帧里两套缩放（混合帧）。
             */
            pxPerSec = clampPxPerSec(target.pxPerSec, midiMinPxPerSec(lengthSec, widthPx));
        }
        if (target.rowHeightPx != null) rowHeightPx = clampRowHeightPx(target.rowHeightPx);
        if (
            import.meta.env.DEV &&
            target.reason === "scroll" &&
            Math.abs(pxPerSec - previousPxPerSec) > 1e-9
        ) {
            // 纯滚动提交**不许**改缩放：那会绕过事务（React 侧的刻度几何不会跟着变），
            // 也就是 I1 的直接违反。dev 下当场炸掉，比在生产里看混合帧便宜得多。
            throw new Error("midi viewport: a scroll commit must not change the horizontal scale");
        }
        commitReason = target.reason;
        commitPxPerSec = target.pxPerSec != null ? pxPerSec : undefined;
        writeContentBox();
        writePosition(target.scrollLeftPx, target.scrollTopPx);
        frameId += 1;
        notify();
        paint();
        // 【一次性】只标注**这一次**写入产生的那一帧；下一次纯滚动不该继承它。
        commitPxPerSec = undefined;
        commitReason = undefined;
        return read();
    };
    return {
        attach(parts) {
            scroller = parts.scroller;
            spacer = parts.spacer;
            // 挂上 spacer 的这一刻就要有尺寸，否则要等第一次 commit。
            writeContentBox();
        },

        read,

        commit,

        setLengthSec(next) {
            lengthSec = Number.isFinite(next) && next > 0 ? next : 1;
            writeContentBox();
            const maxLeft = viewportOf().contentWidthPx;
            if (scrollLeftPx > maxLeft) {
                commit({ scrollLeftPx: maxLeft, scrollTopPx, reason: "resize" });
                return;
            }
            notify();
            requestFrame();
        },

        setGestureScrollExtentSec(sec) {
            const next = Number.isFinite(sec) && sec > 0 ? sec : 0;
            if (next === gestureScrollSec) return;
            gestureScrollSec = next;
            // 可滚范围变了 ⇒ 内容盒（spacer）必须跟着变，否则原生滚动范围挡在前面。
            writeContentBox();
            const maxLeft = viewportOf().contentWidthPx;
            if (scrollLeftPx > maxLeft) {
                commit({ scrollLeftPx: maxLeft, scrollTopPx, reason: "resize" });
                return;
            }
            notify();
            requestFrame();
        },

        setSize(nextWidth, nextHeight) {
            const w = Math.max(1, Math.round(nextWidth));
            const h = Math.max(1, Math.round(nextHeight));
            if (w === widthPx && h === heightPx) return;
            widthPx = w;
            heightPx = h;
            writeContentBox();
            const maxLeft = viewportOf().contentWidthPx;
            /*
             * 【高度变化只改"看见多少"，不改"上缘在哪"】按 `topPitch` 重算 scrollTop：
             * 面板变高 ⇒ 下面多露出几行；变矮 ⇒ 少露几行。上缘音高一个像素都不动。
             * 旧实现拿旧的 `scrollTopPx` 去夹 —— 那一夹没有任何理由，却正是
             * 用户看到的"改高度就上下漂"。
             */
            const nextTop = scrollTopForTopPitch(topPitch, rowHeightPx, h);
            if (scrollLeftPx > maxLeft || Math.abs(nextTop - scrollTopPx) >= 0.5) {
                commit({
                    scrollLeftPx: Math.min(scrollLeftPx, maxLeft),
                    scrollTopPx: nextTop,
                    reason: "resize",
                });
                return;
            }
            notify();
            requestFrame();
        },

        onNativeScroll() {
            if (!scroller) return;
            /*
             * 【回声判据】只忽略"与上次写入值相同"的事件。用户真实滚动会把容器带到
             * 别的值上；程序化写入的量化误差由 0.5px 容差吸收（见 scrollEcho 头注）。
             */
            if (
                isMirrorEcho({ mirroredPx: mirroredLeft, nativePx: scroller.scrollLeft }) &&
                isMirrorEcho({ mirroredPx: mirroredTop, nativePx: scroller.scrollTop })
            ) {
                return;
            }
            scrollLeftPx = scroller.scrollLeft;
            scrollTopPx = scroller.scrollTop;
            // 用户滚动之后，镜像基准跟着走 —— 否则下一次程序化写入前，任何中间事件
            // 都会被判成"不是回声"而重复采纳。
            mirroredLeft = scroller.scrollLeft;
            mirroredTop = scroller.scrollTop;
            topPitch = topPitchOf({ scrollTopPx, rowHeightPx });
            notify();
            requestFrame();
        },

        subscribeFrame(layer) {
            layers.push(layer);
            return () => {
                const index = layers.indexOf(layer);
                if (index >= 0) layers.splice(index, 1);
            };
        },

        subscribe(listener) {
            listeners.add(listener);
            return () => {
                listeners.delete(listener);
            };
        },

        requestFrame,
        paintNow,

        capture() {
            return { pxPerSec, rowHeightPx, scrollLeftPx, scrollTopPx };
        },

        restore(state) {
            // 会话恢复同样是一次**缩放 + 位置**的原子写入：分成两次会先画一帧旧缩放。
            commit({
                pxPerSec: state.pxPerSec,
                rowHeightPx: state.rowHeightPx,
                scrollLeftPx: state.scrollLeftPx,
                scrollTopPx: state.scrollTopPx,
                reason: "restore",
            });
        },

        recordGridOffset(next) {
            const last = log[log.length - 1];
            if (last) last.gridScrollLeft = next;
        },

        setPhase(next) {
            phase = next;
        },

        frameLog() {
            return log;
        },
    };
}

/**
 * React 侧的量化锚点：只服务"刻度窗口化"，**绝不参与绘制**。
 *
 * 与 `useTimelineState` 的 `REACT_SCROLL_STEP_PX` 同一口径（256px）。
 */
export function quantizeMidiAnchor(frame: MidiFrame): {
    scrollLeftAnchorPx: number;
    scrollTopAnchorPx: number;
} {
    return {
        scrollLeftAnchorPx: quantizeTickAnchor(frame.scrollLeftPx),
        scrollTopAnchorPx:
            Math.round(frame.scrollTopPx / MIDI_VERTICAL_ANCHOR_STEP_PX) *
            MIDI_VERTICAL_ANCHOR_STEP_PX,
    };
}
