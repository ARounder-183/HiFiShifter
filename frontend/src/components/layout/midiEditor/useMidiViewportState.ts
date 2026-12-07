/**
 * MIDI 卷帘视口的 React 适配层：**只做四件事**。
 *
 * 1. 建一个 `MidiViewportKernel`（唯一真值，见该模块头注）；
 * 2. 把**滚动容器**的尺寸量给它（`ResizeObserver`）；
 * 3. 把内核的 live 视口**量化**成 React 锚点，只用于刻度窗口化；
 * 4. 把滚轮语义（六表面矩阵）翻译成视口写入。
 *
 * # 缩放为什么必须是一次**事务**（这是本模块最要紧的一段）
 *
 * 刻度几何（`ticks.contentPx = sec × pxPerSec`、`contentWidth`、`pxPerBeat`）是 React
 * 算出来的，而绘制偏移来自内核（同步、命令式）。旧实现在滚轮事件里**直接改内核**，
 * 再让 React 去追：于是必然存在一个"内核已新、刻度还旧"的窗口。而面板模型有三千行、
 * 底下挂着上百条 SVG path 与三块 canvas，这次更新必然越过一帧预算、被 React 让出 ——
 * 浏览器就把"新偏移 + 旧几何"画了出来（用户报告的"缩放时网格/标尺先跳到错误偏移"）。
 *
 * 参数编辑器早就有正确的时序（`usePianoRollViewport.queueHorizontalZoom`），本模块与它
 * **逐字同构**：
 *
 * ```text
 * 事件 → 只记意图（pending）            ← 不碰任何真值
 *      → rAF 合并成一次
 *      → flushSync(setViewState)        ← 一次不可中断的 React 提交
 *      → useLayoutEffect → kernel.commit(target)   ← 同任务内落进内核并重绘
 * ```
 *
 * 【为什么 layout effect 放在这里】React 的 layout effect 自下而上执行：子组件
 * （网格、标尺、琴键、lane）的 effect 先跑，本 hook 所在的父组件最后跑。于是
 * `kernel.commit` 是这一帧的**最后一次**绘制，它覆盖掉子组件用旧偏移画的那一次。
 * 两次绘制都在同一帧、都在 paint 之前，用户只看得到最后一次。
 *
 * 【为什么纯滚动不走事务】刻度的 `contentPx` 是 `sec × pxPerSec` —— 与滚动无关。
 * 滚动只改窗口化范围，而窗口化本来就是量化锚点的职责，所以滚动仍然是"内核直写 +
 * 每帧重绘"（与参数编辑器的 `onScrollLeftCommit` 同一条）。
 */

import React from "react";
import { flushSync } from "react-dom";

import { resolveAutoScrollTarget, type AutoScrollMode } from "../../../utils/autoFollowScroll";
import {
    midiWheelDelta,
    resolveMidiWheel,
    type MidiWheelBindings,
    type MidiWheelSurface,
} from "./midiWheelMatrix";
import {
    createWheelZoomAccumulator,
    resolveWheelZoomStep,
    type WheelZoomAccumulator,
} from "../timeline/kernel/input/wheelZoomIntent";
import { normalizeWheelDelta } from "../timeline/kernel/input/normalizeWheel";
import { buildTimelineTicks, type TimelineTick } from "../timeline/runtime/buildTimelineTicks";
import { createTickAxis } from "../timeline/runtime/tickAxis";
import type { GridSize } from "../../../features/session/sessionTypes";
import type { TempoMap } from "../../../utils/tempoMap";
import type { MidiEditorSessionViewport } from "./midiEditorSessionCache";
import {
    applyCommitToView,
    clampRowHeightPx,
    clampScrollTopPx,
    midiScrollRange,
    mergeCommit,
    planFitRange,
    planScrollBy,
    planScrollTo,
    planZoom,
    planZoomVertical,
    scrollTopForCenterPitch,
    type MidiViewport,
    type MidiViewportCommit,
} from "./midiViewport";
import {
    createMidiViewportKernel,
    quantizeMidiAnchor,
    type MidiFrame,
    type MidiViewportKernel,
} from "./midiViewportKernel";
import { createMidiViewportBus, type MidiViewportBus } from "./midiViewportBus";
import { resolveMidiWheelAnchor } from "./midiWheelAnchor";
import { isActiveMidiEditorRoot } from "./midiEditorActiveRoot";
import { rulerLayerTranslatePx } from "../renderKernel/timelineAxis";
import type { TimeUnit, TimeUnitChoice } from "../timeline/timeFormat";

/** 一次滚轮 = 一步的缩放倍率。 */
const WHEEL_ZOOM_IN_FACTOR = 1.15;
const WHEEL_VERTICAL_ZOOM_IN_FACTOR = 1.12;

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
interface MidiViewportReactState {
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

/**
 * 卷帘视口 hook（内核 + 事务 + 量化锚点）。
 *
 * @param args 与内容宽度、刻度生成相关的会话值。
 */
export function useMidiViewportState(args: MidiViewportStateArgs): MidiEditorViewportApi {
    const {
        lengthSec,
        primaryUnit,
        secondaryUnit,
        bpm,
        beatsPerBar,
        grid,
        minLabelSpacingPx,
        minGridSpacingPx,
        swingPercent,
        tempoMap,
        wheelBindings,
        initialViewport,
        restoreKey,
    } = args;

    /*
     * 缩放锚点策略的**最新值**。
     *
     * 【为什么走 ref 而不是依赖】`zoomBy` 的 identity 挂在滚轮矩阵与工具条按钮上；
     * 把这两个值放进依赖会让它每次渲染都换身份。它们又必须读"此刻"的值 ——
     * 与 `viewportRef.current` 同一条做法。
     */
    const playheadZoomEnabledRef = React.useRef(args.playheadZoomEnabled);
    playheadZoomEnabledRef.current = args.playheadZoomEnabled;
    const readPlayheadSourceSecRef = React.useRef(args.readPlayheadSourceSec);
    readPlayheadSourceSecRef.current = args.readPlayheadSourceSec;

    const kernelRef = React.useRef<MidiViewportKernel | null>(null);
    if (kernelRef.current === null) {
        kernelRef.current = createMidiViewportKernel({
            lengthSec,
            initial: initialViewport ?? null,
        });
    }
    const kernel = kernelRef.current;

    /*
     * 总线与内核**同寿**：由同一个 ref 创建、随同一个 hook 一起丢弃。
     *
     * 【为什么不在卸载时 dispose】dev 的 StrictMode 会跑一次"挂载 → 清理 → 再挂载"，
     * 而 `useMemo` 的值在同一次挂载里不会重建 —— 一旦在清理里摘掉订阅，网格就永久
     * 停在最后一帧。内核与总线都是本 hook 的私有对象，随组件一起被 GC，无需显式释放。
     */
    const bus = React.useMemo(() => createMidiViewportBus(kernel), [kernel]);

    const scrollerRef = React.useRef<HTMLDivElement | null>(null);
    const spacerRef = React.useRef<HTMLDivElement | null>(null);
    const rulerContentRef = React.useRef<HTMLDivElement | null>(null);
    const hScrollbarThumbRef = React.useRef<HTMLDivElement | null>(null);
    const vScrollbarThumbRef = React.useRef<HTMLDivElement | null>(null);
    const hScrollbarTrackRef = React.useRef<HTMLDivElement | null>(null);
    const vScrollbarTrackRef = React.useRef<HTMLDivElement | null>(null);

    const [viewState, setViewState] = React.useState<MidiViewportReactState>(() => {
        const frame = kernel.read();
        const anchor = quantizeMidiAnchor(frame);
        return {
            pxPerSec: frame.pxPerSec,
            rowHeightPx: frame.rowHeightPx,
            scrollLeftAnchorPx: anchor.scrollLeftAnchorPx,
            scrollTopAnchorPx: anchor.scrollTopAnchorPx,
        };
    });
    const [size, setSize] = React.useState({ w: 0, h: 0 });

    const hZoomAccumulatorRef = React.useRef<WheelZoomAccumulator>(createWheelZoomAccumulator());
    const vZoomAccumulatorRef = React.useRef<WheelZoomAccumulator>(createWheelZoomAccumulator());

    // ── 事务 ────────────────────────────────────────────────────────
    /** 待落地的写入（同一帧多次只留合并后的一个）。 */
    const pendingCommitRef = React.useRef<MidiViewportCommit | null>(null);
    /** 合帧的 rAF 句柄。 */
    const commitRafRef = React.useRef<number | null>(null);
    /**
     * 下一次 layout effect 是否属于本事务。
     *
     * 【为什么必须有它】layout effect 每次渲染后都会跑。若只看 `pendingCommitRef`，
     * 一个**无关**的重渲染（滚动锚点跨过 256px、工具条状态片…）会把还没提交到 React
     * 的缩放提前写进内核 —— 于是又出现"内核已新、刻度还旧"的混合帧。
     * 只有事务自己发起的那一次渲染才允许落地。
     */
    const commitArmedRef = React.useRef(false);
    /** 规划用的片段长度（规划函数是纯的，长度是显式入参）。 */
    const lengthRef = React.useRef(lengthSec);
    lengthRef.current = lengthSec;

    /** 把"尚未落地的写入"套到内核当前帧上 —— 事务的规划基准。 */
    const pendingView = React.useCallback(
        () => applyCommitToView(kernel.read(), pendingCommitRef.current, lengthRef.current),
        [kernel],
    );

    const queueCommit = React.useCallback(
        (target: MidiViewportCommit) => {
            pendingCommitRef.current = mergeCommit(pendingCommitRef.current, target);
            if (commitRafRef.current != null) return;
            commitRafRef.current = requestAnimationFrame(() => {
                commitRafRef.current = null;
                const pending = pendingCommitRef.current;
                if (pending == null) return;
                const frame = kernel.read();
                const pxPerSec = pending.pxPerSec ?? frame.pxPerSec;
                const rowHeightPx = pending.rowHeightPx ?? frame.rowHeightPx;
                const anchor = quantizeMidiAnchor({
                    ...frame,
                    pxPerSec,
                    rowHeightPx,
                    scrollLeftPx: pending.scrollLeftPx,
                    scrollTopPx: pending.scrollTopPx,
                });
                commitArmedRef.current = true;
                // 【不可中断】这一次提交必须在同一个任务里完成：刻度几何、内容宽、
                // 标尺刻度、lane 与琴键的可见范围全部按**新**缩放落地，然后由下面的
                // layout effect 把同一个目标写进内核。中间让出一次，混合帧就回来了。
                flushSync(() => {
                    setViewState({
                        pxPerSec,
                        rowHeightPx,
                        scrollLeftAnchorPx: anchor.scrollLeftAnchorPx,
                        scrollTopAnchorPx: anchor.scrollTopAnchorPx,
                    });
                });
                // 状态没有变化时 React 不会重渲染，layout effect 也就不会跑 —— 那就
                // 当场落地，别把这次写入留在 ref 里等下一次无关渲染。
                if (commitArmedRef.current) {
                    commitArmedRef.current = false;
                    pendingCommitRef.current = null;
                    kernel.commit(pending);
                }
            });
        },
        [kernel],
    );

    /*
     * **事务的落地端**：React 已经提交完这一次的刻度几何，现在把同一个目标写进内核。
     *
     * 【为什么是 layout effect】它在 paint 之前、在子组件的 layout effect 之后执行。
     * 子组件（网格 / 标尺 / 琴键 / lane）此刻画的是"旧偏移 + 新几何"，本 hook 紧接着
     * 用新偏移重画一遍 —— 两次都在同一帧里，用户只看得到后者。
     */
    React.useLayoutEffect(() => {
        if (!commitArmedRef.current) return;
        commitArmedRef.current = false;
        const pending = pendingCommitRef.current;
        pendingCommitRef.current = null;
        if (pending != null) kernel.commit(pending);
    });

    // 卸载时丢掉还没落地的写入与 rAF（否则回调会写进一个已卸载的内核）。
    React.useEffect(
        () => () => {
            if (commitRafRef.current != null) {
                cancelAnimationFrame(commitRafRef.current);
                commitRafRef.current = null;
            }
            pendingCommitRef.current = null;
            commitArmedRef.current = false;
        },
        [],
    );

    /*
     * 锚点订阅：内核每帧都会通知，这里**只在值真的变了**才 setState。
     * 这是"滚动不重渲染整块面板"的全部机制 —— 一个 60fps 的 setState 会把工具条、
     * 菜单、对话框一起重新协调。
     */
    React.useEffect(() => {
        const sync = () => {
            const frame = kernel.read();
            const next = quantizeMidiAnchor(frame);
            setViewState((previous) =>
                previous.scrollLeftAnchorPx === next.scrollLeftAnchorPx &&
                previous.scrollTopAnchorPx === next.scrollTopAnchorPx &&
                previous.pxPerSec === frame.pxPerSec &&
                previous.rowHeightPx === frame.rowHeightPx
                    ? previous
                    : {
                          pxPerSec: frame.pxPerSec,
                          rowHeightPx: frame.rowHeightPx,
                          scrollLeftAnchorPx: next.scrollLeftAnchorPx,
                          scrollTopAnchorPx: next.scrollTopAnchorPx,
                      },
            );
        };
        sync();
        return kernel.subscribe(sync);
    }, [kernel]);

    /*
     * React 侧的文档长度（每渲染写入；与 `lengthRef` 同一做法）。
     *
     * `extensionRef` 是手势期间的**临时可滚范围**（只增不减，且**绝不小于文档**），
     * 手势结束交还。它写进内核的 `gestureScrollSec`，**不写 lengthSec** ——
     * 写 lengthSec 就是"拖一下就把文档改短"，也就是用户报告的滚动条总长度乱变。
     */
    const lengthSecRef = React.useRef(lengthSec);
    lengthSecRef.current = lengthSec;
    const extensionRef = React.useRef(0);
    /** 已登记"待交还"，等文档长度落地（或下一帧）再真正交还。 */
    const releaseRef = React.useRef<{ readonly docAtRelease: number } | null>(null);
    /** 交还的兜底 rAF（文档长度没变时，layout effect 不会跑）。 */
    const releaseRafRef = React.useRef<number | null>(null);

    const clearExtension = React.useCallback(() => {
        extensionRef.current = 0;
        releaseRef.current = null;
        if (releaseRafRef.current != null) {
            cancelAnimationFrame(releaseRafRef.current);
            releaseRafRef.current = null;
        }
        kernelRef.current?.setGestureScrollExtentSec(0);
    }, []);

    const extendContentTo = React.useCallback((sec: number) => {
        if (!Number.isFinite(sec)) return;
        const documentSec = lengthSecRef.current;
        /*
         * 【关键】目标不能小于文档。
         *
         * 旧实现只和 `extensionRef` 比，于是"在 2 秒处按下并拖动"会把 30 秒的文档
         * 临时改成 4 秒 —— 滚动条的 thumb 立刻按短文档重算，用户看到的是
         * "每次拖拽，总长度都在变"。这里只允许**推远**可滚上限。
         */
        const target = Math.max(extensionRef.current, sec);
        if (!(target > documentSec) || !(target > extensionRef.current)) return;
        releaseRef.current = null;
        if (releaseRafRef.current != null) {
            cancelAnimationFrame(releaseRafRef.current);
            releaseRafRef.current = null;
        }
        extensionRef.current = target;
        kernelRef.current?.setGestureScrollExtentSec(target);
    }, []);

    const releaseContentExtension = React.useCallback(() => {
        if (extensionRef.current === 0) return;
        /*
         * 不在这里立刻把内核缩回 `lengthSecRef.current`。
         *
         * 原因：`commitOps` 刚刚把新的内容长度排进 React，而这一次提交可能改变
         * `lengthSec`。此刻缩回**旧**文档，会先看到一次"缩回旧长度"，下一帧再长到
         * 新长度 —— 那就是"松手时滚动条又跳一下"。
         *
         * 于是只登记"待交还"：文档长度真的变了 ⇒ 下面的 layout effect 当场交还；
         * 没变（取消 / 无 op / 框选 / Alt+点击空）⇒ 下一帧兜底交还。
         */
        releaseRef.current = { docAtRelease: lengthSecRef.current };
        if (releaseRafRef.current != null) cancelAnimationFrame(releaseRafRef.current);
        releaseRafRef.current = requestAnimationFrame(() => {
            releaseRafRef.current = null;
            if (releaseRef.current == null) return;
            clearExtension();
        });
    }, [clearExtension]);

    /*
     * 文档长度落地：写进内核，并在"这一次提交真的改了文档"时交还扩展。
     *
     * 交还必须发生在**新**长度已经写进内核之后，否则会先画一帧"旧文档 + 旧滚动条"。
     */
    React.useLayoutEffect(() => {
        kernel.setLengthSec(lengthSec);
        const release = releaseRef.current;
        if (release == null) return;
        if (Math.abs(lengthSec - release.docAtRelease) > 1e-9) clearExtension();
    }, [clearExtension, kernel, lengthSec]);

    // 卸载：临时延长必须消失（否则它只活在这个内核里，没有意义也不该留）。
    React.useEffect(
        () => () => {
            extensionRef.current = 0;
            releaseRef.current = null;
            if (releaseRafRef.current != null) {
                cancelAnimationFrame(releaseRafRef.current);
                releaseRafRef.current = null;
            }
        },
        [],
    );

    /*
     * 尺寸的**唯一来源是滚动容器**。
     *
     * 【为什么不量画布】画布的 CSS 尺寸由视口尺寸决定，视口尺寸又来自量测 ——
     * 量画布是循环定义：初值 0 ⇒ 画布塌成 0 ⇒ 报回 1×1 ⇒ 永远 1×1。
     */
    React.useLayoutEffect(() => {
        const scroller = scrollerRef.current;
        if (!scroller) return;
        const measure = () => {
            const w = Math.max(1, scroller.clientWidth);
            const h = Math.max(1, scroller.clientHeight);
            kernel.setSize(w, h);
            setSize((previous) => (previous.w === w && previous.h === h ? previous : { w, h }));
        };
        measure();
        if (typeof ResizeObserver === "undefined") return;
        const observer = new ResizeObserver(measure);
        observer.observe(scroller);
        return () => observer.disconnect();
    }, [kernel]);

    // 内核与 DOM 挂钩（scroller / spacer）。
    const setScroller = React.useCallback(
        (element: HTMLDivElement | null) => {
            scrollerRef.current = element;
            kernel.attach({ scroller: element, spacer: spacerRef.current });
        },
        [kernel],
    );
    const setSpacer = React.useCallback(
        (element: HTMLDivElement | null) => {
            spacerRef.current = element;
            kernel.attach({ scroller: scrollerRef.current, spacer: element });
        },
        [kernel],
    );

    const readViewport = React.useCallback(() => kernel.read(), [kernel]);
    const readScrollLeft = React.useCallback(() => kernel.read().scrollLeftPx, [kernel]);
    const subscribe = React.useCallback(
        (listener: () => void) => kernel.subscribe(listener),
        [kernel],
    );

    /**
     * 标尺内容层的平移：**每帧**跟着 live 走（不经过 React）。
     *
     * 【必须吸附到设备像素】内容层里是 DOM 竖线；层原点落在分数设备像素上时，
     * 每条 1 物理像素的线都会跨两列被抗锯齿，粗细随平移的小数部分变化。
     * 网格（canvas/SVG）本来就是设备像素对齐的，两边一旦不同源，用户看到的就是
     * "标尺和网格两套线"。`rulerLayerTranslatePx` 是全应用唯一那份吸附
     * （时间轴、参数编辑器内核都在用），MIDI 此前漏了它。
     */
    React.useEffect(() => {
        const syncRuler = () => {
            const ruler = rulerContentRef.current;
            if (ruler) {
                const frame = kernel.read();
                ruler.style.transform = `translateX(${-rulerLayerTranslatePx(
                    frame.scrollLeftPx,
                    frame.dpr,
                )}px)`;
            }
        };
        syncRuler();
        return kernel.subscribe(syncRuler);
    }, [kernel]);

    // 换绑定时恢复一次会话视口（等容器有真实尺寸再恢复）。
    const restoredKeyRef = React.useRef<string | null>(null);
    React.useLayoutEffect(() => {
        const key = restoreKey ?? "";
        if (restoredKeyRef.current === key) return;
        if (size.w <= 1 || size.h <= 1) return;
        restoredKeyRef.current = key;
        if (initialViewport) {
            // 走事务：会话恢复同样会改缩放，直接写内核就会先画一帧旧缩放。
            queueCommit({
                pxPerSec: initialViewport.pxPerSec,
                rowHeightPx: initialViewport.rowHeightPx,
                scrollLeftPx: initialViewport.scrollLeftPx,
                scrollTopPx: initialViewport.scrollTopPx,
                reason: "restore",
            });
        }
    }, [initialViewport, queueCommit, restoreKey, size.h, size.w]);

    // ── 缩放入口（全部走事务）───────────────────────────────────────
    /**
     * 一次水平缩放（唯一实现）。
     *
     * @param forcePlayhead 工具条 / 快捷键的聚焦缩放**强制**以播放头为中心 ——
     *   与时间轴、参数编辑器同一条（它们在那条路径上写死 `playheadZoomEnabled: true`）。
     *   播放头不在片段内时自动退化为 `anchorLocalX`（视口中心）。
     */
    const applyZoom = React.useCallback(
        (factor: number, anchorLocalX: number, forcePlayhead: boolean) => {
            if (!Number.isFinite(factor) || factor <= 0) return;
            const target = planZoom(
                { view: pendingView(), lengthSec: lengthRef.current },
                factor,
                anchorLocalX,
                {
                    // 工具条上那个开关与时间轴 / 参数编辑器是**同一个**会话字段。
                    playheadZoomEnabled: forcePlayhead || playheadZoomEnabledRef.current,
                    playheadSourceSec: readPlayheadSourceSecRef.current(),
                },
            );
            if (target) queueCommit(target);
        },
        [pendingView, queueCommit],
    );

    const zoomBy = React.useCallback(
        (factor: number, anchorClientX?: number | null) => {
            const frame = pendingView();
            const rect = scrollerRef.current?.getBoundingClientRect();
            const localX =
                anchorClientX != null && rect
                    ? anchorClientX - rect.left
                    : frame.viewportWidthPx / 2;
            applyZoom(factor, localX, false);
        },
        [applyZoom, pendingView, scrollerRef],
    );

    /*
     * 工具条缩放按钮 / 缩放快捷键（`hifi:zoomTimelineFocus`）。
     *
     * 【为什么 MIDI 必须接它】这个事件只有两个监听者（时间轴、参数编辑器）。面板聚焦
     * 在 MIDI 上时按放大键，缩放的却是**别的面板** —— 用户看不到任何反应，而另一块
     * 界面在动。
     */
    React.useEffect(() => {
        const onZoomFocus = (event: Event) => {
            if (!isActiveMidiEditorRoot(args.rootRef.current)) return;
            const factor = Number((event as CustomEvent<{ factor?: number }>).detail?.factor ?? 1);
            if (!Number.isFinite(factor) || factor <= 0) return;
            applyZoom(factor, kernel.read().viewportWidthPx / 2, true);
        };
        window.addEventListener("hifi:zoomTimelineFocus", onZoomFocus as EventListener);
        return () =>
            window.removeEventListener("hifi:zoomTimelineFocus", onZoomFocus as EventListener);
    }, [applyZoom, args.rootRef, kernel]);

    const zoomVerticalBy = React.useCallback(
        (factor: number, anchorClientY?: number | null) => {
            if (!Number.isFinite(factor) || factor <= 0) return;
            const frame = pendingView();
            const rect = scrollerRef.current?.getBoundingClientRect();
            const localY =
                anchorClientY != null && rect
                    ? anchorClientY - rect.top
                    : frame.viewportHeightPx / 2;
            const target = planZoomVertical(
                { view: frame, lengthSec: lengthRef.current },
                factor,
                localY,
            );
            if (target) queueCommit(target);
        },
        [pendingView, queueCommit],
    );

    const zoomToRange = React.useCallback(
        (startSec: number, endSec: number) => {
            const target = planFitRange(
                { view: pendingView(), lengthSec: lengthRef.current },
                startSec,
                endSec,
            );
            if (target) queueCommit(target);
        },
        [pendingView, queueCommit],
    );

    const zoomToPitchRange = React.useCallback(
        (lowPitch: number, highPitch: number) => {
            const frame = pendingView();
            const span = Math.max(2, Math.abs(highPitch - lowPitch) + 2);
            const targetRow = Math.max(1e-9, frame.viewportHeightPx / span);
            // 行高与纵向位置**一次**写入：分两次会先画一帧"新行高 + 旧位置"。
            const rowHeightPx = clampRowHeightPx(targetRow);
            const view = { ...frame, rowHeightPx };
            queueCommit({
                rowHeightPx,
                scrollLeftPx: frame.scrollLeftPx,
                scrollTopPx: clampScrollTopPx(
                    view,
                    scrollTopForCenterPitch(view, (lowPitch + highPitch) / 2),
                ),
                reason: "zoom-vertical",
            });
        },
        [pendingView, queueCommit],
    );

    // ── 滚动入口（纯位置：直接写内核，不经过 React）──────────────────
    const commitScroll = React.useCallback(
        (target: MidiViewportCommit) => kernel.commit(target),
        [kernel],
    );

    const scrollToSec = React.useCallback(
        (sec: number) => {
            if (!Number.isFinite(sec)) return;
            const frame = kernel.read();
            const target = sec * frame.pxPerSec;
            const margin = frame.viewportWidthPx * 0.1;
            if (
                target < frame.scrollLeftPx ||
                target > frame.scrollLeftPx + frame.viewportWidthPx - margin
            ) {
                commitScroll(
                    planScrollTo(
                        { view: frame, lengthSec: lengthRef.current },
                        target - margin,
                        frame.scrollTopPx,
                    ),
                );
            }
        },
        [commitScroll, kernel],
    );

    const autoScrollTo = React.useCallback(
        (sec: number, mode: AutoScrollMode) => {
            const frame = kernel.read();
            const next = resolveAutoScrollTarget({
                mode,
                playheadSec: sec,
                pxPerSec: frame.pxPerSec,
                viewportWidth: frame.viewportWidthPx,
                scrollLeft: frame.scrollLeftPx,
                contentWidth: frame.contentWidthPx,
            });
            if (next == null) return;
            commitScroll({
                scrollLeftPx: next,
                scrollTopPx: frame.scrollTopPx,
                reason: "autoscroll",
            });
        },
        [commitScroll, kernel],
    );

    const centerOnPitch = React.useCallback(
        (pitch: number) => {
            const frame = kernel.read();
            commitScroll({
                scrollLeftPx: frame.scrollLeftPx,
                scrollTopPx: scrollTopForCenterPitch(frame, pitch),
                reason: "scroll",
            });
        },
        [commitScroll, kernel],
    );

    const scrollBy = React.useCallback(
        (deltaLeftPx: number, deltaTopPx: number) => {
            commitScroll(
                planScrollBy(
                    { view: kernel.read(), lengthSec: lengthRef.current },
                    deltaLeftPx,
                    deltaTopPx,
                ),
            );
        },
        [commitScroll, kernel],
    );

    const scrollToPx = React.useCallback(
        (leftPx: number, topPx: number) => {
            commitScroll(
                planScrollTo({ view: kernel.read(), lengthSec: lengthRef.current }, leftPx, topPx),
            );
        },
        [commitScroll, kernel],
    );

    const handleSurfaceWheel = React.useCallback(
        (
            surface: MidiWheelSurface,
            event: WheelEvent,
            scrollbarZone?: "horizontal" | "vertical" | null,
        ) => {
            const intent = resolveMidiWheel({
                surface,
                event,
                bindings: wheelBindings,
                scrollbarZone: scrollbarZone ?? null,
            });
            if (intent === "none") return;
            event.preventDefault();
            const frame = kernel.read();
            const ctx = {
                lineHeightPx: frame.rowHeightPx,
                pageHeightPx: frame.viewportHeightPx,
            };
            const dx = normalizeWheelDelta(event.deltaX, event.deltaMode, ctx);
            const dy = normalizeWheelDelta(event.deltaY, event.deltaMode, ctx);

            if (intent === "horizontal-zoom" || intent === "vertical-zoom") {
                const vertical = intent === "vertical-zoom";
                const accumulator = vertical
                    ? vZoomAccumulatorRef.current
                    : hZoomAccumulatorRef.current;
                const step = resolveWheelZoomStep({ accumulator, deltaX: dx, deltaY: dy });
                if (vertical) vZoomAccumulatorRef.current = step.accumulator;
                else hZoomAccumulatorRef.current = step.accumulator;
                if (step.direction === 0) return;
                const factor =
                    step.direction < 0
                        ? vertical
                            ? WHEEL_VERTICAL_ZOOM_IN_FACTOR
                            : WHEEL_ZOOM_IN_FACTOR
                        : 1 / (vertical ? WHEEL_VERTICAL_ZOOM_IN_FACTOR : WHEEL_ZOOM_IN_FACTOR);
                /*
                 * 【锚点必须按**表面**解析】标尺在卷帘上方、琴键列在左侧、控制器行
                 * 在下方 —— 直接拿 clientX/Y 会把缩放中心推到画面之外（见
                 * midiWheelAnchor 头注）。解析出来的值已经是滚动容器坐标系里的
                 * 合法坐标，下面的 zoomBy / zoomVerticalBy 只负责减 rect。
                 */
                const rect = scrollerRef.current?.getBoundingClientRect();
                const anchor = rect
                    ? resolveMidiWheelAnchor({ surface, event, rect })
                    : { clientX: event.clientX, clientY: event.clientY };
                if (vertical) zoomVerticalBy(factor, anchor.clientY);
                else zoomBy(factor, anchor.clientX);
                return;
            }

            if (intent === "free-scroll") {
                scrollBy(dx, dy);
                return;
            }
            if (intent === "horizontal-scroll") {
                scrollBy(midiWheelDelta(intent, { x: dx, y: dy }), 0);
                return;
            }
            scrollBy(0, midiWheelDelta("vertical-scroll", { x: dx, y: dy }));
        },
        [kernel, scrollBy, scrollerRef, wheelBindings, zoomBy, zoomVerticalBy],
    );

    const handleRulerWheel = React.useCallback(
        (event: WheelEvent) => handleSurfaceWheel("ruler", event),
        [handleSurfaceWheel],
    );
    const handleRollWheel = React.useCallback(
        (event: WheelEvent) => handleSurfaceWheel("roll", event),
        [handleSurfaceWheel],
    );
    const handleScrollbarWheel = React.useCallback(
        (zone: "horizontal" | "vertical", event: WheelEvent) =>
            handleSurfaceWheel(zone === "horizontal" ? "hScrollbar" : "vScrollbar", event, zone),
        [handleSurfaceWheel],
    );

    const captureViewport = React.useCallback(
        (): MidiEditorSessionViewport => kernel.capture(),
        [kernel],
    );
    const applyViewport = React.useCallback(
        (state: MidiEditorSessionViewport) => {
            queueCommit({
                pxPerSec: state.pxPerSec,
                rowHeightPx: state.rowHeightPx,
                scrollLeftPx: state.scrollLeftPx,
                scrollTopPx: state.scrollTopPx,
                reason: "restore",
            });
        },
        [queueCommit],
    );

    const tickAxis = React.useMemo(
        () =>
            createTickAxis({
                pxPerSec: viewState.pxPerSec,
                scrollLeftPx: viewState.scrollLeftAnchorPx,
                viewportWidthPx: Math.max(1, size.w),
            }),
        [viewState.pxPerSec, viewState.scrollLeftAnchorPx, size.w],
    );

    const timelineTicks = React.useMemo(
        () =>
            buildTimelineTicks({
                axis: tickAxis.axis,
                bpm,
                beatsPerBar,
                grid,
                primaryUnit,
                secondaryUnit,
                minLabelSpacingPx,
                minGridSpacingPx,
                swingPercent,
                tempoMap,
            }),
        [
            bpm,
            beatsPerBar,
            grid,
            minGridSpacingPx,
            minLabelSpacingPx,
            primaryUnit,
            secondaryUnit,
            swingPercent,
            tempoMap,
            tickAxis,
        ],
    );

    const viewport = React.useMemo<MidiViewport>(() => {
        const range = midiScrollRange(viewState.pxPerSec, lengthSec, size.w);
        return {
            pxPerSec: viewState.pxPerSec,
            scrollLeftPx: viewState.scrollLeftAnchorPx,
            scrollTopPx: viewState.scrollTopAnchorPx,
            /*
             * React 侧的这份视口只服务**文档级**几何（网格可见范围、滚动条 thumb、
             * 标尺）。手势的临时扩展是内核的私有事实，不经过 React —— 否则每个
             * pointermove 都要重渲染整块面板。
             */
            documentWidthPx: range.maxScrollLeft,
            contentWidthPx: range.maxScrollLeft,
            paddedContentWidthPx: range.paddedContentWidth,
            rowHeightPx: viewState.rowHeightPx,
            viewportWidthPx: Math.max(1, size.w),
            viewportHeightPx: Math.max(1, size.h),
        };
    }, [viewState, lengthSec, size.h, size.w]);

    return {
        kernel,
        bus,
        viewport,
        canvasWidthPx: size.w,
        canvasHeightPx: size.h,
        pxPerSec: viewState.pxPerSec,
        rowHeightPx: viewState.rowHeightPx,
        timelineTicks,
        scrollerRef,
        spacerRef,
        setScroller,
        setSpacer,
        rulerContentRef,
        hScrollbarThumbRef,
        vScrollbarThumbRef,
        hScrollbarTrackRef,
        vScrollbarTrackRef,
        readViewport,
        readScrollLeft,
        subscribe,
        reportCanvasSize: (widthPx: number, heightPx: number) => kernel.setSize(widthPx, heightPx),
        onScroll: () => kernel.onNativeScroll(),
        handleSurfaceWheel,
        handleRulerWheel,
        handleRollWheel,
        handleScrollbarWheel,
        zoomBy,
        zoomVerticalBy,
        zoomToRange,
        zoomToPitchRange,
        scrollToSec,
        autoScrollTo,
        centerOnPitch,
        scrollBy,
        scrollToPx,
        captureViewport,
        applyViewport,
        extendContentTo,
        releaseContentExtension,
    };
}
