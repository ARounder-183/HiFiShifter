/**
 * MIDI 卷帘视口的 React 适配层：**只做四件事**。
 *
 * 1. 建一个 `MidiViewportKernel`（唯一真值，见该模块头注）；
 * 2. 把**滚动容器**的尺寸量给它（`ResizeObserver`）；
 * 3. 把内核的 live 视口**量化**成 React 锚点，只用于刻度窗口化；
 * 4. 把滚轮语义（六表面矩阵）翻译成内核操作。
 *
 * 绘制、命中、标尺、播放头一律读 `kernel.read()` / `readViewport()`，**不读** React
 * 的量化锚点。旧实现把量化值当绘制偏移传给网格，于是缩放时网格先画在旧偏移上、
 * 再被命令式重绘纠偏 —— 那正是"缩放时网格/标尺跳一下"的根因。
 */

import React from "react";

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
import { contentWidthFor, scrollTopForCenterPitch, type MidiViewport } from "./midiViewport";
import {
    createMidiViewportKernel,
    quantizeMidiAnchor,
    type MidiFrame,
    type MidiViewportKernel,
} from "./midiViewportKernel";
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
}

export interface MidiEditorViewportApi {
    /** 视口内核（唯一真值；滚动条、网格总线、帧日志都读它）。 */
    readonly kernel: MidiViewportKernel;
    /** React 侧的量化视口：**只用于刻度窗口化**。 */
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
    readViewport: () => MidiLiveViewport;
    /** 读取精确滚动位置（标尺的 `scrollLeftLive`）。 */
    readScrollLeft: () => number;
    /** 订阅"视口变了"（滚动 / 缩放 / 尺寸变化）。 */
    subscribe: (listener: () => void) => () => void;
    /** 画布上报自己的 CSS 尺寸（与滚动容器同尺寸，正常路径由 ResizeObserver 量）。 */
    reportCanvasSize: (widthPx: number, heightPx: number) => void;
    onScroll: () => void;
    handleSurfaceWheel: (
        surface: MidiWheelSurface,
        event: WheelEvent,
        scrollbarZone?: "horizontal" | "vertical" | null,
    ) => void;
    handleRulerWheel: (event: WheelEvent) => void;
    handleRollWheel: (event: WheelEvent) => void;
    handleScrollbarWheel: (zone: "horizontal" | "vertical", event: WheelEvent) => void;
    zoomBy: (factor: number, anchorClientX?: number | null) => void;
    zoomVerticalBy: (factor: number, anchorClientY?: number | null) => void;
    zoomToRange: (startSec: number, endSec: number) => void;
    zoomToPitchRange: (lowPitch: number, highPitch: number) => void;
    scrollToSec: (sec: number) => void;
    autoScrollTo: (sec: number, mode: AutoScrollMode) => void;
    centerOnPitch: (pitch: number) => void;
    scrollBy: (deltaLeftPx: number, deltaTopPx: number) => void;
    scrollToPx: (leftPx: number, topPx: number) => void;
    captureViewport: () => MidiEditorSessionViewport;
    applyViewport: (state: MidiEditorSessionViewport) => void;
}

/**
 * 卷帘视口 hook（内核 + 量化锚点）。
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

    const kernelRef = React.useRef<MidiViewportKernel | null>(null);
    if (kernelRef.current === null) {
        kernelRef.current = createMidiViewportKernel({
            lengthSec,
            initial: initialViewport ?? null,
        });
    }
    const kernel = kernelRef.current;

    const scrollerRef = React.useRef<HTMLDivElement | null>(null);
    const spacerRef = React.useRef<HTMLDivElement | null>(null);
    const rulerContentRef = React.useRef<HTMLDivElement | null>(null);
    const hScrollbarThumbRef = React.useRef<HTMLDivElement | null>(null);
    const vScrollbarThumbRef = React.useRef<HTMLDivElement | null>(null);
    const hScrollbarTrackRef = React.useRef<HTMLDivElement | null>(null);
    const vScrollbarTrackRef = React.useRef<HTMLDivElement | null>(null);

    const [anchor, setAnchor] = React.useState(() => {
        const frame = kernel.read();
        return {
            ...quantizeMidiAnchor(frame),
            pxPerSec: frame.pxPerSec,
            rowHeightPx: frame.rowHeightPx,
        };
    });
    const [size, setSize] = React.useState({ w: 0, h: 0 });

    const hZoomAccumulatorRef = React.useRef<WheelZoomAccumulator>(createWheelZoomAccumulator());
    const vZoomAccumulatorRef = React.useRef<WheelZoomAccumulator>(createWheelZoomAccumulator());

    /*
     * 锚点订阅：内核每帧都会通知，这里**只在量化值真的变了**才 setState。
     * 这是"滚动不重渲染整块面板"的全部机制 —— 一个 60fps 的 setState 会把工具条、
     * 菜单、对话框一起重新协调。
     */
    React.useEffect(() => {
        const sync = () => {
            const frame = kernel.read();
            const next = quantizeMidiAnchor(frame);
            setAnchor((previous) =>
                previous.scrollLeftAnchorPx === next.scrollLeftAnchorPx &&
                previous.scrollTopAnchorPx === next.scrollTopAnchorPx &&
                previous.pxPerSec === frame.pxPerSec &&
                previous.rowHeightPx === frame.rowHeightPx
                    ? previous
                    : {
                          ...next,
                          pxPerSec: frame.pxPerSec,
                          rowHeightPx: frame.rowHeightPx,
                      },
            );
        };
        sync();
        return kernel.subscribe(sync);
    }, [kernel]);

    // 内容宽度变化（换片段 / 改长度）。
    React.useEffect(() => {
        kernel.setLengthSec(lengthSec);
    }, [kernel, lengthSec]);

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

    /** 标尺内容层的平移：**每帧**跟着 live 走（不经过 React）。 */
    React.useEffect(() => {
        const syncRuler = () => {
            const ruler = rulerContentRef.current;
            if (ruler) {
                ruler.style.transform = `translateX(${-kernel.read().scrollLeftPx}px)`;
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
        if (initialViewport) kernel.restore(initialViewport);
    }, [initialViewport, kernel, restoreKey, size.h, size.w]);

    const zoomBy = React.useCallback(
        (factor: number, anchorClientX?: number | null) => kernel.zoomBy(factor, anchorClientX),
        [kernel],
    );
    const zoomVerticalBy = React.useCallback(
        (factor: number, anchorClientY?: number | null) =>
            kernel.zoomVerticalBy(factor, anchorClientY),
        [kernel],
    );

    const zoomToRange = React.useCallback(
        (startSec: number, endSec: number) => {
            const frame = kernel.read();
            const span = Math.max(0.05, Math.abs(endSec - startSec));
            const next = Math.max(1e-9, frame.viewportWidthPx / (span * 1.1));
            kernel.zoomBy(next / frame.pxPerSec, null);
            const after = kernel.read();
            kernel.setScroll(
                startSec * after.pxPerSec - after.viewportWidthPx * 0.05,
                after.scrollTopPx,
            );
        },
        [kernel],
    );

    const zoomToPitchRange = React.useCallback(
        (lowPitch: number, highPitch: number) => {
            const frame = kernel.read();
            const span = Math.max(2, Math.abs(highPitch - lowPitch) + 2);
            const targetRow = Math.max(1e-9, frame.viewportHeightPx / span);
            kernel.zoomVerticalBy(targetRow / frame.rowHeightPx, null);
            const after = kernel.read();
            kernel.setScroll(
                after.scrollLeftPx,
                scrollTopForCenterPitch(after, (lowPitch + highPitch) / 2),
            );
        },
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
                kernel.setScroll(target - margin, frame.scrollTopPx);
            }
        },
        [kernel],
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
            kernel.setScroll(next, frame.scrollTopPx);
        },
        [kernel],
    );

    const centerOnPitch = React.useCallback(
        (pitch: number) => {
            const frame = kernel.read();
            kernel.setScroll(frame.scrollLeftPx, scrollTopForCenterPitch(frame, pitch));
        },
        [kernel],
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
                if (vertical) kernel.zoomVerticalBy(factor, event.clientY);
                else kernel.zoomBy(factor, event.clientX);
                return;
            }

            if (intent === "free-scroll") {
                kernel.scrollBy(dx, dy);
                return;
            }
            if (intent === "horizontal-scroll") {
                kernel.scrollBy(midiWheelDelta(intent, { x: dx, y: dy }), 0);
                return;
            }
            kernel.scrollBy(0, midiWheelDelta("vertical-scroll", { x: dx, y: dy }));
        },
        [kernel, wheelBindings],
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
        (state: MidiEditorSessionViewport) => kernel.restore(state),
        [kernel],
    );

    const tickAxis = React.useMemo(
        () =>
            createTickAxis({
                pxPerSec: anchor.pxPerSec,
                scrollLeftPx: anchor.scrollLeftAnchorPx,
                viewportWidthPx: Math.max(1, size.w),
            }),
        [anchor.pxPerSec, anchor.scrollLeftAnchorPx, size.w],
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

    const viewport = React.useMemo<MidiViewport>(
        () => ({
            pxPerSec: anchor.pxPerSec,
            scrollLeftPx: anchor.scrollLeftAnchorPx,
            scrollTopPx: anchor.scrollTopAnchorPx,
            contentWidthPx: contentWidthFor(anchor.pxPerSec, lengthSec),
            rowHeightPx: anchor.rowHeightPx,
            viewportWidthPx: Math.max(1, size.w),
            viewportHeightPx: Math.max(1, size.h),
        }),
        [anchor, lengthSec, size.h, size.w],
    );

    return {
        kernel,
        viewport,
        canvasWidthPx: size.w,
        canvasHeightPx: size.h,
        pxPerSec: anchor.pxPerSec,
        rowHeightPx: anchor.rowHeightPx,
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
        reportCanvasSize: (widthPx, heightPx) => kernel.setSize(widthPx, heightPx),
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
        scrollBy: (deltaLeftPx, deltaTopPx) => kernel.scrollBy(deltaLeftPx, deltaTopPx),
        scrollToPx: (leftPx, topPx) => kernel.setScroll(leftPx, topPx),
        captureViewport,
        applyViewport,
    };
}
