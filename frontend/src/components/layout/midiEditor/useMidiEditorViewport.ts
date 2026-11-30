/**
 * MIDI 卷帘的视口：原生 scroller 的镜像、刻度轴、缩放锚点、自绘滚动条。
 *
 * # 为什么滚动位置有两份
 *
 * - **真值**是原生 scroller 的 `scrollLeft / scrollTop`。它同时承载滚轮、
 *   触摸、键盘 PageDown 与程序化写入，任何"自己维护一个 scrollLeft"的做法
 *   最终都会与它分叉（滚动条拖不动、缩放后位置漂移）。
 * - **镜像**是一对 ref（`scrollLeftRef / scrollTopRef`），在 `onScroll` 里同步。
 *   绘制读它，因此**滚动不触发 React 重渲染**。
 * - React 只持有**量化**后的滚动锚点（`quantizeTickAnchor` 的 256px 步长，
 *   与时间轴/参数编辑器同一个函数）。刻度与标尺只在锚点跨越时重算，滚动过程中
 *   标尺内容层由命令式 transform 平移 —— 与 `EditorArea` 完全一致。
 *
 * # 缩放锚点必须先转成内容值
 *
 * `Ctrl+滚轮` 缩放时，若先改 `pxPerSec` 再按新比例反算滚动量，指针下的时间会漂移
 * （连续缩放能偏出一整个小节）。正确顺序是：先把指针位置转成**内容秒**，
 * 缩放后再反算 `scrollLeft` 让那个秒数回到原像素处。
 */

import React from "react";

import { resolveAutoScrollTarget, type AutoScrollMode } from "../../../utils/autoFollowScroll";
import {
    classifyMidiWheel,
    wheelDeltaFor,
    wheelZoomFactor,
    type MidiWheelBindings,
} from "./midiWheel";
import { buildTimelineTicks, type TimelineTick } from "../timeline/runtime/buildTimelineTicks";
import { createTickAxis, quantizeTickAnchor } from "../timeline/runtime/tickAxis";
import type { GridSize } from "../../../features/session/sessionTypes";
import type { TempoMap } from "../../../utils/tempoMap";
import {
    MIDI_DEFAULT_PX_PER_SEC,
    MIDI_DEFAULT_ROW_HEIGHT_PX,
    clampPxPerSec,
    clampRowHeightPx,
    clampScrollTopPx,
    contentHeightPx,
    contentWidthFor,
    pitchAtY,
    rowHeightForSemitones,
    scrollTopForCenterPitch,
    xToSec,
    type MidiViewport,
} from "./midiViewport";
import type { TimeUnit, TimeUnitChoice } from "../timeline/timeFormat";

/** 自绘滚动条的最小拇指长度（CSS px）：再短就抓不住了。 */
const MIN_THUMB_PX = 24;

/** 竖直滚动锚点的量化步长（CSS px）：只为让"内容层跟随"不逐像素重渲。 */
const VERTICAL_ANCHOR_STEP_PX = 64;

/** 卷帘的实时视口（绘制读它，不经过 React）。 */
export interface MidiLiveViewport extends MidiViewport {
    /** 画布 CSS 尺寸（用于断言"画布尺寸 === 绘制尺寸"）。 */
    readonly canvasWidthPx: number;
    readonly canvasHeightPx: number;
}

export interface MidiEditorViewportArgs {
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
    /** 滚轮语义的修饰键绑定（来自键位设置，见 midiWheel）。 */
    readonly wheelBindings: MidiWheelBindings;
}

export interface MidiEditorViewportApi {
    /** React 侧的视口（滚动量已量化；用于刻度、标尺与内容层）。 */
    readonly viewport: MidiViewport;
    readonly canvasWidthPx: number;
    readonly canvasHeightPx: number;
    readonly pxPerSec: number;
    readonly rowHeightPx: number;
    readonly timelineTicks: readonly TimelineTick[];
    readonly scrollerRef: React.RefObject<HTMLDivElement | null>;
    readonly rulerContentRef: React.RefObject<HTMLDivElement | null>;
    readonly hScrollbarThumbRef: React.RefObject<HTMLDivElement | null>;
    readonly vScrollbarThumbRef: React.RefObject<HTMLDivElement | null>;
    readonly hScrollbarTrackRef: React.RefObject<HTMLDivElement | null>;
    readonly vScrollbarTrackRef: React.RefObject<HTMLDivElement | null>;
    /** 读取**精确**视口（绘制、命中、读数都用它）。 */
    readViewport: () => MidiLiveViewport;
    /** 读取精确滚动位置（标尺的 `scrollLeftLive`）。 */
    readScrollLeft: () => number;
    /** 订阅"视口变了"（滚动 / 缩放 / 尺寸变化），供画布同步重绘。 */
    subscribe: (listener: () => void) => () => void;
    /** 画布上报自己的 CSS 尺寸。 */
    reportCanvasSize: (widthPx: number, heightPx: number) => void;
    onScroll: () => void;
    handleRulerWheel: (event: WheelEvent) => void;
    handleRollWheel: (event: WheelEvent) => void;
    zoomBy: (factor: number, anchorClientX?: number | null) => void;
    zoomVerticalBy: (factor: number, anchorClientY?: number | null) => void;
    zoomToRange: (startSec: number, endSec: number) => void;
    zoomToPitchRange: (lowPitch: number, highPitch: number) => void;
    scrollToSec: (sec: number) => void;
    /**
     * 自动滚屏：按全局模式（滚动式 / 翻页式）把播放头带进视口。
     *
     * 与时间轴、参数编辑器共用 `resolveAutoScrollTarget` 这一个入口 ——
     * 三种面板的"跟随"因此是同一套手感，而不是三份各自调过的系数。
     */
    autoScrollTo: (sec: number, mode: AutoScrollMode) => void;
    /** 让某个音高落在视口中心（初始视图 / 双击琴键列）。 */
    centerOnPitch: (pitch: number) => void;
    /** 相对滚动（滚动条拖动 / 轨道翻页）。 */
    scrollBy: (deltaLeftPx: number, deltaTopPx: number) => void;
    /** 绝对滚动（中键平移：一次写入目标位置，不累加）。 */
    scrollToPx: (leftPx: number, topPx: number) => void;
}

/**
 * 卷帘视口 hook。
 *
 * @param args 与内容宽度、刻度生成相关的会话值。
 */
export function useMidiEditorViewport(args: MidiEditorViewportArgs): MidiEditorViewportApi {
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
    } = args;

    const [pxPerSec, setPxPerSec] = React.useState(MIDI_DEFAULT_PX_PER_SEC);
    const [rowHeightPx, setRowHeightPx] = React.useState(MIDI_DEFAULT_ROW_HEIGHT_PX);
    const [canvasSize, setCanvasSize] = React.useState({ w: 0, h: 0 });
    const [scrollAnchor, setScrollAnchor] = React.useState(0);
    const [scrollTopAnchor, setScrollTopAnchor] = React.useState(0);

    const scrollerRef = React.useRef<HTMLDivElement | null>(null);
    const rulerContentRef = React.useRef<HTMLDivElement | null>(null);
    const hScrollbarThumbRef = React.useRef<HTMLDivElement | null>(null);
    const vScrollbarThumbRef = React.useRef<HTMLDivElement | null>(null);
    const hScrollbarTrackRef = React.useRef<HTMLDivElement | null>(null);
    const vScrollbarTrackRef = React.useRef<HTMLDivElement | null>(null);

    const scrollLeftRef = React.useRef(0);
    const scrollTopRef = React.useRef(0);
    const canvasSizeRef = React.useRef({ w: 0, h: 0 });
    const pxPerSecRef = React.useRef(MIDI_DEFAULT_PX_PER_SEC);
    const rowHeightRef = React.useRef(MIDI_DEFAULT_ROW_HEIGHT_PX);
    const lengthRef = React.useRef(lengthSec);
    const listenersRef = React.useRef(new Set<() => void>());

    // 渲染期不写 ref（React 编译器规则）：这些镜像只影响绘制，
    // 每次提交后绘制都会因 props 变化再跑一次，effect 同步足够。
    React.useEffect(() => {
        pxPerSecRef.current = pxPerSec;
    }, [pxPerSec]);
    React.useEffect(() => {
        rowHeightRef.current = rowHeightPx;
    }, [rowHeightPx]);
    React.useEffect(() => {
        lengthRef.current = lengthSec;
    }, [lengthSec]);

    const notify = React.useCallback(() => {
        for (const listener of listenersRef.current) listener();
    }, []);

    const subscribe = React.useCallback((listener: () => void) => {
        listenersRef.current.add(listener);
        return () => {
            listenersRef.current.delete(listener);
        };
    }, []);

    const readViewport = React.useCallback((): MidiLiveViewport => {
        const size = canvasSizeRef.current;
        const width = Math.max(1, size.w);
        const height = Math.max(1, size.h);
        return {
            pxPerSec: pxPerSecRef.current,
            scrollLeftPx: scrollLeftRef.current,
            scrollTopPx: scrollTopRef.current,
            contentWidthPx: contentWidthFor(pxPerSecRef.current, lengthRef.current),
            rowHeightPx: rowHeightRef.current,
            viewportWidthPx: width,
            viewportHeightPx: height,
            canvasWidthPx: width,
            canvasHeightPx: height,
        };
    }, []);

    const readScrollLeft = React.useCallback(() => scrollLeftRef.current, []);

    /** 同步自绘滚动条的拇指几何（命令式：滚动期间不经过 React）。 */
    const syncScrollbars = React.useCallback(() => {
        const view = readViewport();
        const hThumb = hScrollbarThumbRef.current;
        if (hThumb) {
            const track = view.viewportWidthPx;
            const content = Math.max(view.contentWidthPx, track);
            const thumb = Math.max(MIN_THUMB_PX, Math.round(track * (track / content)));
            const maxScroll = Math.max(0, content - track);
            const progress = maxScroll > 0 ? Math.min(1, view.scrollLeftPx / maxScroll) : 0;
            hThumb.style.width = `${thumb}px`;
            hThumb.style.transform = `translateX(${Math.round(progress * (track - thumb))}px)`;
        }
        const vThumb = vScrollbarThumbRef.current;
        if (vThumb) {
            const track = view.viewportHeightPx;
            const content = Math.max(contentHeightPx(view), track);
            const thumb = Math.max(MIN_THUMB_PX, Math.round(track * (track / content)));
            const maxScroll = Math.max(0, content - track);
            const progress = maxScroll > 0 ? Math.min(1, view.scrollTopPx / maxScroll) : 0;
            vThumb.style.height = `${thumb}px`;
            vThumb.style.transform = `translateY(${Math.round(progress * (track - thumb))}px)`;
        }
    }, [readViewport]);

    /** 把内容层的平移量写进 DOM（标尺内容层 + 滚动条）。 */
    const syncLayers = React.useCallback(() => {
        const ruler = rulerContentRef.current;
        if (ruler) ruler.style.transform = `translateX(${-scrollLeftRef.current}px)`;
        syncScrollbars();
    }, [syncScrollbars]);

    /** 程序化写入滚动位置：同时更新镜像、图层与 React 锚点。 */
    const applyScroll = React.useCallback(
        (left: number, top: number) => {
            const view = readViewport();
            const maxLeft = Math.max(0, view.contentWidthPx - view.viewportWidthPx);
            const nextLeft = Math.max(0, Math.min(maxLeft, Number.isFinite(left) ? left : 0));
            const nextTop = clampScrollTopPx(view, top);
            scrollLeftRef.current = nextLeft;
            scrollTopRef.current = nextTop;
            const scroller = scrollerRef.current;
            if (scroller) {
                if (Math.abs(scroller.scrollLeft - nextLeft) >= 0.5) scroller.scrollLeft = nextLeft;
                if (Math.abs(scroller.scrollTop - nextTop) >= 0.5) scroller.scrollTop = nextTop;
            }
            syncLayers();
            const anchor = quantizeTickAnchor(nextLeft);
            setScrollAnchor((previous) => (previous === anchor ? previous : anchor));
            const topAnchor = Math.round(nextTop / VERTICAL_ANCHOR_STEP_PX);
            setScrollTopAnchor((previous) => (previous === topAnchor ? previous : topAnchor));
            notify();
        },
        [notify, readViewport, syncLayers],
    );

    /** 原生滚动事件：只更新镜像与图层，不写回 scroller（避免回声）。 */
    const onScroll = React.useCallback(() => {
        const scroller = scrollerRef.current;
        if (!scroller) return;
        scrollLeftRef.current = scroller.scrollLeft;
        scrollTopRef.current = scroller.scrollTop;
        syncLayers();
        const anchor = quantizeTickAnchor(scroller.scrollLeft);
        setScrollAnchor((previous) => (previous === anchor ? previous : anchor));
        const topAnchor = Math.round(scroller.scrollTop / VERTICAL_ANCHOR_STEP_PX);
        setScrollTopAnchor((previous) => (previous === topAnchor ? previous : topAnchor));
        notify();
    }, [notify, syncLayers]);

    const reportCanvasSize = React.useCallback(
        (widthPx: number, heightPx: number) => {
            const w = Math.max(1, Math.round(widthPx));
            const h = Math.max(1, Math.round(heightPx));
            if (canvasSizeRef.current.w === w && canvasSizeRef.current.h === h) return;
            canvasSizeRef.current = { w, h };
            setCanvasSize((previous) =>
                previous.w === w && previous.h === h ? previous : { w, h },
            );
            syncLayers();
            notify();
        },
        [notify, syncLayers],
    );

    /**
     * 视口尺寸的唯一来源：**滚动容器自己**。
     *
     * 【为什么不是量画布】画布的 CSS 尺寸由 `canvasWidthPx` / `canvasHeightPx` 决定，
     * 而那两个值又来自量测结果 —— 量画布是**循环定义**：初值 0 ⇒ 画布塌成 0 ⇒ 报回
     * 1×1 ⇒ 永远 1×1。实测症状就是"卷帘一片空白、只有琴键列与力度 lane 正常"。
     * 参数编辑器量的是 scroller（`clientWidth/Height`），这里照抄同一口径。
     *
     * 【为什么用 clientWidth 而不是 getBoundingClientRect】整数 CSS 宽同时是 sticky
     * 包裹层的 `width`；分数宽会让包裹层与画布落在不同的亚像素相位上，边缘露缝
     * （同 `usePianoRollPanelModel` 的注释）。
     *
     * 【为什么放在 hook 里而不是画布里】尺寸是**视口**的属性，不是某一块画布的。
     * 画布随 lane / 标尺变化而变，用它当尺子会把"布局变了"误当成"视口变了"。
     */
    React.useLayoutEffect(() => {
        const scroller = scrollerRef.current;
        if (!scroller) return;
        const measure = () => reportCanvasSize(scroller.clientWidth, scroller.clientHeight);
        measure();
        if (typeof ResizeObserver === "undefined") return;
        const observer = new ResizeObserver(measure);
        observer.observe(scroller);
        return () => observer.disconnect();
    }, [reportCanvasSize, scrollerRef]);

    /** 横向缩放，锚定指针下的时间。 */
    const zoomBy = React.useCallback(
        (factor: number, anchorClientX?: number | null) => {
            const view = readViewport();
            const next = clampPxPerSec(view.pxPerSec * factor);
            if (Math.abs(next - view.pxPerSec) < 1e-9) return;
            const scroller = scrollerRef.current;
            const rect = scroller?.getBoundingClientRect();
            const localX =
                anchorClientX != null && rect
                    ? anchorClientX - rect.left
                    : view.viewportWidthPx / 2;
            // 先把指针位置转成内容秒，缩放后再反算 scrollLeft（顺序不能反）。
            const anchorSec = xToSec(view, localX);
            pxPerSecRef.current = next;
            setPxPerSec(next);
            const maxLeft = Math.max(
                0,
                contentWidthFor(next, lengthRef.current) - view.viewportWidthPx,
            );
            applyScroll(
                Math.max(0, Math.min(maxLeft, anchorSec * next - localX)),
                view.scrollTopPx,
            );
        },
        [applyScroll, readViewport],
    );

    /** 纵向缩放，锚定指针下的音高。 */
    const zoomVerticalBy = React.useCallback(
        (factor: number, anchorClientY?: number | null) => {
            const view = readViewport();
            const next = clampRowHeightPx(view.rowHeightPx * factor);
            if (Math.abs(next - view.rowHeightPx) < 1e-9) return;
            const scroller = scrollerRef.current;
            const rect = scroller?.getBoundingClientRect();
            const localY =
                anchorClientY != null && rect
                    ? anchorClientY - rect.top
                    : view.viewportHeightPx / 2;
            const anchorPitch = pitchAtY(view, localY);
            rowHeightRef.current = next;
            setRowHeightPx(next);
            // 让 anchorPitch 仍落在 localY：scrollTop = (128 - anchorPitch) * rowH - localY
            applyScroll(view.scrollLeftPx, (128 - anchorPitch) * next - localY);
        },
        [applyScroll, readViewport],
    );

    /** 缩放至时间区间（选区 / 片段）。 */
    const zoomToRange = React.useCallback(
        (startSec: number, endSec: number) => {
            const view = readViewport();
            const span = Math.max(0.05, Math.abs(endSec - startSec));
            const next = clampPxPerSec(view.viewportWidthPx / (span * 1.1));
            pxPerSecRef.current = next;
            setPxPerSec(next);
            const maxLeft = Math.max(
                0,
                contentWidthFor(next, lengthRef.current) - view.viewportWidthPx,
            );
            applyScroll(
                Math.max(0, Math.min(maxLeft, startSec * next - view.viewportWidthPx * 0.05)),
                view.scrollTopPx,
            );
        },
        [applyScroll, readViewport],
    );

    /** 缩放至音高区间。 */
    const zoomToPitchRange = React.useCallback(
        (lowPitch: number, highPitch: number) => {
            const view = readViewport();
            const span = Math.max(2, Math.abs(highPitch - lowPitch) + 2);
            const next = rowHeightForSemitones(view.viewportHeightPx, span);
            rowHeightRef.current = next;
            setRowHeightPx(next);
            applyScroll(
                view.scrollLeftPx,
                scrollTopForCenterPitch({ ...view, rowHeightPx: next }, (lowPitch + highPitch) / 2),
            );
        },
        [applyScroll, readViewport],
    );

    const scrollToSec = React.useCallback(
        (sec: number) => {
            if (!Number.isFinite(sec)) return;
            const view = readViewport();
            const target = sec * view.pxPerSec;
            const margin = view.viewportWidthPx * 0.1;
            if (
                target < view.scrollLeftPx ||
                target > view.scrollLeftPx + view.viewportWidthPx - margin
            ) {
                applyScroll(target - margin, view.scrollTopPx);
            }
        },
        [applyScroll, readViewport],
    );

    const autoScrollTo = React.useCallback(
        (sec: number, mode: AutoScrollMode) => {
            const view = readViewport();
            const next = resolveAutoScrollTarget({
                mode,
                playheadSec: sec,
                pxPerSec: view.pxPerSec,
                viewportWidth: view.viewportWidthPx,
                scrollLeft: view.scrollLeftPx,
                contentWidth: view.contentWidthPx,
            });
            if (next == null) return;
            applyScroll(next, view.scrollTopPx);
        },
        [applyScroll, readViewport],
    );

    const centerOnPitch = React.useCallback(
        (pitch: number) => {
            const view = readViewport();
            applyScroll(view.scrollLeftPx, scrollTopForCenterPitch(view, pitch));
        },
        [applyScroll, readViewport],
    );

    const scrollBy = React.useCallback(
        (deltaLeftPx: number, deltaTopPx: number) => {
            const view = readViewport();
            applyScroll(view.scrollLeftPx + deltaLeftPx, view.scrollTopPx + deltaTopPx);
        },
        [applyScroll, readViewport],
    );

    /**
     * 绝对滚动。
     *
     * 【为什么中键平移需要它】平移的位移是"相对按下时的锚点"，若用 scrollBy 累加，
     * 指针回到原点时视图回不到原点（每次 move 的增量叠加会漂移）；写绝对值则天然
     * 可逆。
     */
    const scrollToPx = React.useCallback(
        (leftPx: number, topPx: number) => {
            applyScroll(leftPx, topPx);
        },
        [applyScroll],
    );

    /**
     * 标尺滚轮：**横向缩放与横向滚动**（时间轴方向）。
     *
     * 分类与画布共用 classifyMidiWheel，只是把"横向缩放"固定绑到标尺：
     * 标尺的语义就是时间轴，纵向缩放 / 纵向滚动在那里没有意义。
     * 因此这里只区分"缩放 / 滚动"两件事，修饰键仍读同一份绑定。
     */
    const handleRulerWheel = React.useCallback(
        (event: WheelEvent) => {
            const intent = classifyMidiWheel(event, wheelBindings);
            if (intent === "horizontal-zoom" || intent === "vertical-zoom") {
                event.preventDefault();
                zoomBy(wheelZoomFactor("horizontal-zoom", event), event.clientX);
                return;
            }
            if (intent === "vertical-scroll") {
                // 标尺没有纵向可滚的东西：纵向滚动手势在那里按横向滚动处理，
                // 否则滚轮会在标尺上"什么都不做"。
                event.preventDefault();
                scrollBy(wheelDeltaFor("vertical-scroll", event), 0);
                return;
            }
            if (intent === "horizontal-scroll") {
                event.preventDefault();
                scrollBy(wheelDeltaFor("horizontal-scroll", event), 0);
                return;
            }
            // 没有命中任何绑定：Ctrl/⌘ 仍然缩放（触摸板捏合与 DAW 惯例），
            // 其余交给浏览器（标尺没有可滚容器，等于无操作）。
            if (event.ctrlKey || event.metaKey) {
                event.preventDefault();
                zoomBy(event.deltaY < 0 ? 1.15 : 1 / 1.15, event.clientX);
                return;
            }
            scrollBy(
                Math.abs(event.deltaX) > Math.abs(event.deltaY) ? event.deltaX : event.deltaY,
                0,
            );
        },
        [scrollBy, wheelBindings, zoomBy],
    );

    /**
     * 卷帘滚轮。
     *
     * 分类走 classifyMidiWheel（唯一的修饰键判据，读键位设置）；
     * **只有命中绑定才 preventDefault** —— 未命中时让原生 scroller 走，
     * 触摸板的惯性滚动与触控板双指滚动因此保持原生手感。
     *
     * | 输入（出厂绑定） | 行为 |
     * |---|---|
     * | 无修饰键 | 纵向滚动（原生） |
     * | Ctrl / ⌘ | 纵向缩放，锚定指针下的音高 |
     * | Shift | 横向滚动 |
     * | Alt | 纵向滚动 |
     */
    const handleRollWheel = React.useCallback(
        (event: WheelEvent) => {
            const intent = classifyMidiWheel(event, wheelBindings);
            if (intent === null) return;
            event.preventDefault();
            switch (intent) {
                case "horizontal-zoom":
                    zoomBy(wheelZoomFactor(intent, event), event.clientX);
                    return;
                case "vertical-zoom":
                    zoomVerticalBy(wheelZoomFactor(intent, event), event.clientY);
                    return;
                case "horizontal-scroll":
                    scrollBy(wheelDeltaFor(intent, event), 0);
                    return;
                case "vertical-scroll":
                    scrollBy(0, wheelDeltaFor(intent, event));
                    return;
                default:
                    return;
            }
        },
        [scrollBy, wheelBindings, zoomBy, zoomVerticalBy],
    );

    // 内容宽度或视口变化时，滚动位置可能越界（缩小窗口 / 放大后内容变短）。
    React.useEffect(() => {
        const view = readViewport();
        const maxLeft = Math.max(0, view.contentWidthPx - view.viewportWidthPx);
        if (scrollLeftRef.current > maxLeft) {
            applyScroll(maxLeft, scrollTopRef.current);
            return;
        }
        syncLayers();
        notify();
    }, [
        applyScroll,
        canvasSize.h,
        canvasSize.w,
        lengthSec,
        notify,
        pxPerSec,
        readViewport,
        rowHeightPx,
        syncLayers,
    ]);

    const tickAxis = React.useMemo(
        () =>
            createTickAxis({
                pxPerSec,
                scrollLeftPx: scrollAnchor,
                viewportWidthPx: Math.max(1, canvasSize.w),
            }),
        [canvasSize.w, pxPerSec, scrollAnchor],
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
            pxPerSec,
            scrollLeftPx: scrollAnchor,
            scrollTopPx: scrollTopAnchor * VERTICAL_ANCHOR_STEP_PX,
            contentWidthPx: contentWidthFor(pxPerSec, lengthSec),
            rowHeightPx,
            viewportWidthPx: Math.max(1, canvasSize.w),
            viewportHeightPx: Math.max(1, canvasSize.h),
        }),
        [
            canvasSize.h,
            canvasSize.w,
            lengthSec,
            pxPerSec,
            rowHeightPx,
            scrollAnchor,
            scrollTopAnchor,
        ],
    );

    return {
        viewport,
        canvasWidthPx: canvasSize.w,
        canvasHeightPx: canvasSize.h,
        pxPerSec,
        rowHeightPx,
        timelineTicks,
        scrollerRef,
        rulerContentRef,
        hScrollbarThumbRef,
        vScrollbarThumbRef,
        hScrollbarTrackRef,
        vScrollbarTrackRef,
        readViewport,
        readScrollLeft,
        subscribe,
        reportCanvasSize,
        onScroll,
        handleRulerWheel,
        handleRollWheel,
        zoomBy,
        zoomVerticalBy,
        zoomToRange,
        zoomToPitchRange,
        scrollToSec,
        autoScrollTo,
        centerOnPitch,
        scrollBy,
        scrollToPx,
    };
}
