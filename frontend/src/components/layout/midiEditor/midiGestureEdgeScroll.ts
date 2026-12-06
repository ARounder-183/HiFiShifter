/**
 * 手势期间的**边缘自动滚屏**装配。
 *
 * 【为什么单独成文件】两条轴（时间轴横向、音高纵向）的构造、速度常量、以及
 * "视图动了要按同一个指针位置重算手势"这条接线，与"手势状态机"是两件事：
 * 状态机只关心"这一帧的指针落在哪个内容点"。
 */
import {
    createEdgeScrollDriver,
    type EdgeScrollDriver,
} from "../pianoRoll/kernel/edgeScrollDriver";
import {
    DEFAULT_EDGE_SCROLL_AXIS_POLICY,
    EDGE_SCROLL_MAX_AXIS_FRAME_MS,
    EDGE_SCROLL_MIN_STEP,
    createHorizontalEdgeScrollAxis,
    type EdgeScrollAxis,
} from "../pianoRoll/kernel/edgeScrollAxis";
import type { MidiEditorViewportApi } from "./useMidiViewportState";
import type { EdgeScrollAxes } from "../../../features/midiEditor/drawAxisPolicy";
import { maxScrollTopPx } from "./midiViewport";

/** 边缘自动滚屏的满带速度（CSS px / 秒）。与参数编辑器的 420 / 720 同一量级。 */
const MIDI_EDGE_SCROLL_X_PX_PER_SEC = 1080;
const MIDI_EDGE_SCROLL_Y_PX_PER_SEC = 720;

/**
 * 竖直边缘滚屏轴（像素域）。
 *
 * 【为什么不用 createHorizontalEdgeScrollAxis】那一支的语义是"时间轴横向"，
 * 名字与下界（可为负）都是为参数编辑器的值域代理设计的。音高轴的 scrollTop
 * 恒在 [0, max] 内，直接用像素域更清楚。
 */
function createVerticalEdgeScrollAxis(options: {
    getScrollTop: () => number;
    setScrollTop: (next: number) => void;
    getMaxScrollTop: () => number;
    maxSpeedPxPerSec: number;
}): EdgeScrollAxis {
    return {
        id: "y",
        policy: DEFAULT_EDGE_SCROLL_AXIS_POLICY,
        maxFrameMs: EDGE_SCROLL_MAX_AXIS_FRAME_MS,
        canScroll: () => options.getMaxScrollTop() > 0,
        apply: (ratio, frameMs) => {
            const max = options.getMaxScrollTop();
            if (!(max > 0)) return false;
            const before = options.getScrollTop();
            const delta = (ratio * options.maxSpeedPxPerSec * Math.max(0, frameMs)) / 1000;
            if (!Number.isFinite(delta) || Math.abs(delta) < EDGE_SCROLL_MIN_STEP) return false;
            const next = Math.min(max, Math.max(0, before + delta));
            if (Math.abs(next - before) < EDGE_SCROLL_MIN_STEP) return false;
            options.setScrollTop(next);
            return true;
        },
    };
}

/** 一条手势一个驱动：两条轴共用同一份矩形（每帧只取一次 getBoundingClientRect）。 */
export function createMidiEdgeScrollDriver(args: {
    readonly viewportRef: React.RefObject<MidiEditorViewportApi>;
    /** 滚屏改变了视图：用同一个指针位置重算一次手势。 */
    readonly onScrolled: () => void;
    /** 本帧允许的轴（绘制手势只有水平轴）。 */
    readonly resolveAxes: () => EdgeScrollAxes;
}): EdgeScrollDriver {
    const { viewportRef, onScrolled, resolveAxes } = args;
    return createEdgeScrollDriver({
        getBounds: () => {
            const el = viewportRef.current.scrollerRef.current;
            if (!el) return null;
            const rect = el.getBoundingClientRect();
            return { left: rect.left, right: rect.right, top: rect.top, bottom: rect.bottom };
        },
        resolveAxes,
        axes: [
            createHorizontalEdgeScrollAxis({
                getScrollLeft: () => viewportRef.current.readViewport().scrollLeftPx,
                setScrollLeft: (next) => {
                    const view = viewportRef.current.readViewport();
                    viewportRef.current.scrollToPx(next, view.scrollTopPx);
                },
                // 上限**就是**内容宽（与时间轴 / 参数编辑器同一个数，见 midiScrollRange）。
                getMaxScrollLeft: () => viewportRef.current.readViewport().contentWidthPx,
                getMinScrollLeft: () => 0,
                maxSpeedPxPerSec: MIDI_EDGE_SCROLL_X_PX_PER_SEC,
            }),
            createVerticalEdgeScrollAxis({
                getScrollTop: () => viewportRef.current.readViewport().scrollTopPx,
                setScrollTop: (next) => {
                    const view = viewportRef.current.readViewport();
                    viewportRef.current.scrollToPx(view.scrollLeftPx, next);
                },
                getMaxScrollTop: () => maxScrollTopPx(viewportRef.current.readViewport()),
                maxSpeedPxPerSec: MIDI_EDGE_SCROLL_Y_PX_PER_SEC,
            }),
        ],
        onScrolled,
    });
}
