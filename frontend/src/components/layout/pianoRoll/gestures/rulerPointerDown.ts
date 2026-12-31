/**
 * 标尺按下（定位播放头 / 拖动）。
 *
 * 【为什么单独成文件】它原本是 `usePianoRollInteractions` 里的一个 `useCallback`
 * （71 行）。这些回调只做一件事，却和另外几十个回调挤在同一个 hook 里。
 *
 * 【依赖怎么拿】上下文由调用方打包传入（`Pick<PointerDeps, …>`，字段清单由 AST
 * 扫描得出），函数体原样搬过来，开头解构回局部变量。
 */
import { seekPlayhead, setPlayheadSec } from "../../../../features/session/sessionSlice";
import { isLegacyMouseEventFromStylus } from "../../../../utils/penInput";
import { registerDragAbort } from "../../../../utils/gestureFocusGuard";
import { clamp } from "../../timeline";
import { edgeScrollMaxLeftPx } from "../../shared/edgeAutoScroll";
import { createRulerDragAutoScroll } from "../../shared/rulerDragAutoScroll";
import { EDGE_SCROLL_MAX_SPEED_PX_PER_SEC } from "../kernel/dragArithmetic";
import { timeToFrame } from "../utils";
import { secFromViewportClientX } from "../seekPlayheadMapping";
import type { MouseEvent as ReactMouseEvent } from "react";

import type { PointerDeps } from "./pointerDeps";

/** 本回调需要的上下文。 */
type Deps = Pick<
    PointerDeps,
    | "axisFromRefs"
    | "dispatch"
    | "applyEdgeScrollLeft"
    | "getViewportTruth"
    | "scrollLeftRef"
    | "scrollerRef"
    | "dynamicProjectSec"
    | "framePeriodMs"
    | "syncTimelineEnabled"
    | "timelineOffsetRef"
>;

/** 标尺按下（定位播放头 / 拖动）。 */
export function handleRulerPointerDown(deps: Deps, e: ReactMouseEvent<HTMLDivElement>): void {
    const {
        axisFromRefs,
        dispatch,
        applyEdgeScrollLeft,
        getViewportTruth,
        scrollLeftRef,
        scrollerRef,
        dynamicProjectSec,
        framePeriodMs,
        syncTimelineEnabled,
        timelineOffsetRef,
    } = deps;

    // 数位笔 / 触摸不触发标尺 seek：pen 的兼容 mouse 事件（无
    // pointerType）会让"悬停画线起笔"误定位播放头；悬停时间气泡
    // （只读）不受影响。按"最近一次真实 pointer 事件"的设备类型判定。
    if (isLegacyMouseEventFromStylus()) return;
    if (e.button !== 0) return;
    const ruler = e.currentTarget as HTMLDivElement;
    let moved = false;

    const updateAt = (clientX: number, commit: boolean): number => {
        const bounds = ruler.getBoundingClientRect();
        const sec = clamp(
            secFromViewportClientX({
                clientX,
                viewportLeft: bounds.left,
                // 同上：seek 的投影也必须取内核真值，否则滚动后点标尺会落到
                // 与画面播放头不同的位置（量化残差）。
                axis: axisFromRefs(),
            }),
            0,
            1e12,
        );

        if (commit) {
            dispatch(setPlayheadSec(sec));
            void dispatch(seekPlayhead(sec));
        }
        return sec;
    };

    // 标尺没有其他编辑操作需要区分，按下时立即提交一次 seek。
    let lastSec = updateAt(e.clientX, true);

    // 拖动中的 setPlayheadSec 逐事件派发会让所有订阅 session 的组件
    // 随 mousemove 频率重渲；rAF 合帧后与画布重绘节奏一致。
    let rafId: number | null = null;
    let queuedSec: number | null = null;

    /** 按 clientX 重算落点并合帧派发（拖动帧与自动滚屏重放共用）。 */
    const previewAt = (clientX: number) => {
        queuedSec = updateAt(clientX, false);
        if (rafId == null) {
            rafId = requestAnimationFrame(() => {
                rafId = null;
                if (queuedSec == null) return;
                dispatch(setPlayheadSec(queuedSec));
                queuedSec = null;
            });
        }
    };

    const projectMaxScrollLeft = (): number => {
        const scroller = scrollerRef.current;
        if (!scroller) return 0;
        const axis = axisFromRefs();
        const nativeOffsetPx = syncTimelineEnabled ? timelineOffsetRef.current : 0;
        return edgeScrollMaxLeftPx({
            pxPerSec: axis.pxPerSec,
            framePeriodMs,
            maxFrame: Math.max(0, timeToFrame(dynamicProjectSec, framePeriodMs)),
            viewportWidthPx: scroller.clientWidth,
            nativeOffsetPx,
        });
    };

    // 标尺拖拽的水平边缘自动滚屏：与内核 seek 手势同一套规则（只滚水平轴、
    // 越过拖拽阈值才启动、每帧按同一指针位置重放落点，见共享装配的说明）。
    const autoScroll = createRulerDragAutoScroll({
        getBounds: () => {
            const rect = ruler.getBoundingClientRect();
            return { left: rect.left, right: rect.right };
        },
        getScrollLeft: () => getViewportTruth()?.scrollLeft ?? scrollLeftRef.current,
        setScrollLeft: (next) => applyEdgeScrollLeft(next),
        getMaxScrollLeft: projectMaxScrollLeft,
        getMinScrollLeft: () => (syncTimelineEnabled ? -timelineOffsetRef.current : 0),
        maxSpeedPxPerSec: EDGE_SCROLL_MAX_SPEED_PX_PER_SEC,
        onScrolled: (clientX) => previewAt(clientX),
    });
    autoScroll.down(e.clientX, e.clientY);

    const onMove = (ev: MouseEvent) => {
        moved = true;
        previewAt(ev.clientX);
        autoScroll.move(ev.clientX, ev.clientY);
    };

    let ended = false;
    /**
     * 事件无关的收尾：窗口失焦 / 页面隐藏时由 gestureFocusGuard 调用。
     * Chromium 在窗口外松开鼠标不会派发 mouseup，若不注册，三个 window 监听
     * 会一直挂着，之后任何 mousemove 都在偷偷改播放头。
     */
    let unregisterAbort: (() => void) | null = null;
    const finish = (commit: boolean, clientX: number) => {
        if (ended) return;
        ended = true;
        autoScroll.stop();
        if (unregisterAbort !== null) unregisterAbort();
        window.removeEventListener("mousemove", onMove, true);
        window.removeEventListener("mouseup", onEnd, true);
        window.removeEventListener("mouseleave", onLeave, true);
        if (rafId != null) {
            cancelAnimationFrame(rafId);
            rafId = null;
        }
        if (commit && moved) {
            lastSec = updateAt(clientX, true);
            void dispatch(seekPlayhead(lastSec));
        }
    };

    const onEnd = (ev: MouseEvent) => finish(true, ev.clientX);
    /**
     * 只认「指针离开**标尺本身**」的 mouseleave。
     *
     * `mouseleave` 不冒泡，但捕获阶段的 window 监听器会收到**任意子元素**
     * 的离开事件（刻度文字 / 播放头等）。把它们当成松手，拖动刚离开起手标签就
     * 结束，播放头停在半路。
     */
    const onLeave = (ev: MouseEvent) => {
        if (ev.target !== ruler) return;
        onEnd(ev);
    };
    // 失焦时不提交最后一次 seek：指针已经不在窗口里，坐标不可信；但必须摘监听。
    unregisterAbort = registerDragAbort(() => finish(false, 0));

    window.addEventListener("mousemove", onMove, true);
    window.addEventListener("mouseup", onEnd, true);
    window.addEventListener("mouseleave", onLeave, true);
}
