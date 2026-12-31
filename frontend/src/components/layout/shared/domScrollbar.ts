/**
 * 自绘滚动条的**行为**（几何在 `renderKernel/scrollbars`）。
 *
 * # 为什么需要它
 *
 * 自绘滚动条只写 thumb 的 `width/height/transform` 是不够的 —— 那只是"画出来"。
 * 用户报告的"滚动条拖不动"就是这条：thumb 没有任何 `pointerdown`，轨道也没有
 * "点一下翻一页"，于是滚动条退化成一根装饰线。
 *
 * 本模块把参数编辑器里早已跑通的那套行为抽出来（thumb 拖拽 / 轨道翻页 / 指针捕获 /
 * 数位笔防误触 / 不可滚动时隐藏），MIDI 卷帘直接接上。几何仍由
 * `renderKernel/scrollbars` 统一计算，因此两条滚动条不可能在长度/位置上分叉。
 *
 * # 事件为什么挂在 window 上
 *
 * 指针移出 thumb（甚至移出窗口）后仍要跟随；只挂 thumb 会在移出瞬间丢掉拖拽。
 * `pointerId` 过滤保证第二根手指不会终止第一根手指的拖拽。
 */

import { registerDragAbort } from "../../../utils/gestureFocusGuard";
import {
    hitTestScrollbarThumb,
    scrollDeltaFromThumbDrag,
    scrollTargetFromTrackClick,
    type ScrollbarGeometry,
} from "../renderKernel/scrollbars";

export interface DomScrollbarArgs {
    readonly axis: "x" | "y";
    readonly track: HTMLElement;
    readonly thumb: HTMLElement;
    readonly getGeometry: () => ScrollbarGeometry;
    readonly getScroll: () => number;
    readonly getViewportSize: () => number;
    /** 该轴滚动上限（CSS px）。与几何同源，由调用方提供。 */
    readonly getMaxScroll: () => number;
    readonly setScroll: (next: number) => void;
    /** thumb 相对轨道起/上缘的偏移（MIDI 水平条 = 琴键列宽）。 */
    readonly insetPx?: number;
    /** 是否可滚动（缺省取几何的 `scrollable`）。 */
    readonly canScroll?: () => boolean;
}

/** 数位笔 / 触摸不拖 thumb、不翻页：8px 命中太窄，会劫持画线。 */
function isStylusLike(event: PointerEvent): boolean {
    return event.pointerType === "pen" || event.pointerType === "touch";
}

/**
 * 把几何写进滚动条 DOM。
 *
 * 不可滚动时**整条隐藏**（thumb 与轨道都要）：留着一条恒亮的拇指会告诉用户
 * "这里还能滚"，而实际上没有任何内容。
 */
export function syncDomScrollbar(args: {
    axis: "x" | "y";
    track: HTMLElement | null;
    thumb: HTMLElement | null;
    geometry: ScrollbarGeometry;
    insetPx?: number;
}): void {
    const { axis, track, thumb, geometry } = args;
    const inset = Math.max(0, args.insetPx ?? 0);
    const visible = geometry.scrollable;
    if (thumb) {
        thumb.style.display = visible ? "" : "none";
        if (visible) {
            if (axis === "x") {
                thumb.style.left = `${Math.round(inset + geometry.thumbStartPx)}px`;
                thumb.style.width = `${Math.max(1, Math.round(geometry.thumbLengthPx))}px`;
                thumb.style.top = "0";
                thumb.style.height = "100%";
                thumb.style.transform = "none";
            } else {
                thumb.style.top = `${Math.round(geometry.thumbStartPx)}px`;
                thumb.style.height = `${Math.max(1, Math.round(geometry.thumbLengthPx))}px`;
                thumb.style.left = "0";
                thumb.style.width = "100%";
                thumb.style.transform = "none";
            }
        }
    }
    if (track) {
        track.style.pointerEvents = visible ? "" : "none";
    }
}

/**
 * 挂上滚动条的交互（thumb 拖拽 + 轨道翻页）。
 *
 * @returns 注销函数。
 */
export function attachDomScrollbar(args: DomScrollbarArgs): () => void {
    const { axis, track, thumb } = args;
    const inset = Math.max(0, args.insetPx ?? 0);
    const canScroll = () => (args.canScroll ? args.canScroll() : args.getGeometry().scrollable);

    let dragPointerId: number | null = null;
    let dragStartPointer = 0;
    let dragStartScroll = 0;
    let unregisterAbort: (() => void) | null = null;

    /*
     * 【失焦必须收尾】拖 thumb 时 Alt+Tab 到别的窗口并在**窗口外**松开，WebView2 不会
     * 把 pointerup 派发回来 —— 拖拽态会冻在画面上（拇指跟着指针走到半个屏幕外）。
     * 与时间轴/钢琴卷帘的所有拖拽共用同一个失焦收尾注册表。
     */
    const endDrag = () => {
        dragPointerId = null;
        thumb.style.cursor = "grab";
        unregisterAbort?.();
        unregisterAbort = null;
    };

    const pointerOffset = (clientX: number, clientY: number): number => {
        const rect = track.getBoundingClientRect();
        return axis === "x" ? clientX - rect.left - inset : clientY - rect.top;
    };
    const pointerPosition = (event: PointerEvent): number =>
        axis === "x" ? event.clientX : event.clientY;

    const onThumbDown = (event: PointerEvent) => {
        if (isStylusLike(event)) return;
        if (!canScroll()) return;
        event.preventDefault();
        event.stopPropagation();
        dragPointerId = event.pointerId;
        dragStartPointer = pointerPosition(event);
        dragStartScroll = args.getScroll();
        thumb.setPointerCapture?.(event.pointerId);
        thumb.style.cursor = "grabbing";
        unregisterAbort?.();
        unregisterAbort = registerDragAbort(() => {
            if (dragPointerId === null) return;
            endDrag();
        });
    };

    const onThumbMove = (event: PointerEvent) => {
        if (dragPointerId === null || event.pointerId !== dragPointerId) return;
        const delta = pointerPosition(event) - dragStartPointer;
        const geometry = args.getGeometry();
        // **加在起始位置上**，不逐帧累加：逐帧累加会把每一帧的取整误差攒起来。
        args.setScroll(
            dragStartScroll + scrollDeltaFromThumbDrag(delta, geometry, args.getMaxScroll()),
        );
    };

    const onThumbUp = (event: PointerEvent) => {
        if (dragPointerId === null || event.pointerId !== dragPointerId) return;
        endDrag();
        thumb.releasePointerCapture?.(event.pointerId);
    };

    const onTrackDown = (event: PointerEvent) => {
        if (isStylusLike(event)) return;
        if (!canScroll()) return;
        const geometry = args.getGeometry();
        const offset = pointerOffset(event.clientX, event.clientY);
        if (hitTestScrollbarThumb(offset, geometry)) return;
        const target = scrollTargetFromTrackClick(
            offset,
            geometry,
            args.getScroll(),
            args.getViewportSize(),
        );
        // 不可滚动 / 点在 thumb 上：**不吞事件**（透明轨道会劫持贴边内容的按下）。
        if (target === null) return;
        event.preventDefault();
        event.stopPropagation();
        args.setScroll(target);
    };

    thumb.style.cursor = "grab";
    thumb.addEventListener("pointerdown", onThumbDown);
    track.addEventListener("pointerdown", onTrackDown);
    const windowTarget = (globalThis as { window?: Window }).window;
    windowTarget?.addEventListener("pointermove", onThumbMove);
    windowTarget?.addEventListener("pointerup", onThumbUp);
    windowTarget?.addEventListener("pointercancel", onThumbUp);

    return () => {
        thumb.removeEventListener("pointerdown", onThumbDown);
        track.removeEventListener("pointerdown", onTrackDown);
        windowTarget?.removeEventListener("pointermove", onThumbMove);
        windowTarget?.removeEventListener("pointerup", onThumbUp);
        windowTarget?.removeEventListener("pointercancel", onThumbUp);
        endDrag();
    };
}
