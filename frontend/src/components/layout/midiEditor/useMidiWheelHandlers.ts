/**
 * 滚轮语义：**六个表面 × 六种意图**翻译成视口写入。
 *
 * # 为什么单独一份
 *
 * 这张矩阵（标尺 / 卷帘 / 琴键 / 三个滚动条 × 缩放 / 自由滚动 / 轴向滚动）是**输入**的
 * 知识，与"视口怎么提交"（事务、量化锚点）没有交集。拆开之后，改一个修饰键的语义不用
 * 碰事务代码，改提交时序也不用担心动到矩阵。
 *
 * # 锚点为什么按表面解析
 *
 * 标尺在卷帘上方、琴键列在左侧、控制器行在下方 —— 直接拿 clientX/Y 会把缩放中心推到
 * 画面之外（见 `midiWheelAnchor` 头注）。解析出来的值已经是滚动容器坐标系里的合法
 * 坐标，`zoomBy` / `zoomVerticalBy` 只负责减 rect。
 */
import React from "react";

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
import { resolveMidiWheelAnchor } from "./midiWheelAnchor";
import type { MidiViewportKernel } from "./midiViewportController";

/** 一次滚轮 = 一步的缩放倍率。 */
const WHEEL_ZOOM_IN_FACTOR = 1.15;
const WHEEL_VERTICAL_ZOOM_IN_FACTOR = 1.12;

export interface MidiWheelHandlers {
    readonly handleSurfaceWheel: (
        surface: MidiWheelSurface,
        event: WheelEvent,
        scrollbarZone?: "horizontal" | "vertical" | null,
    ) => void;
    readonly handleRulerWheel: (event: WheelEvent) => void;
    readonly handleRollWheel: (event: WheelEvent) => void;
    readonly handleScrollbarWheel: (zone: "horizontal" | "vertical", event: WheelEvent) => void;
}

export function useMidiWheelHandlers(args: {
    readonly kernel: MidiViewportKernel;
    readonly scrollerRef: React.RefObject<HTMLDivElement | null>;
    readonly wheelBindings: MidiWheelBindings;
    readonly zoomBy: (factor: number, anchorClientX?: number | null) => void;
    readonly zoomVerticalBy: (factor: number, anchorClientY?: number | null) => void;
    readonly scrollBy: (deltaLeftPx: number, deltaTopPx: number) => void;
}): MidiWheelHandlers {
    const { kernel, scrollBy, scrollerRef, wheelBindings, zoomBy, zoomVerticalBy } = args;
    const hZoomAccumulatorRef = React.useRef<WheelZoomAccumulator>(createWheelZoomAccumulator());
    const vZoomAccumulatorRef = React.useRef<WheelZoomAccumulator>(createWheelZoomAccumulator());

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

    return { handleSurfaceWheel, handleRulerWheel, handleRollWheel, handleScrollbarWheel };
}
