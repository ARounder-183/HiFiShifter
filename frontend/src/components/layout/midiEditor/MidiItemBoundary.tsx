/**
 * 片段边界层：末端竖线 + 越界暗区。
 *
 * # 为什么它必须单独成层
 *
 * "片段到哪儿结束"是编辑器里唯一一条**语义线**（不是装饰、不是网格）：它决定哪些音符
 * 会被播放、会被写回宿主。画进网格会让它跟着网格的粗细/透明度一起变化；画进音符画布
 * 会随每次拖动重画。它自己一层，只随视口与长度变化。
 *
 * # 为什么注册在视口总线上
 *
 * 边界线在**内容坐标**里（`sec × pxPerSec`），滚动时必须逐帧平移。总线是唯一
 * "这一帧视口是什么"的广播（见 `midiViewportBus`），注册上去就与网格、标尺同源。
 * 只靠 React 重渲染会让它像旧网格那样每 256px 跳一次。
 */
import React from "react";

import {
    HAIRLINE_PHYSICAL_PX,
    deviceColumnLeftPx,
    readDevicePixelRatio,
} from "../../../utils/devicePixelLine";
import { LAYER_ORDER } from "../timeline/runtime/timelineFrameCommitter";
import type { MidiViewportBus } from "./midiViewportBus";
import type { MidiEditorColors } from "./midiEditorColors";
import { secToX, type MidiViewport } from "./midiViewport";

export function MidiItemBoundary({
    readViewport,
    /** 片段末端（秒）。拖动末端手柄时返回的是**草稿**长度。 */
    readItemEndSec,
    colors,
    viewportBus,
    subscribePaint,
}: {
    readViewport: () => MidiViewport;
    readItemEndSec: () => number;
    colors: MidiEditorColors;
    viewportBus: MidiViewportBus | null;
    subscribePaint: (listener: () => void) => () => void;
}) {
    const canvasRef = React.useRef<HTMLCanvasElement | null>(null);

    const paint = React.useCallback(() => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        const width = Math.max(1, Math.round(canvas.clientWidth));
        const height = Math.max(1, Math.round(canvas.clientHeight));
        const dpr = readDevicePixelRatio();
        const backingWidth = Math.max(1, Math.round(width * dpr));
        const backingHeight = Math.max(1, Math.round(height * dpr));
        if (canvas.width !== backingWidth || canvas.height !== backingHeight) {
            canvas.width = backingWidth;
            canvas.height = backingHeight;
        }
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, width, height);

        const view: MidiViewport = {
            ...readViewport(),
            viewportWidthPx: width,
            viewportHeightPx: height,
        };
        const endSec = Math.max(0, readItemEndSec());
        const rawX = secToX(view, endSec);

        // 越界暗区：从边界右缘到视口右缘（边界在视口外时不画）。
        const shadeLeft = Math.max(0, rawX);
        if (shadeLeft < width) {
            ctx.fillStyle = colors.beyondItemMask;
            ctx.fillRect(shadeLeft, 0, width - shadeLeft, height);
        }

        // 边界线：1 物理像素，落在设备列上（与网格/标尺同一张线宽表）。
        const lineWidth = HAIRLINE_PHYSICAL_PX / dpr;
        const left = deviceColumnLeftPx(rawX, dpr, HAIRLINE_PHYSICAL_PX);
        if (left > -lineWidth - 1 && left < width + 1) {
            ctx.fillStyle = colors.itemBoundary;
            ctx.fillRect(left, 0, lineWidth, height);
        }
    }, [colors, readItemEndSec, readViewport]);

    // 注册与首次绘制都必须在 layout 阶段：父级的 layout effect 会立刻提交一帧。
    React.useLayoutEffect(() => {
        paint();
    });

    React.useEffect(() => subscribePaint(paint), [paint, subscribePaint]);

    React.useLayoutEffect(() => {
        if (!viewportBus) return undefined;
        return viewportBus.register({ name: "midi-item-boundary", paint }, LAYER_ORDER.gridOverlay);
    }, [paint, viewportBus]);

    return (
        <canvas
            ref={canvasRef}
            data-hs-midi-item-boundary
            aria-hidden
            className="pointer-events-none absolute inset-0 h-full w-full"
        />
    );
}
