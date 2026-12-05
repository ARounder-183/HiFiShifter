/**
 * 片段边界层：末端竖线。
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

import { HAIRLINE_PHYSICAL_PX, deviceColumnLeftPx } from "../../../utils/devicePixelLine";
import { strokeDashedColumn } from "../shared/canvasDashes";
import { useCanvasLayer, type CanvasFrame } from "../shared/canvasLayer";
import { LAYER_ORDER } from "../timeline/runtime/timelineFrameCommitter";
import type { MidiViewportBus } from "./midiViewportBus";
import type { MidiEditorColors } from "./midiEditorColors";
import type { MidiItemWindow } from "../../../features/midiEditor/itemWindow";
import { resolveLoopRegion } from "../../../features/midiEditor/loopRegion";
import { secToX, type MidiViewport } from "./midiViewport";

export function MidiItemBoundary({
    readViewport,
    /** 片段窗口（源域）。拖动末端手柄时返回的是**草稿**窗口。 */
    readItemWindow,
    /** 这条边界是**草稿**（还没有实体片段）时为 true：虚线 + 不画越界暗区。 */
    readIsDraft,
    colors,
    viewportBus,
    subscribePaint,
}: {
    readViewport: () => MidiViewport;
    readItemWindow: () => MidiItemWindow;
    readIsDraft: () => boolean;
    colors: MidiEditorColors;
    viewportBus: MidiViewportBus | null;
    subscribePaint: (listener: () => void) => () => void;
}) {
    const paint = React.useCallback(
        (frame: CanvasFrame) => {
            const { ctx, width, height, dpr } = frame;
            const view: MidiViewport = {
                ...readViewport(),
                viewportWidthPx: width,
                viewportHeightPx: height,
            };
            /*
             * 末端读**可编辑区**（I49），不再读"播放末端"。
             *
             * 【为什么】Loop 片段的播放末端是"圈数 × 周期"，而编辑器里只有**一份**
             * 内容（一个周期）。按播放末端画线，这条唯一的语义线会落在画布右侧的
             * 空白里 —— 用户看到"内容结束在这里，线在那里"。
             *
             * 倒放仍然正确：`resolveLoopRegion` 的倒放分支给出 `[se − L·rate, se]`，
             * 其 `endSec` 就是工程末端对应的源位置。
             */
            const rawX = secToX(view, resolveLoopRegion(readItemWindow()).endSec);
            const isDraft = readIsDraft();

            /*
             * 边界层**只画线**。越界暗区由消费窗口（`consumeWindow`）画一次；
             * 这里再画一层会让片段右侧比左侧暗一倍，用户以为"末端之后更严重"。
             */

            // 边界线：1 物理像素，落在设备列上（与网格/标尺同一张线宽表）。
            const lineWidth = HAIRLINE_PHYSICAL_PX / dpr;
            const left = deviceColumnLeftPx(rawX, dpr, HAIRLINE_PHYSICAL_PX);
            if (!(left > -lineWidth - 1 && left < width + 1)) return;
            ctx.fillStyle = colors.itemBoundary;
            if (!isDraft) {
                ctx.fillRect(left, 0, lineWidth, height);
                return;
            }
            // 虚线：一串短矩形，每段都落在同一列上（见 `shared/canvasDashes`）。
            strokeDashedColumn({ ctx, leftPx: left, lineWidth, heightPx: height });
        },
        [colors, readIsDraft, readItemWindow, readViewport],
    );

    /** 内容层：每次提交都画（见 `canvasLayer` 头注）。 */
    const { canvasRef, repaint } = useCanvasLayer({ data: null, paint, subscribe: subscribePaint });

    /*
     * 视口总线：边界线在**内容坐标**里，滚动时必须逐帧平移（只靠 React 重渲染会
     * 像旧网格那样每 256px 跳一次）。注册的是稳定的 `repaint`，不是每次都新建的闭包。
     */
    React.useLayoutEffect(() => {
        if (!viewportBus) return undefined;
        return viewportBus.register(
            { name: "midi-item-boundary", paint: repaint },
            LAYER_ORDER.gridOverlay,
        );
    }, [repaint, viewportBus]);

    return (
        <canvas
            ref={canvasRef}
            data-hs-midi-item-boundary
            aria-hidden
            className="pointer-events-none absolute inset-0 h-full w-full"
        />
    );
}
