/**
 * 片段边界层：取用窗口末端竖线。
 *
 * # 它回答什么
 *
 * 「这条片段在 take 里取用到哪儿为止」。它不是「内容到哪儿结束」—— 内容可以比
 * 片段长（音符落在取用窗口之外仍然属于这份 take，仍然可编辑），也可以比片段短
 * （片段右侧是静音）。它也不是「循环播到哪儿」—— 那是时间轴上的矩形宽度。
 *
 * # 为什么它必须单独成层
 *
 * 这条线是编辑器里唯一一条**放置语义**的线（不是装饰、不是网格）：它决定哪些
 * 音符会被这条片段播放、会被写回宿主。画进网格会让它跟着网格的粗细/透明度一起
 * 变化；画进音符画布会随每次拖动重画。它自己一层，只随视口与窗口变化。
 *
 * 【Loop 片段上它通常在画布之外】Loop 的工程末端落在「圈数 × 周期」处，而画布只
 * 展开到 take —— 那条线因此画不出来。这是对的：Loop 片段没有「一个末端」，取用
 * 范围由标尺上那条带回答。
 *
 * # 为什么注册在视口总线上
 *
 * 边界线在**内容坐标**里（`sec × pxPerSec`），滚动时必须逐帧平移。总线是唯一
 * 「这一帧视口是什么」的广播（见 `midiViewportBus`），注册上去就与网格、标尺同源。
 * 只靠 React 重渲染会让它像旧网格那样每 256px 跳一次。
 */
import React from "react";

import { HAIRLINE_PHYSICAL_PX, deviceColumnLeftPx } from "../../../utils/devicePixelLine";
import { strokeDashedColumn } from "../shared/canvasDashes";
import { useCanvasLayer, type CanvasFrame } from "../shared/canvasLayer";
import { LAYER_ORDER } from "../timeline/runtime/timelineFrameCommitter";
import type { MidiViewportBus } from "./midiViewportBus";
import type { MidiEditorColors } from "./midiEditorColors";
import { midiItemEndSourceSec, type MidiItemWindow } from "../../../features/midiEditor/itemWindow";
import { secToX, type MidiViewport } from "./midiViewport";

export function MidiItemBoundary({
    readViewport,
    /** 片段窗口（源域）。拖动末端手柄时返回的是**草稿**窗口。 */
    readItemWindow,
    /** 这条边界是**草稿**（还没有实体片段）时为 true：虚线。 */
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
             * 末端读 `midiItemEndSourceSec` —— 「片段的**工程末端**落在源域的哪一秒」。
             *
             * 【为什么不是存储的 `sourceEndSec`】Loop 片段的 `sourceEndSec` 只是回绕周期
             * 锚点，与「播到哪儿」无关；按它画线，这条唯一的语义线会落在几圈之外。
             *
             * 【为什么也不是取用窗口的 `endSec`】倒放片段的工程末端对应的是窗口**左缘**
             * （它从右往左播）。两者只在正放与 Loop 上同值 —— 按窗口末端画线，倒放片段
             * 的边界线会跑到另一头。
             */
            const rawX = secToX(view, midiItemEndSourceSec(readItemWindow()));
            const isDraft = readIsDraft();

            /*
             * 边界层**只画线**。取用窗口之外的区域不压暗 —— take 里没有「区外」，
             * 只有「这一圈没播到」。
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
