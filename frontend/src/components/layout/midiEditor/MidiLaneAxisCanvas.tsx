/**
 * 行带左侧值轴的画布（第 7 块画布）。
 *
 * # 为什么它是一块画布，不是三个 DOM 数字
 *
 * 拖动行高时**只有画布在重绘**（行高直接写 `style.height`，React 不参与）。刻度
 * 若留在 DOM 里，它会全程停在旧位置、松手才跳过去 —— 上一轮就是为此把刻度搬进
 * 了画布（只是搬错了地方：搬到了画布的右缘）。现在它仍与柱子同帧，但画在**轴列**
 * 里，因此不会与柱子抢像素。
 *
 * # 为什么走 `useCanvasLayer`
 *
 * DPR、尺寸、订阅、提交后重绘这四件事每块画布都逃不掉，而这个原语是它们唯一的
 * 装配点（见 `shared/canvasLayer` 头注）。手写一遍就是第五份时序。
 *
 * # 为什么 `subscribe` 是 `subscribePaint`
 *
 * 内核每一帧都会调它（模型把 `kernel.subscribeFrame` 接到了 `repaint`），因此
 * 滚动、缩放、行高拖动三种"不经过 React"的变化都会让刻度与柱子在同一帧更新。
 */
import React from "react";

import { useCanvasLayer, type CanvasFrame } from "../shared/canvasLayer";
import type { MidiEditorColors } from "./midiEditorColors";
import type { MidiLaneSource } from "../../../features/midiEditor/lanes";
import { drawLaneAxis, laneAxisSurface } from "./laneAxis";

export function MidiLaneAxisCanvas({
    source,
    colors,
    fontFamily,
    subscribePaint,
}: {
    readonly source: MidiLaneSource;
    readonly colors: MidiEditorColors;
    /** 用户选择的字体族（与卷帘、参数编辑器同一份）。 */
    readonly fontFamily: string;
    readonly subscribePaint: (listener: () => void) => () => void;
}) {
    const lineColor = colors.laneGrid;
    const textColor = colors.laneScaleText;
    const paint = React.useCallback(
        (frame: CanvasFrame) => {
            drawLaneAxis(frame.ctx, laneAxisSurface({ heightPx: frame.height, source }), {
                color: textColor,
                lineColor,
                fontFamily,
                dpr: frame.dpr,
            });
        },
        [fontFamily, lineColor, source, textColor],
    );
    const { canvasRef } = useCanvasLayer({ data: null, paint, subscribe: subscribePaint });
    return (
        <canvas
            ref={canvasRef}
            data-hs-midi-lane-axis-canvas
            className="absolute inset-0 h-full w-full"
            aria-hidden
        />
    );
}
