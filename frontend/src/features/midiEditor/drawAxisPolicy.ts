/**
 * 手势的边缘滚屏**轴策略**（纯函数）。
 *
 * 绘制音符只改时间：它的边缘滚屏只有水平轴。竖直轴不是"速度 0"，而是**不存在** ——
 * 结构事实写在轴表里，驱动连 `getMaxScrollTop` 都不读。
 */
import type { MarqueeMode } from "../selection/marqueeMode";
import type {
    MidiGestureKind,
    MidiLaneGestureKind,
} from "../../components/layout/midiEditor/midiGestureState";

export interface EdgeScrollAxes {
    readonly x: boolean;
    readonly y: boolean;
}

export function resolveMidiEdgeScrollAxes(args: {
    readonly kind: MidiGestureKind | MidiLaneGestureKind | "none";
    readonly marqueeMode?: MarqueeMode;
}): EdgeScrollAxes {
    switch (args.kind) {
        case "none":
            return { x: false, y: false };
        case "empty":
        case "draw":
        case "resize-left":
        case "resize-right":
            return { x: true, y: false };
        case "move":
        case "copy-move":
        case "erase":
            return { x: true, y: true };
        case "menu":
            switch (args.marqueeMode ?? "normal") {
                case "horizontal":
                    return { x: true, y: false };
                case "vertical":
                    return { x: false, y: true };
                case "normal":
                    return { x: true, y: true };
            }
            return { x: true, y: true };
        default:
            // 控制器行手势：时间与值都可能拖到边缘。
            return { x: true, y: true };
    }
}
