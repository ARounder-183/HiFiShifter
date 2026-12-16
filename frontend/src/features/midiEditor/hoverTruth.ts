/**
 * 手势收尾时的**指针真值**。
 *
 * 旧实现用最后一次 `pointermove` 重算悬停：一次没有移动的点击会复用上一次拖拽
 * 绘制的位置，于是读数气泡在旧位置显示旧音符。收尾必须以 **pointerup /
 * pointercancel 事件**的坐标为准；只有事件缺失（失焦 / 系统抢占）才退回最后移动。
 */
export interface PointerTruth {
    readonly clientX: number;
    readonly clientY: number;
    readonly pointerId: number;
}

export function resolveHoverAfterGesture(args: {
    readonly event: PointerEvent | null;
    readonly lastMove: PointerTruth | null;
    readonly insideCanvas: boolean;
    readonly cancelled: boolean;
}): PointerTruth | null {
    if (args.cancelled) return null;
    if (args.event) {
        if (!args.insideCanvas) return null;
        return {
            clientX: args.event.clientX,
            clientY: args.event.clientY,
            pointerId: args.event.pointerId,
        };
    }
    return args.lastMove;
}
