/**
 * 标尺拖拽（播放头）水平边缘自动滚屏 —— 三条时间轴标尺共用的装配。
 *
 * 【为什么需要】轨道时间轴、参数编辑器、MIDI 编辑器三个窗口的标尺都支持
 * 「按住标尺拖动 = 实时跳转播放光标」，但它们的拖动逻辑各自写在 DOM 鼠标监听
 * 里，都没有接上边缘自动滚屏：指针拖到视口边缘后视口不再移动，播放头就无法继续
 * 往更远的时间走。内核的 seek 手势（空白区拖动）已有同样的自动滚屏
 * （见 `timeline/kernel/input/dragAutoScroll.ts`），标尺这里补上同一套语义。
 *
 * 【与内核 seek 手势同一套规则】
 * 1. 只开放**水平**轴：播放光标只有水平移动语义，竖直方向不滚；
 * 2. 只有真正**拖动**（越过起手阈值）才滚：单纯左键点击（哪怕落在边缘带内）
 *    不是拖拽，不得把视口滚走；
 * 3. 每帧步长走共享几何（`shared/edgeAutoScroll`），时钟 / rAF / 带内判定复用
 *    参数编辑器内核的 `createEdgeScrollDriver`（同一套「离开带复位时钟、帧时长
 *    每帧只算一次、重入安全」不变式）；
 * 4. 每帧确实滚动后回调 `onScrolled(clientX)`，调用方按同一指针位置重放落点。
 *
 * 【为什么阈值放在这里】三条标尺的 pointerdown 都立即 seek（保留既有语义），
 * 是否「进入拖拽」只能由连续的 pointermove 位移判定 —— 这是三者共同的部分，
 * 放在装配里就不必各自再写一遍 4px 判定。
 */

import { createHorizontalEdgeScrollAxis } from "../pianoRoll/kernel/edgeScrollAxis";
import { createEdgeScrollDriver } from "../pianoRoll/kernel/edgeScrollDriver";

/** 起手阈值（CSS px）：位移小于它按单击处理，不启动边缘自动滚屏。 */
export const RULER_DRAG_AUTO_SCROLL_THRESHOLD_PX = 4;

export interface RulerDragAutoScrollOptions {
    /** 视口横向边界（一般取标尺元素自身的 rect：标尺与视口等宽）。 */
    readonly getBounds: () => { readonly left: number; readonly right: number } | null;
    /** 当前水平滚动位置（**内核真值**，不是原生镜像）。 */
    readonly getScrollLeft: () => number;
    readonly setScrollLeft: (next: number) => void;
    readonly getMaxScrollLeft: () => number;
    /** 缺省 0。 */
    readonly getMinScrollLeft?: () => number;
    /** 满带速度（CSS px/秒）。 */
    readonly maxSpeedPxPerSec: number;
    /** 本帧确实滚动了：调用方用同一指针位置重放落点。 */
    readonly onScrolled?: (clientX: number) => void;
    readonly requestFrame?: (callback: () => void) => number;
    readonly cancelFrame?: (id: number) => void;
    readonly now?: () => number;
}

export interface RulerDragAutoScroll {
    /** 按下：记录起点（不立即滚动）。 */
    down(clientX: number, clientY?: number): void;
    /** 指针移动：越过阈值后开始 / 继续边缘自动滚屏。 */
    move(clientX: number, clientY?: number): void;
    /** 手势结束（松手 / 失焦）：停止循环。 */
    stop(): void;
}

export function createRulerDragAutoScroll(
    options: RulerDragAutoScrollOptions,
): RulerDragAutoScroll {
    let downClientX = 0;
    let downClientY = 0;
    let dragging = false;
    let active = false;

    const driver = createEdgeScrollDriver({
        getBounds: () => {
            const bounds = options.getBounds();
            return bounds === null ? null : { left: bounds.left, right: bounds.right };
        },
        axes: [
            createHorizontalEdgeScrollAxis({
                getScrollLeft: options.getScrollLeft,
                setScrollLeft: options.setScrollLeft,
                getMaxScrollLeft: options.getMaxScrollLeft,
                getMinScrollLeft: options.getMinScrollLeft ?? (() => 0),
                maxSpeedPxPerSec: options.maxSpeedPxPerSec,
            }),
        ],
        onScrolled: (clientX) => options.onScrolled?.(clientX),
        requestFrame: options.requestFrame,
        cancelFrame: options.cancelFrame,
        now: options.now,
    });

    return {
        down(clientX, clientY = 0) {
            active = true;
            dragging = false;
            downClientX = clientX;
            downClientY = clientY;
            driver.stop();
        },
        move(clientX, clientY = downClientY) {
            if (!active) return;
            if (!dragging) {
                const dx = clientX - downClientX;
                const dy = clientY - downClientY;
                if (dx * dx + dy * dy < RULER_DRAG_AUTO_SCROLL_THRESHOLD_PX ** 2) return;
                dragging = true;
            }
            driver.track(clientX);
        },
        stop() {
            active = false;
            dragging = false;
            driver.stop();
        },
    };
}
