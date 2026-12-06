/**
 * 控制器行的**几何与绘制**（纯函数 + 一段 canvas 绘制）。
 *
 * # 为什么单独成文件
 *
 * 手柄与网格都是"位置算术"：手柄恒在 lane 内侧、网格与卷帘同一份刻度。把它们写成
 * 纯函数之后，`G-L1`（手柄不越出 lane）与 `G-L4`（lane 网格与卷帘同列）都能在
 * node 里断言，而不必靠截图。
 */

import {
    BAR_LINE_PHYSICAL_PX,
    HAIRLINE_PHYSICAL_PX,
    deviceColumnLeftPx,
} from "../../../utils/devicePixelLine";
import type { TimelineTick } from "../timeline/runtime/buildTimelineTicks";

/** 拖拽手柄的高度（CSS px）：贴在 lane **顶边内侧**，不是外侧的独立盒子。 */
export const MIDI_LANE_GRIP_PX = 6;

/** 手柄的短杠尺寸（视觉提示，不是命中区）。 */
export const MIDI_LANE_GRIP_BAR = { width: 24, height: 3 } as const;

/** lane 网格的透明度：比卷帘更淡，它是参考而不是主体。 */
export const MIDI_LANE_GRID_ALPHA = 0.55;

/**
 * 控制器行里的**选择带**：选中音符的时间区间，画在网格之上、柱子之下。
 *
 * 【为什么要有它】力度柱与控制器点只画"值"，不画"这是哪几枚音符"。用户在框选
 * 过程中看画布高亮在变，却看不出控制器行里哪些点属于这次选择 —— 两边不同步。
 * 带子读的是**同一个有效选择**（`readSelected`），因此框选期间实时跟着变。
 */
export function drawLaneSelectionBands(
    ctx: CanvasRenderingContext2D,
    args: {
        readonly notes: readonly {
            readonly startSec: number;
            readonly endSec: number;
            readonly channel: number;
        }[];
        readonly selected: ReadonlySet<number>;
        readonly view: { readonly pxPerSec: number; readonly scrollLeftPx: number };
        readonly heightPx: number;
        readonly color: string;
    },
): void {
    if (args.selected.size === 0) return;
    ctx.fillStyle = args.color;
    for (const index of args.selected) {
        const note = args.notes[index];
        if (!note) continue;
        const left = note.startSec * args.view.pxPerSec - args.view.scrollLeftPx;
        const right = note.endSec * args.view.pxPerSec - args.view.scrollLeftPx;
        if (right < 0 || left > 1e9) continue;
        ctx.fillRect(left, 0, Math.max(1, right - left), args.heightPx);
    }
}

/** 手柄矩形：lane 顶部内侧的 6px 带，**永远**不越出 lane。 */
export function laneGripRect(lane: { readonly topPx: number; readonly heightPx: number }): {
    topPx: number;
    heightPx: number;
} {
    return {
        topPx: lane.topPx,
        heightPx: Math.min(MIDI_LANE_GRIP_PX, Math.max(0, lane.heightPx)),
    };
}

/**
 * 在 lane 画布上画**与卷帘同一份**的竖向网格。
 *
 * 【为什么要传 ticks 而不是自己采样】采样步长、swing、Tempo Map 都在
 * `buildTimelineTicks` 里；lane 自己再算一遍必然与卷帘错开 —— 而"把 CC 点对到
 * 小节线"正是控制器行存在的理由。
 *
 * @param ctx 2D 上下文（已按 dpr 设好 transform）。
 * @param args.ticks 统一刻度源（与卷帘、标尺同一份）。
 * @param args.scrollLeftPx 内容坐标的水平偏移（内核 live 值）。
 * @param args.widthPx 画布宽（CSS px）。
 * @param args.heightPx 画布高（CSS px）。
 * @param args.dpr 设备像素比。
 * @param args.color 网格色（rgba 字面量，Canvas2D 不解析 CSS 变量）。
 */
export function drawLaneGrid(
    ctx: CanvasRenderingContext2D,
    args: {
        readonly ticks: readonly TimelineTick[];
        readonly scrollLeftPx: number;
        readonly widthPx: number;
        readonly heightPx: number;
        readonly dpr: number;
        readonly color: string;
    },
): void {
    const dpr = Number.isFinite(args.dpr) && args.dpr > 0 ? args.dpr : 1;
    ctx.save();
    ctx.globalAlpha = MIDI_LANE_GRID_ALPHA;
    ctx.fillStyle = args.color;
    for (const tick of args.ticks) {
        const viewportX = tick.contentPx - args.scrollLeftPx;
        if (viewportX < -4 || viewportX > args.widthPx + 4) continue;
        const physical = tick.isStrongGridLine ? BAR_LINE_PHYSICAL_PX : HAIRLINE_PHYSICAL_PX;
        const left = deviceColumnLeftPx(viewportX, dpr, physical);
        ctx.fillRect(left, 0, physical / dpr, args.heightPx);
    }
    ctx.restore();
}
