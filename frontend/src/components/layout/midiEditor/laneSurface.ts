/**
 * 控制器行的**值刻度**：与柱子同源、同帧、同画布。
 *
 * # 为什么刻度不能在左列的 DOM 里
 *
 * 旧实现把 `127 / 64 / 0` 三个数字画在 56px 标签列的 `span` 里，`top` 由
 * `createMidiLaneAxis(spec.heightPx)` 在**渲染时**算出来。两个后果都真实发生过：
 *
 * 1. **拖动行高时刻度不动** —— 拖动只写 `row.style.height`，React 不参与，
 *    于是数字停旧位置，松手才跳过去；
 * 2. **数字压在标签按钮上** —— 标签列同时装着标题按钮、通道色条和这三个数字，
 *    实测 `127` 的盒子与按钮的盒子重叠 7px。
 *
 * 现在刻度是**画布的一部分**：它和柱子读同一个 `midiLaneValueToY`、在同一次
 * `paint` 里画、跟着同一帧重绘。拖动行高时只要重绘，刻度就跟着走 —— 不需要
 * 任何额外的 DOM 同步，也不需要 React 重渲染。
 *
 * # 为什么靠右缘
 *
 * 左缘是"数据开始的地方"（0 秒），把数字放在那儿会盖住最早的那几根柱子。右缘
 * 是内容末端之后的空白，也是所有 DAW 放值刻度的地方。
 */
import { canvasFont, CANVAS_TEXT_SIZE_PX } from "../shared/canvasText";
import { createMidiLaneAxis, type MidiLaneScaleLabel } from "./midiLaneAxis";
import type { MidiLaneSource } from "../../../features/midiEditor/lanes";

/** 刻度数字距画布右缘的内缩（CSS px）：避开竖直滚动条与画布边界。 */
export const LANE_SCALE_INSET_PX = 10;

/**
 * 刻度数字的不透明度。
 *
 * 【为什么不是 1】它是背景标尺，不是数据。满不透明会让"127"读起来比柱子本身还重；
 * 55% 恰好与 `text-qt-text-muted` 在两种主题下的对比度相当。
 */
export const LANE_SCALE_ALPHA = 0.55;

/** 一条 lane 的刻度几何。 */
export interface MidiLaneSurface {
    readonly widthPx: number;
    readonly heightPx: number;
    /** 该行高下应该显示的刻度（行高 < 32 时为空）。 */
    readonly labels: readonly MidiLaneScaleLabel[];
    /** 数字的右对齐基线 x。 */
    readonly labelRightPx: number;
}

/**
 * 由画布尺寸与数据源构造刻度几何。
 *
 * 【为什么是纯函数】"数字该出现在哪个 y"必须与"柱子该出现在哪个 y"是**同一次**
 * 计算。做成纯函数之后，像素测试可以直接断言 `labels[i].yPx === midiLaneValueToY(...)`，
 * 而不是靠截图目测。
 */
export function laneSurface(args: {
    readonly widthPx: number;
    readonly heightPx: number;
    readonly source: MidiLaneSource;
}): MidiLaneSurface {
    const widthPx = Math.max(1, Number.isFinite(args.widthPx) ? args.widthPx : 1);
    const heightPx = Math.max(1, Number.isFinite(args.heightPx) ? args.heightPx : 1);
    return {
        widthPx,
        heightPx,
        labels: createMidiLaneAxis(heightPx).labels(args.source, (value) => String(value)),
        labelRightPx: Math.max(0, widthPx - LANE_SCALE_INSET_PX),
    };
}

/**
 * 把刻度画进 lane 画布。
 *
 * 【调用位置是契约】**网格之后、数据之前**：刻度是背景标尺，不能盖住柱子。
 * 因此它不会与数据争夺注意力，也不会因为柱子密集而变得不可读 —— 反过来，
 * 它被柱子盖住是正常的（柱子才是主体）。
 *
 * @param ctx 2D 上下文（已按 dpr 设好 transform）。
 * @param surface 由 {@link laneSurface} 算出的几何。
 * @param args.color 文字色（rgba 字面量）。
 * @param args.fontFamily 用户选择的字体族（与卷帘同一份）。
 */
export function drawLaneScale(
    ctx: CanvasRenderingContext2D,
    surface: MidiLaneSurface,
    args: { readonly color: string; readonly fontFamily: string },
): void {
    if (surface.labels.length === 0) return;
    ctx.save();
    ctx.globalAlpha = LANE_SCALE_ALPHA;
    ctx.fillStyle = args.color;
    ctx.font = canvasFont(args.fontFamily, CANVAS_TEXT_SIZE_PX);
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const label of surface.labels) {
        ctx.fillText(label.text, surface.labelRightPx, label.yPx);
    }
    ctx.restore();
}
