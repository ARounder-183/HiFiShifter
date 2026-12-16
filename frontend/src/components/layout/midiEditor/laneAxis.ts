/**
 * 控制器行的**值轴**：行带左侧 56px 那一列（刻度线 + 数字）。
 *
 * # 为什么值刻度在左边
 *
 * 本项目里"值刻度"只有一个位置：**左列**。参数编辑器的数值轴就是一条 56px 的轴列，
 * 数字 `x = 6`、左对齐、10px、0.55 透明度，刻度线**横贯整条轴列**；MIDI 行栈却把
 * 同一个数画在画布**右缘**、右对齐、内缩 10px。同一个数在两个面板里出现在两个位置、
 * 两种对齐 —— 用户找不到刻度，只能靠猜（问题 2）。
 *
 * 修法不是"把数字挪到画布左缘"（那会盖住最早的那几根柱子，也是上一轮选右缘的
 * 唯一理由），而是承认**行带的左列就是这条行的值轴**：它没有数据，只有刻度。
 *
 * # 与参数编辑器同源（不复制常量）
 *
 * | 项 | 参数编辑器 | 这里 |
 * |---|---|---|
 * | 列宽 | `AXIS_W` = 56 | 同一个常量 |
 * | 标签 x | 6 | `LANE_AXIS_LABEL_X_PX` |
 * | 对齐 / 基准 | `left` / `middle` | 同 |
 * | 字号 | `AXIS_TICK_LABEL_FONT_SIZE_PX` = 10 | 同一个常量（**直接 import**） |
 * | 端点夹取 | `axisTickLabelAnchorBounds` | 同一个函数（**直接 import**） |
 * | 透明度 | 0.55 | `LANE_AXIS_ALPHA` |
 *
 * 两条规则各只有一份，因此"刻度该出现在哪"不会在两个面板里分叉。
 *
 * # 为什么刻度线的 y 与数字的 y 是两个字段
 *
 * 刻度线必须落在 `midiLaneValueToY` 上（它要与绘图区里的参考线**接成一条**）；
 * 而数字是**文字槽位**，必须被 `axisTickLabelAnchorBounds` 夹进绘图区内部，否则
 * 最上 / 最下那个数会被画布边缘裁掉半个字。参数编辑器也是这么做的：只夹文字
 * 位置，刻度线不动。
 */
import { AXIS_W } from "../pianoRoll/constants";
import {
    AXIS_TICK_LABEL_FONT_SIZE_PX,
    axisTickLabelAnchorBounds,
} from "../pianoRoll/kernel/glyph/pianoRollGlyphs";
import { canvasFont } from "../shared/canvasText";
import { horizontalHairlineGeometry } from "../../../utils/devicePixelLine";
import { midiLaneReferenceValues, midiLaneValueToY } from "./midiLaneModel";
import type { MidiLaneSource } from "../../../features/midiEditor/lanes";

/** 值轴标签距轴列左缘的内缩（CSS px）。与参数编辑器 `render.ts` 的 `x = 6` 同一个数。 */
export const LANE_AXIS_LABEL_X_PX = 6;

/**
 * 值轴标签的不透明度。
 *
 * 【为什么不是 1】它是背景标尺，不是数据。满不透明会让 `127` 读起来比柱子本身还重；
 * 55% 恰好与 `text-qt-text-muted` 在两种主题下的对比度相当 —— 也是参数编辑器
 * 刻度标签的同一个数。
 */
export const LANE_AXIS_ALPHA = 0.55;

/**
 * 值轴能画出**两端刻度**的最小高度（CSS px）。
 *
 * 两个 10px 的字（槽位 12px）上下各内缩 6 / 8px 之后还剩 24px 起。比这更矮的轴列
 * 一个字都放不下 —— 那时宁可不画，也不要画两个压在一起的字。
 */
export const LANE_AXIS_MIN_HEIGHT_PX = 24;

/** 三档刻度（127 / 64 / 0）需要的高度：两个 12px 槽位 + 中间一格。 */
export const LANE_AXIS_THREE_VALUES_MIN_HEIGHT_PX = 56;

/** 一条参考线（值 + 它在行里的 y）。 */
export interface MidiLaneReferenceLine {
    readonly value: number;
    /** 与绘图区里的横向参考线**逐像素同一个** y。 */
    readonly yPx: number;
}

/**
 * 一条行里要画的**参考线**：绘图区与值轴共用这一份。
 *
 * 【为什么线与数字必须分开决定】线回答"值在这一行的哪里"，数字回答"这条线是多少"。
 * 两者共用同一个高度预算，但**降级方式不同**：数字放不下时应当消失（两个 10px 的字
 * 压在一起谁都读不出），而线放不下时**仍然必须画** —— 绘图区那几条线是画在画布上的，
 * 轴列若因为"放不下数字"就一条线都不画，`x = AXIS_W` 处就会凭空断开。
 *
 * 上一版把两件事绑在 `labels.length === 0 ⇒ return` 上，于是行带被压到 `tight`
 * （30px ⇒ 轴列 5px）时，左边一列全空、右边三条线照画。
 *
 * 因此：**线恒为全部参考值，数字按高度降级**。力度行、控制器行与轴列三处都读
 * 这一个函数，参考值表因此只有一份（力度行此前硬写着 `[127, 64, 0]`）。
 */
export function laneReferenceLines(
    source: MidiLaneSource,
    heightPx: number,
): readonly MidiLaneReferenceLine[] {
    const height = Math.max(1, Number.isFinite(heightPx) ? heightPx : 1);
    return midiLaneReferenceValues(source).map((value) => ({
        value,
        yPx: midiLaneValueToY(source, value, height),
    }));
}

/** 轴列上的一条刻度。 */
export interface MidiLaneAxisLabel {
    readonly value: number;
    readonly text: string;
    /** **刻度线**的 y（= `midiLaneValueToY`，与绘图区的参考线是同一个 y）。 */
    readonly yPx: number;
    /** **数字**的锚点 y（`middle` 基准），被 `axisTickLabelAnchorBounds` 夹进轴列内。 */
    readonly labelYPx: number;
}

/** 一条行的值轴几何。 */
export interface MidiLaneAxisSurface {
    readonly heightPx: number;
    /**
     * 参考线（**恒为全部参考值**，与绘图区同源）。
     *
     * 【为什么不跟着 `labels` 一起降级】见 `laneReferenceLines` 的头注：线断了，
     * 绘图区那几条线就成了"从 x = 56 开始的凭空横线"。
     */
    readonly lines: readonly MidiLaneReferenceLine[];
    /** 该高度下应该显示的刻度（轴列 < 24px 时为空）。 */
    readonly labels: readonly MidiLaneAxisLabel[];
}

/**
 * 由轴列高度构造刻度几何。
 *
 * 【为什么是纯函数】"数字该出现在哪个 y"必须与"柱子该出现在哪个 y"是**同一次**
 * 计算。做成纯函数之后，测试可以直接断言 `labels[i].yPx === midiLaneValueToY(...)`，
 * 而不是靠截图目测。
 */
export function laneAxisSurface(args: {
    readonly heightPx: number;
    readonly source: MidiLaneSource;
}): MidiLaneAxisSurface {
    const heightPx = Math.max(1, Number.isFinite(args.heightPx) ? args.heightPx : 1);
    const lines = laneReferenceLines(args.source, heightPx);
    if (heightPx < LANE_AXIS_MIN_HEIGHT_PX) return { heightPx, lines, labels: [] };
    const three = heightPx >= LANE_AXIS_THREE_VALUES_MIN_HEIGHT_PX;
    const shown = three ? lines : [lines[0]!, lines[lines.length - 1]!];
    const bounds = axisTickLabelAnchorBounds(AXIS_TICK_LABEL_FONT_SIZE_PX, heightPx);
    return {
        heightPx,
        lines,
        labels: shown.map((line) => ({
            value: line.value,
            text: String(line.value),
            yPx: line.yPx,
            labelYPx: Math.min(bounds.maxY, Math.max(bounds.minY, line.yPx)),
        })),
    };
}

/**
 * 把值轴画进轴列画布。
 *
 * 【顺序是契约】**先刻度线、后数字**：线是背景，字压在线上才读得出"这个数在哪"。
 * 反过来（先字后线）会让线从数字中间穿过去。
 *
 * 【为什么刻度线与数字是两个颜色入参】刻度线必须与绘图区里的横向参考线**逐像素
 * 同色同粗**（它们在 `x = AXIS_W` 处接成一条），而数字用更淡的字色。一个入参
 * 会强迫两者二选一。
 *
 * @param ctx 2D 上下文（已按 dpr 设好 transform）。
 * @param surface 由 {@link laneAxisSurface} 算出的几何。
 * @param args.lineColor 刻度线颜色（= 绘图区参考线的 `laneGrid`）。
 * @param args.color 数字颜色（= `laneScaleText`，alpha 由本函数统一乘上）。
 * @param args.fontFamily 用户选择的字体族（与卷帘同一份）。
 * @param args.dpr 设备像素比（刻度线按物理像素落笔）。
 */
export function drawLaneAxis(
    ctx: CanvasRenderingContext2D,
    surface: MidiLaneAxisSurface,
    args: {
        readonly color: string;
        readonly lineColor: string;
        readonly fontFamily: string;
        readonly dpr: number;
    },
): void {
    ctx.save();
    ctx.fillStyle = args.lineColor;
    for (const line of surface.lines) {
        const geometry = horizontalHairlineGeometry(line.yPx, 1, args.dpr);
        ctx.fillRect(0, geometry.top, AXIS_W, geometry.height);
    }
    if (surface.labels.length > 0) {
        ctx.globalAlpha = LANE_AXIS_ALPHA;
        ctx.fillStyle = args.color;
        ctx.font = canvasFont(args.fontFamily, AXIS_TICK_LABEL_FONT_SIZE_PX);
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        for (const label of surface.labels) {
            ctx.fillText(label.text, LANE_AXIS_LABEL_X_PX, label.labelYPx);
        }
    }
    ctx.restore();
}
