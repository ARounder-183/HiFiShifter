/**
 * 派生线 → **可绘制的折线**（纯函数，无 DOM）。
 *
 * # 为什么单独一层
 *
 * 帧曲线（`pitchCurve.ts`）是"每一帧响什么音高"，折线是"屏幕上的哪些像素点"。
 * 两者之间隔着三件事：投影（秒 → x、音高 → y）、断笔（无音高的帧）、抽稀
 * （2000 帧不必变成 2000 个点）。把它们写在一起，第二个表面就会抄错其中一件 ——
 * 而第五轮之前的 `planPitchSourceLine` 正是抄错了投影（用了行的下缘）与断笔
 * （把空隙连成斜线）。
 *
 * # 四条规则，顺序即语义
 *
 * 1. **投影**：`x = secToX(源域秒)`、`y = pitchToY(音高)`。`pitchToY` 是**行中心**
 *    （`yOfPitch(p + 0.5)`），于是 `60.3` 落在行内 30% 处 —— 弯音因此是连续的，
 *    而不是"贴在某条边上"。
 * 2. **断笔**：`NaN`（无音高）结束当前折线。空隙、窗口外、被丢弃的段**各自成线**，
 *    相邻两段之间**永不连线** —— 连线就是用户抱怨的那条"滑音斜线"。
 * 3. **抽稀**：与上一个已落点水平相距 < `minSpacingPx` 的点跳过；但**每段的最后
 *    一个点必须落**，否则段尾会缺一截（表现为"音符结束了线还在"）。
 * 4. **视口外丢弃**：整段 bbox 完全在视口左/右之外时丢掉，省掉后续绘制。
 *
 * # "竖线"去哪了
 *
 * 不需要。帧曲线在音高切换处的台阶在 5ms 分辨率下天然是一条陡峭的斜线；在
 * `pxPerSec <= 64` 时 5ms 只有 0.32px，视觉上就是一条竖线。用帧曲线代替"手工
 * 竖线"的收益是：**台阶位置永远等于音频的切换位置**（同一份数学），而手工竖线
 * 只能等于"两枚音符的边界" —— 在弯音、裁剪、Loop 下都与音频不一致。
 */
import {
    pitchToY,
    secToX,
    type MidiViewport,
} from "../../components/layout/midiEditor/midiViewport";
import { FRAME_PERIOD_MS } from "./pitchCurve";

/** 折线上的一个点（卷帘内像素坐标）。 */
export interface MidiPitchPoint {
    readonly x: number;
    readonly y: number;
}

/** 相邻已落点的最小水平间距（CSS px）。低于这个距离的点看不见，却要付绘制成本。 */
export const MIDI_PITCH_LINE_MIN_SPACING_PX = 0.5;

/**
 * 帧曲线 → 折线集合。
 *
 * @param args.view 卷帘视口（决定 x / y 投影）。
 * @param args.curve 逐帧音高（`NaN` = 无音高）。
 * @param args.curveStartSec 第 0 帧对应的**源域**秒。
 * @param args.framePeriodMs 帧周期（毫秒）；与内核 `frame_period_ms` 同值。
 * @param args.minSpacingPx 抽稀阈值，缺省 {@link MIDI_PITCH_LINE_MIN_SPACING_PX}。
 * @returns 每条折线 >= 2 个点；无音高时返回空数组。
 */
export function planPitchLine(args: {
    readonly view: MidiViewport;
    readonly curve: readonly number[];
    readonly curveStartSec: number;
    readonly framePeriodMs: number;
    readonly minSpacingPx?: number;
}): readonly (readonly MidiPitchPoint[])[] {
    const { view, curve, curveStartSec } = args;
    const framePeriodMs =
        Number.isFinite(args.framePeriodMs) && args.framePeriodMs > 0
            ? args.framePeriodMs
            : FRAME_PERIOD_MS;
    const minSpacingPx =
        args.minSpacingPx === undefined ? MIDI_PITCH_LINE_MIN_SPACING_PX : args.minSpacingPx;
    const secondsPerFrame = framePeriodMs / 1000;

    /*
     * 一帧的宽度：帧曲线的粒度是 5ms，一帧在屏幕上可能远大于 1px（2000px/s 时
     * 是 10px）。**只有一帧**的段（比一个帧周期还短的音）必须仍然画得出来 ——
     * 否则"极短音"会在放大之后凭空消失。它按"这一帧覆盖的横向区间"落笔。
     */
    const frameWidthPx = Math.max(0, secondsPerFrame * view.pxPerSec);
    const lines: MidiPitchPoint[][] = [];
    let current: MidiPitchPoint[] = [];
    const flush = (): void => {
        if (current.length === 1) {
            const only = current[0]!;
            lines.push([only, { x: only.x + frameWidthPx, y: only.y }]);
        } else if (current.length >= 2) {
            lines.push(decimate(current, minSpacingPx));
        }
        current = [];
    };

    for (let frame = 0; frame < curve.length; frame += 1) {
        const value = curve[frame];
        if (value === undefined || !Number.isFinite(value)) {
            flush();
            continue;
        }
        current.push({
            x: secToX(view, curveStartSec + frame * secondsPerFrame),
            y: pitchToY(view, value),
        });
    }
    flush();

    return lines.filter((line) => isVisible(line, view.viewportWidthPx));
}

/** 抽稀：保留首点、间距足够的中间点、以及**必落**的末点。 */
function decimate(points: readonly MidiPitchPoint[], minSpacingPx: number): MidiPitchPoint[] {
    if (points.length <= 2 || !(minSpacingPx > 0)) return [...points];
    const out: MidiPitchPoint[] = [points[0]!];
    const last = points[points.length - 1]!;
    for (let index = 1; index < points.length - 1; index += 1) {
        const point = points[index]!;
        const previous = out[out.length - 1]!;
        if (Math.abs(point.x - previous.x) >= minSpacingPx) out.push(point);
    }
    out.push(last);
    return out;
}

/** 整段 bbox 是否与视口水平区间相交。 */
function isVisible(line: readonly MidiPitchPoint[], viewportWidthPx: number): boolean {
    let minX = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    for (const point of line) {
        if (point.x < minX) minX = point.x;
        if (point.x > maxX) maxX = point.x;
    }
    return maxX >= 0 && minX <= viewportWidthPx;
}
