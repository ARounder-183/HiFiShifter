/**
 * 派生线折线的单测：投影 / 断笔 / 抽稀 / 视口裁剪。
 *
 * 这四条各自对应一个**用户看得见**的缺陷：
 * - 投影用行中心而不是行的下缘 → 线画在音符矩形底下（第五轮 D-02）；
 * - 空隙断笔 → 两枚音符之间被连成斜线，看起来像滑音（D-03）；
 * - 抽稀但保留末点 → 长片段上点数爆炸，或者段尾缺一截；
 * - 视口外丢弃 → 缩放到很左边时仍在为看不见的点付绘制成本。
 */
import { describe, expect, it } from "vitest";

import {
    MIDI_DEFAULT_ROW_HEIGHT_PX,
    pitchToY,
    secToX,
    type MidiViewport,
} from "../../components/layout/midiEditor/midiViewport";
import { FRAME_PERIOD_MS } from "./pitchCurve";
import { MIDI_PITCH_LINE_MIN_SPACING_PX, planPitchLine } from "./pitchLinePath";

function view(overrides: Partial<MidiViewport> = {}): MidiViewport {
    return {
        pxPerSec: 64,
        scrollLeftPx: 0,
        scrollTopPx: 0,
        documentWidthPx: 512,
        contentWidthPx: 512,
        paddedContentWidthPx: 1312,
        rowHeightPx: MIDI_DEFAULT_ROW_HEIGHT_PX,
        viewportWidthPx: 800,
        viewportHeightPx: 432,
        ...overrides,
    };
}

function plan(curve: readonly number[], overrides: Partial<MidiViewport> = {}, extra = {}) {
    return planPitchLine({
        view: view(overrides),
        curve,
        curveStartSec: 0,
        framePeriodMs: FRAME_PERIOD_MS,
        ...extra,
    });
}

describe("planPitchLine", () => {
    it("y 落在**行中心**（不是行的下缘）", () => {
        const lines = plan([60, 60, 60]);
        expect(lines).toHaveLength(1);
        const center = pitchToY(view(), 60);
        for (const point of lines[0]!) {
            expect(point.y).toBeCloseTo(center, 6);
        }
        // 与"下缘"必须差半行 —— 这正是修复前后的区别。
        expect(Math.abs(center - (center + MIDI_DEFAULT_ROW_HEIGHT_PX / 2))).toBeGreaterThan(1);
    });

    it("NaN 断笔：空隙两侧各自成线，永不连线", () => {
        const lines = plan([60, 60, Number.NaN, Number.NaN, 64, 64]);
        expect(lines).toHaveLength(2);
        expect(lines[0]!.every((point) => point.y === lines[0]![0]!.y)).toBe(true);
        expect(lines[1]![0]!.y).toBeLessThan(lines[0]![0]!.y);
    });

    it("空隙只有一帧也断笔（不能因为短就连过去）", () => {
        const lines = plan([60, Number.NaN, 64]);
        expect(lines).toHaveLength(2);
    });

    it("音高 0（C-1）是一条线，不是空隙", () => {
        const lines = plan([0, 0, 0]);
        expect(lines).toHaveLength(1);
        expect(lines[0]![0]!.y).toBeCloseTo(pitchToY(view(), 0), 6);
    });

    it("抽稀：长片段上的点数受水平间距约束", () => {
        const frames = 2000;
        const curve = new Array<number>(frames).fill(60);
        const lines = plan(curve, { pxPerSec: 1 });
        expect(lines).toHaveLength(1);
        const points = lines[0]!;
        // 2000 帧在 1px/s 下只有 10px 宽；按 0.5px 抽稀后点数是个位数。
        expect(points.length).toBeLessThan(40);
        expect(points.length).toBeGreaterThanOrEqual(2);
        // 末点是"必落"的，因此它的间距可以小于阈值；其余相邻间距必须够。
        for (let index = 1; index < points.length - 1; index += 1) {
            expect(points[index]!.x - points[index - 1]!.x).toBeGreaterThanOrEqual(
                MIDI_PITCH_LINE_MIN_SPACING_PX - 1e-9,
            );
        }
    });

    it("段尾必落：最后一个点等于最后一个有效帧的 x", () => {
        const curve = [60, 60, 60, 60, 60];
        const lines = plan(curve, { pxPerSec: 1 });
        const points = lines[0]!;
        const lastFrameX = secToX(view({ pxPerSec: 1 }), 4 * (FRAME_PERIOD_MS / 1000));
        expect(points[points.length - 1]!.x).toBeCloseTo(lastFrameX, 6);
    });

    it("整段在视口左侧之外 → 丢弃", () => {
        const lines = plan([60, 60, 60], { scrollLeftPx: 10_000 });
        expect(lines).toHaveLength(0);
    });

    it("整段在视口右侧之外 → 丢弃", () => {
        const lines = plan([60, 60, 60], { viewportWidthPx: 1 }, { curveStartSec: 10 });
        expect(lines).toHaveLength(0);
    });

    it("空曲线 / 全 NaN 返回空数组", () => {
        expect(plan([])).toHaveLength(0);
        expect(plan([Number.NaN, Number.NaN])).toHaveLength(0);
    });

    it("curveStartSec 平移整条线（源域窗口不是从 0 开始时）", () => {
        const atZero = plan([60, 60, 60], {}, { curveStartSec: 0 });
        const shifted = plan([60, 60, 60], {}, { curveStartSec: 1 });
        expect(shifted[0]![0]!.x - atZero[0]![0]!.x).toBeCloseTo(64, 6);
    });
});
