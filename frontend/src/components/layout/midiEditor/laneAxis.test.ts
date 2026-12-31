/**
 * 值轴：**刻度线落在数据上、数字落在轴列里**。
 *
 * 这一组钉的是问题 2 的修法本身：
 * 1. 刻度线的 y 与柱子 / 参考线是**同一个** `midiLaneValueToY`（不是第二份算术）；
 * 2. 数字的位置被 `axisTickLabelAnchorBounds` 夹进轴列内部（两端不裁字）；
 * 3. 轴列太矮时宁可不画，也不画两个压在一起的字；
 * 4. 三档 / 两档的切换只看高度；
 * 5. 绘制顺序是**先线后字**（线是背景，字压在线上才读得出"这个数在哪"）。
 */
import { describe, expect, it } from "vitest";

import {
    AXIS_TICK_LABEL_FONT_SIZE_PX,
    axisTickLabelAnchorBounds,
} from "../pianoRoll/kernel/glyph/pianoRollGlyphs";
import {
    LANE_AXIS_LABEL_X_PX,
    LANE_AXIS_MIN_HEIGHT_PX,
    LANE_AXIS_THREE_VALUES_MIN_HEIGHT_PX,
    drawLaneAxis,
    laneAxisSurface,
} from "./laneAxis";
import { midiLaneReferenceValues, midiLaneValueToY } from "./midiLaneModel";
import { MIDI_LANE_HEADER_PX, MIDI_LANE_HEIGHT } from "../../../features/midiEditor/lanes";

const SOURCES = [
    { kind: "velocity" as const },
    { kind: "control_change" as const, controller: 11 },
    { kind: "pitch_bend" as const },
];

describe("laneAxisSurface", () => {
    it("刻度线的 y 与绘图区的参考线是**同一次**计算（三种源）", () => {
        for (const source of SOURCES) {
            const surface = laneAxisSurface({ heightPx: 96, source });
            expect(surface.labels.map((label) => label.value)).toEqual(
                midiLaneReferenceValues(source),
            );
            for (const label of surface.labels) {
                expect(label.yPx).toBeCloseTo(midiLaneValueToY(source, label.value, 96), 9);
            }
        }
    });

    it("数字的锚点被 axisTickLabelAnchorBounds 夹在轴列内部", () => {
        // 最矮的可读高度：两端的值（127 与 0）本身就在 y=6 与 y=h-6 之外。
        const heightPx = MIDI_LANE_HEIGHT.min - MIDI_LANE_HEADER_PX - 1;
        const bounds = axisTickLabelAnchorBounds(AXIS_TICK_LABEL_FONT_SIZE_PX, heightPx);
        for (const source of SOURCES) {
            for (const label of laneAxisSurface({ heightPx, source }).labels) {
                expect(label.labelYPx).toBeGreaterThanOrEqual(bounds.minY);
                expect(label.labelYPx).toBeLessThanOrEqual(bounds.maxY);
            }
        }
    });

    it("轴列比一个数字还矮 ⇒ 一个都不画", () => {
        expect(
            laneAxisSurface({ heightPx: LANE_AXIS_MIN_HEIGHT_PX - 1, source: SOURCES[0]! }).labels,
        ).toEqual([]);
    });

    it("够高 ⇒ 三档（127 / 64 / 0）；只够两端 ⇒ 两端两项", () => {
        expect(
            laneAxisSurface({ heightPx: LANE_AXIS_THREE_VALUES_MIN_HEIGHT_PX, source: SOURCES[0]! })
                .labels,
        ).toHaveLength(3);
        expect(
            laneAxisSurface({
                heightPx: LANE_AXIS_THREE_VALUES_MIN_HEIGHT_PX - 1,
                source: SOURCES[0]!,
            }).labels,
        ).toHaveLength(2);
    });

    it("最矮的行带仍画得出两端刻度（头部 + 上边线 + 轴列）", () => {
        /*
         * 这条把两个常量钉在一起：`MIDI_LANE_HEIGHT.min` 不是凭空定的，它是
         * "头部 18 + 上边线 1 + 轴列 25" 的和；轴列 25 ≥ `LANE_AXIS_MIN_HEIGHT_PX`。
         */
        const axisHeight = MIDI_LANE_HEIGHT.min - MIDI_LANE_HEADER_PX - 1;
        expect(axisHeight).toBeGreaterThanOrEqual(LANE_AXIS_MIN_HEIGHT_PX);
        expect(laneAxisSurface({ heightPx: axisHeight, source: SOURCES[0]! }).labels).toHaveLength(
            2,
        );
    });

    it("行高变化之后刻度跟着变（不是停在旧位置）", () => {
        const short = laneAxisSurface({ heightPx: 78, source: SOURCES[0]! });
        const tall = laneAxisSurface({ heightPx: 160, source: SOURCES[0]! });
        // 中间那一项随高度线性移动；两端被夹住。
        expect(tall.labels[1]!.yPx).toBeCloseTo(midiLaneValueToY(SOURCES[0]!, 64, 160), 9);
        expect(Math.abs(tall.labels[1]!.yPx - short.labels[1]!.yPx)).toBeGreaterThan(20);
    });
});

describe("drawLaneAxis", () => {
    it("先刻度线、后数字，且左对齐", () => {
        const calls: string[] = [];
        const texts: { text: string; x: number }[] = [];
        const textAlpha: number[] = [];
        let alpha = 1;
        const ctx = {
            get globalAlpha() {
                return alpha;
            },
            set globalAlpha(next: number) {
                alpha = next;
            },
            fillStyle: "",
            font: "",
            textAlign: "start",
            textBaseline: "alphabetic",
            save() {},
            restore() {
                alpha = 1;
            },
            fillRect() {
                calls.push("line");
            },
            fillText(text: string, x: number) {
                calls.push("text");
                texts.push({ text, x });
                textAlpha.push(alpha);
            },
        } as unknown as CanvasRenderingContext2D;

        const surface = laneAxisSurface({ heightPx: 96, source: SOURCES[0]! });
        drawLaneAxis(ctx, surface, {
            color: "#999",
            lineColor: "#333",
            fontFamily: "sans-serif",
            dpr: 1,
        });
        expect(calls.slice(0, surface.lines.length)).toEqual(surface.lines.map(() => "line"));
        expect(calls.slice(surface.lines.length)).toEqual(surface.labels.map(() => "text"));
        // 左对齐 + 固定的 x 内缩（与参数编辑器同一个数）。
        expect(texts.map((entry) => entry.x)).toEqual(
            surface.labels.map(() => LANE_AXIS_LABEL_X_PX),
        );
        expect(ctx.textAlign).toBe("left");
        expect(ctx.textBaseline).toBe("middle");
        expect(ctx.font).toBe(AXIS_TICK_LABEL_FONT_SIZE_PX + "px sans-serif");
        // 数字用 0.55 的透明度（刻度线不加）。
        expect(textAlpha).toEqual(surface.labels.map(() => 0.55));
    });

    it("轴列太矮 ⇒ 一个字都不画，但参考线仍然画（否则线在 x = 56 处凭空断开）", () => {
        const calls: string[] = [];
        const ctx = {
            save() {
                calls.push("save");
            },
            restore() {},
            fillRect() {
                calls.push("line");
            },
            fillText() {
                calls.push("text");
            },
        } as unknown as CanvasRenderingContext2D;
        const surface = laneAxisSurface({ heightPx: 1, source: SOURCES[0]! });
        drawLaneAxis(ctx, surface, {
            color: "#999",
            lineColor: "#333",
            fontFamily: "sans-serif",
            dpr: 1,
        });
        expect(surface.labels).toEqual([]);
        // 线恒为全部参考值：绘图区那三条线在轴列里各有一段落点。
        expect(surface.lines.map((line) => line.value)).toEqual(
            midiLaneReferenceValues(SOURCES[0]!),
        );
        expect(calls.filter((call) => call === "line")).toHaveLength(surface.lines.length);
        expect(calls).not.toContain("text");
    });
});
