import { describe, expect, it } from "vitest";
import { createMidiLaneAxis } from "./midiLaneAxis";
import { midiLaneValueToY } from "./midiLaneModel";

describe("midiLaneAxis", () => {
    for (const height of [28, 32, 40, 56, 72, 96, 160, 320]) {
        it(`高度 ${height}：标签中心与画布参考线误差 <= 1px`, () => {
            const axis = createMidiLaneAxis(height);
            for (const source of [{ kind: "velocity" as const }, { kind: "pitch_bend" as const }]) {
                const labels = axis.labels(source, (value) => String(value));
                for (const label of labels) {
                    expect(
                        Math.abs(label.yPx - midiLaneValueToY(source, label.value, height)),
                    ).toBeLessThanOrEqual(1);
                }
            }
        });
    }

    it("32px 显示两端两项，40px 不重叠，28px 隐藏文字", () => {
        expect(createMidiLaneAxis(32).labels({ kind: "velocity" }, String)).toHaveLength(2);
        expect(createMidiLaneAxis(40).labels({ kind: "velocity" }, String)).toHaveLength(2);
        expect(createMidiLaneAxis(28).labels({ kind: "velocity" }, String)).toHaveLength(0);
    });

    it("96px 显示三项且不重叠", () => {
        const labels = createMidiLaneAxis(96).labels({ kind: "velocity" }, String);
        expect(labels).toHaveLength(3);
        for (let i = 1; i < labels.length; i += 1) {
            expect(labels[i]!.yPx - labels[i - 1]!.yPx).toBeGreaterThanOrEqual(12);
        }
    });

    it("yToValue 是 valueToY 的反函数", () => {
        const axis = createMidiLaneAxis(96);
        for (const value of [0, 32, 64, 127]) {
            const y = axis.valueToY({ kind: "velocity" }, value);
            expect(axis.yToValue({ kind: "velocity" }, y)).toBeCloseTo(value, 0);
        }
    });
});
