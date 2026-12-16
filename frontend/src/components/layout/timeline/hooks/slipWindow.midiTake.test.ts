/**
 * Slip 的源窗口语义：**锚点**与「有没有内容」是两件事。
 *
 * 【要钉死什么】崩溃现场唯一稳定复现的状态破坏是：Slip 一次就把一条 115 秒
 * MIDI Take 的存储窗口塌成零宽（`src_start=99.211 src_end=99.211`）。零跨度是
 * 所有 Loop / 平铺数学的周期来源 —— 它归零，一条 115 秒的片段就会被放大
 * 23 042 倍。
 *
 * 根因是谓词用错了：上一轮用"有没有 `sourcePath`"当"是否派生终点"，于是纯 MIDI
 * Take 正放被归到**锚点**一侧，Slip 只做整体平移 —— 而它进来时的跨度可能已经
 * 是 0（lite 载荷可以不带 `sourceEndSec`），"保持跨度"于是保住了零宽。
 *
 * 正确的判据是**锚点语义**：`loopEnabled || reversed`。
 */
import { afterEach, describe, expect, it } from "vitest";

import { computeSlipWindow, readSlipClip, resetSlipWindowTelemetryForTests } from "./slipWindow";
import type { SessionState } from "../../../../features/session/sessionSlice";
import { resetEditTelemetryForTests } from "../../../../features/session/editTelemetry";

type Clip = SessionState["clips"][number];

function clip(overrides: Partial<Clip> = {}): Clip {
    return {
        id: "clip",
        trackId: "track",
        name: "clip",
        startSec: 0,
        lengthSec: 4,
        color: "blue",
        gain: 1,
        muted: false,
        sourceStartSec: 0,
        sourceEndSec: 4,
        playbackRate: 1,
        reversed: false,
        loopEnabled: false,
        channelMode: 0,
        snapOffsetSec: 0,
        fadeInSec: 0,
        fadeOutSec: 0,
        fadeInShape: 1,
        fadeOutShape: 1,
        fadeInDir: 0,
        fadeOutDir: 0,
        ...overrides,
    } as Clip;
}

const midiTake = {
    midiTakeNoteData: [{ startSec: 0, endSec: 1, note: 60, velocity: 100, channel: 0 }],
    midiTakeLengthSec: 4,
};

function label(material: string, start: number, end: number, shift: number): string {
    return material + " start=" + start + " end=" + end + " shift=" + shift;
}

afterEach(() => {
    resetSlipWindowTelemetryForTests();
    resetEditTelemetryForTests();
});

describe("readSlipClip · anchored", () => {
    it("纯 MIDI 片段正放：有内容，但**不**是锚点", () => {
        const view = readSlipClip(clip(midiTake));
        expect(view.isContentBearing).toBe(true);
        expect(view.anchored).toBe(false);
    });

    it("★ 有源媒体的片段正放：同样**不**是锚点（本轮的行为变更）", () => {
        /*
         * 上一轮的判据是 `!!clip.sourcePath`，所以这条用例断言 `true`。那是错的：
         * 非 Loop 正放的终点由"起点 + 长度 × 速率"派生，与素材是音频还是 MIDI
         * 无关。判据换成锚点语义之后，两者必须落在同一边。
         */
        const view = readSlipClip(clip({ sourcePath: "C:/a.wav", durationSec: 10 }));
        expect(view.isContentBearing).toBe(true);
        expect(view.anchored).toBe(false);
    });

    it("倒放 / Loop：是锚点（终点必须跟着平移）", () => {
        expect(readSlipClip(clip({ ...midiTake, reversed: true })).anchored).toBe(true);
        expect(readSlipClip(clip({ ...midiTake, loopEnabled: true })).anchored).toBe(true);
    });
});

describe("computeSlipWindow · 纯 MIDI", () => {
    it("★ 正放滑 1 s：终点 = 起点 + 长度 × 速率（不再被塌陷的存储值拖住）", () => {
        const target = clip({ ...midiTake, sourceStartSec: 2, sourceEndSec: 4 });
        const next = computeSlipWindow(target, 1)!;
        expect(next.sourceStartSec).toBeCloseTo(3, 9);
        expect(next.sourceEndSec).toBeCloseTo(7, 9);
        expect(next.sourceEndSec - next.sourceStartSec).toBeCloseTo(4, 9);
    });

    it("★ 存储窗口已经是零宽时，第一帧 Slip 就把它修回来", () => {
        // 这正是崩溃现场的形状：lite 载荷没带 sourceEndSec ⇒ 前端读到 0。
        const collapsed = clip({ ...midiTake, sourceStartSec: 0, sourceEndSec: 0 });
        const next = computeSlipWindow(collapsed, 99.211)!;
        expect(next.sourceStartSec).toBeCloseTo(99.211, 6);
        expect(next.sourceEndSec - next.sourceStartSec).toBeCloseTo(4, 6);
        expect(next.sourceEndSec).toBeGreaterThan(next.sourceStartSec);
    });

    it("倒放滑 1 s：两端同时反向平移（锚点语义需要）", () => {
        const target = clip({
            ...midiTake,
            reversed: true,
            sourceStartSec: 2,
            sourceEndSec: 6,
        });
        const next = computeSlipWindow(target, 1)!;
        expect(next.sourceStartSec).toBeCloseTo(1, 9);
        expect(next.sourceEndSec).toBeCloseTo(5, 9);
    });

    it("Loop：两端对内容时长取模环绕（与引擎同一套 floor_mod）", () => {
        const target = clip({
            ...midiTake,
            loopEnabled: true,
            sourceStartSec: 3,
            sourceEndSec: 4,
        });
        const next = computeSlipWindow(target, 2)!;
        // 4 s 周期：3 + 2 = 5 → 1；4 + 2 = 6 → 2。
        expect(next.sourceStartSec).toBeCloseTo(1, 9);
        expect(next.sourceEndSec).toBeCloseTo(2, 9);
    });
});

describe("computeSlipWindow · 媒体片段（回归）", () => {
    it("正放滑 1 s：终点 = 起点 + 长度 × 速率", () => {
        const target = clip({ sourcePath: "C:/a.wav", durationSec: 30, sourceStartSec: 2 });
        const next = computeSlipWindow(target, 1)!;
        expect(next.sourceStartSec).toBeCloseTo(3, 9);
        expect(next.sourceEndSec).toBeCloseTo(7, 9);
    });

    it("速率 2 时派生窗口按速率缩放", () => {
        const target = clip({
            sourcePath: "C:/a.wav",
            durationSec: 30,
            playbackRate: 2,
            sourceStartSec: 0,
        });
        const next = computeSlipWindow(target, 1)!;
        expect(next.sourceStartSec).toBeCloseTo(2, 9);
        expect(next.sourceEndSec).toBeCloseTo(2 + 4 * 2, 9);
    });

    it("空片段同样走派生窗口（长度仍然是事实）", () => {
        const target = clip({ sourceStartSec: 0, sourceEndSec: 1 });
        const next = computeSlipWindow(target, 1)!;
        expect(next.sourceStartSec).toBeCloseTo(1, 9);
        expect(next.sourceEndSec).toBeCloseTo(5, 9);
    });
});

describe("computeSlipWindow · 跨度不变量（G-03）", () => {
    const starts = [0, -12, 3.5, 1e5];
    const ends = [0, 4, -3, 1e5 + 4];
    const materials: Array<[string, Partial<Clip>]> = [
        ["纯 MIDI", midiTake],
        ["媒体", { sourcePath: "C:/a.wav", durationSec: 30 }],
    ];
    const directions: Array<[string, Partial<Clip>]> = [
        ["正放", { reversed: false, loopEnabled: false }],
        ["倒放", { reversed: true, loopEnabled: false }],
        ["Loop", { reversed: false, loopEnabled: true }],
    ];
    const shifts = [-1000, -3.25, -0.001, 0.001, 2.5, 1000];

    it("★ 正放：任何起点 / 终点 / 位移组合下跨度都 > 0", () => {
        for (const [materialName, material] of materials) {
            for (const start of starts) {
                for (const end of ends) {
                    for (const shift of shifts) {
                        const target = clip({
                            ...material,
                            sourceStartSec: start,
                            sourceEndSec: end,
                        });
                        const next = computeSlipWindow(target, shift);
                        const where = label(materialName, start, end, shift);
                        expect(next, where).not.toBeNull();
                        const span = next!.sourceEndSec - next!.sourceStartSec;
                        expect(Math.abs(span) > 1e-9, where + " span=" + span).toBe(true);
                    }
                }
            }
        }
    });

    it("★ 倒放 / Loop：跨度（绝对值）同样不会塌成 0", () => {
        for (const [, direction] of directions) {
            for (const start of starts) {
                for (const end of ends) {
                    for (const shift of shifts) {
                        const target = clip({
                            ...midiTake,
                            ...direction,
                            sourceStartSec: start,
                            sourceEndSec: end,
                        });
                        const next = computeSlipWindow(target, shift);
                        expect(next).not.toBeNull();
                        const span = Math.abs(next!.sourceEndSec - next!.sourceStartSec);
                        expect(span > 1e-9).toBe(true);
                    }
                }
            }
        }
    });

    it("非有限位移被拒绝（不写这一帧）", () => {
        expect(computeSlipWindow(clip(midiTake), Number.NaN)).toBeNull();
        expect(computeSlipWindow(clip(midiTake), Number.POSITIVE_INFINITY)).toBeNull();
    });

    it("极大的有限位移被夹住，结果仍然有限", () => {
        const next = computeSlipWindow(clip(midiTake), 1e12)!;
        expect(Number.isFinite(next.sourceStartSec)).toBe(true);
        expect(Number.isFinite(next.sourceEndSec)).toBe(true);
        expect(next.sourceStartSec).toBeCloseTo(1_000_000, 6);
    });
});
