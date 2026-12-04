/**
 * Slip 的源窗口语义：**派生终点**与「有没有内容」是两件事。
 *
 * 【要钉死什么】纯 MIDI 片段正放时，窗口终点由消费方按 `起点 + 长度 × 速率`
 * 派生，存储的 `sourceEndSec` 只是**倒放 / Loop 的锚点**。旧实现把「有内容」
 * 当成「派生终点」，于是 Slip 顺手改写了锚点 —— 症状只在「滑完再改一个音符」
 * 时出现（后端 `set_midi_take` 会再补一次默认值），不崩、不报错。
 */
import { describe, expect, it } from "vitest";

import { computeSlipWindow, readSlipClip } from "./slipWindow";
import type { SessionState } from "../../../../features/session/sessionSlice";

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

describe("readSlipClip · derivesSourceEnd", () => {
    it("纯 MIDI 片段：有内容，但不派生终点", () => {
        const view = readSlipClip(
            clip({
                midiTakeNoteData: [{ startSec: 0, endSec: 1, note: 60, velocity: 100, channel: 0 }],
                midiTakeLengthSec: 4,
            }),
        );
        expect(view.isContentBearing).toBe(true);
        expect(view.derivesSourceEnd).toBe(false);
    });

    it("有源媒体的片段：派生终点", () => {
        const view = readSlipClip(clip({ sourcePath: "C:/a.wav", durationSec: 10 }));
        expect(view.isContentBearing).toBe(true);
        expect(view.derivesSourceEnd).toBe(true);
    });
});

describe("computeSlipWindow · 纯 MIDI", () => {
    it("★ 正放滑 1 s：窗口整体平移，**跨度保持不变**（不再被派生终点覆盖）", () => {
        const target = clip({
            midiTakeNoteData: [{ startSec: 0, endSec: 1, note: 60, velocity: 100, channel: 0 }],
            midiTakeLengthSec: 4,
            sourceStartSec: 2,
            sourceEndSec: 4,
        });
        const next = computeSlipWindow(target, 1)!;
        expect(next.sourceStartSec).toBeCloseTo(3, 9);
        /*
         * 【为什么终点也 +1，而不是「保持 4 不变」】Slip 的语义是**平移整个窗口**：
         * 跨度必须活下来。旧实现把它改写成 `起点 + 长度 × 速率`（= 7），跨度从 2
         * 变成 4 —— 用户之后把这条片段翻转成倒放，锚点就在 7 上，整段相位跳一次。
         * 判据因此是「跨度不变」，而不是「数值不变」。
         */
        expect(next.sourceEndSec).toBeCloseTo(5, 9);
        expect(next.sourceEndSec - next.sourceStartSec).toBeCloseTo(2, 9);
    });

    it("倒放滑 1 s：两端同时反向平移（锚点语义需要）", () => {
        const target = clip({
            midiTakeNoteData: [{ startSec: 0, endSec: 1, note: 60, velocity: 100, channel: 0 }],
            midiTakeLengthSec: 4,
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
            midiTakeNoteData: [{ startSec: 0, endSec: 1, note: 60, velocity: 100, channel: 0 }],
            midiTakeLengthSec: 4,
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

    it("空片段（无内容）只平移，不派生", () => {
        const target = clip({ sourceStartSec: 0, sourceEndSec: 1 });
        const next = computeSlipWindow(target, 1)!;
        expect(next.sourceStartSec).toBeCloseTo(1, 9);
        expect(next.sourceEndSec).toBeCloseTo(2, 9);
    });
});
