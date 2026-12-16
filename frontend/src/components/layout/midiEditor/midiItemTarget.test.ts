/**
 * Take 目标的**唯一真值**（不变量 I14）。
 *
 * 这组用例钉的是"编辑器作用于哪条 take"，不是"片段边界画在哪"：MIDI 编辑器
 * 不承载片段长度，长度只属于时间轴。
 */
import { describe, expect, it } from "vitest";

import { MIDI_ITEM_LENGTH } from "../../../features/midiEditor/settings";
import {
    MIDI_DRAFT_ITEM_BARS,
    midiBarSec,
    midiDraftLengthSec,
    resolveMidiTakeTarget,
} from "./midiItemTarget";

const CLIP = { id: "clip-1", trackId: "track-1", startSec: 12, lengthSec: 8 };

function resolve(overrides: Partial<Parameters<typeof resolveMidiTakeTarget>[0]> = {}) {
    return resolveMidiTakeTarget({
        boundary: CLIP,
        takeId: "take-1",
        role: "midi_take",
        takeReadonly: false,
        hostWritable: true,
        fallbackTrackId: "track-2",
        draftLengthSec: 8,
        draftStartSec: 0,
        ...overrides,
    });
}

describe("resolveMidiTakeTarget —— 四种绑定状态", () => {
    it("有 MIDI 片段：目标是 take，窗口只用于光标换算", () => {
        const target = resolve();
        expect(target.kind).toBe("take");
        if (target.kind !== "take") throw new Error("unreachable");
        expect(target.clipId).toBe("clip-1");
        expect(target.takeId).toBe("take-1");
        expect(target.trackId).toBe("track-1");
        expect(target.startSec).toBe(12);
        expect(target.consumption.projectLengthSec).toBe(8);
        expect(target.role).toBe("midi_take");
        expect(target.writable).toBe(true);
        expect("lengthSec" in target).toBe(false);
        expect("projectLengthSec" in target).toBe(false);
    });

    it("take 的 role 原样带出（音高参考块也要能编辑）", () => {
        const target = resolve({ role: "pitch_reference" });
        if (target.kind !== "take") throw new Error("unreachable");
        expect(target.role).toBe("pitch_reference");
    });

    it("有音频片段（没有 MIDI 目标）：草稿落在调用方给的轨道上", () => {
        const target = resolve({ boundary: null });
        expect(target.kind).toBe("draft");
        if (target.kind !== "draft") throw new Error("unreachable");
        // 模型层按「绑定片段所在轨 → 选中轨 → 第一轨」算好这个值再传进来。
        expect(target.trackId).toBe("track-2");
        expect(target.consumption.projectLengthSec).toBe(8);
        expect(target.role).toBe("midi_take");
    });

    it("无绑定：草稿落在 fallback 轨道上", () => {
        const target = resolve({ boundary: null });
        expect(target.kind).toBe("draft");
        if (target.kind !== "draft") throw new Error("unreachable");
        expect(target.trackId).toBe("track-2");
        expect(target.writable).toBe(true);
    });

    it("非活动 take：可读不可写，但仍然是一个 take 目标", () => {
        const target = resolve({ takeReadonly: true });
        expect(target.kind).toBe("take");
        if (target.kind !== "take") throw new Error("unreachable");
        expect(target.writable).toBe(false);
    });

    it("宿主不可写：草稿也不可写（不能假装能建片段）", () => {
        const target = resolve({ boundary: null, hostWritable: false });
        expect(target.writable).toBe(false);
    });
});

describe("clip 长度的非法值", () => {
    it("走 `clampMidiItemLength` 的同一条夹取（窗口需要真实长度）", () => {
        const target = resolve({ boundary: { ...CLIP, lengthSec: Number.NaN } });
        if (target.kind !== "take") throw new Error("unreachable");
        expect(target.consumption.projectLengthSec).toBe(MIDI_ITEM_LENGTH.min);
    });
});

describe("草稿片段的默认长度", () => {
    it("是 4 小节，不是 4 秒（同一个数在 60/180 BPM 下是两种东西）", () => {
        expect(MIDI_DRAFT_ITEM_BARS).toBe(4);
        expect(midiBarSec(120, 4)).toBeCloseTo(2, 9);
        expect(midiDraftLengthSec(midiBarSec(120, 4))).toBe(8);
        expect(midiDraftLengthSec(midiBarSec(60, 4))).toBe(16);
        expect(midiDraftLengthSec(midiBarSec(120, 3))).toBe(6);
    });

    it("非法 BPM / 拍号退回 120 BPM 的 4/4", () => {
        expect(midiBarSec(Number.NaN, Number.NaN)).toBeCloseTo(2, 9);
        expect(midiBarSec(0, 0)).toBeCloseTo(2, 9);
    });
});
