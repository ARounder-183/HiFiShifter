// @vitest-environment node
/**
 * 音高参考提取的**纯计划层**（I17）。
 *
 * 这些用例钉的是"用户到底要什么"：几个输出组、每组哪些通道、名字、会不会删源。
 * 建轨道 / 建片段在后端，本层不重复实现。
 */
import { describe, expect, it } from "vitest";

import type { MidiNote } from "./types";
import {
    allowedFlattenModes,
    channelsOfSelection,
    defaultExtractDraft,
    normalizeExtractDraft,
    planExtract,
    toExtractRequest,
    type MidiExtractContext,
} from "./pitchReferenceExtract";

function note(startSec: number, channel: number, pitch = 60): MidiNote {
    return {
        startSec,
        endSec: startSec + 0.5,
        note: pitch,
        velocity: 100,
        channel,
        muted: false,
        releaseVelocity: 0,
    };
}

/** 三通道夹具：通道 0 两枚、通道 2 两枚、通道 9 一枚。 */
const NOTES: MidiNote[] = [
    note(0, 0, 40),
    note(0.5, 0, 43),
    note(1, 2, 45),
    note(1.5, 2, 48),
    note(2, 9, 36),
];

function ctx(overrides: Partial<MidiExtractContext> = {}): MidiExtractContext {
    return {
        notes: NOTES,
        indices: [0, 1],
        sourceName: "Bass",
        canRemoveFromSource: true,
        ...overrides,
    };
}

describe("channelsOfSelection", () => {
    it("去重并升序", () => {
        expect(channelsOfSelection(NOTES, [3, 1, 2, 0])).toEqual([0, 2]);
    });

    it("越界下标被忽略", () => {
        expect(channelsOfSelection(NOTES, [0, 99])).toEqual([0]);
    });
});

describe("defaultExtractDraft", () => {
    it("选区只有一个通道时默认按通道压平", () => {
        const draft = defaultExtractDraft(ctx(), "selection");
        expect(draft.channels).toEqual([0]);
        expect(draft.flatten).toEqual({ channel: 0 });
        expect(draft.target).toBe("newTrackBelow");
        expect(draft.removeFromSource).toBe(false);
    });

    it("多通道选区默认 Highest", () => {
        const draft = defaultExtractDraft(ctx({ indices: [0, 2] }), "selection");
        expect(draft.channels).toEqual([0, 2]);
        expect(draft.flatten).toBe("highest");
    });

    it("按通道作用域默认每通道一条", () => {
        const draft = defaultExtractDraft(ctx({ indices: [0, 2, 4] }), "channels");
        expect(draft.perChannel).toBe(true);
        expect(draft.channels).toEqual([0, 2, 9]);
    });
});

describe("allowedFlattenModes", () => {
    it("按通道且每通道一条时没有可选空间", () => {
        const draft = defaultExtractDraft(ctx(), "channels");
        expect(allowedFlattenModes(draft, ctx())).toEqual([]);
    });

    it("单通道选区允许 Channel(n)", () => {
        const draft = defaultExtractDraft(ctx(), "selection");
        expect(allowedFlattenModes(draft, ctx())).toEqual(["highest", "lowest", { channel: 0 }]);
    });

    it("多通道选区只有 Highest / Lowest", () => {
        const draft = defaultExtractDraft(ctx({ indices: [0, 2] }), "selection");
        expect(allowedFlattenModes(draft, ctx({ indices: [0, 2] }))).toEqual(["highest", "lowest"]);
    });
});

describe("normalizeExtractDraft", () => {
    it("切到多通道后，Channel(n) 被收敛成 Highest", () => {
        const draft = defaultExtractDraft(ctx(), "selection");
        const next = normalizeExtractDraft(
            { ...draft, scope: "channels", perChannel: false },
            ctx({
                indices: [0, 2],
            }),
        );
        expect(next.flatten).toBe("highest");
    });

    it("源不可写时移动模式被关掉", () => {
        const draft = { ...defaultExtractDraft(ctx(), "selection"), removeFromSource: true };
        expect(
            normalizeExtractDraft(draft, ctx({ canRemoveFromSource: false })).removeFromSource,
        ).toBe(false);
    });
});

describe("planExtract", () => {
    it("选区：一条片段、一条新轨", () => {
        const draft = defaultExtractDraft(ctx(), "selection");
        expect(planExtract(draft, ctx())).toEqual({
            clips: 1,
            tracks: 1,
            notes: 2,
            error: null,
        });
    });

    it("同轨时不计新轨", () => {
        const draft = { ...defaultExtractDraft(ctx(), "selection"), target: "sameTrack" as const };
        expect(planExtract(draft, ctx()).tracks).toBe(0);
    });

    it("按通道：只数有音符的通道", () => {
        const draft = normalizeExtractDraft(
            { ...defaultExtractDraft(ctx(), "channels"), channels: [0, 2, 7] },
            ctx(),
        );
        expect(planExtract(draft, ctx())).toEqual({
            clips: 2,
            tracks: 2,
            notes: 4,
            error: null,
        });
    });

    it("合并模式：一条片段、全部选中通道的音符", () => {
        const draft = normalizeExtractDraft(
            { ...defaultExtractDraft(ctx(), "channels"), perChannel: false, channels: [0, 2] },
            ctx(),
        );
        expect(planExtract(draft, ctx())).toEqual({
            clips: 1,
            tracks: 1,
            notes: 4,
            error: null,
        });
    });

    it("空选区报 midi_extract_empty", () => {
        const draft = defaultExtractDraft(ctx({ indices: [] }), "selection");
        expect(planExtract(draft, ctx({ indices: [] })).error).toBe("midi_extract_empty");
    });

    it("越界下标报 midi_extract_invalid_index", () => {
        const draft = defaultExtractDraft(ctx({ indices: [99] }), "selection");
        expect(planExtract(draft, ctx({ indices: [99] })).error).toBe("midi_extract_invalid_index");
    });
});

describe("toExtractRequest", () => {
    const args = { clipId: "clip-1", takeId: "take-1", contentHash: "abc", ctx: ctx() };

    it("选区：名字默认是模板", () => {
        const request = toExtractRequest(defaultExtractDraft(ctx(), "selection"), args);
        expect(request.name).toBe("Bass · Pitch Ref");
        expect(request.scope).toEqual({ kind: "selection", indices: [0, 1] });
        expect(request.target).toBe("new_track_below");
        expect(request.options.fill_gaps).toBe(false);
        expect(request.expectedContentHash).toBe("abc");
    });

    it("按通道：传 base，后端拼 CH n", () => {
        const draft = defaultExtractDraft(ctx(), "channels");
        const request = toExtractRequest(draft, args);
        expect(request.name).toBe("Bass");
        expect(request.perChannel).toBe(true);
        expect(request.scope).toEqual({ kind: "channels", channels: [0] });
    });

    it("用户名字优先", () => {
        const draft = { ...defaultExtractDraft(ctx(), "selection"), name: " Lead " };
        expect(toExtractRequest(draft, args).name).toBe("Lead");
    });

    it("源不可写时请求里的移动模式恒为 false", () => {
        const draft = { ...defaultExtractDraft(ctx(), "selection"), removeFromSource: true };
        const request = toExtractRequest(draft, {
            ...args,
            ctx: ctx({ canRemoveFromSource: false }),
        });
        expect(request.removeFromSource).toBe(false);
    });
});
