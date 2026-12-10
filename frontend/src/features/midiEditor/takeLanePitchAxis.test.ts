/**
 * 共享音高轴（I407）：一个 Clip 的所有 MIDI lane 用同一根尺子。
 */
import { describe, expect, it } from "vitest";

import { clearTakeLanePitchAxisCache, resolveTakeLanePitchAxis } from "./takeLanePitchAxis";
import type { ClipInfo, ClipTakeInfo } from "../session/sessionTypes";

function take(overrides: Partial<ClipTakeInfo> = {}): ClipTakeInfo {
    return {
        id: "take-1",
        name: "Take",
        gain: 1,
        sourceStartSec: 0,
        sourceEndSec: 4,
        playbackRate: 1,
        reversed: false,
        loopEnabled: false,
        channelMode: 0,
        ...overrides,
    };
}

function clip(takes: ClipTakeInfo[]): ClipInfo {
    return {
        id: "clip-1",
        trackId: "track",
        name: "Clip",
        startSec: 0,
        lengthSec: 4,
        color: "blue",
        gain: 1,
        muted: false,
        sourceStartSec: 0,
        sourceEndSec: 4,
        playbackRate: 1,
        reversed: false,
        channelMode: 0,
        loopEnabled: false,
        snapOffsetSec: 0,
        fadeInSec: 0,
        fadeOutSec: 0,
        takes,
    } as ClipInfo;
}

/** 归一化轴的音域（绝对轴不可能出现在这里：本函数只产出 normalized）。 */
function rangeOf(axis: ReturnType<typeof resolveTakeLanePitchAxis>): { min: number; max: number } {
    if (axis == null || axis.mode !== "normalized") throw new Error("expected a normalized axis");
    return axis.pitchRange;
}

const note = (pitch: number) => ({
    startSec: 0,
    endSec: 0.5,
    note: pitch,
    velocity: 100,
    channel: 0,
    muted: false,
    releaseVelocity: 0,
});

describe("resolveTakeLanePitchAxis", () => {
    it("取所有 MIDI Take 的并集（含上下各一格留白）", () => {
        clearTakeLanePitchAxisCache();
        const axis = resolveTakeLanePitchAxis({
            clip: clip([
                take({ id: "a", midiContentKind: "midi_take", midiTakeNoteData: [note(60)] }),
                take({
                    id: "b",
                    midiContentKind: "midi_take",
                    midiTakeNoteData: [note(72)],
                }),
            ]),
        });
        expect(axis).not.toBeNull();
        expect(rangeOf(axis)).toEqual({ min: 59, max: 73 });
    });

    it("跨度不足 12 个半音时按最小跨度撑开", () => {
        clearTakeLanePitchAxisCache();
        const axis = resolveTakeLanePitchAxis({
            clip: clip([
                take({ id: "a", midiContentKind: "midi_take", midiTakeNoteData: [note(60)] }),
            ]),
        });
        const range = rangeOf(axis);
        expect(range.max - range.min).toBeGreaterThanOrEqual(12);
    });

    it("音频 Take 不参与音域", () => {
        clearTakeLanePitchAxisCache();
        const takes = [
            take({ id: "audio", sourcePath: "/a.wav" }),
            take({ id: "m", midiContentKind: "midi_take", midiTakeNoteData: [note(60)] }),
        ];
        const axis = resolveTakeLanePitchAxis({ clip: clip(takes) });
        expect(rangeOf(axis)).toEqual({ min: 54, max: 66 });
    });

    it("没有 MIDI 音符：null（调用方回退到该 Take 自己的音域）", () => {
        clearTakeLanePitchAxisCache();
        const takes = [take({ id: "audio", sourcePath: "/a.wav" })];
        expect(resolveTakeLanePitchAxis({ clip: clip(takes) })).toBeNull();
    });

    it("同 id 同内容代次命中缓存（每帧不重算）", () => {
        clearTakeLanePitchAxisCache();
        const takes = [
            take({ id: "m", midiContentKind: "midi_take", midiTakeNoteData: [note(60)] }),
        ];
        const first = resolveTakeLanePitchAxis({ clip: clip(takes) });
        const second = resolveTakeLanePitchAxis({ clip: clip(takes) });
        expect(second).toBe(first);
    });

    it("内容代次变了就重算（哈希 / 音符数进键）", () => {
        clearTakeLanePitchAxisCache();
        const before = [
            take({
                id: "m",
                midiContentKind: "midi_take",
                midiTakeContentHash: "h1",
                midiTakeNoteData: [note(60)],
            }),
        ];
        const first = resolveTakeLanePitchAxis({ clip: clip(before) });
        const after = [
            take({
                id: "m",
                midiContentKind: "midi_take",
                midiTakeContentHash: "h2",
                midiTakeNoteData: [note(40), note(90)],
            }),
        ];
        const second = resolveTakeLanePitchAxis({ clip: clip(after) });
        expect(second).not.toBe(first);
        expect(rangeOf(second)).toEqual({ min: 39, max: 91 });
    });
});
