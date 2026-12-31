/**
 * 「哪个 Take 是音高参考目标」的唯一解析器。
 *
 * 钉住：只认 active Take（active 是音频时绝不 fallback 到隐藏的 MIDI Take）；
 * enabled 只读 normalizePitchSourceState(...).enabled；旧扁平载荷才退回 Clip 投影；
 * 横幅「取自 X」读的是绑定 Take 的出处，而不是 Clip 的 active 扁平投影。
 */
import { describe, expect, it } from "vitest";

import type { ClipInfo, ClipTakeInfo } from "../session/sessionTypes";
import {
    resolveMidiClipPitchReferenceSourceName,
    resolveMidiClipPitchSourceTarget,
    resolveMidiClipSourcePath,
} from "./pitchSourceTarget";

function take(overrides: Partial<ClipTakeInfo> = {}): ClipTakeInfo {
    return {
        id: "take-1",
        name: "Take",
        gain: 1,
        sourceStartSec: 0,
        sourceEndSec: 1,
        playbackRate: 1,
        reversed: false,
        loopEnabled: false,
        channelMode: 0,
        ...overrides,
    };
}

function clip(overrides: Partial<ClipInfo> = {}): ClipInfo {
    return {
        id: "clip-1",
        trackId: "track-1",
        name: "Clip",
        startSec: 0,
        lengthSec: 1,
        color: "blue",
        gain: 1,
        muted: false,
        sourceStartSec: 0,
        sourceEndSec: 1,
        playbackRate: 1,
        reversed: false,
        channelMode: 0,
        loopEnabled: false,
        ...overrides,
    } as ClipInfo;
}

function midiTake(overrides: Partial<ClipTakeInfo> = {}): ClipTakeInfo {
    return take({
        id: "midi-1",
        name: "Vocal MIDI",
        midiContentKind: "midi_take",
        midiTakeNoteCount: 2,
        midiTakeLengthSec: 1,
        ...overrides,
    });
}

const OPTIONS = { channels: 1 << 2, flatten: "lowest" as const, fillGaps: true };

describe("resolveMidiClipPitchSourceTarget", () => {
    it("active 是 MIDI Take：takeId / enabled / options 都来自那一条", () => {
        const midi = midiTake({
            midiPitchSource: { enabled: true, options: OPTIONS },
        });
        const target = resolveMidiClipPitchSourceTarget(
            clip({ takes: [midi], activeTakeId: "midi-1" }),
        );
        expect(target).toEqual({
            takeId: "midi-1",
            enabled: true,
            options: OPTIONS,
            legacyOnly: false,
            takeName: "Vocal MIDI",
        });
    });

    it("enabled 只读 .enabled（对象存在 ≠ 已开启），关闭时 options 仍然在", () => {
        const midi = midiTake({ midiPitchSource: { enabled: false, options: OPTIONS } });
        const target = resolveMidiClipPitchSourceTarget(
            clip({ takes: [midi], activeTakeId: "midi-1" }),
        );
        expect(target?.enabled).toBe(false);
        expect(target?.options).toEqual(OPTIONS);
    });

    it("active 是音频时不 fallback 到隐藏的 MIDI Take", () => {
        const audio = take({ id: "audio-1", sourcePath: "C:/audio/a.wav" });
        const midi = midiTake({ midiPitchSource: { enabled: true, options: OPTIONS } });
        const target = resolveMidiClipPitchSourceTarget(
            clip({ takes: [audio, midi], activeTakeId: "audio-1" }),
        );
        expect(target).toBeNull();
    });

    it("多条 MIDI Take：只认 active 那一条，不是第一条", () => {
        const first = midiTake({ id: "m1", name: "One" });
        const second = midiTake({
            id: "m2",
            name: "Two",
            midiPitchSource: { enabled: true, options: OPTIONS },
        });
        const target = resolveMidiClipPitchSourceTarget(
            clip({ takes: [first, second], activeTakeId: "m2" }),
        );
        expect(target?.takeId).toBe("m2");
        expect(target?.enabled).toBe(true);
    });

    it("旧 pitch_reference 没有可写状态时 legacyOnly；有状态时走新开关", () => {
        const legacy = take({
            id: "legacy",
            midiContentKind: "pitch_reference",
        });
        const legacyTarget = resolveMidiClipPitchSourceTarget(
            clip({ takes: [legacy], activeTakeId: "legacy" }),
        );
        expect(legacyTarget?.legacyOnly).toBe(true);
        expect(legacyTarget?.enabled).toBe(false);

        const migrated = take({
            id: "legacy",
            midiContentKind: "pitch_reference",
            midiPitchSource: { enabled: true, options: OPTIONS },
        });
        const migratedTarget = resolveMidiClipPitchSourceTarget(
            clip({ takes: [migrated], activeTakeId: "legacy" }),
        );
        expect(migratedTarget?.legacyOnly).toBe(false);
        expect(migratedTarget?.enabled).toBe(true);
    });

    it("没有 takes 的旧扁平载荷：takeId=null，读 Clip 的 MIDI 投影", () => {
        const flat = clip({
            midiContentKind: "midi_take",
            midiTakeNoteCount: 2,
            midiPitchSource: { enabled: true, options: OPTIONS },
        });
        const target = resolveMidiClipPitchSourceTarget(flat);
        expect(target?.takeId).toBeNull();
        expect(target?.enabled).toBe(true);
        expect(target?.options).toEqual(OPTIONS);
        expect(resolveMidiClipPitchSourceTarget(clip())).toBeNull();
    });

    it("没有 takes 时旧 pitch_reference 也算 legacyOnly", () => {
        const flat = clip({ midiContentKind: "pitch_reference", midiNoteCount: 2 });
        expect(resolveMidiClipPitchSourceTarget(flat)?.legacyOnly).toBe(true);
    });
});

describe("resolveMidiClipSourcePath", () => {
    it("取 active Take 的 midiSourcePath（不是另一条）", () => {
        const first = midiTake({ id: "m1", midiSourcePath: "C:/midi/one.mid" });
        const second = midiTake({ id: "m2", midiSourcePath: "C:/midi/two.mid" });
        expect(
            resolveMidiClipSourcePath(clip({ takes: [first, second], activeTakeId: "m2" })),
        ).toBe("C:/midi/two.mid");
    });

    it("active 是音频时返回 null（隐藏 MIDI Take 的路径不能门控入口）", () => {
        const audio = take({ id: "a" });
        const midi = midiTake({ midiSourcePath: "C:/midi/one.mid" });
        expect(
            resolveMidiClipSourcePath(clip({ takes: [audio, midi], activeTakeId: "a" })),
        ).toBeNull();
    });

    it("旧扁平载荷退回 clip.midiSourcePath", () => {
        expect(resolveMidiClipSourcePath(clip({ midiSourcePath: "C:/midi/flat.mid" }))).toBe(
            "C:/midi/flat.mid",
        );
        expect(resolveMidiClipSourcePath(clip())).toBeNull();
    });
});

describe("resolveMidiClipPitchReferenceSourceName", () => {
    it("读绑定 Take 的出处，不读 active 的扁平投影", () => {
        const active = take({
            id: "a",
            midiPitchReference: { clipId: "x", takeId: null, sourceName: "Wrong" },
        });
        const bound = take({
            id: "b",
            midiPitchReference: { clipId: "x", takeId: null, sourceName: "Bass" },
        });
        const c = clip({ takes: [active, bound], activeTakeId: "a" });
        expect(resolveMidiClipPitchReferenceSourceName(c, "b")).toBe("Bass");
        expect(resolveMidiClipPitchReferenceSourceName(c, "a")).toBe("Wrong");
        expect(resolveMidiClipPitchReferenceSourceName(c, "missing")).toBeNull();
    });

    it("没有 takes 的旧扁平载荷才读 Clip 的出处", () => {
        const flat = clip({
            midiPitchReference: { clipId: "x", takeId: null, sourceName: "Bass" },
        });
        expect(resolveMidiClipPitchReferenceSourceName(flat, null)).toBe("Bass");
        expect(resolveMidiClipPitchReferenceSourceName(null, null)).toBeNull();
    });
});
