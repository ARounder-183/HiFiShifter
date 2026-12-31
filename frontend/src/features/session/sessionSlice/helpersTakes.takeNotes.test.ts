/**
 * Take 级音符缓存（I402）。
 *
 * lite 载荷会剥掉 `midi_take_note_data`，只留 count 与 hash。旧实现每次快照都
 * 重新 `map` 一遍：载荷没有数组就是 undefined —— 任何一次轮询之后，**非活跃**
 * MIDI Take 的 lane 预览会整段消失。
 *
 * 这组用例钉三件事：
 * 1. 同 hash + 同长度 ⇒ 复用**同一个数组引用**（几何缓存才命中）；
 * 2. hash 变了 ⇒ 不借旧内容（宁可空一帧，也不画上一版）；
 * 3. 旧载荷 fallback 合成的那条 Take 也带 MIDI 身份。
 */
import { describe, expect, it } from "vitest";

import type { TimelineClip, TimelineClipTake } from "../../../types/api";
import type { ClipInfo } from "../sessionTypes";
import { parseClipTakes } from "./helpersTakes";

const wireNote = (note = 60) => ({
    start_sec: 0,
    end_sec: 0.5,
    note,
    velocity: 100,
});

const wireTake = (overrides: Partial<TimelineClipTake> = {}): TimelineClipTake => ({
    id: "take-a",
    name: "Take A",
    gain: 1,
    source_start_sec: 0,
    source_end_sec: 1,
    playback_rate: 1,
    reversed: false,
    loop_enabled: false,
    midi_content_kind: "midi_take",
    midi_take_note_count: 1,
    midi_take_length_sec: 1,
    midi_take_content_hash: "hash-1",
    midi_take_note_data: [wireNote()],
    ...overrides,
});

const wireClip = (takes: TimelineClipTake[]): TimelineClip => ({
    id: "clip-a",
    track_id: "root",
    name: "Clip",
    start_sec: 0,
    length_sec: 2,
    color: "blue",
    takes,
    active_take_id: takes[0]?.id,
});

const FLAT = {
    id: "clip-a",
    trackId: "root",
    name: "Clip",
    startSec: 0,
    lengthSec: 2,
    color: "blue",
    gain: 1,
    muted: false,
    sourceStartSec: 0,
    sourceEndSec: 1,
    playbackRate: 1,
    reversed: false,
    channelMode: 0,
    loopEnabled: false,
} as ClipInfo;

describe("parseClipTakes —— Take 级音符缓存", () => {
    it("同一份内容：复用上一份数组（引用相同）", () => {
        const first = parseClipTakes(wireClip([wireTake()]), FLAT);
        const second = parseClipTakes(wireClip([wireTake()]), FLAT, {
            ...FLAT,
            takes: first,
        });
        expect(second[0]!.midiTakeNoteData).toBe(first[0]!.midiTakeNoteData);
    });

    it("lite 载荷（没有数组、hash 没变）：仍然复用，不整段消失", () => {
        const first = parseClipTakes(wireClip([wireTake()]), FLAT);
        const lite = wireTake({ midi_take_note_data: undefined });
        const second = parseClipTakes(wireClip([lite]), FLAT, { ...FLAT, takes: first });
        expect(second[0]!.midiTakeNoteData).toBe(first[0]!.midiTakeNoteData);
    });

    it("hash 变了且没有新数组：不借旧内容", () => {
        const first = parseClipTakes(wireClip([wireTake()]), FLAT);
        const changed = wireTake({
            midi_take_note_data: undefined,
            midi_take_content_hash: "hash-2",
        });
        const second = parseClipTakes(wireClip([changed]), FLAT, { ...FLAT, takes: first });
        expect(second[0]!.midiTakeNoteData).toBeUndefined();
    });

    it("多 Take 各按自己的 hash 复用（混合 Clip 的非活跃 MIDI Take 也能活下来）", () => {
        const takes = [
            wireTake({ id: "audio", midi_content_kind: undefined, midi_take_note_data: undefined }),
            wireTake({ id: "midi-a" }),
            wireTake({ id: "midi-b", midi_take_content_hash: "hash-b" }),
        ];
        const first = parseClipTakes(wireClip(takes), FLAT);
        const liteTakes = takes.map((entry) => ({ ...entry, midi_take_note_data: undefined }));
        const second = parseClipTakes(wireClip(liteTakes), FLAT, { ...FLAT, takes: first });
        expect(second[1]!.midiTakeNoteData).toBe(first[1]!.midiTakeNoteData);
        expect(second[2]!.midiTakeNoteData).toBe(first[2]!.midiTakeNoteData);
    });
});

describe("parseClipTakes —— 旧载荷 fallback", () => {
    it("合成的那条 Take 也带 MIDI 身份 / 内容长度 / 哈希", () => {
        const clip = {
            id: "clip-a",
            track_id: "root",
            name: "Clip",
            start_sec: 0,
            length_sec: 2,
            color: "blue",
            takes: [],
        } as unknown as TimelineClip;
        const parsed = parseClipTakes(clip, {
            ...FLAT,
            midiContentKind: "midi_take",
            midiTakeNoteCount: 1,
            midiTakeLengthSec: 1,
            midiTakeContentHash: "hash-1",
            midiTakeNoteData: [
                {
                    startSec: 0,
                    endSec: 0.5,
                    note: 60,
                    velocity: 100,
                    channel: 0,
                    muted: false,
                    releaseVelocity: 0,
                },
            ],
        });
        expect(parsed).toHaveLength(1);
        expect(parsed[0]!.midiContentKind).toBe("midi_take");
        expect(parsed[0]!.midiTakeLengthSec).toBe(1);
        expect(parsed[0]!.midiTakeContentHash).toBe("hash-1");
        expect(parsed[0]!.midiTakeNoteData).toHaveLength(1);
    });
});
