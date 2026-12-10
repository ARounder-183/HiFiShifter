/**
 * Take 内容种类：**唯一判据**（I400）。
 *
 * 这组用例钉的是"两个问题有两个名字"：
 *
 * | 问题 | 判据 |
 * |---|---|
 * | 这条 Clip 的**活跃投影**是什么 | `resolveClipContentKind` |
 * | 这条 Clip **里有没有** MIDI Take | `clipHasMidiTake` |
 * | 这**一条 Take** 是什么 | `resolveTakeContentKind` |
 *
 * 混合 Take 的 Clip（active 音频 + inactive MIDI）是这套判据存在的**唯一理由**：
 * 用扁平判据回答第二个问题，源菜单 / 双击 / 右键 / 编辑器会把整条 Clip 判成音频。
 */
import { describe, expect, it } from "vitest";

import { resolveClipContentKind } from "./clipContentKind";
import {
    clipHasMidiTake,
    isAudioTake,
    isMidiTake,
    listMidiTakes,
    resolveActiveMidiTake,
    resolveTakeContentKind,
    takeMidiNotes,
} from "./takeContentKind";
import type { ClipInfo, ClipTakeInfo } from "../features/session/sessionTypes";

function take(overrides: Partial<ClipTakeInfo> = {}): ClipTakeInfo {
    return {
        id: "take-1",
        name: "Take 1",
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
        ...overrides,
    } as ClipInfo;
}

const AUDIO_TAKE = take({ id: "audio", sourcePath: "/a.wav" });
const MIDI_TAKE = take({
    id: "midi",
    midiContentKind: "midi_take",
    midiTakeNoteCount: 1,
    midiTakeLengthSec: 1,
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

describe("resolveTakeContentKind", () => {
    it("显式角色优先于任何音符字段", () => {
        expect(resolveTakeContentKind(take({ midiContentKind: "midi_take" }))).toBe("midi_take");
        expect(resolveTakeContentKind(take({ midiContentKind: "pitch_reference" }))).toBe(
            "pitch_reference",
        );
    });

    it("没有角色时：MIDI Take 的计数 / 数组 / 内容长度都算 MIDI", () => {
        expect(resolveTakeContentKind(take({ midiTakeNoteCount: 0 }))).toBe("midi_take");
        expect(resolveTakeContentKind(take({ midiTakeNoteData: [{}] as never }))).toBe("midi_take");
        // 空 MIDI Take（还没画音符）仍然是 MIDI —— 否则会退化成一条"没有波形的音频"。
        expect(resolveTakeContentKind(take({ midiTakeLengthSec: 2 }))).toBe("midi_take");
    });

    it("旧镜像 midi_note_data 按历史语义是音高参考，不是 MIDI Take", () => {
        expect(resolveTakeContentKind(take({ midiNoteData: [{}, {}, {}] as never }))).toBe(
            "pitch_reference",
        );
    });

    it("什么都没有才是音频", () => {
        expect(resolveTakeContentKind(AUDIO_TAKE)).toBe("audio");
        expect(resolveTakeContentKind(null)).toBe("audio");
    });
});

describe("clipHasMidiTake —— 与扁平投影分开回答", () => {
    it("混合 Take（active 音频 + inactive MIDI）：扁平是 audio，Clip 有 MIDI", () => {
        const mixed = clip({
            activeTakeId: "audio",
            takes: [AUDIO_TAKE, MIDI_TAKE],
            // 扁平投影 = active take 的投影 = 音频。
            midiContentKind: undefined,
            midiTakeNoteCount: undefined,
            midiTakeNoteData: undefined,
        });
        expect(resolveClipContentKind(mixed)).toBe("audio");
        expect(clipHasMidiTake(mixed)).toBe(true);
    });

    it("纯音频：两条都回答 audio / false", () => {
        const audioOnly = clip({ activeTakeId: "audio", takes: [AUDIO_TAKE] });
        expect(resolveClipContentKind(audioOnly)).toBe("audio");
        expect(clipHasMidiTake(audioOnly)).toBe(false);
    });

    it("旧载荷没有 takes：退回扁平投影", () => {
        const legacy = clip({ midiContentKind: "midi_take", midiTakeNoteCount: 2 });
        expect(clipHasMidiTake(legacy)).toBe(true);
    });
});

describe("listMidiTakes / resolveActiveMidiTake", () => {
    it("只列 MIDI Take，保持 takes 顺序", () => {
        const mixed = clip({
            activeTakeId: "audio",
            takes: [AUDIO_TAKE, MIDI_TAKE, take({ id: "audio-2", sourcePath: "/b.wav" })],
        });
        expect(listMidiTakes(mixed).map((entry) => entry.id)).toEqual(["midi"]);
    });

    it("active 是音频时，活跃 MIDI Take 是第一条 MIDI Take", () => {
        const mixed = clip({ activeTakeId: "audio", takes: [AUDIO_TAKE, MIDI_TAKE] });
        expect(resolveActiveMidiTake(mixed)?.id).toBe("midi");
    });

    it("active 是 MIDI 时就是它", () => {
        const second = take({ id: "midi-2", midiContentKind: "midi_take" });
        const mixed = clip({ activeTakeId: "midi-2", takes: [MIDI_TAKE, second] });
        expect(resolveActiveMidiTake(mixed)?.id).toBe("midi-2");
    });
});

describe("takeMidiNotes", () => {
    it("MIDI Take 读 midiTakeNoteData，音高参考读 midiNoteData", () => {
        expect(takeMidiNotes(MIDI_TAKE)).toHaveLength(1);
        expect(takeMidiNotes(take({ midiNoteData: [{}, {}] as never }))).toHaveLength(2);
    });

    it("isAudioTake / isMidiTake 是同一个判据的两个方向", () => {
        expect(isAudioTake(AUDIO_TAKE)).toBe(true);
        expect(isMidiTake(AUDIO_TAKE)).toBe(false);
        expect(isAudioTake(MIDI_TAKE)).toBe(false);
        expect(isMidiTake(MIDI_TAKE)).toBe(true);
    });
});
