/**
 * 绑定 Take 的**唯一投影**（I401）。
 *
 * 这组用例钉的是"编辑器看到的是哪条 Take 的窗口"：
 * 绑定到一条 inactive MIDI Take 时，源窗口 / 速率 / 方向 / Loop / 内容长度
 * 必须全部来自那条 Take，而不是 Clip 的 active-take 扁平投影。
 */
import { describe, expect, it } from "vitest";

import {
    projectClipForTake,
    resolveMidiEditorTarget,
    resolveMidiTargetTake,
} from "./midiEditorTarget";
import type { ClipInfo, ClipTakeInfo } from "../../../features/session/sessionTypes";

function take(overrides: Partial<ClipTakeInfo> = {}): ClipTakeInfo {
    return {
        id: "take-1",
        name: "Take 1",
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

function clip(overrides: Partial<ClipInfo> = {}): ClipInfo {
    return {
        id: "clip-1",
        trackId: "track-1",
        name: "Clip",
        startSec: 8,
        lengthSec: 4,
        color: "blue",
        gain: 1,
        muted: false,
        sourceStartSec: 0,
        sourceEndSec: 4,
        playbackRate: 1,
        clipPlaybackRate: 1,
        reversed: false,
        channelMode: 0,
        loopEnabled: false,
        snapOffsetSec: 0,
        fadeInSec: 0,
        fadeOutSec: 0,
        ...overrides,
    } as ClipInfo;
}

const AUDIO_TAKE = take({ id: "audio", sourcePath: "/a.wav", sourceStartSec: 2, sourceEndSec: 6 });
const MIDI_TAKE = take({
    id: "midi",
    midiContentKind: "midi_take",
    midiTakeNoteCount: 1,
    midiTakeLengthSec: 1,
    sourceStartSec: 0.5,
    sourceEndSec: 1.5,
    playbackRate: 2,
    loopEnabled: true,
});

const MIXED = clip({
    activeTakeId: "audio",
    takes: [AUDIO_TAKE, MIDI_TAKE],
    // 扁平投影 = active（音频）take 的窗口。
    sourceStartSec: 2,
    sourceEndSec: 6,
    playbackRate: 1,
    loopEnabled: false,
    midiTakeLengthSec: undefined,
    midiContentKind: undefined,
});

describe("projectClipForTake", () => {
    it("速率是 Clip 倍率 × Take 倍率（与后端 apply_to_clip 同口径）", () => {
        const boundary = projectClipForTake(
            clip({ clipPlaybackRate: 2 }),
            take({ playbackRate: 1.5 }),
        );
        expect(boundary.playbackRate).toBeCloseTo(3, 9);
    });

    it("没有 Take 时退回 Clip 的扁平投影", () => {
        const boundary = projectClipForTake(clip({ playbackRate: 1.25 }), null);
        expect(boundary.playbackRate).toBeCloseTo(1.25, 9);
        expect(boundary.sourceStartSec).toBe(0);
    });

    it("容器事实（id / 轨 / 起点 / 长度）来自 Clip，不来自 Take", () => {
        const boundary = projectClipForTake(MIXED, MIDI_TAKE);
        expect(boundary.id).toBe("clip-1");
        expect(boundary.trackId).toBe("track-1");
        expect(boundary.startSec).toBe(8);
        expect(boundary.lengthSec).toBe(4);
    });

    it("inactive MIDI Take 的窗口 / 方向 / Loop / 内容长度全部来自它自己", () => {
        const boundary = projectClipForTake(MIXED, MIDI_TAKE);
        expect(boundary.sourceStartSec).toBeCloseTo(0.5, 9);
        expect(boundary.sourceEndSec).toBeCloseTo(1.5, 9);
        expect(boundary.playbackRate).toBeCloseTo(2, 9);
        expect(boundary.loopEnabled).toBe(true);
        expect(boundary.midiTakeLengthSec).toBe(1);
    });
});

describe("resolveMidiTargetTake", () => {
    it("绑定指向 MIDI Take：就是它", () => {
        expect(resolveMidiTargetTake(MIXED, "midi")?.id).toBe("midi");
    });

    it("空绑定 / 绑定指向音频：退回第一条 MIDI Take", () => {
        expect(resolveMidiTargetTake(MIXED, null)?.id).toBe("midi");
        expect(resolveMidiTargetTake(MIXED, "audio")?.id).toBe("midi");
    });

    it("纯音频 Clip：null", () => {
        const audioOnly = clip({ activeTakeId: "audio", takes: [AUDIO_TAKE] });
        expect(resolveMidiTargetTake(audioOnly, null)).toBeNull();
    });
});

describe("resolveMidiEditorTarget", () => {
    it("混合 Clip + 绑定 MIDI Take：目标就是那条 Take", () => {
        const target = resolveMidiEditorTarget({
            clip: MIXED,
            takeId: "midi",
            hostWritable: true,
        });
        expect(target).not.toBeNull();
        expect(target!.takeId).toBe("midi");
        expect(target!.contentKind).toBe("midi_take");
        expect(target!.role).toBe("midi_take");
        expect(target!.boundary.playbackRate).toBeCloseTo(2, 9);
        expect(target!.writable).toBe(true);
        expect(target!.readonlyReason).toBeNull();
    });

    it("纯音频 Clip：null（调用方据此进入草稿态）", () => {
        const audioOnly = clip({ activeTakeId: "audio", takes: [AUDIO_TAKE] });
        expect(
            resolveMidiEditorTarget({ clip: audioOnly, takeId: "audio", hostWritable: true }),
        ).toBeNull();
    });

    it("音高参考 Take 的 role 原样带出", () => {
        const pitch = take({ id: "pitch", midiContentKind: "pitch_reference" });
        const target = resolveMidiEditorTarget({
            clip: clip({ activeTakeId: "pitch", takes: [pitch] }),
            takeId: "pitch",
            hostWritable: true,
        });
        expect(target!.contentKind).toBe("pitch_reference");
        expect(target!.role).toBe("pitch_reference");
    });

    it("只读原因分得清「宿主不允许」与「非活动 Take」", () => {
        expect(
            resolveMidiEditorTarget({ clip: MIXED, takeId: "midi", hostWritable: false })!
                .readonlyReason,
        ).toBe("host");
        expect(
            resolveMidiEditorTarget({
                clip: MIXED,
                takeId: "midi",
                hostWritable: true,
                takeReadonly: true,
            })!.readonlyReason,
        ).toBe("inactive_take");
    });
});
