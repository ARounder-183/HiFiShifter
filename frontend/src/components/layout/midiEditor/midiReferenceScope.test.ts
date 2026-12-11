/**
 * 音高参考横幅要的那几个数：**只算筛**，不算压平。
 *
 * 【为什么单独一个文件】这些数是"有几枚音符在喂这条规则"，而它是横幅、菜单勾选态
 * 与一次性读数三处共用的唯一判据。各算一遍就会出现"横幅说 12、读数说 15" ——
 * 两个数都没错，只是它们回答的问题被悄悄换了。
 */
import { describe, expect, it } from "vitest";

import type { MidiNote } from "../../../features/midiEditor/types";
import { DEFAULT_MIDI_PITCH_SOURCE } from "../../../features/midiEditor/pitchSource";
import { countParticipatingNotes, resolveMidiReferenceScope } from "./midiReferenceScope";

function note(overrides: Partial<MidiNote> = {}): MidiNote {
    return {
        startSec: 0,
        endSec: 1,
        note: 60,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
        ...overrides,
    };
}

describe("countParticipatingNotes", () => {
    it("全部通道 + 没有静音 ⇒ 每一枚都参与", () => {
        const notes = [note(), note({ note: 64 }), note({ note: 67 })];
        expect(countParticipatingNotes(DEFAULT_MIDI_PITCH_SOURCE, notes)).toBe(3);
    });

    it("静音的音符不参与（内核的派生跳过它们）", () => {
        const notes = [note(), note({ muted: true }), note({ muted: true })];
        expect(countParticipatingNotes(DEFAULT_MIDI_PITCH_SOURCE, notes)).toBe(1);
    });

    it("掩码之外的通道不参与", () => {
        // 只有通道 2 打开。
        const options = { ...DEFAULT_MIDI_PITCH_SOURCE, channels: 1 << 2 };
        const notes = [note({ channel: 0 }), note({ channel: 2 }), note({ channel: 2 })];
        expect(countParticipatingNotes(options, notes)).toBe(2);
    });

    it("空掩码 ⇒ 一枚都不参与（而不是退回全部）", () => {
        const options = { ...DEFAULT_MIDI_PITCH_SOURCE, channels: 0 };
        expect(countParticipatingNotes(options, [note(), note()])).toBe(0);
    });
});

describe("resolveMidiReferenceScope", () => {
    it("关闭态：enabled 为假，参与数仍然算出来（横幅只在开启时用，但判据不分叉）", () => {
        const scope = resolveMidiReferenceScope(null, [note(), note({ muted: true })], 0);
        expect(scope.enabled).toBe(false);
        expect(scope.total).toBe(2);
        expect(scope.participating).toBe(1);
        expect(scope.segments).toBe(0);
    });

    it("开启态：规则原样带出，段数来自快照（前端不自己压平）", () => {
        const scope = resolveMidiReferenceScope(
            { enabled: true, options: { channels: 1, flatten: "lowest", fill_gaps: true } },
            [note({ channel: 0 }), note({ channel: 1 })],
            4,
        );
        expect(scope.enabled).toBe(true);
        expect(scope.options.flatten).toBe("lowest");
        expect(scope.options.fillGaps).toBe(true);
        expect(scope.participating).toBe(1);
        expect(scope.segments).toBe(4);
        expect(scope.channels).toEqual([0]);
    });

    it("旧形状（布尔 true）按默认规则解释", () => {
        const scope = resolveMidiReferenceScope(true, [note()], 1);
        expect(scope.enabled).toBe(true);
        expect(scope.options).toEqual(DEFAULT_MIDI_PITCH_SOURCE);
    });
});
