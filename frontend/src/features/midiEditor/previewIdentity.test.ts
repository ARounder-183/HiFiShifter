/**
 * 片段身份判据的单测：四种身份与判据顺序。
 *
 * 最重要的两条：
 * 1. **来源优先于内容种类** —— 一条当来源的片段画派生线，不画音符块；
 * 2. 旧布尔载荷（`true` / `false`）仍能归一化，旧工程不丢参考线。
 */
import { describe, expect, it } from "vitest";

import { resolveMidiPreviewIdentity } from "./previewIdentity";
import { DEFAULT_MIDI_PITCH_SOURCE } from "./pitchSource";

describe("resolveMidiPreviewIdentity", () => {
    it("没有 MIDI 字段 ⇒ audio", () => {
        expect(resolveMidiPreviewIdentity(null).kind).toBe("audio");
        expect(resolveMidiPreviewIdentity({}).kind).toBe("audio");
        expect(resolveMidiPreviewIdentity({ midiContentKind: null }).kind).toBe("audio");
    });

    it("MIDI take ⇒ midiNotes（带音符数）", () => {
        const identity = resolveMidiPreviewIdentity({
            midiContentKind: "midi_take",
            midiTakeNoteCount: 42,
        });
        expect(identity).toEqual({ kind: "midiNotes", noteCount: 42 });
    });

    it("旧 pitch_reference 内容种类 ⇒ midiPitchReference", () => {
        expect(
            resolveMidiPreviewIdentity({ midiContentKind: "pitch_reference", midiNoteCount: 3 })
                .kind,
        ).toBe("midiPitchReference");
    });

    it("来源优先于内容种类（Q3 的核心答案）", () => {
        const identity = resolveMidiPreviewIdentity({
            midiContentKind: "midi_take",
            midiTakeNoteCount: 5000,
            midiPitchSource: {
                enabled: true,
                options: { channels: 1 << 3, flatten: "lowest", fill_gaps: true },
            },
        });
        expect(identity).toEqual({
            kind: "midiPitchSource",
            options: { channels: 1 << 3, flatten: "lowest", fillGaps: true },
            noteCount: 5000,
        });
    });

    it("旧布尔 true ⇒ 来源（规则取默认）", () => {
        const identity = resolveMidiPreviewIdentity({
            midiContentKind: "midi_take",
            midiPitchSource: true,
        });
        expect(identity).toEqual({
            kind: "midiPitchSource",
            options: DEFAULT_MIDI_PITCH_SOURCE,
            noteCount: 0,
        });
    });

    it("旧布尔 false ⇒ 不是来源（退回内容种类）", () => {
        expect(
            resolveMidiPreviewIdentity({
                midiContentKind: "midi_take",
                midiTakeNoteCount: 7,
                midiPitchSource: false,
            }),
        ).toEqual({ kind: "midiNotes", noteCount: 7 });
    });

    it("缺内容种类但有 take 音符数 ⇒ midiNotes（旧载荷兜底）", () => {
        expect(resolveMidiPreviewIdentity({ midiTakeNoteCount: 2 })).toEqual({
            kind: "midiNotes",
            noteCount: 2,
        });
    });

    it("只有旧镜像音符数 ⇒ midiPitchReference（历史语义）", () => {
        expect(resolveMidiPreviewIdentity({ midiNoteCount: 5 }).kind).toBe("midiPitchReference");
    });
});
