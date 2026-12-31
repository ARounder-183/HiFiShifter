/**
 * 派生行的语义单测（六种情形 + 参与状态 + 缓存）。
 *
 * 跨语言一致性由 `pitchRow.parity.test.ts` 与内核的 `mod parity` 钉住；这里钉的是
 * **规则本身**（为什么要这样取值），以及那些无法用夹具表达的性质（缓存命中、
 * 空掩码、参与状态的优先级）。
 */
import { describe, expect, it } from "vitest";

import { DEFAULT_MIDI_PITCH_SOURCE, type MidiPitchSourceOptions } from "./pitchSource";
import {
    bakePitchBends,
    derivePitchRow,
    EMPTY_PITCH_ROW,
    pitchSourceParticipation,
} from "./pitchRow";
import type { MidiExpressionEvent, MidiNote } from "./types";

function note(
    startSec: number,
    endSec: number,
    pitch: number,
    overrides: Partial<MidiNote> = {},
): MidiNote {
    return {
        startSec,
        endSec,
        note: pitch,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
        ...overrides,
    };
}

function options(overrides: Partial<MidiPitchSourceOptions> = {}): MidiPitchSourceOptions {
    return { ...DEFAULT_MIDI_PITCH_SOURCE, ...overrides };
}

describe("derivePitchRow", () => {
    it("静音的音符不参与派生（「仅以选中音符为来源」用静音表达）", () => {
        const row = derivePitchRow(
            { notes: [note(0, 1, 60), note(0, 1, 72, { muted: true })] },
            options(),
        );
        expect(row).toHaveLength(1);
        expect(row[0]!.note).toBe(60);
    });

    it("通道掩码之外的声音不参与派生", () => {
        const row = derivePitchRow(
            { notes: [note(0, 1, 60, { channel: 0 }), note(0, 1, 72, { channel: 3 })] },
            options({ channels: 1 << 3 }),
        );
        expect(row).toHaveLength(1);
        expect(row[0]!.channel).toBe(3);
    });

    it("同时发声时取最高音；相邻同音高的段合并", () => {
        const row = derivePitchRow(
            { notes: [note(0, 2, 60), note(0.5, 1.5, 67)] },
            options({ flatten: "highest" }),
        );
        expect(row.map((segment) => segment.note)).toEqual([60, 67, 60]);
    });

    it("空隙不产出段（不连线、不填隙）", () => {
        const row = derivePitchRow({ notes: [note(0, 1, 60), note(2, 3, 64)] }, options());
        expect(row).toHaveLength(2);
        expect(row[0]!.endSec).toBe(1);
        expect(row[1]!.startSec).toBe(2);
    });

    it("fill_gaps 不是派生行的属性（分工在曲线那一层）", () => {
        const notes = [note(0, 1, 60), note(2, 3, 64)];
        const off = derivePitchRow({ notes }, options({ fillGaps: false }));
        const on = derivePitchRow({ notes }, options({ fillGaps: true }));
        expect(on).toEqual(off);
    });

    it("空掩码与空内容同义（不是「覆盖成 0」）", () => {
        const row = derivePitchRow({ notes: [note(0, 1, 60)] }, options({ channels: 0 }));
        expect(row).toBe(EMPTY_PITCH_ROW);
    });

    it("音高 0（C-1）是一段真实音高，不是空行", () => {
        const row = derivePitchRow({ notes: [note(0, 1, 0)] }, options());
        expect(row).toHaveLength(1);
        expect(row[0]!.note).toBe(0);
    });

    it("同一份输入返回同一个引用（手势期间每帧调用，不能每帧新建数组）", () => {
        const notes = [note(0, 1, 60), note(1, 2, 64)];
        const first = derivePitchRow({ notes }, options());
        const second = derivePitchRow({ notes }, options());
        expect(second).toBe(first);
    });

    it("规则变了就重算（缓存键含掩码与压平方式）", () => {
        const notes = [note(0, 1, 60), note(0, 1, 72)];
        const highest = derivePitchRow({ notes }, options({ flatten: "highest" }));
        const lowest = derivePitchRow({ notes }, options({ flatten: "lowest" }));
        expect(highest[0]!.note).toBe(72);
        expect(lowest[0]!.note).toBe(60);
    });

    it("20000 枚音符压平不退化（扫描线，不是逐区间全扫）", () => {
        const notes: MidiNote[] = [];
        for (let index = 0; index < 20_000; index += 1) {
            const start = (index % 400) * 0.25 + (index % 7) * 0.001;
            notes.push(note(start, start + 0.3, 36 + (index % 60), { channel: index % 16 }));
        }
        const started = Date.now();
        const row = derivePitchRow({ notes }, options());
        const elapsed = Date.now() - started;
        expect(row.length).toBeGreaterThan(0);
        // 旧实现（逐区间全扫）在 20000 枚上要跑上亿次比较；2s 是"显然不是平方级"的门槛。
        expect(elapsed).toBeLessThan(2_000);
    });
});

describe("bakePitchBends", () => {
    it("没有弯音事件时原样返回（不克隆）", () => {
        const notes = [note(0, 1, 60)];
        const baked = bakePitchBends(
            notes,
            [],
            Array.from({ length: 16 }, () => 2),
        );
        expect(baked.notes).toBe(notes);
    });

    it("按弯音事件切分，音高 = 名义音高 + 弯音偏移", () => {
        const expression: MidiExpressionEvent[] = [
            { timeSec: 0.5, kind: { type: "pitch_bend", channel: 0, value: 4096 } },
        ];
        const baked = bakePitchBends(
            [note(0, 1, 60)],
            expression,
            Array.from({ length: 16 }, () => 2),
        );
        expect(baked.notes.map((entry) => entry.note)).toEqual([60, 61]);
    });

    it("起点之前的弯音事件决定第一段的音高", () => {
        const expression: MidiExpressionEvent[] = [
            { timeSec: 0.1, kind: { type: "pitch_bend", channel: 0, value: 8192 } },
        ];
        const baked = bakePitchBends(
            [note(0.5, 1, 60)],
            expression,
            Array.from({ length: 16 }, () => 2),
        );
        expect(baked.notes).toHaveLength(1);
        expect(baked.notes[0]!.note).toBe(62);
    });

    it("别的通道的弯音事件不影响本音符", () => {
        const expression: MidiExpressionEvent[] = [
            { timeSec: 0.5, kind: { type: "pitch_bend", channel: 1, value: 4096 } },
        ];
        const baked = bakePitchBends(
            [note(0, 1, 60, { channel: 0 })],
            expression,
            Array.from({ length: 16 }, () => 2),
        );
        expect(baked.notes).toHaveLength(1);
        expect(baked.notes[0]!.note).toBe(60);
    });

    it("弯音把音高推出 0..127 时被夹住", () => {
        const expression: MidiExpressionEvent[] = [
            { timeSec: 0.5, kind: { type: "pitch_bend", channel: 0, value: 8191 } },
        ];
        const baked = bakePitchBends(
            [note(0, 1, 127)],
            expression,
            Array.from({ length: 16 }, () => 2),
        );
        expect(baked.notes.every((entry) => entry.note <= 127)).toBe(true);
    });

    it("同一份输入返回同一个包装（缓存键含 expression 与 ranges）", () => {
        const notes = [note(0, 1, 60)];
        const expression: MidiExpressionEvent[] = [];
        const ranges = Array.from({ length: 16 }, () => 2);
        expect(bakePitchBends(notes, expression, ranges)).toBe(
            bakePitchBends(notes, expression, ranges),
        );
    });
});

describe("pitchSourceParticipation", () => {
    it("静音优先于通道掩码", () => {
        expect(
            pitchSourceParticipation({ muted: true, channel: 3 }, options({ channels: 1 << 0 })),
        ).toBe("muted");
    });

    it("通道不在掩码内 → channel", () => {
        expect(
            pitchSourceParticipation({ muted: false, channel: 3 }, options({ channels: 1 << 0 })),
        ).toBe("channel");
    });

    it("参与 → in", () => {
        expect(
            pitchSourceParticipation({ muted: false, channel: 0 }, options({ channels: 1 << 0 })),
        ).toBe("in");
    });

    it("越界通道按「开」处理（旧数据不得被吞掉）", () => {
        expect(
            pitchSourceParticipation({ muted: false, channel: 99 }, options({ channels: 0 })),
        ).toBe("in");
    });
});
