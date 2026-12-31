/**
 * 派生行的**跨语言一致性**：TS 显示实现 vs 内核音频实现。
 *
 * # 为什么需要它
 *
 * "一条当音高来源的 MIDI take 在某一秒响什么音高"有两个实现（见
 * `pitchRow.ts` 的模块注释）：内核 `flatten_with` 决定**音频**，本模块决定
 * **画面**。两份实现的理由成立（手势期间不可能等 IPC），但两份**行为**不成立。
 *
 * 夹具是两边唯一的共同事实：`frontend/tests/fixtures/pitch-row/*.json`。
 * Rust 侧由 `hifishifter-kernel/src/midi_take.rs` 的 `mod parity` 读同一批文件。
 * 任何一边改了规则而另一边没改，这里与那里会同时红。
 *
 * # 夹具形状
 *
 * ```json
 * {
 *   "name": "…",
 *   "notes": [ { "start_sec": 0, "end_sec": 1, "note": 60, "velocity": 100,
 *                "channel": 0, "muted": false, "release_velocity": 0 } ],
 *   "expression": [ { "time_sec": 0.5,
 *                     "kind": { "type": "pitch_bend", "channel": 0, "value": 4096 } } ],
 *   "pitch_bend_ranges": [ 2, … 16 项 ],
 *   "cases": [ { "options": { "channels": 65535, "flatten": "highest", "fill_gaps": false },
 *                "expected": [ { "start_sec": 0, "end_sec": 1, "note": 60,
 *                                "velocity": 100, "channel": 0 } ] } ]
 * }
 * ```
 *
 * 【为什么是 `cases` 而不是单个 `options` / `expected`】同一组音符必须同时钉住
 * 取最高与取最低（并列取值的方向相反），而"两份不同的音符表"会让两个用例
 * 之间失去可比性。
 */
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

import { normalizeMidiPitchSource, type MidiPitchSourceOptions } from "./pitchSource";
import { bakePitchBends, derivePitchRow } from "./pitchRow";
import type { MidiExpressionEvent, MidiNote } from "./types";

const FIXTURE_DIR = join("tests", "fixtures", "pitch-row");
const EPSILON = 1e-6;

interface RawNote {
    start_sec: number;
    end_sec: number;
    note: number;
    velocity: number;
    channel: number;
    muted?: boolean;
    release_velocity?: number;
}

interface RawSegment {
    start_sec: number;
    end_sec: number;
    note: number;
    velocity: number;
    channel: number;
}

interface Fixture {
    name: string;
    notes: RawNote[];
    expression?: Array<{
        time_sec: number;
        kind: { type: string; channel?: number; value?: number };
    }>;
    pitch_bend_ranges?: number[];
    cases: Array<{ options: unknown; expected: RawSegment[] }>;
}

function toNotes(raw: readonly RawNote[]): MidiNote[] {
    return raw.map((note) => ({
        startSec: note.start_sec,
        endSec: note.end_sec,
        note: note.note,
        velocity: note.velocity,
        channel: note.channel,
        muted: note.muted === true,
        releaseVelocity: note.release_velocity ?? 0,
    }));
}

function toExpression(raw: Fixture["expression"]): MidiExpressionEvent[] {
    const out: MidiExpressionEvent[] = [];
    for (const event of raw ?? []) {
        const kind = event.kind;
        if (kind.type !== "pitch_bend") continue;
        out.push({
            timeSec: event.time_sec,
            kind: {
                type: "pitch_bend",
                channel: kind.channel ?? 0,
                value: kind.value ?? 0,
            },
        });
    }
    return out;
}

const files = readdirSync(FIXTURE_DIR).filter((file) => file.endsWith(".json"));

describe("派生行跨语言一致性", () => {
    it("夹具目录不是空的", () => {
        expect(files.length).toBeGreaterThanOrEqual(10);
    });

    for (const file of files) {
        const fixture = JSON.parse(readFileSync(join(FIXTURE_DIR, file), "utf8")) as Fixture;
        describe(fixture.name, () => {
            for (const [index, testCase] of fixture.cases.entries()) {
                const options: MidiPitchSourceOptions = normalizeMidiPitchSource(
                    testCase.options,
                ) ?? { channels: 0xffff, flatten: "highest", fillGaps: false };
                const label = `${options.flatten} / 掩码 ${options.channels} / 填隙 ${options.fillGaps ? "开" : "关"}`;
                it(`用例 ${index + 1}：${label}`, () => {
                    const baked = bakePitchBends(
                        toNotes(fixture.notes),
                        toExpression(fixture.expression),
                        fixture.pitch_bend_ranges ?? Array.from({ length: 16 }, () => 2),
                    );
                    const row = derivePitchRow(baked, options);
                    expect(row).toHaveLength(testCase.expected.length);
                    for (const [at, segment] of testCase.expected.entries()) {
                        const actual = row[at]!;
                        expect(actual.startSec).toBeCloseTo(segment.start_sec, 6);
                        expect(actual.endSec).toBeCloseTo(segment.end_sec, 6);
                        expect(actual.note).toBeCloseTo(segment.note, 6);
                        expect(actual.velocity).toBe(segment.velocity);
                        expect(actual.channel).toBe(segment.channel);
                        expect(Math.abs(actual.startSec - segment.start_sec)).toBeLessThan(EPSILON);
                        expect(Math.abs(actual.endSec - segment.end_sec)).toBeLessThan(EPSILON);
                    }
                });
            }
        });
    }
});
