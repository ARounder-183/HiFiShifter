// @vitest-environment jsdom
/**
 * 单击创建 / 双击删除的仲裁（G-P1、G-P2、G-P4 的纯函数部分）。
 *
 * 手势本身由浏览器验收（tests/acceptance/midi-editor.spec.mjs 的 G-CLICK-1）钉住；
 * 这里钉住**判据**：什么算"刚刚建过的那一枚"、什么时候不该再插一枚。
 */
import { describe, expect, it } from "vitest";

import type { MidiNote } from "../../../features/midiEditor/types";
import {
    MIDI_CLICK_CREATE_WINDOW_MS,
    findJustCreatedIndex,
    isJustCreatedNote,
} from "./midiClickCreate";

const note = (overrides: Partial<MidiNote> = {}): MidiNote => ({
    note: 60,
    startSec: 1,
    endSec: 1.25,
    velocity: 100,
    releaseVelocity: 0,
    channel: 0,
    muted: false,
    ...overrides,
});

describe("isJustCreatedNote", () => {
    it("recognises the note the previous click created", () => {
        const last = { pitch: 60, startSec: 1, at: 1000 };
        expect(isJustCreatedNote(note(), last, 1100)).toBe(true);
    });

    it("forgets it after the double-click window", () => {
        const last = { pitch: 60, startSec: 1, at: 1000 };
        expect(isJustCreatedNote(note(), last, 1000 + MIDI_CLICK_CREATE_WINDOW_MS + 1)).toBe(false);
    });

    it("does not confuse a different pitch or a different grid cell", () => {
        const last = { pitch: 60, startSec: 1, at: 1000 };
        expect(isJustCreatedNote(note({ note: 62 }), last, 1100)).toBe(false);
        expect(isJustCreatedNote(note({ startSec: 1.5 }), last, 1100)).toBe(false);
    });

    it("tolerates a 1ms float tail", () => {
        const last = { pitch: 60, startSec: 1, at: 1000 };
        expect(isJustCreatedNote(note({ startSec: 1.0009 }), last, 1100)).toBe(true);
    });
});

describe("findJustCreatedIndex", () => {
    it("returns the index of the note created by the previous click", () => {
        const last = { pitch: 60, startSec: 1, at: 1000 };
        const notes = [note({ note: 64 }), note()];
        expect(findJustCreatedIndex(notes, note(), last, 1100)).toBe(1);
    });

    it("returns -1 when there is nothing to dedupe", () => {
        const notes = [note({ note: 64 })];
        // 没有记录
        expect(findJustCreatedIndex(notes, note(), null, 1100)).toBe(-1);
        // 记录过期
        expect(
            findJustCreatedIndex(
                notes,
                note(),
                { pitch: 60, startSec: 1, at: 0 },
                MIDI_CLICK_CREATE_WINDOW_MS + 1,
            ),
        ).toBe(-1);
        // 落点不同
        expect(
            findJustCreatedIndex(
                notes,
                note({ startSec: 2 }),
                { pitch: 60, startSec: 1, at: 1000 },
                1100,
            ),
        ).toBe(-1);
    });
});
