/**
 * MIDI 导入的默认值（**三个入口共用一份**）。
 *
 * 这些用例钉的不是"能不能导入"，而是"不弹对话框时到底导入了什么"：
 * 哪些轨道、什么角色、落点在哪、文件里没有音符时会不会建出一个空片段。
 */
import { describe, expect, it } from "vitest";

import { MIDI_DIRECT_IMPORT, planMidiDirectImport } from "./midiImport";

describe("MIDI_DIRECT_IMPORT 的默认值", () => {
    it("角色是 MIDI 片段（音高参考是一个内容角色，不是导入目标）", () => {
        expect(MIDI_DIRECT_IMPORT.midiRole).toBe("midi_take");
    });

    it("多轨合并、关闭开头空隙、BPM 取文件自身", () => {
        expect(MIDI_DIRECT_IMPORT.multiTrackMerge).toBe(true);
        expect(MIDI_DIRECT_IMPORT.closeLeadingGap).toBe(true);
        expect(MIDI_DIRECT_IMPORT.noteBpmMode).toBe("midi");
    });
});

describe("planMidiDirectImport", () => {
    const tracks = [
        { index: 0, note_count: 4 },
        { index: 1, note_count: 0 },
        { index: 2, note_count: 6 },
    ];

    it("只取含音符的轨道，并汇总音符数", () => {
        const plan = planMidiDirectImport({
            midiPath: "/tmp/a.mid",
            tracks,
            trackId: "track-1",
            startSec: 12.5,
        });
        expect(plan).toEqual({
            midiPath: "/tmp/a.mid",
            trackIndices: [0, 2],
            trackId: "track-1",
            startSec: 12.5,
            notesCount: 10,
        });
    });

    it("文件里一个音符都没有 ⇒ null（不建空片段）", () => {
        expect(
            planMidiDirectImport({
                midiPath: "/tmp/empty.mid",
                tracks: [{ index: 0, note_count: 0 }],
                trackId: null,
                startSec: 0,
            }),
        ).toBeNull();
        expect(
            planMidiDirectImport({
                midiPath: "/tmp/empty.mid",
                tracks: [],
                trackId: null,
                startSec: 0,
            }),
        ).toBeNull();
    });

    it("落点非法 ⇒ 收到 0（不会把播放头写到负数）", () => {
        expect(
            planMidiDirectImport({
                midiPath: "/tmp/a.mid",
                tracks,
                trackId: null,
                startSec: Number.NaN,
            })?.startSec,
        ).toBe(0);
        expect(
            planMidiDirectImport({
                midiPath: "/tmp/a.mid",
                tracks,
                trackId: null,
                startSec: -5,
            })?.startSec,
        ).toBe(0);
    });
});
