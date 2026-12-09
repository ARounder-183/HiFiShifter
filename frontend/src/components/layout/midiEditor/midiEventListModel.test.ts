/**
 * 事件列表的**窗口化算术**（纯函数）。
 *
 * 【为什么它值得单独测】"1000 行只画 20 行"是一条可以逐数断言的判据；而一旦它
 * 写成组件内部的一段 `slice`，就只能靠"渲染完之后数 DOM"来验证 —— 那种测试在
 * 改了行高之后会静默变绿（它数的还是 20 个节点，只是每一个都不对）。
 */
import { describe, expect, it } from "vitest";

import type { MidiNote } from "../../../features/midiEditor/types";
import {
    MIDI_EVENT_ROW_PX,
    MIDI_EVENT_VIEWPORT_FALLBACK_PX,
    midiEventListWindow,
    midiEventRows,
} from "./midiEventListModel";

function note(startSec: number, pitch: number): MidiNote {
    return {
        startSec,
        endSec: startSec + 0.25,
        note: pitch,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
    };
}

describe("midiEventRows", () => {
    it("按起点 → 音高 → 原下标排序（和弦从下往上一叠）", () => {
        const rows = midiEventRows([note(2, 72), note(1, 60), note(1, 64)]);
        expect(rows.map((row) => row.index)).toEqual([1, 2, 0]);
    });

    it("同起点同音高时保持原下标（排序是稳定的）", () => {
        const rows = midiEventRows([note(1, 60), note(1, 60)]);
        expect(rows.map((row) => row.index)).toEqual([0, 1]);
    });
});

describe("midiEventListWindow", () => {
    it("1000 行、视口 480px ⇒ 只画 20 行（上下各多 2 行）", () => {
        const win = midiEventListWindow({ rowCount: 1000, scrollTopPx: 0, viewportHeightPx: 480 });
        expect(win.start).toBe(0);
        // 顶部没有可回退的行，因此只有下方多画 2 行。
        expect(win.end - win.start).toBe(20 + 2);
        expect(win.padTopPx).toBe(0);
        expect(win.padBottomPx).toBe((1000 - win.end) * MIDI_EVENT_ROW_PX);
    });

    it("滚到第 400 行：窗口跟着走，上下撑高的空白正好补齐", async () => {
        const win = midiEventListWindow({
            rowCount: 1000,
            scrollTopPx: 400 * MIDI_EVENT_ROW_PX,
            viewportHeightPx: 480,
        });
        expect(win.start).toBe(400 - 2);
        expect(win.end).toBe(400 + 20 + 2);
        expect(win.padTopPx).toBe(398 * MIDI_EVENT_ROW_PX);
    });

    it("量不到视口高度（jsdom）时用 20 行的兜底，而不是一行都不画", () => {
        const win = midiEventListWindow({ rowCount: 100, scrollTopPx: 0, viewportHeightPx: 0 });
        expect(win.end - win.start).toBe(MIDI_EVENT_VIEWPORT_FALLBACK_PX / MIDI_EVENT_ROW_PX + 2);
        expect(win.end).toBeLessThan(100);
    });

    it("行数少于窗口时不会越界", () => {
        const win = midiEventListWindow({ rowCount: 3, scrollTopPx: 0, viewportHeightPx: 480 });
        expect(win.start).toBe(0);
        expect(win.end).toBe(3);
        expect(win.padBottomPx).toBe(0);
    });

    it("空表：窗口是空的，且没有负数", () => {
        const win = midiEventListWindow({ rowCount: 0, scrollTopPx: 999, viewportHeightPx: 480 });
        expect(win).toEqual({ start: 0, end: 0, padTopPx: 0, padBottomPx: 0 });
    });
});
