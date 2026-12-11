// 事件表的**表面契约**：宿主事件表里读到的每一条，要么被画出来，要么原样写回去 ——
// 任何一条都不许在"去重 / 排序 / 列行"这三步里静默消失。
//
// 【为什么这组用例在前端】去重与列行都发生在这里（`normalizeExpression` 是写回前
// 必做的一步）。后端已经把事件表读全了（见 `midi_event_table_tests.rs`），前端再
// 把它合掉一条，用户看到的就是"宿主里的一段私有状态自己没了"——而日志里一个字
// 都不会有。
import { describe, expect, test } from "vitest";
import type { MidiExpressionEvent, MidiNote } from "../../../features/midiEditor/types";
import { normalizeExpression } from "./midiExpressionEdit";
import { midiEventRows, midiEventListWindow } from "./midiEventListModel";

function note(overrides: Partial<MidiNote> = {}): MidiNote {
    return {
        startSec: 0,
        endSec: 0.5,
        note: 60,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
        ...overrides,
    };
}

describe("normalizeExpression：写回前不许合掉任何一条系统消息", () => {
    test("同一时刻的两条未知 message 都留下（Raw 不是可去重的语义事件）", () => {
        const events: MidiExpressionEvent[] = [
            { timeSec: 1, kind: { type: "raw", data: [0x90, 0x3c, 0x40] } },
            { timeSec: 1, kind: { type: "raw", data: [0xf0, 0x01, 0xf7] } },
        ];
        expect(normalizeExpression(events)).toHaveLength(2);
    });

    test("同一时刻的 sysex 与 meta 都留下", () => {
        const events: MidiExpressionEvent[] = [
            { timeSec: 2, kind: { type: "sys_ex", data: [0xf0, 0x7e, 0xf7] } },
            { timeSec: 2, kind: { type: "meta", kind: 0x51, data: [0x07, 0xa1, 0x20] } },
        ];
        expect(normalizeExpression(events)).toHaveLength(2);
    });

    test("同一个 (时刻, 通道, 控制器) 的 CC 只留最后一笔", () => {
        const events: MidiExpressionEvent[] = [
            {
                timeSec: 0.5,
                kind: { type: "control_change", channel: 0, controller: 1, value: 10 },
            },
            {
                timeSec: 0.5,
                kind: { type: "control_change", channel: 0, controller: 1, value: 90 },
            },
        ];
        const next = normalizeExpression(events);
        expect(next).toHaveLength(1);
        expect(next[0].kind).toEqual({
            type: "control_change",
            channel: 0,
            controller: 1,
            value: 90,
        });
    });

    test("结果按时间排序（写回的先后就是用户看到的先后）", () => {
        const events: MidiExpressionEvent[] = [
            { timeSec: 2, kind: { type: "pitch_bend", channel: 0, value: 100 } },
            { timeSec: 1, kind: { type: "pitch_bend", channel: 0, value: -100 } },
        ];
        expect(normalizeExpression(events).map((event) => event.timeSec)).toEqual([1, 2]);
    });
});

describe("事件列表：mute 是标记，不是删除", () => {
    test("空表是正常状态：0 行，不是错误", () => {
        expect(midiEventRows([])).toEqual([]);
        expect(midiEventListWindow({ rowCount: 0, scrollTopPx: 0, viewportHeightPx: 240 })).toEqual(
            { start: 0, end: 0, padTopPx: 0, padBottomPx: 0 },
        );
    });

    test("被 mute 的音符仍然占一行", () => {
        const rows = midiEventRows([note({ muted: true })]);
        expect(rows).toHaveLength(1);
        expect(rows[0].note.muted).toBe(true);
    });

    test("同起点的和弦按音高排（列表与卷帘同一个阅读顺序）", () => {
        const rows = midiEventRows([note({ note: 67 }), note({ note: 60 }), note({ note: 64 })]);
        expect(rows.map((row) => row.note.note)).toEqual([60, 64, 67]);
        // 原下标必须跟着走：点击要按**原表下标**选中，按排好的位置选会选错音符。
        expect(rows.map((row) => row.index)).toEqual([1, 2, 0]);
    });
});
