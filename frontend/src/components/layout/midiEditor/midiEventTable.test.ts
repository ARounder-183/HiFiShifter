// 事件表的**表面契约**：宿主事件表里读到的每一条，要么被画出来，要么原样写回去 ——
// 任何一条都不许在"去重 / 排序"这两步里静默消失。
//
// 【为什么这组用例在前端】去重与排序都发生在这里（`normalizeExpression` 是写回前
// 必做的一步）。后端已经把事件表读全了（见 `midi_event_table_tests.rs`），前端再
// 把它合掉一条，用户看到的就是"宿主里的一段私有状态自己没了"——而日志里一个字
// 都不会有。
//
// 【这里曾经还有「事件列表」那一半】它断言 `midiEventRows` 的行序与窗口化。那个
// 只读列表随检查器一起删除了（D5）：它列的每一类事件要么画在画布上，要么在行头
// 已标注"不可写回"；真要排查宿主侧的事实，宿主自己的事件表才是工具。
import { describe, expect, test } from "vitest";
import type { MidiExpressionEvent } from "../../../features/midiEditor/types";
import { normalizeExpression } from "./midiExpressionEdit";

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
