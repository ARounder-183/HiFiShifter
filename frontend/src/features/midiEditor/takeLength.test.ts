import { describe, expect, it } from "vitest";

import {
    MIDI_TAKE_LENGTH,
    contentEndSec,
    expressionContentEndSec,
    isTakeLengthAtContent,
    noteContentEndSec,
    resolveTakeLength,
} from "./takeLength";

const notes = (...ends: number[]) => ends.map((endSec) => ({ endSec }));

describe("noteContentEndSec", () => {
    it("空表是 0（不是 -Infinity）", () => {
        expect(noteContentEndSec([])).toBe(0);
    });

    it("取最大末端，忽略非有限值", () => {
        expect(noteContentEndSec(notes(1, 4, 2))).toBe(4);
        expect(noteContentEndSec([{ endSec: Number.NaN }, { endSec: 3 }])).toBe(3);
    });
});

describe("resolveTakeLength", () => {
    it("空内容 + 显式内容长度：保留显式值", () => {
        expect(resolveTakeLength({ explicitLengthSec: 8, notes: [] })).toBe(8);
    });

    it("空内容 + 没有显式值：夹到最小值，而不是 0", () => {
        expect(resolveTakeLength({ explicitLengthSec: 0, notes: [] })).toBe(MIDI_TAKE_LENGTH.min);
    });

    it("音符超出显式内容长度：抬到内容末端", () => {
        expect(resolveTakeLength({ explicitLengthSec: 4, notes: notes(12) })).toBe(12);
    });

    it("显式内容长度超出内容：保留（尾部静音是合法内容）", () => {
        expect(resolveTakeLength({ explicitLengthSec: 16, notes: notes(4) })).toBe(16);
    });

    it("非有限的显式值被当成 0", () => {
        expect(resolveTakeLength({ explicitLengthSec: Number.NaN, notes: notes(3) })).toBe(3);
        expect(resolveTakeLength({ explicitLengthSec: Number.POSITIVE_INFINITY, notes: [] })).toBe(
            MIDI_TAKE_LENGTH.min,
        );
    });

    it("超过上限被夹住", () => {
        expect(resolveTakeLength({ explicitLengthSec: 1e9, notes: [] })).toBe(MIDI_TAKE_LENGTH.max);
    });

    it("低于下限被抬到下限（但内容更长时仍取内容）", () => {
        expect(resolveTakeLength({ explicitLengthSec: 0.001, notes: [] })).toBe(
            MIDI_TAKE_LENGTH.min,
        );
        expect(resolveTakeLength({ explicitLengthSec: 0.001, notes: notes(2) })).toBe(2);
    });

    it("是幂等的：同一个结果再解析一次不变", () => {
        const first = resolveTakeLength({ explicitLengthSec: 4, notes: notes(12) });
        expect(resolveTakeLength({ explicitLengthSec: first, notes: notes(12) })).toBe(first);
    });
});

const cc = (...times: number[]) => times.map((timeSec) => ({ timeSec }));

/*
 * ★ 控制器事件也是内容。
 *
 * 【为什么这条必须单列】旧实现只看音符：在 8 秒处画一个 CC，而 take 长度停在
 * 4 秒 —— Loop 周期就是 4 秒，那个 CC **永远不会播**，而它明明画在画布上。
 * 用户看到的是"画完一条 CC，画布松手后又缩回去"。
 */
describe("内容末端包含控制器事件", () => {
    it("expressionContentEndSec 取最大时间，忽略非有限值", () => {
        expect(expressionContentEndSec([])).toBe(0);
        expect(expressionContentEndSec(null)).toBe(0);
        expect(expressionContentEndSec(cc(1, 8, 3))).toBe(8);
        expect(expressionContentEndSec([{ timeSec: Number.NaN }, { timeSec: 5 }])).toBe(5);
    });

    it("contentEndSec 是音符与控制器两者的最大", () => {
        expect(contentEndSec({ notes: notes(4), expression: cc(8) })).toBe(8);
        expect(contentEndSec({ notes: notes(12), expression: cc(8) })).toBe(12);
        expect(contentEndSec({ notes: [], expression: [] })).toBe(0);
        // 缺数据（lite 载荷里的 null）当成空表，而不是崩掉。
        expect(contentEndSec({ notes: null, expression: null })).toBe(0);
    });

    it("只有 CC、显式长度 4 秒 ⇒ 抬到 8 秒", () => {
        expect(resolveTakeLength({ explicitLengthSec: 4, notes: [], expression: cc(8) })).toBe(8);
    });

    it("只有弯音（同样是 expression）也抬高内容长度", () => {
        expect(resolveTakeLength({ explicitLengthSec: 4, notes: [], expression: cc(8) })).toBe(8);
    });

    it("音符 12 秒、控制器 8 秒 ⇒ 12 秒（取最大，不是相加）", () => {
        expect(
            resolveTakeLength({ explicitLengthSec: 4, notes: notes(12), expression: cc(8) }),
        ).toBe(12);
    });

    it("控制器事件同样被夹在物理上限内", () => {
        expect(resolveTakeLength({ explicitLengthSec: 1, notes: [], expression: cc(1e9) })).toBe(
            MIDI_TAKE_LENGTH.max,
        );
    });

    it("收口判据同样看控制器事件", () => {
        expect(isTakeLengthAtContent({ takeLengthSec: 8, notes: [], expression: cc(8) })).toBe(
            true,
        );
        expect(isTakeLengthAtContent({ takeLengthSec: 4, notes: [], expression: cc(8) })).toBe(
            false,
        );
    });
});

describe("isTakeLengthAtContent", () => {
    it("相等时为真（含 1e-6 容差）", () => {
        expect(isTakeLengthAtContent({ takeLengthSec: 4, notes: notes(4) })).toBe(true);
        expect(isTakeLengthAtContent({ takeLengthSec: 4.0000001, notes: notes(4) })).toBe(true);
    });

    it("更长时为假（还有尾部留白可收）", () => {
        expect(isTakeLengthAtContent({ takeLengthSec: 8, notes: notes(4) })).toBe(false);
    });
});
