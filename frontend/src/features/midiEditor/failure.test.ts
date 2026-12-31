/**
 * 后端失败 → 界面文案的**分类表**。
 *
 * 【为什么这些用例值得写】这一层存在的唯一理由是"用户不再看到
 * `Backend invoke failed: plugin:edit_midi_take`"。因此每条用例断言两件事：
 * 分类码对不对（日志 / 测试依赖它稳定），以及**上屏的键**对不对（用户依赖它可读）。
 * 只断言其中一件，都允许"分类对了但文案还是英文"这种回归悄悄通过。
 */
import { describe, expect, it } from "vitest";

import { classifyMidiFailure, describeMidiFailure } from "./failure";
import { enUS } from "../../i18n/en-US";
import { zhCN } from "../../i18n/zh-CN";

describe("MIDI 失败分类", () => {
    it("每种已知失败各自落到自己的键，未知失败落到通用键", () => {
        const cases: ReadonlyArray<[unknown, string, keyof typeof enUS]> = [
            [
                new Error("backend: midi_take_conflict: stale hash"),
                "conflict",
                "midi_fail_conflict",
            ],
            [
                new Error("host midi write is unavailable for this item"),
                "host_unavailable",
                "midi_fail_host_unavailable",
            ],
            [
                new Error("edits are limited to the active take"),
                "take_readonly",
                "midi_fail_take_readonly",
            ],
            [new Error("take_not_found"), "not_midi", "midi_fail_not_midi"],
            [
                { code: "invalid_patch", error: "note 12 is out of range" },
                "invalid_patch",
                "midi_fail_invalid_patch",
            ],
            /*
             * 【空表 + 非零计数必须自成一类】它不是"读不出来"（重试没用），也不是
             * "空"（当空处理会让下一次写回删掉用户看不见的音符）。
             */
            [
                new Error(
                    "host_midi_events_empty_but_counted: event table is empty but MIDI_CountEvts reports 3 notes",
                ),
                "host_empty",
                "midi_fail_host_empty",
            ],
            /*
             * 【兜底读取下拒绝写入是保护，不是故障】文案必须让用户知道不用重试。
             */
            [new Error("midi_take_read_degraded"), "read_degraded", "midi_fail_read_degraded"],
            [new Error("disk full"), "unknown", "midi_fail_unknown"],
        ];
        for (const [input, code, key] of cases) {
            const failure = classifyMidiFailure(input);
            expect(failure.code, describeMidiFailure(input)).toBe(code);
            expect(failure.messageKey).toBe(key);
            // 键必须真的有译文：否则上屏的是键名本身。
            expect(String(enUS[key]).length).toBeGreaterThan(0);
            expect(String(zhCN[key]).length).toBeGreaterThan(0);
            // 界面文案里不得出现后端原文（英文句子）。
            expect(String(enUS[key])).not.toContain("Backend invoke failed");
        }
    });

    it("把任意失败值拍成可搜索文本时，不抛也不吞掉 cause", () => {
        expect(describeMidiFailure(null)).toBe("");
        expect(describeMidiFailure(undefined)).toBe("");
        expect(describeMidiFailure("plain")).toBe("plain");
        expect(describeMidiFailure(42)).toBe("42");
        expect(
            describeMidiFailure(Object.assign(new Error("outer"), { cause: new Error("inner") })),
        ).toBe("outer inner");
        expect(describeMidiFailure({ code: "x", message: "y" })).toBe("x y");
        // 分类对大小写不敏感：两侧的错误文本本身不统一。
        expect(classifyMidiFailure(new Error("Invalid_Patch")).code).toBe("invalid_patch");
    });
});
