/**
 * `MidiEditOp` 的**线上形状**契约（前端这一半）。
 *
 * 【为什么值得一个专门的测试】补丁的键名是跨语言的字符串契约：后端用 serde 的
 * `rename_all_fields = "camelCase"` 声明它，前端用类型字面量声明它，两边都没有
 * 编译器能检查对方。历史上只有 `set_length` 一个变体的字段名含下划线，于是它
 * 单独坏掉、而且是**静默**坏掉（见 `backend/hifishifter-kernel/tests/midi_edit_op_json.rs`
 * 的姊妹测试）。
 *
 * 这里钉住三件事：
 * 1. 七个变体都还在（新增变体必须同时更新这里与 Rust 那份测试）；
 * 2. 变体自身的键名全是 camelCase（顶层键是**命令层**的词汇，不是后端结构体的）；
 * 3. `set_length` 的键就是 `lengthSec` —— 它是唯一含多词的字段。
 *
 * 注意：`notes` / `expression` 里的**载荷**是后端形状（`start_sec` / `time_sec`），
 * 由 `toBackendNote` / `toBackendExpression` 统一换算，不参与本测试的键名规则。
 */
import { describe, expect, it } from "vitest";

import { toBackendExpression, toBackendNote, type MidiEditOp, type MidiNote } from "./types";

const note: MidiNote = {
    startSec: 0,
    endSec: 0.5,
    note: 60,
    velocity: 100,
    channel: 0,
    muted: false,
    releaseVelocity: 0,
};

/** 与编辑器实际发送的一模一样的七个变体。 */
function allOps(): MidiEditOp[] {
    return [
        { type: "insert_notes", notes: [toBackendNote(note)] },
        { type: "remove_notes", indices: [0] },
        { type: "update_notes", updates: [{ index: 0, note: toBackendNote(note) }] },
        { type: "replace_notes", notes: [toBackendNote(note)] },
        {
            type: "set_expression",
            expression: [
                toBackendExpression({
                    timeSec: 0,
                    kind: { type: "pitch_bend", channel: 0, value: 0 },
                }),
            ],
        },
        { type: "set_length", lengthSec: 8 },
        { type: "set_name", name: "Verse" },
    ];
}

const SNAKE = /_/;

describe("MidiEditOp 的线上形状", () => {
    it("七个变体齐全（后端少一个就会 invalid_patch）", () => {
        expect(allOps().map((op) => op.type)).toEqual([
            "insert_notes",
            "remove_notes",
            "update_notes",
            "replace_notes",
            "set_expression",
            "set_length",
            "set_name",
        ]);
    });

    it("变体自身的键名全是 camelCase", () => {
        for (const op of allOps()) {
            for (const key of Object.keys(op)) {
                expect(SNAKE.test(key), `${op.type} 的键 ${key} 不能含下划线`).toBe(false);
            }
        }
    });

    it("set_length 发的就是 lengthSec", () => {
        const op = allOps().find((entry) => entry.type === "set_length");
        expect(op).toBeDefined();
        expect(Object.keys(op!)).toEqual(["type", "lengthSec"]);
    });

    it("载荷保持后端形状（换算函数是唯一的翻译点）", () => {
        expect(Object.keys(toBackendNote(note))).toEqual([
            "start_sec",
            "end_sec",
            "note",
            "velocity",
            "channel",
            "muted",
            "release_velocity",
        ]);
        expect(
            Object.keys(
                toBackendExpression({
                    timeSec: 1,
                    kind: { type: "pitch_bend", channel: 0, value: 0 },
                }),
            ),
        ).toEqual(["time_sec", "kind"]);
    });
});
