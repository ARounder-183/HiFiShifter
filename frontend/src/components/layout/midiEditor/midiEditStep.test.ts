/**
 * 「这一步是什么」的**推导规则**与**跨语言契约**（node，无 DOM）。
 *
 * # 为什么需要它
 *
 * 撤销列表里的每一步此前都叫「编辑 MIDI 数据」：改力度、量化、移调、画 CC ——
 * 二十步长得一模一样。后端加了这个字段（`MidiEditPatch.step`），前端必须填。
 *
 * # 为什么默认按 op 形状推导
 *
 * 十九个提交点里绝大多数只写一种东西。让每个调用点各写一次标签，漏掉一个就得到
 * 一条名字错误的撤销步 —— 而漏掉的那一个恰恰最不容易被测试覆盖。只有"op 形状
 * 分不出来"的那几类（力度 / 变换 / 量化）才显式标注。
 *
 * # 为什么契约要在这里钉
 *
 * 种类名会被原样发给内核，内核用 `serde(rename_all = "snake_case")` 解析。
 * 拼错一个字母就是"整份 patch 被拒绝"（`unknown variant`），而错误的现场是
 * 用户按下"量化"之后什么都没发生。前端 `tsc` 抓不到 Rust 的枚举名，所以这里
 * 直接读 Rust 源码比对。
 */
import { readFileSync } from "node:fs";

import { describe, expect, it } from "vitest";

import type { MidiEditOp, MidiEditStep } from "../../../features/midiEditor/types";
import { deriveStep } from "./midiEditorTransaction";

const note = { start_sec: 0, end_sec: 0.5, note: 60, velocity: 100, channel: 0, muted: false };

const RUST = readFileSync(
    new URL("../../../../../backend/hifishifter-kernel/src/midi_edit.rs", import.meta.url),
    "utf8",
);

describe("deriveStep", () => {
    it("控制器编辑按 op 形状推导为 expression", () => {
        expect(deriveStep([{ type: "set_expression", expression: [] }])).toBe("expression");
    });

    it("音符编辑推导为 notes", () => {
        const ops: MidiEditOp[] = [
            { type: "insert_notes", notes: [note] },
            { type: "update_notes", updates: [{ index: 0, note }] },
        ];
        expect(deriveStep(ops)).toBe("notes");
        expect(deriveStep([{ type: "replace_notes", notes: [] }])).toBe("notes");
        // 空 patch 也该有一个确定的答案（而不是 undefined）。
        expect(deriveStep([])).toBe("notes");
    });

    it("只要沾了控制器就是 expression（同一笔里既有音符又有 CC）", () => {
        expect(
            deriveStep([
                { type: "replace_notes", notes: [note] },
                { type: "set_expression", expression: [] },
            ]),
        ).toBe("expression");
    });

    it("显式标注覆盖推导结果", () => {
        expect(deriveStep([{ type: "replace_notes", notes: [] }], "quantize")).toBe("quantize");
        // 显式标注也覆盖"看起来像控制器"的推导：例如将来某条命令一次改两样。
        expect(deriveStep([{ type: "set_expression", expression: [] }], "transform")).toBe(
            "transform",
        );
    });

    it("六种取值各自唯一（没有两个种类折叠成同一个名字）", () => {
        const steps: MidiEditStep[] = [
            "notes",
            "velocity",
            "expression",
            "transform",
            "quantize",
            "pitch_source",
        ];
        expect(new Set(steps).size).toBe(6);
        for (const step of steps) expect(deriveStep([], step)).toBe(step);
    });
});

describe("种类名与内核枚举逐字一致", () => {
    it("六个变体名都在 Rust 源码里", () => {
        // `serde(rename_all = "snake_case")` ⇒ `PitchSource` 的线上名是 `pitch_source`。
        for (const variant of [
            "Notes",
            "Velocity",
            "Expression",
            "Transform",
            "Quantize",
            "PitchSource",
        ]) {
            expect(RUST, `内核缺少 MidiEditStep::${variant}`).toContain(variant + ",");
        }
    });

    it("Rust 侧也把 step 声明成可选（老前端仍能写）", () => {
        expect(RUST).toContain("pub step: Option<MidiEditStep>");
        // 序列化时省略而不是 null：让"未标注"的 patch 与加字段之前逐字节相同。
        expect(RUST).toContain('skip_serializing_if = "Option::is_none"');
    });

    it("每个种类都有独立的历史 key", () => {
        const keys = [...RUST.matchAll(/"edit_midi(?:_(\w+))?"/g)].map((match) => match[0]);
        const unique = new Set(keys);
        expect(unique.size, "种类之间共用了历史 key").toBe(keys.length);
        // 旧的兜底 key 仍然保留（历史文件里已有这类步骤）。
        expect(unique.has('"edit_midi"')).toBe(true);
        for (const suffix of [
            "notes",
            "velocity",
            "expression",
            "transform",
            "quantize",
            "pitch_source",
        ]) {
            expect(unique.has('"edit_midi_' + suffix + '"'), "缺少 edit_midi_" + suffix).toBe(true);
        }
    });
});
