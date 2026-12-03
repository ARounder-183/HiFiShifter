/**
 * 对话框联合的**形状契约**（node，无 DOM）。
 *
 * 三条：每一种 kind 都有默认草稿、默认值落在合法范围、`none` 不可被打开。
 */
import { describe, expect, it } from "vitest";

import { NO_DIALOG, defaultMidiDialog, type MidiDialog, type MidiDialogKind } from "./midiDialogs";

const KINDS: readonly MidiDialogKind[] = [
    "newClip",
    "settings",
    "preview",
    "pitchSource",
    "info",
    "quantize",
    "transpose",
    "legato",
    "humanize",
    "velocityFixed",
    "timeStretch",
];

describe("defaultMidiDialog", () => {
    it("每一种 kind 都返回同名的那一支", () => {
        for (const kind of KINDS) {
            expect(defaultMidiDialog(kind).kind).toBe(kind);
        }
    });

    it("草稿默认值落在合法范围", () => {
        const quantize = defaultMidiDialog("quantize") as Extract<MidiDialog, { kind: "quantize" }>;
        expect(["start", "end", "both"]).toContain(quantize.target);
        expect(quantize.strength).toBeGreaterThanOrEqual(0);
        expect(quantize.strength).toBeLessThanOrEqual(100);

        const humanize = defaultMidiDialog("humanize") as Extract<MidiDialog, { kind: "humanize" }>;
        expect(humanize.velocityRange).toBeGreaterThanOrEqual(0);
        expect(humanize.velocityRange).toBeLessThanOrEqual(127);
        // 时间范围是**网格步长的百分比**（I32），不是毫秒。
        expect(humanize.timingPercent).toBeGreaterThanOrEqual(0);
        expect(humanize.timingPercent).toBeLessThanOrEqual(100);

        const velocity = defaultMidiDialog("velocityFixed") as Extract<
            MidiDialog,
            { kind: "velocityFixed" }
        >;
        expect(velocity.value).toBeGreaterThanOrEqual(0);
        expect(velocity.value).toBeLessThanOrEqual(127);

        const stretch = defaultMidiDialog("timeStretch") as Extract<
            MidiDialog,
            { kind: "timeStretch" }
        >;
        expect(stretch.percent).toBeGreaterThanOrEqual(10);
        expect(stretch.percent).toBeLessThanOrEqual(400);

        const legato = defaultMidiDialog("legato") as Extract<MidiDialog, { kind: "legato" }>;
        // 重叠量是**物理秒**（I32：毫秒只作为辅助读数）。
        expect(legato.overlapSec).toBeGreaterThanOrEqual(0);
        // 固定长度是**音乐时值**（I32），不是秒。
        expect(legato.fixedSize).toMatch(/^1\//);
    });

    it("每次调用都是新对象（草稿不会被上一次的 patch 污染）", () => {
        const first = defaultMidiDialog("quantize");
        const second = defaultMidiDialog("quantize");
        expect(first).not.toBe(second);
        expect(first).toEqual(second);
    });

    it("none 是「全关」，不是可打开的 kind", () => {
        expect(NO_DIALOG).toEqual({ kind: "none" });
        expect(KINDS).not.toContain("none" as MidiDialogKind);
    });
});
