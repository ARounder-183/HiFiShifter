/**
 * 对话框联合的**形状契约**（node，无 DOM）。
 *
 * 三条：每一种 kind 都有默认草稿、默认值落在合法范围、`none` 不可被打开。
 */
import { readFileSync } from "node:fs";

import { describe, expect, it } from "vitest";

import { NO_DIALOG, defaultMidiDialog, type MidiDialog, type MidiDialogKind } from "./midiDialogs";

const KINDS: readonly MidiDialogKind[] = [
    "newClip",
    "settings",
    "quantize",
    "transpose",
    "legato",
    "humanize",
    "velocity",
    "timeStretch",
    "resetSettings",
    "commandPalette",
    "chord",
    "pitchSourceBake",
    /*
     * 2026-12-12 新增的三支：它们接住了被删掉的检查器的全部**可写**能力
     * （音符属性 / 内容长度 / 音高参考规则）。每一支都是"一次精确输入 = 一次提交
     * = 一个撤销步"，而不是"一边看画布一边拖"。
     */
    "noteProperties",
    "takeLength",
    "pitchSourceRules",
];

/**
 * 合并之后的两条**形状**契约：一个量只有一支对话框。
 *
 * 【为什么钉这个】三个力度对话框、两个量化对话框曾经各有自己的记忆表与校验。合并
 * 的价值不在"少三个组件"，而在"切换方式不丢参数" —— 载荷里必须同时装着三种写法
 * 的全部字段，否则切回去就空了。
 */
describe("一个量一支对话框", () => {
    it("力度对话框只有一支，方式由载荷给", () => {
        expect(defaultMidiDialog("velocity")).toEqual({
            kind: "velocity",
            mode: "set",
            value: 100,
            percent: 100,
            from: 40,
            to: 110,
            curve: "linear",
        });
        expect(KINDS as readonly string[]).not.toContain("velocityFixed");
        expect(KINDS as readonly string[]).not.toContain("velocityScale");
        expect(KINDS as readonly string[]).not.toContain("velocityRamp");
    });

    it("量化对话框只有一支，目标由载荷给", () => {
        expect(defaultMidiDialog("quantize").kind).toBe("quantize");
        expect((defaultMidiDialog("quantize") as { target: string }).target).toBe("grid");
        expect(KINDS as readonly string[]).not.toContain("quantizeToScale");
    });
});

describe("defaultMidiDialog", () => {
    it("每一种 kind 都返回同名的那一支", () => {
        for (const kind of KINDS) {
            expect(defaultMidiDialog(kind).kind).toBe(kind);
        }
    });

    it("草稿默认值落在合法范围", () => {
        const quantize = defaultMidiDialog("quantize") as Extract<MidiDialog, { kind: "quantize" }>;
        expect(["grid", "scale"]).toContain(quantize.target);
        expect(["start", "end", "both"]).toContain(quantize.edge);
        expect(quantize.strength).toBeGreaterThanOrEqual(0);
        expect(quantize.strength).toBeLessThanOrEqual(100);

        const humanize = defaultMidiDialog("humanize") as Extract<MidiDialog, { kind: "humanize" }>;
        expect(humanize.velocityRange).toBeGreaterThanOrEqual(0);
        expect(humanize.velocityRange).toBeLessThanOrEqual(127);
        // 时间范围是**网格步长的百分比**（I32），不是毫秒。
        expect(humanize.timingPercent).toBeGreaterThanOrEqual(0);
        expect(humanize.timingPercent).toBeLessThanOrEqual(100);

        const velocity = defaultMidiDialog("velocity") as Extract<MidiDialog, { kind: "velocity" }>;
        expect(velocity.value).toBeGreaterThanOrEqual(0);
        expect(velocity.value).toBeLessThanOrEqual(127);
        expect(velocity.percent).toBeGreaterThanOrEqual(10);
        expect(velocity.percent).toBeLessThanOrEqual(200);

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
/**
 * 【为什么这条在联合里】"恢复默认设置"的确认框此前是**游离的弹层**：内联在齿轮菜单里，
 * 绕过了 `MidiDialogHost` 这个唯一挂载点 —— 于是既不登记层（Esc 关不掉它却会清空
 * 选区），也让"同一时刻至多一个对话框"从结构上不成立。
 */
describe("游离对话框已经进联合", () => {
    it("resetSettings 是可打开的 kind", () => {
        expect(defaultMidiDialog("resetSettings").kind).toBe("resetSettings");
    });

    /*
     * 【这一条在 2026-12-12 反了过来】内容长度曾经**没有**对话框，理由是"同一个数
     * 已经有直接操作（标尺手柄）+ 数值输入（检查器里的常驻字段）"。检查器删除之后
     * 常驻字段没有了，而手柄拖不到"正好 8 小节" —— 于是这个数重新回到三条入口：
     * 手柄（直接操作）+ 对话框（精确输入）+ 工具条（读数），**没有一条是常驻字段**
     * （D4）。现在断言的是"它必须有对话框"，以及"它不再是一个常驻字段组件"。
     */
    it("内容长度有一个对话框（而不是一列常驻字段）", () => {
        expect(KINDS as readonly string[]).toContain("takeLength");
        const dialog = readFileSync(new URL("./MidiTakeLengthDialog.tsx", import.meta.url), "utf8");
        expect(dialog).toContain("<AppNumberField");
        expect(dialog).toContain("<AppDialog");
        // 常驻字段组件已经删除：它在检查器里住了整整一轮。
        expect(() =>
            readFileSync(new URL("./MidiTakeLengthField.tsx", import.meta.url), "utf8"),
        ).toThrow();
    });

    it("齿轮菜单不再自己挂确认框", () => {
        const menu = readFileSync(new URL("./MidiSettingsMenu.tsx", import.meta.url), "utf8");
        expect(menu).not.toContain("<AppConfirmDialog");
    });
});

/*
 * ★ 一个试听表面（I307）。
 *
 * 试听参数曾经分居两个对话框：增益 / 音色 / 复音 / 通道在一个，开关在另一个，
 * 而**通道矩阵出现了两次**。现在只有一个设置对话框，右键扬声器只是"直接落到
 * 试听那一节" —— 节名是载荷，不是第二个 kind。
 */
describe("一个试听表面", () => {
    it("联合里没有 preview 这一支", () => {
        expect(KINDS as readonly string[]).not.toContain("preview");
    });

    it("settings 的载荷可以带一个节名", () => {
        const dialog: MidiDialog = { kind: "settings", section: "sound" };
        expect(dialog.kind).toBe("settings");
        if (dialog.kind !== "settings") throw new Error("unreachable");
        expect(dialog.section).toBe("sound");
        // 不带节名 = 从头开始（齿轮菜单那条入口）。
        expect(defaultMidiDialog("settings")).toEqual({ kind: "settings" });
    });
});
