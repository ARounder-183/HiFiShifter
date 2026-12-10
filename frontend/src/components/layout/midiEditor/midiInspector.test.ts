/**
 * 卷帘右轨的**几何常量**与通道试听文案的**模板化**契约（node，无 DOM）。
 *
 * # 为什么值得单独钉一遍
 *
 * 两件事看着都微不足道，但它们各自对应一类"只在运行时才露馅"的缺陷：
 *
 * 1. **宽度字面量写两遍**。检查器右轨的宽度此前在 `MidiEditorArea`（塞进
 *    `--midi-inspector-w`）和 `MidiNoteInspectorRail`（`width` 兜底值）
 *    各写了一遍字符串。两份必须逐字符相同，否则竖直滚动条的左偏移和右轨的
 *    实际宽度对不上 —— 滚动条被右轨盖住一截，只在某个面板宽度下才看得见。
 *    这类"两份字面量必须相等"的约定，评审抓不住，只能靠测试。
 *
 * 2. **三段信息靠字符串拼接**。通道按钮的提示是"功能名 · 新音符通道 · 当前掩码"
 *    三段拼起来的。旧写法用 `+ " · " +` 手拼，中文能看，日语/韩语一翻译就塌
 *    （分隔符和语序都不是通用的）。现在走 `{base}` / `{channels}` 两个模板键，
 *    本文件钉住"占位符还在"——翻译时把占位符删掉是词典门禁唯一抓不到的那类
 *    回归。
 */
import { readFileSync } from "node:fs";

import { describe, expect, it } from "vitest";

import { messages } from "../../../i18n/messages";
import { MIDI_INSPECTOR_WIDTH_CSS } from "./midiInspector";

const read = (file: string): string => readFileSync(new URL(file, import.meta.url), "utf8");

describe("MIDI_INSPECTOR_WIDTH_CSS", () => {
    it("是 min(绝对上限, 相对上限) 的形状", () => {
        // 两条约束同时存在：太窄标签折行，太宽把卷帘挤没。
        // 写成 min() 而不是固定 px，窄面板才会自动退让。
        const match = /^min\(\s*(\d+)px\s*,\s*(\d+)%\s*\)$/.exec(MIDI_INSPECTOR_WIDTH_CSS);
        expect(match, `宽度必须是 min(<px>, <pct>)：${MIDI_INSPECTOR_WIDTH_CSS}`).not.toBeNull();
        const px = Number(match![1]);
        const percent = Number(match![2]);
        // "标签 + 输入框"两列在 200px 以下必然折行；360px 以上在 480px 的面板里
        // 会把卷帘挤到看不见。
        expect(px).toBeGreaterThanOrEqual(200);
        expect(px).toBeLessThanOrEqual(360);
        // 相对上限必须真的"更保守"才有意义：100% 等于没写。
        expect(percent).toBeGreaterThan(0);
        expect(percent).toBeLessThan(100);
    });

    it("两个消费方都引用常量，没有第二份字面量", () => {
        const area = read("./MidiEditorArea.tsx");
        const rail = read("./MidiNoteInspectorRail.tsx");
        for (const [name, source] of [
            ["MidiEditorArea", area],
            ["MidiNoteInspectorRail", rail],
        ] as const) {
            expect(source, `${name} 没有引用常量`).toContain("MIDI_INSPECTOR_WIDTH_CSS");
            // 字面量本身绝不能再出现 —— 一旦出现就意味着又有人复制了一份。
            expect(source, `${name} 仍在写死宽度`).not.toContain(MIDI_INSPECTOR_WIDTH_CSS);
        }
        // 变量名两侧都要用到：容器写变量，右轨读变量。
        expect(area).toContain("--midi-inspector-w");
        expect(rail).toContain("--midi-inspector-w");
    });

    it("除常量模块外没有第三处硬编码同一个宽度", () => {
        const sources = [
            "./MidiEditorArea.tsx",
            "./MidiNoteInspectorRail.tsx",
            "./MidiRollVerticalScrollbar.tsx",
            "./MidiEditorPanel.tsx",
        ];
        for (const file of sources) {
            let text: string;
            try {
                text = read(file);
            } catch {
                // 文件不存在（例如滚动条被改名）时跳过：本用例只负责"存在的文件别写死"。
                continue;
            }
            const literal = /min\(\s*300px\s*,\s*70%\s*\)/.exec(text);
            expect(literal, `${file} 里还有一份 min(300px, 70%) 字面量`).toBeNull();
        }
    });
});

describe("通道试听文案走模板而不是拼接", () => {
    const locales = Object.keys(messages) as (keyof typeof messages)[];

    it("五语系都保留 {channels} 占位符", () => {
        expect(locales.length).toBe(5);
        for (const locale of locales) {
            const dict = messages[locale] as unknown as Record<string, string>;
            expect(dict.midi_monitor_channels_active, `${String(locale)} 缺键`).toBeDefined();
            expect(
                dict.midi_monitor_channels_active,
                `${String(locale)} 丢了 {channels}`,
            ).toContain("{channels}");
        }
    });

    it("外层拼装键同时保留 {base} 与 {channels}", () => {
        for (const locale of locales) {
            const dict = messages[locale] as unknown as Record<string, string>;
            const template = dict.midi_channel_tooltip_active;
            expect(template, `${String(locale)} 缺键`).toBeDefined();
            expect(template, `${String(locale)} 丢了 {base}`).toContain("{base}");
            expect(template, `${String(locale)} 丢了 {channels}`).toContain("{channels}");
        }
    });

    it("工具栏用 tVars 传入通道列表，没有手拼分隔符", () => {
        const toolbar = read("./MidiEditorToolbar.tsx");
        expect(toolbar).toContain('tVars("midi_monitor_channels_active"');
        expect(toolbar).toContain('tVars("midi_channel_tooltip_active"');
        // 手拼的典型形状：base + " · " + ...；分隔符属于语系，不属于代码。
        expect(toolbar).not.toMatch(/channelTooltipBase\s*\+/);
    });
});
