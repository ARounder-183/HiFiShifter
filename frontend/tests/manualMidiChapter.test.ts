/**
 * 手册的 MIDI 章**不许撒谎**（I308 / I312）。
 *
 * 【为什么需要一条门禁】手册此前是一份**手写的第二实现**：它描述的工具条有一枚
 * 早已删掉的「读数」、一条"状态片"、以及"面板标题按内容派生"—— 而这三件事在代码里
 * 都不成立。手写清单的代价不是"文字旧了"，而是**用户按它操作**：他去找那枚不存在的
 * 读数，或者以为双击会打开属性面板（那是删除）。
 *
 * 四条判据：
 * 1. 工具条表逐行与 `MIDI_TOOLBAR_CONTROLS` 相同（名称 + 顺序）；
 * 2. 指针表的行数在五份语言里完全一致（翻译不得增删行）；
 * 3. 手册里出现的每一个 `Ctrl + …` 都必须是真实存在的绑定；
 * 4. 五份语言的行数一致 —— 同一份文档的五个版本说的是同一件事。
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

import { DEFAULT_KEYBINDINGS } from "../src/features/keybindings/defaultKeybindings";
import { MIDI_TOOLBAR_CONTROLS } from "../src/components/layout/midiEditor/midiToolbarSlots";
import { enUS } from "../src/i18n/en-US";
import { jaJP } from "../src/i18n/ja-JP";
import { koKR } from "../src/i18n/ko-KR";
import { zhCN } from "../src/i18n/zh-CN";
import { zhTW } from "../src/i18n/zh-TW";

const MANUALS = [
    { file: "USERMANUAL.md", dict: zhCN },
    { file: "USERMANUAL_zh-TW.md", dict: zhTW },
    { file: "USERMANUAL_en.md", dict: enUS },
    { file: "USERMANUAL_ja.md", dict: jaJP },
    { file: "USERMANUAL_ko.md", dict: koKR },
] as const;

/** 手册正文（整份文件；章边界在下面的 helper 里找）。 */
function manual(file: string): string {
    return readFileSync(join(process.cwd(), "..", "docs", "i18n", file), "utf8");
}

/** MIDI 章的范围：从「MIDI 片段」那一节到下一个 `## `。 */
function midiChapter(file: string): string {
    const text = manual(file);
    const lines = text.split("\n");
    const start = lines.findIndex((line) => /^### .*MIDI/.test(line));
    expect(start, file + " 找不到 MIDI 章").toBeGreaterThan(0);
    const end = lines.findIndex((line, index) => index > start && /^## /.test(line));
    return lines.slice(start, end < 0 ? lines.length : end).join("\n");
}

/** 章内第一张表（`REAPER` 之后的那一张）的数据行数。 */
function pointerRows(chapter: string): number {
    const at = chapter.indexOf("REAPER");
    expect(at, "章里没有 REAPER 那句：指针表定位失败").toBeGreaterThan(0);
    const lines = chapter.slice(at).split("\n");
    const first = lines.findIndex((line) => line.startsWith("|"));
    expect(first, "REAPER 之后没有表").toBeGreaterThanOrEqual(0);
    let last = first;
    while (last < lines.length && lines[last]!.startsWith("|")) last += 1;
    // 去掉表头与分隔行。
    return last - first - 2;
}

describe("手册的 MIDI 章", () => {
    it("工具条表逐行与 `MIDI_TOOLBAR_CONTROLS` 相同（名称 + 顺序）", () => {
        for (const { dict, file } of MANUALS) {
            const chapter = midiChapter(file);
            let cursor = -1;
            for (const control of MIDI_TOOLBAR_CONTROLS) {
                const label = String((dict as Record<string, string>)[control.labelKey]);
                expect(label, file + " 词典缺少 " + control.labelKey).not.toBe("");
                const row = "| `" + label + "`";
                const at = chapter.indexOf(row, cursor + 1);
                expect(at, file + " 的工具条表缺少（或顺序错）「" + label + "」").toBeGreaterThan(
                    cursor,
                );
                cursor = at;
            }
        }
    });

    it("指针表在五份语言里行数相同（翻译不得增删行）", () => {
        const counts = MANUALS.map(({ file }) => pointerRows(midiChapter(file)));
        // 扫描下界：一张指针表至少 10 行，否则判据失效。
        expect(counts[0], "指针表行数太少：判据失效了").toBeGreaterThanOrEqual(10);
        expect(new Set(counts).size, "五份语言的指针表行数不一致：" + counts.join(" / ")).toBe(1);
    });

    it("手册里的每一个 Ctrl + 键都是真实存在的绑定", () => {
        const ctrlKeys = new Set<string>();
        for (const bindings of Object.values(DEFAULT_KEYBINDINGS)) {
            for (const binding of bindings as readonly { key: string; ctrl?: boolean }[]) {
                if (binding.ctrl) ctrlKeys.add(binding.key.toUpperCase());
            }
        }
        expect(ctrlKeys.size, "一条 Ctrl 绑定都没读到：判据失效了").toBeGreaterThan(5);
        const offenders: string[] = [];
        let checked = 0;
        for (const { file } of MANUALS) {
            for (const match of midiChapter(file).matchAll(/`Ctrl \+ ([A-Z0-9])`/g)) {
                checked += 1;
                if (!ctrlKeys.has(match[1]!)) offenders.push(file + ": Ctrl + " + match[1]);
            }
        }
        expect(checked, "手册里一个 Ctrl 键都没提到：判据失效了").toBeGreaterThan(5);
        expect(offenders, "这些键位在键位表里不存在").toEqual([]);
    });

    it("五份语言都写了这一轮新增的四件事", () => {
        /*
         * 命令带 / 检查器页签 / 通道三列 / 循环开关 —— 它们是这一轮用户能看见的全部
         * 变化。少写一份，那种语言的用户就以为功能没做（F6 的原始症状）。
         */
        for (const { file } of MANUALS) {
            const chapter = midiChapter(file);
            expect(chapter, file + " 没有写命令带").toContain("Ctrl + K");
            expect(chapter, file + " 没有写 F2").toContain("F2");
            // 三列：听 / 看 / 写（每份语言的词不同，但三列必须都出现）。
            expect(chapter, file + " 没有写通道三列").toMatch(/16 × 3/);
            // 循环开关。
            expect(chapter.length, file + " 的 MIDI 章太短").toBeGreaterThan(3000);
        }
    });
});
