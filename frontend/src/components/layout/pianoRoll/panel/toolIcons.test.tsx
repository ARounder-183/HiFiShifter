/**
 * 工具图标注册表的门禁。
 *
 * 【为什么图标唯一性要靠测试，而不是靠命名规范】"这枚图标长什么样"是**像素事实**，
 * 命名规范管不到像素。一条 `outerHTML` 两两不等的断言可以在**零人力**的前提下拦住
 * "复制粘贴一个图标改个名" —— 而本轮报告 2 正是这样发生的：「MIDI 吸附」直接复用了
 * 「半音吸附」的阶梯图，菜单里两项的图形逐像素相同，只有文字能区分。
 *
 * 【本文件钉住四件事】
 *   1. 每枚图标都把自己的名字写进 DOM（`data-tool-icon`）—— 否则"这是哪枚图标"
 *      只能靠猜，浏览器验收与排查都无从下手；
 *   2. 两两不等 —— 像素事实；
 *   3. 每枚图标都有真实消费者 —— 注册表不许空转（与 barrel 导出同一条纪律）；
 *   4. 三种吸附模式各有一枚不同的图标 —— 报告 2 的直接判据。
 */
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import type { ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, test } from "vitest";

import { snapIconFor, TOOL_ICONS, type ToolIconName } from "./toolIcons";

const REGISTRY_FILE = join("src", "components", "layout", "pianoRoll", "panel", "toolIcons.tsx");
const NAMES = Object.keys(TOOL_ICONS) as ToolIconName[];

/** 去空白、合并相邻标签：只比较**形状**，不比较源码里的缩进。 */
function normalize(markup: string): string {
    return markup.replace(/\s+/g, " ").replace(/>\s+</g, "><").trim();
}

function markupOf(name: ToolIconName): string {
    const draw = TOOL_ICONS[name] as () => ReactElement;
    return normalize(renderToStaticMarkup(draw()));
}

function walk(dir: string, out: string[] = []): string[] {
    for (const entry of readdirSync(dir)) {
        const full = join(dir, entry);
        if (statSync(full).isDirectory()) {
            if (entry !== "node_modules") walk(full, out);
        } else if (/\.tsx?$/.test(entry)) {
            out.push(full);
        }
    }
    return out;
}

test("每枚图标都把自己的名字写进 DOM", () => {
    expect(NAMES.length, "注册表是空的，正则/导出已失效").toBeGreaterThan(8);
    for (const name of NAMES) {
        expect(markupOf(name), `${name} 的 data-tool-icon 与注册表键不一致`).toContain(
            `data-tool-icon="${name}"`,
        );
    }
});

test("★ 任意两枚图标的形状都不相同", () => {
    /*
     * 逐对比较而不是"放进 Set 看长度"：失败信息要说清**是哪两枚**撞了，否则下一个人
     * 只知道"有重复"，还得自己二分。
     */
    const clashes: string[] = [];
    for (let i = 0; i < NAMES.length; i += 1) {
        for (let j = i + 1; j < NAMES.length; j += 1) {
            const a = NAMES[i]!;
            const b = NAMES[j]!;
            if (markupOf(a) === markupOf(b)) clashes.push(`${a} 与 ${b}`);
        }
    }
    expect(clashes, "以下图标逐像素相同 —— 菜单里只能靠文字区分它们").toEqual([]);
});

test("★ MIDI 吸附是全仓唯一带椭圆的工具图标（它的形状语义）", () => {
    /*
     * "把音高吸到片段里已有的音符上"画的是**音符**：椭圆符头 + 符干 + 符尾 + 对齐虚线。
     * 阶梯是折线、音阶是矩形、颤音是正弦、直线是斜线、块选择是直角矩形、
     * 参数块常显是横条 —— 椭圆只有这一个。这条把设计意图钉成可执行的判据：
     * 以后谁再画一枚带椭圆的图标，必须同时回答"它和音符怎么区分"。
     */
    const withEllipse = NAMES.filter((name) => markupOf(name).includes("<ellipse"));
    expect(withEllipse).toEqual(["snapMidiNote"]);
});

test("三种吸附模式各有一枚不同的图标名", () => {
    const names = [snapIconFor("semitone"), snapIconFor("scale"), snapIconFor("midi_note")];
    expect(new Set(names).size, "两个模式落到了同一枚图标上").toBe(3);
    expect(names).toEqual(["snapSemitone", "snapScale", "snapMidiNote"]);
});

test("参数块常显的两态共用同一份几何（切换时轮廓不跳）", () => {
    const solid = normalize(renderToStaticMarkup(TOOL_ICONS.paramBlocksAlwaysShow(true)));
    const outline = normalize(renderToStaticMarkup(TOOL_ICONS.paramBlocksAlwaysShow(false)));
    expect(solid).not.toBe(outline);
    // 三条横条的位置与尺寸逐字相同：只有填充方式不同。
    const rects = (markup: string): string[] => markup.match(/<rect[^>]*>/g) ?? [];
    expect(rects(solid)).toHaveLength(3);
    expect(rects(outline)).toHaveLength(3);
    for (let index = 0; index < 3; index += 1) {
        /*
         * 只取**几何**属性，且要求前面是空白（或属性串开头）：`stroke-width` 的
         * 尾巴也是 `width="…"`，不锚定就会把它当成尺寸比进去。
         */
        const geometry = (rect: string): string =>
            (rect.match(/(?:^|\s)(?:x|y|width|height|rx)="[^"]*"/g) ?? []).join(",");
        expect(geometry(rects(outline)[index]!)).toBe(geometry(rects(solid)[index]!));
    }
});

test("注册表里没有空转的图标（每枚都有真实消费者）", () => {
    /*
     * 判据与 barrel 导出的"采用率"同源：只在**别的文件**里出现的引用才算消费者。
     * 注册表自己内部的 `TOOL_ICONS.x`（`drawToolIconFor` 那张分派表）不算 ——
     * 否则这条门禁永远为真。
     */
    const sources = walk("src")
        .filter((file) => file !== REGISTRY_FILE && !/\.test\.tsx?$/.test(file))
        .map((file) => readFileSync(file, "utf8"));
    const orphans = NAMES.filter(
        (name) => !sources.some((source) => source.includes(`TOOL_ICONS.${name}`)),
    );
    expect(orphans, "以下图标没有任何消费者 —— 注册表在空转，删掉或接上：").toEqual([]);
});
