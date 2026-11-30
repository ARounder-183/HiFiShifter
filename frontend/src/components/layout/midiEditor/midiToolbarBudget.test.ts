/**
 * 工具条的**宽度预算**（480px 最小面板宽度）。
 *
 * # 为什么这条测试算数而不是量 DOM
 *
 * 宽度预算的输入是"按钮盒 + 间距 + 文字宽度"，其中只有文字宽度依赖字体与语言。
 * 在 jsdom 里量出来的宽度恒为 0（没有排版引擎），量不到任何东西；而真实浏览器
 * 的宽度又会随字体版本漂移。因此这里把**结构常量**（24px 按钮、4px 间距、9px
 * 分隔线、16px 内边距）与**文字宽度估计**分开：常量必须与源码一致，估计只用于
 * 给出量级。真正的像素断言在浏览器门禁里（见设计文档 §12.3）。
 *
 * # 这条测试要回答的问题
 *
 * "删掉「⋯」之后，480px 还放得下吗？" —— 答案是：tier 0 在中文下放得下，
 * 其余语言最坏由 tier 1（读数让位）兜住。因此**不需要任何溢出菜单**。
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

import { MIDI_TOOLBAR_MAX_TIER, MIDI_TOOLBAR_SLOTS } from "./midiToolbarSlots";

const MIDI_DIR = join("src", "components", "layout", "midiEditor");

function midiSource(name: string): string {
    return readFileSync(join(MIDI_DIR, name), "utf8");
}

/** AppIconButton 的盒子（size="md" = 24px）。 */
const ICON_BUTTON_PX = 24;
/** 工具条的 gap="1"。 */
const GAP_PX = 4;
/** AppToolbarSeparator：1px 线 + 左右各 4px 外边距。 */
const SEPARATOR_PX = 1 + 4 * 2;
/** 网格下拉：minWidth 64 + 触发器内边距。 */
const GRID_SELECT_PX = 76;
/** 工具条左右内边距（px-2）。 */
const TOOLBAR_PADDING_PX = 8 * 2;
/** 最小面板宽度。 */
const MIN_PANEL_PX = 480;

/**
 * 读数的文字宽度估计（CSS px，11px system-ui）。
 *
 * 中文 "8 个音符" / "已选 3 / 8" 约 90–110px；日韩的同义串更长（"8 ノート" /
 * "8개 노트"），最坏约 120px。数字部分用 SlotText 的定宽槽位，因此位数变化不会
 * 让这个估计漂移。
 */
const READOUT_PX: Record<string, number> = {
    "zh-CN": 110,
    "zh-TW": 110,
    "en-US": 116,
    "ja-JP": 120,
    "ko-KR": 120,
};

/** 左簇（传输 3 + 分隔线 + 工具 3 + 分隔线 + 网格 + 控制器行）。 */
function leftClusterPx(): number {
    const transport = ICON_BUTTON_PX * 3;
    const tools = ICON_BUTTON_PX * 3 + GAP_PX * 2;
    const children = [transport, SEPARATOR_PX, tools, SEPARATOR_PX, GRID_SELECT_PX, ICON_BUTTON_PX];
    return children.reduce((sum, width) => sum + width, 0) + GAP_PX * (children.length - 1);
}

/** 右簇：读数（可让位）+ 试听 + 试听通道。 */
function rightClusterPx(readoutPx: number): number {
    return readoutPx + ICON_BUTTON_PX * 2 + GAP_PX * 2;
}

describe("工具条宽度预算", () => {
    it("★ 结构常量与源码一致（改一处就要改这里）", () => {
        const toolbar = midiSource("MidiEditorToolbar.tsx");
        // 网格下拉的最小宽度。
        expect(toolbar).toContain("minWidth={64}");
        // 分隔线高度 18（与参数编辑器的竖线同高）。
        expect(toolbar).toContain("AppToolbarSeparator height={18}");
        // 按钮一律走 AppIconButton / TransportIconButton（24px 盒）。
        expect(toolbar).toContain("AppIconButton");
        expect(toolbar).toContain("TransportIconButton");
    });

    it("★ tier 1（读数让位）在五种语言下都放得下 480px", () => {
        const width = leftClusterPx() + rightClusterPx(0) + TOOLBAR_PADDING_PX;
        for (const [locale, readout] of Object.entries(READOUT_PX)) {
            // tier 1 = 读数隐藏，右簇只剩两枚图标。
            expect(width, locale + " tier1=" + String(width)).toBeLessThanOrEqual(MIN_PANEL_PX);
            expect(readout).toBeGreaterThan(0);
        }
        expect(width).toBeLessThanOrEqual(MIN_PANEL_PX);
    });

    it("★ tier 0 在中文下放得下 480px", () => {
        const width = leftClusterPx() + rightClusterPx(READOUT_PX["zh-CN"]!) + TOOLBAR_PADDING_PX;
        expect(width).toBeLessThanOrEqual(MIN_PANEL_PX);
    });

    it("★ 日语/韩语的最坏情况由读数让位兜住（不是靠溢出菜单）", () => {
        const worst = leftClusterPx() + rightClusterPx(READOUT_PX["ja-JP"]!) + TOOLBAR_PADDING_PX;
        // tier 0 可能超出，但 tier 1 一定放得下 —— 这就是为什么只保留一级让位。
        const tier1 = leftClusterPx() + rightClusterPx(0) + TOOLBAR_PADDING_PX;
        expect(tier1).toBeLessThan(worst);
        expect(tier1).toBeLessThanOrEqual(MIN_PANEL_PX);
    });

    it("★ 层级表里没有「溢出菜单」这一级", () => {
        expect(Object.keys(MIDI_TOOLBAR_SLOTS)).toEqual(["readout"]);
        expect(MIDI_TOOLBAR_MAX_TIER).toBe(1);
    });
});
