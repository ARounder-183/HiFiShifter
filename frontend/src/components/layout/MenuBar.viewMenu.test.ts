/**
 * 「视图」菜单的结构约束（用户反馈的两个冗余入口 + 顶部孤立分隔线）。
 *
 * 与 MenuBar.optionsMenu.test.ts 同一手法：MenuBar 没有测试宿主（2000+ 行、二十多个
 * 来自 App 的回调），来源级断言足以锁住"条目顺序 / 冗余项 / 前导分隔线"这三件事。
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test } from "vitest";

const source = readFileSync(join("src", "components", "layout", "MenuBar.tsx"), "utf8");

const viewStart = source.indexOf("const viewMenuItems");
const viewEnd = source.indexOf("];", viewStart);
const viewBlock = source.slice(viewStart, viewEnd);

test("视图菜单里「命令带」放在「布局」之后，且不再带前导分隔线", () => {
    // dockLayoutItems 依次产出「窗口」与「布局」；命令带必须排在它们之后。
    const dockAt = viewBlock.indexOf("...dockLayoutItems");
    const paletteAt = viewBlock.indexOf('key: "view-command-palette"');
    expect(dockAt).toBeGreaterThanOrEqual(0);
    expect(paletteAt).toBeGreaterThan(dockAt);

    // 顶部那条孤立分隔线来自该条的 separatorBefore —— 移除后顶端不再有分隔线。
    const paletteBlock = viewBlock.slice(paletteAt, paletteAt + 300);
    expect(paletteBlock).not.toContain("separatorBefore");
});

test("视图一级菜单不再重复「参数编辑器」「MIDI 编辑器」（已在「窗口」二级菜单）", () => {
    expect(viewBlock).not.toContain('key: "view-param-editor"');
    expect(viewBlock).not.toContain('key: "view-midi-editor"');
});
