/**
 * ★ 门禁：`TimelineKernelInteractions` 上的每一个回调都必须在
 * `TimelineKernelView` 的 `stableInteractions` 里被**转发**。
 *
 * # 防的是什么
 *
 * 内核创建时只取一次交互回调集合（引用必须稳定），因此视图层维护了一份手工转发
 * 清单。漏一项的表现不是报错，而是**功能完全没反应**：宿主拿到的是 `undefined`。
 * 这条路上已经踩过两次（`onSelectClip` 新增参数、`onFadeHover`），最近一次是
 * MIDI 身份 chip 的 `onMidiChipActivate` —— 点 chip 毫无反应，而单测全绿。
 *
 * # 检查什么
 *
 * 从宿主接口里抽出全部 `onXxx` 名字，逐个断言它出现在转发块里。它不检查参数
 * 是否原样传递（那要靠行为测试），但"名字不在"是这一整类缺陷里唯一 100% 可判定的
 * 那一半。
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

const HOST_SOURCE = readFileSync(
    join("src", "components", "layout", "timeline", "kernel", "host", "timelineKernelHost.ts"),
    "utf8",
);
const VIEW_SOURCE = readFileSync(
    join("src", "components", "layout", "timeline", "kernel", "TimelineKernelView.tsx"),
    "utf8",
);

/** 抽出宿主交互接口里声明的全部回调名。 */
function hostCallbackNames(): string[] {
    const start = HOST_SOURCE.indexOf("export interface TimelineKernelInteractions");
    expect(start).toBeGreaterThanOrEqual(0);
    const end = HOST_SOURCE.indexOf("\n}", start);
    expect(end).toBeGreaterThan(start);
    const block = HOST_SOURCE.slice(start, end);
    const names = new Set<string>();
    for (const match of block.matchAll(/readonly (on[A-Z][A-Za-z0-9]*)\??:/g)) {
        names.add(match[1]!);
    }
    return [...names].sort();
}

/** 抽出视图层的转发块。 */
function forwardingBlock(): string {
    const start = VIEW_SOURCE.indexOf("const stableInteractions");
    expect(start).toBeGreaterThanOrEqual(0);
    const end = VIEW_SOURCE.indexOf("}),", start);
    expect(end).toBeGreaterThan(start);
    return VIEW_SOURCE.slice(start, end);
}

describe("TimelineKernelInteractions 转发清单", () => {
    it("宿主声明的每个回调都出现在 stableInteractions 里", () => {
        const names = hostCallbackNames();
        // 接口至少该有几十个回调：数量异常说明抽取规则失效，而不是"全都转发了"。
        expect(names.length).toBeGreaterThan(30);
        const block = forwardingBlock();
        const missing = names.filter((name) => !block.includes(name + ":"));
        expect(missing).toEqual([]);
    });
});
