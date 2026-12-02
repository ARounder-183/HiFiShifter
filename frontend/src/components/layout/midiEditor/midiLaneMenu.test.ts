/**
 * 控制器行菜单的**结构契约**。
 *
 * 三条硬约束：
 * 1. 菜单里**没有「隐藏」** —— 显隐是工具条按钮左键的事，不是一种 lane；
 * 2. 控制器清单是**完整的 0–127**（分四页），不是"四个常用号"；
 * 3. "只读"标注只在**往返能力位**为 partial 时出现 —— 可写时出现"只读"就是谎报。
 */
import { describe, expect, it, vi } from "vitest";

import { buildMidiLaneMenu, type MidiLaneMenuActions } from "./midiLaneMenu";
import type { MessageKey } from "../../../i18n/messages";
import type { ExpressionRoundTrip } from "../../../features/midiEditor/types";

/** 一份最小词表：只用来确认"哪一项是哪一项"，不测文案。 */
const t = (key: MessageKey): string => String(key);
/** 模板文案：把占位符按名字替换（与真实实现同一个契约）。 */
const tVars = (key: MessageKey, vars: Record<string, string | number>): string =>
    String(key).replace(/\{(\w+)\}/g, (_match, name: string) => String(vars[name] ?? ""));

function actions(): MidiLaneMenuActions {
    return {
        setLane: vi.fn(),
        setExpressionKind: vi.fn(),
        setExpressionController: vi.fn(),
        setExpressionChannel: vi.fn(),
    };
}

function build(
    lane: "velocity" | "expression" = "velocity",
    expressionRoundTrip: ExpressionRoundTrip = "full",
) {
    return buildMidiLaneMenu(
        {
            lane,
            expressionKind: "pitch_bend",
            expressionController: 1,
            expressionChannel: null,
            expressionRoundTrip,
            t,
            tVars,
        },
        actions(),
    );
}

describe("控制器行菜单", () => {
    it('没有「隐藏」项，也没有任何一种 "none" lane', () => {
        const keys = build().map((item) => item.key);
        expect(keys).not.toContain("lane-none");
        expect(keys).toEqual(["lane-velocity", "lane-expression"]);
        expect(JSON.stringify(build())).not.toContain("midi_lane_none");
    });

    it("力度是单选，且当前 lane 被勾选", () => {
        expect(build("velocity")[0]!.checked).toBe(true);
        expect(build("expression")[0]!.checked).toBe(false);
    });

    it("控制器子菜单：弯音 + 四页 0–127 + 通道，可写时**没有**只读标注", () => {
        const items = build()[1]!.items ?? [];
        const pages = items.filter((item) => item.key.startsWith("lane-cc-page-"));
        expect(pages.map((item) => item.key)).toEqual([
            "lane-cc-page-0",
            "lane-cc-page-32",
            "lane-cc-page-64",
            "lane-cc-page-96",
        ]);
        // 四页合起来正好 128 个控制器，一个不少、一个不重。
        const controllers = pages.flatMap((page) => page.items ?? []);
        expect(controllers).toHaveLength(128);
        expect(new Set(controllers.map((item) => item.key)).size).toBe(128);
        // 可写时不应出现任何只读标注。
        expect(items.every((item) => item.hint === undefined)).toBe(true);
    });

    it("往返能力位为 partial 时，弯音与每个 CC 都标出只读原因", () => {
        const items = build("expression", "notesAndControllersOnly")[1]!.items ?? [];
        const selectable = items.filter((item) => item.radio === true);
        expect(selectable.length).toBeGreaterThan(0);
        for (const item of selectable) {
            expect(item.hint, item.key).toBe("midi_lane_roundtrip_partial");
        }
    });

    it("选控制器项 = 切 lane + 设源（一次点击完成两件事）", () => {
        const act = actions();
        const items = buildMidiLaneMenu(
            {
                lane: "velocity",
                expressionKind: "pitch_bend",
                expressionController: 1,
                expressionChannel: null,
                expressionRoundTrip: "full",
                t,
                tVars,
            },
            act,
        );
        const page = items[1]!.items!.find((item) => item.key === "lane-cc-page-0")!;
        const cc11 = page.items!.find((item) => item.key === "lane-cc-11")!;
        cc11.onSelect?.();
        expect(act.setExpressionKind).toHaveBeenCalledWith("cc");
        expect(act.setExpressionController).toHaveBeenCalledWith(11);
        expect(act.setLane).toHaveBeenCalledWith("expression");
    });

    it("通道子菜单是「全部 + 16 个通道」", () => {
        const items = build()[1]!.items!;
        const channel = items.find((item) => item.key === "lane-channel")!;
        expect(channel.items).toHaveLength(17);
        expect(channel.items![0]!.checked).toBe(true);
    });
});
