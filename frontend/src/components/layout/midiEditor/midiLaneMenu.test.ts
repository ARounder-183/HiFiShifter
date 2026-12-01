/**
 * 控制器行菜单的**结构契约**（用户报告的第 6 条）。
 *
 * 两条硬约束：
 * 1. 菜单里**没有「隐藏」** —— 显隐是工具条按钮左键的事，不是一种 lane；
 * 2. 只读的控制器项**在点击之前**就标出来（`hint`），用户不必点一次才知道改不了。
 */
import { describe, expect, it, vi } from "vitest";

import { buildMidiLaneMenu, MIDI_LANE_CONTROLLERS, type MidiLaneMenuActions } from "./midiLaneMenu";
import type { MessageKey } from "../../../i18n/messages";

/** 一份最小词表：只用来确认"哪一项是哪一项"，不测文案。 */
const t = (key: MessageKey): string => String(key);

function actions(): MidiLaneMenuActions {
    return {
        setLane: vi.fn(),
        setExpressionKind: vi.fn(),
        setExpressionController: vi.fn(),
        setExpressionChannel: vi.fn(),
    };
}

function build(lane: "velocity" | "expression" = "velocity") {
    return buildMidiLaneMenu(
        { lane, expressionKind: "pitch_bend", expressionController: 1, expressionChannel: null, t },
        actions(),
    );
}

describe("控制器行菜单", () => {
    it('没有「隐藏」项，也没有任何一种 "none" lane', () => {
        const keys = build().map((item) => item.key);
        expect(keys).not.toContain("lane-none");
        expect(keys).toEqual(["lane-velocity", "lane-expression"]);
        // 显隐归按钮左键管：菜单里出现"隐藏"就说明两件事又混回一个入口了。
        expect(JSON.stringify(build())).not.toContain("midi_lane_none");
    });

    it("力度是单选，且当前 lane 被勾选", () => {
        const velocity = build("velocity")[0]!;
        expect(velocity.radio).toBe(true);
        expect(velocity.checked).toBe(true);
        const expression = build("expression")[0]!;
        expect(expression.checked).toBe(false);
    });

    it("控制器子菜单：弯音 + 四个常用 CC + 通道，且全部标了「只读」", () => {
        const expression = build()[1]!;
        const items = expression.items ?? [];
        const selectable = items.filter((item) => !item.heading && !item.items);
        expect(selectable.map((item) => item.key)).toEqual([
            "lane-pitch-bend",
            ...MIDI_LANE_CONTROLLERS.map((controller) => "lane-cc-" + String(controller)),
        ]);
        for (const item of selectable) {
            expect(item.hint, item.key).toBe("midi_readonly_host");
            expect(item.radio).toBe(true);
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
                t,
            },
            act,
        );
        const cc11 = items[1]!.items!.find((item) => item.key === "lane-cc-11")!;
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
