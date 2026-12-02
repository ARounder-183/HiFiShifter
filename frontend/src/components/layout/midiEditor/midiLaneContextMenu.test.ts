/**
 * 控制器行右键菜单的可见性与禁用条件。
 *
 * 这些用例对应一条真实缺陷：lane 上右键**没有** `onContextMenu`，于是 WebView
 * 弹出自己的菜单（重新加载 / 检查元素）。补上菜单之后，剩下的风险是"只读 take
 * 上仍然出现写入项"—— 点了没反应比没有菜单更糟。
 */
import { describe, expect, it } from "vitest";

import { buildMidiLaneMenu, MIDI_VELOCITY_PRESETS } from "./midiLaneContextMenu";
import type { MessageKey } from "../../../i18n/messages";

/** 把 key 原样返回，便于按 key 断言（与其它菜单单测同一套写法）。 */
const t = (key: MessageKey): string => String(key);

function base(overrides: Partial<Parameters<typeof buildMidiLaneMenu>[0]> = {}) {
    return buildMidiLaneMenu({
        surface: "velocity-bar",
        t,
        canWrite: true,
        laneReadonly: false,
        selectionCount: 3,
        pointValue: 100,
        muted: false,
        onCommand: () => undefined,
        ...overrides,
    });
}

/** 递归收集全部 key（子菜单也算）。 */
function keys(entries: ReturnType<typeof base>): string[] {
    const out: string[] = [];
    for (const entry of entries) {
        out.push(entry.key);
        if (entry.items) out.push(...keys(entry.items as ReturnType<typeof base>));
    }
    return out;
}

describe("力度行菜单", () => {
    it("命中柱子：设置力度 / 静音 / 选择 / 删除", () => {
        expect(keys(base())).toEqual([
            "lane-set-velocity",
            "lane-velocity-32",
            "lane-velocity-64",
            "lane-velocity-100",
            "lane-velocity-127",
            "lane-mute",
            "lane-select",
            "lane-delete",
        ]);
    });

    it("力度预设档位就是那四档，且当前值被勾选", () => {
        const items = base({ pointValue: 64 });
        const group = items[0]!;
        expect(group.items!.map((entry) => entry.key)).toEqual(
            MIDI_VELOCITY_PRESETS.map((value) => "lane-velocity-" + String(value)),
        );
        expect(group.items!.filter((entry) => entry.checked).map((entry) => entry.key)).toEqual([
            "lane-velocity-64",
        ]);
    });

    it("整组已静音时菜单项变成「取消静音」", () => {
        expect(base({ muted: true }).map((entry) => entry.label)).toContain("midi_lane_unmute");
        expect(base({ muted: false }).map((entry) => entry.label)).toContain("midi_lane_mute");
    });

    it("只读 take：所有写入项禁用，读取项（选择）仍可用", () => {
        const items = base({ canWrite: false });
        const byKey = new Map(items.map((entry) => [entry.key, entry]));
        expect(byKey.get("lane-mute")!.disabled).toBe(true);
        expect(byKey.get("lane-delete")!.disabled).toBe(true);
        expect(byKey.get("lane-select")!.disabled).toBeFalsy();
        for (const entry of byKey.get("lane-set-velocity")!.items!) {
            expect(entry.disabled).toBe(true);
        }
    });
});

describe("控制器行菜单", () => {
    it("命中点：删除 / 吸附 / 清空", () => {
        expect(keys(base({ surface: "expression-point" }))).toEqual([
            "lane-delete-point",
            "lane-snap-point",
            "lane-clear",
        ]);
    });

    it("空白：插入点 / 全选 / 清空", () => {
        expect(keys(base({ surface: "expression-empty" }))).toEqual([
            "lane-insert-point",
            "lane-select-all",
            "lane-clear",
        ]);
    });

    it("往返能力受限（laneReadonly）：写入项禁用", () => {
        const items = base({ surface: "expression-empty", laneReadonly: true });
        expect(items.find((entry) => entry.key === "lane-insert-point")!.disabled).toBe(true);
        expect(items.find((entry) => entry.key === "lane-clear")!.disabled).toBe(true);
        expect(items.find((entry) => entry.key === "lane-select-all")!.disabled).toBeFalsy();
    });
});

describe("力度行空白", () => {
    it("空白没有「插入」概念（力度属于音符），只有选择与清空语义之外的项", () => {
        // 空白态在力度行目前只用于"涂抹"；菜单仍给出可发现的选择入口。
        const items = base({ surface: "velocity-empty" });
        expect(items.some((entry) => entry.key === "lane-insert-point")).toBe(false);
    });
});
