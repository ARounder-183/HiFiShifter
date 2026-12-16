/**
 * 行栈菜单的**结构契约**。
 *
 * 四条硬约束：
 * 1. 菜单里**没有「隐藏」**作为单选组 —— 显隐是工具条按钮左键的事，菜单里只有一条
 *    显式勾选项；
 * 2. 控制器清单是**完整的 0–127**（分四页），不是"四个常用号"；
 * 3. "只读"标注只在**往返能力位**为 partial 时出现 —— 可写时出现"只读"就是谎报；
 * 4. 已经加进行栈的源**不能再加一次**（同一份数据画两遍只会让人以为它有两份）。
 */
import { describe, expect, it, vi } from "vitest";

import { buildMidiLaneStackMenu } from "./midiLaneMenu";
import { encodeLaneTarget } from "./midiCommandPayloads";
import type { MessageKey } from "../../../i18n/messages";
import type { ExpressionRoundTrip } from "../../../features/midiEditor/types";
import { DEFAULT_MIDI_LANES, type MidiLaneSpec } from "../../../features/midiEditor/lanes";

/**
 * 一份最小词表：只用来确认"哪一项是哪一项"，不测文案。
 *
 * 唯一一条真实模板是**行名 + 通道**：它把"两条 CC 11 在 CH 1 / CH 2 上"这件事
 * 变成两个不同的标签，而"标签一样"正是旧菜单无法区分的缺陷。
 */
const TEMPLATES: Partial<Record<MessageKey, string>> = {
    midi_lane_label_channel: "{lane} · CH {n}",
};
const t = (key: MessageKey): string => TEMPLATES[key] ?? String(key);
/** 模板文案：把占位符按名字替换（与真实实现同一个契约）。 */
const tVars = (key: MessageKey, vars: Record<string, string | number>): string =>
    (TEMPLATES[key] ?? String(key)).replace(/\{(\w+)\}/g, (_match, name: string) =>
        String(vars[name] ?? ""),
    );

/** 菜单只发命令：这里收所有 (命令名, 载荷) 对（I309）。 */
type RunSpy = ReturnType<typeof vi.fn<(command: string, payload?: string | number) => void>>;

function build(
    options: {
        readonly lanes?: readonly MidiLaneSpec[];
        readonly targetLaneId?: string | null;
        readonly expressionRoundTrip?: ExpressionRoundTrip;
    } = {},
) {
    const runCommand: RunSpy = vi.fn();
    const items = buildMidiLaneStackMenu({
        lanes: options.lanes ?? DEFAULT_MIDI_LANES,
        laneVisible: true,
        expressionRoundTrip: options.expressionRoundTrip ?? "full",
        targetLaneId: options.targetLaneId ?? null,
        t,
        tVars,
        runCommand,
    });
    return { items, runCommand };
}

/** 在二级子菜单里按 key 找一项（找不到就抛错，避免断言静默通过）。 */
function item(items: ReturnType<typeof build>["items"], key: string) {
    const found = items.find((entry) => entry.key === key);
    if (!found) throw new Error("missing menu item " + key);
    return found;
}

describe("行栈菜单", () => {
    it("工具条菜单：显隐 + 添加 + 删除，没有「隐藏」单选组", () => {
        const { items } = build();
        expect(items.map((entry) => entry.key)).toEqual([
            "lane-visible",
            "lane-add",
            "lane-remove",
        ]);
        expect(JSON.stringify(items)).not.toContain("midi_lane_none");
    });

    it("显隐是勾选项，点一下就是 laneToggleVisible 命令", () => {
        const { items, runCommand } = build();
        item(items, "lane-visible").onSelect?.();
        expect(runCommand).toHaveBeenCalledWith("laneToggleVisible");
    });

    it("添加子菜单：弯音 + 四页 0–127，可写时**没有**只读标注", () => {
        const { items } = build();
        const add = item(items, "lane-add");
        const cc = item(add.items ?? [], "lane-source-cc");
        const pages = cc.items ?? [];
        expect(pages.map((entry) => entry.key)).toEqual([
            "lane-cc-page-0",
            "lane-cc-page-32",
            "lane-cc-page-64",
            "lane-cc-page-96",
        ]);
        // 四页合起来正好 128 个控制器，一个不少、一个不重。
        const controllers = pages.flatMap((page) => page.items ?? []);
        expect(controllers).toHaveLength(128);
        expect(new Set(controllers.map((entry) => entry.key)).size).toBe(128);
        // 可写时不应出现任何只读标注。
        expect(controllers.every((entry) => entry.hint === undefined)).toBe(true);
    });

    it("已经在行栈里的源不能再加（力度默认就有一条）", () => {
        const { items } = build();
        const add = item(items, "lane-add");
        const velocity = item(add.items ?? [], "lane-source-velocity");
        expect(velocity.disabled).toBe(true);
        const pitchBend = item(add.items ?? [], "lane-source-pitch-bend");
        expect(pitchBend.disabled).toBe(false);
    });

    it("往返能力位为 partial 时，弯音与每个 CC 都标出只读原因", () => {
        const { items } = build({ expressionRoundTrip: "notesAndControllersOnly" });
        const add = item(items, "lane-add");
        // 力度行写的是音符表，与控制器往返能力无关 —— 它不该带只读标注。
        const selectable = (add.items ?? []).filter(
            (entry) => entry.radio === true && entry.key !== "lane-source-velocity",
        );
        expect(selectable.length).toBeGreaterThan(0);
        for (const entry of selectable) {
            expect(entry.hint, entry.key).toBe("midi_lane_roundtrip_partial");
        }
        const ccPages = item(add.items ?? [], "lane-source-cc").items ?? [];
        for (const page of ccPages) {
            for (const entry of page.items ?? []) {
                expect(entry.hint, entry.key).toBe("midi_lane_roundtrip_partial");
            }
        }
    });

    it("添加一条 CC11 = 一次 addLane（不再有「切 lane + 设源」的三步）", () => {
        const { items, runCommand } = build();
        const add = item(items, "lane-add");
        const cc = item(add.items ?? [], "lane-source-cc");
        const page = item(cc.items ?? [], "lane-cc-page-0");
        const cc11 = item(page.items ?? [], "lane-cc-11");
        cc11.onSelect?.();
        expect(runCommand).toHaveBeenCalledWith("laneAdd", "cc:11");
    });

    it("标签菜单：数据源 + 通道 + 删除这一行（行高只有抓手）", () => {
        const { items } = build({ targetLaneId: "lane-1" });
        expect(items.map((entry) => entry.key)).toEqual([
            "lane-source",
            "lane-channel",
            "lane-remove",
        ]);
        const source = item(items, "lane-source");
        const velocity = item(source.items ?? [], "lane-source-velocity");
        expect(velocity.checked).toBe(true);
        const channel = item(items, "lane-channel");
        expect(channel.items).toHaveLength(17);
        expect(channel.items![0]!.checked).toBe(true);
    });

    it("改源不换 id：laneSetSource(这一行的 id + 新源)", () => {
        const { items, runCommand } = build({ targetLaneId: "lane-1" });
        const source = item(items, "lane-source");
        item(source.items ?? [], "lane-source-pitch-bend").onSelect?.();
        expect(runCommand).toHaveBeenCalledWith(
            "laneSetSource",
            encodeLaneTarget("lane-1", "pitch_bend"),
        );
    });

    it("没有行高子菜单：行高只有抓手一个入口（R-01）", () => {
        /*
         * 抓手能拖到 [min, max] 的任意高度，而三档菜单只能表达三个值 —— 用户拖到
         * 73px 之后打开菜单，三个 radio 一个都不亮。同一个量两个入口、其中一个
         * 只会说谎，因此菜单这一份被删掉了。
         */
        const { items } = build({ targetLaneId: "lane-1" });
        expect(items.some((entry) => entry.key.startsWith("lane-height"))).toBe(false);
    });

    it("删除这一行走 laneRemove(这一行的 id)", () => {
        const { items, runCommand } = build({ targetLaneId: "lane-1" });
        item(items, "lane-remove").onSelect?.();
        expect(runCommand).toHaveBeenCalledWith("laneRemove", "lane-1");
    });

    /*
     * ★ 通道：控制器行的**写入通道**是这一行的一部分。
     *
     * 旧实现里 `channel = null` 表示"全部通道"，而写入通道是一个隐藏的默认值
     * （选区里唯一的通道，否则 CH 1）。用户看到一条"全部通道"的曲线，画出来的点
     * 却只属于某一个通道 —— 切一下过滤就"消失"了。
     */
    describe("行栈菜单：控制器行的通道是身份", () => {
        const CC11_CH1: MidiLaneSpec = {
            id: "lane-2",
            source: { kind: "control_change", controller: 11 },
            heightPx: 96,
            channel: 0,
        };
        const CC11_CH2: MidiLaneSpec = { ...CC11_CH1, id: "lane-3", channel: 1 };

        it("控制器行的通道子菜单**没有**「全部通道」（16 项，不是 17）", () => {
            const { items } = build({ lanes: [CC11_CH1], targetLaneId: "lane-2" });
            const channel = item(items, "lane-channel");
            expect(channel.items).toHaveLength(16);
            expect(channel.items!.some((entry) => entry.key === "lane-channel-all")).toBe(false);
            // 当前通道被勾上。
            expect(item(channel.items ?? [], "lane-channel-0").checked).toBe(true);
        });

        it("力度行保留「全部通道」—— 那是显示过滤，不是写入通道", () => {
            const { items } = build({ targetLaneId: "lane-1" });
            const channel = item(items, "lane-channel");
            expect(channel.items).toHaveLength(17);
            expect(item(channel.items ?? [], "lane-channel-all").checked).toBe(true);
        });

        it("同一号 CC 在 CH 2 上已经有一条时，CH 1 仍然可以加", () => {
            const { items } = build({ lanes: [CC11_CH2] });
            const add = item(items, "lane-add");
            const cc = item(add.items ?? [], "lane-source-cc");
            const page = item(cc.items ?? [], "lane-cc-page-0");
            const cc11 = item(page.items ?? [], "lane-cc-11");
            // 新行默认 CH 1，而 CH 1 还没有这条曲线 ⇒ 可以加。
            expect(cc11.disabled).toBe(false);
        });

        it("同一条行（源 + 通道都相同）不能再加一次", () => {
            const { items } = build({ lanes: [CC11_CH1] });
            const add = item(items, "lane-add");
            const cc = item(add.items ?? [], "lane-source-cc");
            const page = item(cc.items ?? [], "lane-cc-page-0");
            const cc11 = item(page.items ?? [], "lane-cc-11");
            expect(cc11.disabled).toBe(true);
            expect(cc11.hint).toBe("midi_lane_duplicate");
        });

        it("删除项的标签带通道（同一条 CC 可以在两行里）", () => {
            const { items } = build({ lanes: [CC11_CH1, CC11_CH2] });
            const remove = item(items, "lane-remove");
            const labels = (remove.items ?? []).map((entry) => String(entry.label));
            expect(new Set(labels).size).toBe(labels.length);
            // 模板键 `midi_lane_label_channel` 展开成 "… · CH n"。
            expect(labels.some((label) => label.includes("CH 1"))).toBe(true);
            expect(labels.some((label) => label.includes("CH 2"))).toBe(true);
        });
    });

    it("行栈满了：添加项禁用并给出上限文案", () => {
        const lanes: MidiLaneSpec[] = [
            { id: "lane-1", source: { kind: "velocity" }, heightPx: 96, channel: null },
            { id: "lane-2", source: { kind: "pitch_bend" }, heightPx: 96, channel: null },
            {
                id: "lane-3",
                source: { kind: "control_change", controller: 1 },
                heightPx: 96,
                channel: null,
            },
            {
                id: "lane-4",
                source: { kind: "control_change", controller: 11 },
                heightPx: 96,
                channel: null,
            },
        ];
        const { items } = build({ lanes });
        const add = item(items, "lane-add");
        expect(add.disabled).toBe(true);
        expect(add.hint).toBe("midi_lane_stack_full");
    });
});
