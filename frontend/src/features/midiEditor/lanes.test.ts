/**
 * 行栈模型的**纯函数契约**（node，无 DOM）。
 *
 * 四条：
 * 1. 归一化把任何坏载荷收敛成合法行栈（不抛错、不产生重复 id）；
 * 2. 旧设置（`lane` + `laneHeightPx`）迁移成一条行，且只在 `lanes` 缺失时发生；
 * 3. 增删改都是**不可变**的（返回新数组，改源不换 id）；
 * 4. 高度预算：不超预算时原样返回；超了先压其它行，被拖的那一行最后才动。
 */
import { describe, expect, it } from "vitest";

import {
    MAX_MIDI_LANES,
    MIDI_LANE_HEIGHT,
    addMidiLane,
    createMidiLane,
    findMidiLane,
    fitMidiLaneHeights,
    hasMidiLaneSource,
    midiLaneHeightBudget,
    midiLaneSourceEquals,
    midiLaneSourceKey,
    midiLaneStackHeightPx,
    migrateLegacyMidiLanes,
    nextMidiLaneId,
    normalizeMidiLanes,
    removeMidiLane,
    updateMidiLane,
    type MidiLaneSpec,
} from "./lanes";

const velocity: MidiLaneSpec = {
    id: "lane-1",
    source: { kind: "velocity" },
    heightPx: 96,
    channel: null,
};

function lane(id: string, source: MidiLaneSpec["source"], heightPx = 96): MidiLaneSpec {
    return { id, source, heightPx, channel: null };
}

describe("行栈归一化", () => {
    it("不是数组 ⇒ 原样退回 fallback", () => {
        expect(normalizeMidiLanes(null, [velocity])).toEqual([velocity]);
        expect(normalizeMidiLanes({ lanes: [] }, [velocity])).toEqual([velocity]);
    });

    it("空数组是合法值（行栈里没有行），不是「缺失」", () => {
        expect(normalizeMidiLanes([], [velocity])).toEqual([]);
    });

    it("坏源退回力度、坏高度夹到范围内、坏通道退回全部", () => {
        const result = normalizeMidiLanes(
            [{ id: "lane-1", source: { kind: "???" }, heightPx: 5000, channel: 99 }],
            [],
        );
        expect(result).toHaveLength(1);
        expect(result[0]!.source).toEqual({ kind: "velocity" });
        expect(result[0]!.heightPx).toBe(MIDI_LANE_HEIGHT.max);
        expect(result[0]!.channel).toBe(15);
    });

    it("id 重复时只留第一条（id 是身份，不能重）", () => {
        const result = normalizeMidiLanes(
            [lane("lane-1", { kind: "velocity" }), lane("lane-1", { kind: "pitch_bend" })],
            [],
        );
        expect(result).toHaveLength(1);
        expect(result[0]!.source).toEqual({ kind: "velocity" });
    });

    it("超过上限的行被截掉", () => {
        const input = Array.from({ length: MAX_MIDI_LANES + 2 }, (_unused, index) =>
            lane("lane-" + String(index + 1), { kind: "control_change", controller: index }),
        );
        expect(normalizeMidiLanes(input, [])).toHaveLength(MAX_MIDI_LANES);
    });

    it("CC 号夹到 0..127", () => {
        const result = normalizeMidiLanes(
            [{ id: "lane-1", source: { kind: "control_change", controller: 999 } }],
            [],
        );
        expect(result[0]!.source).toEqual({ kind: "control_change", controller: 127 });
    });
});

describe("旧设置迁移", () => {
    it("旧的 velocity ⇒ 一条力度行，高度沿用", () => {
        const lanes = migrateLegacyMidiLanes({ lane: "velocity", laneHeightPx: 120 });
        expect(lanes).toHaveLength(1);
        expect(lanes[0]!.source).toEqual({ kind: "velocity" });
        expect(lanes[0]!.heightPx).toBe(120);
    });

    it("旧的 expression + pitch_bend ⇒ 一条弯音行", () => {
        const lanes = migrateLegacyMidiLanes({ lane: "expression", expressionKind: "pitch_bend" });
        expect(lanes[0]!.source).toEqual({ kind: "pitch_bend" });
    });

    it("旧的 expression + cc ⇒ 一条该 CC 的行（号夹到 0..127）", () => {
        const lanes = migrateLegacyMidiLanes({
            lane: "expression",
            expressionKind: "cc",
            expressionController: 11,
        });
        expect(lanes[0]!.source).toEqual({ kind: "control_change", controller: 11 });
    });

    it("旧高度 0 / 负值 ⇒ 折叠到 min（折叠一行 ≠ 关掉行栈）", () => {
        expect(migrateLegacyMidiLanes({ lane: "velocity", laneHeightPx: 0 })[0]!.heightPx).toBe(
            MIDI_LANE_HEIGHT.min,
        );
    });
});

describe("增删改", () => {
    it("下一个 id 永不复用已删掉的序号", () => {
        expect(nextMidiLaneId([velocity])).toBe("lane-2");
        expect(
            nextMidiLaneId([
                lane("lane-1", { kind: "velocity" }),
                lane("lane-5", { kind: "pitch_bend" }),
            ]),
        ).toBe("lane-6");
    });

    it("加一条行：id 递增、源不重复、满了原样返回", () => {
        const one = addMidiLane([velocity], { kind: "pitch_bend" });
        expect(one).toHaveLength(2);
        expect(one[1]!.id).toBe("lane-2");
        // 同一个源再加一次：不新增。
        expect(addMidiLane(one, { kind: "pitch_bend" })).toEqual(one);
        let full: readonly MidiLaneSpec[] = [];
        for (const controller of [1, 2, 3, 4]) {
            full = addMidiLane(full, { kind: "control_change", controller });
        }
        expect(full).toHaveLength(MAX_MIDI_LANES);
        expect(addMidiLane(full, { kind: "pitch_bend" })).toHaveLength(MAX_MIDI_LANES);
    });

    it("删一条行只影响它自己", () => {
        const lanes = [velocity, lane("lane-2", { kind: "pitch_bend" })];
        expect(removeMidiLane(lanes, "lane-1")).toEqual([lanes[1]]);
        expect(removeMidiLane(lanes, "lane-9")).toEqual(lanes);
    });

    it("改源不换 id", () => {
        const lanes = [velocity, lane("lane-2", { kind: "pitch_bend" })];
        const next = updateMidiLane(lanes, "lane-2", {
            source: { kind: "control_change", controller: 11 },
        });
        expect(next[1]!.id).toBe("lane-2");
        expect(next[1]!.source).toEqual({ kind: "control_change", controller: 11 });
    });

    it("改高度会夹到 [min, max]", () => {
        expect(updateMidiLane([velocity], "lane-1", { heightPx: 1 })[0]!.heightPx).toBe(
            MIDI_LANE_HEIGHT.min,
        );
        expect(updateMidiLane([velocity], "lane-1", { heightPx: 9999 })[0]!.heightPx).toBe(
            MIDI_LANE_HEIGHT.max,
        );
    });

    it("查行 / 判重 / 源键", () => {
        expect(findMidiLane([velocity], "lane-1")).toBe(velocity);
        expect(findMidiLane([velocity], "lane-9")).toBeUndefined();
        expect(hasMidiLaneSource([velocity], { kind: "velocity" })).toBe(true);
        expect(hasMidiLaneSource([velocity], { kind: "pitch_bend" })).toBe(false);
        expect(
            midiLaneSourceEquals(
                { kind: "control_change", controller: 11 },
                { kind: "control_change", controller: 11 },
            ),
        ).toBe(true);
        expect(
            midiLaneSourceEquals(
                { kind: "control_change", controller: 11 },
                { kind: "control_change", controller: 7 },
            ),
        ).toBe(false);
        expect(midiLaneSourceKey({ kind: "velocity" })).toBe("velocity");
        expect(midiLaneSourceKey({ kind: "control_change", controller: 11 })).toBe("cc:11");
    });

    it("createMidiLane 的缺省值", () => {
        const created = createMidiLane({ kind: "velocity" });
        expect(created.id).toBe("lane-1");
        expect(created.heightPx).toBe(MIDI_LANE_HEIGHT.default);
        expect(created.channel).toBeNull();
    });
});

describe("高度预算", () => {
    it("预算 = 面板高 − chrome（不再扣掉一个「卷帘最小高」）", () => {
        // 旧实现扣 160px，600px 的面板只剩 352px；现在整块可用高度都是预算。
        expect(midiLaneHeightBudget(600, 88)).toBe(512);
        // 220px 的矮面板：旧实现只剩 4px（手柄几乎拖不动），现在是 132px。
        expect(midiLaneHeightBudget(220, 88)).toBe(132);
        // 物理高度不足时仍然是 0，不会给出负预算。
        expect(midiLaneHeightBudget(100, 88)).toBe(12);
        expect(midiLaneHeightBudget(40, 88)).toBe(0);
    });

    it("单行上限仍是 320，与面板高度无关（面板矮时由 fit 压缩）", () => {
        expect(MIDI_LANE_HEIGHT.max).toBe(320);
        // 220px 面板：一行 320 仍可被"设置"，渲染时被 fit 压到物理高度。
        const lanes = [lane("lane-1", { kind: "velocity" }, 320)];
        const fitted = fitMidiLaneHeights(lanes, midiLaneHeightBudget(220, 88));
        expect(fitted[0]!.heightPx).toBe(132);
    });

    it("总高不超预算时**原样**返回（不改用户设定的高度）", () => {
        const lanes = [
            lane("lane-1", { kind: "velocity" }, 96),
            lane("lane-2", { kind: "pitch_bend" }, 96),
        ];
        expect(fitMidiLaneHeights(lanes, 400)).toEqual(lanes);
    });

    it("超预算时按比例压缩其它行，被拖的那一行保持", () => {
        const lanes = [
            lane("lane-1", { kind: "velocity" }, 200),
            lane("lane-2", { kind: "pitch_bend" }, 200),
            lane("lane-3", { kind: "control_change", controller: 11 }, 200),
        ];
        const fitted = fitMidiLaneHeights(lanes, 300, "lane-1");
        expect(fitted[0]!.heightPx).toBe(200);
        expect(midiLaneStackHeightPx(fitted)).toBeLessThanOrEqual(300);
        expect(fitted[1]!.heightPx).toBeLessThan(200);
        expect(fitted[2]!.heightPx).toBeLessThan(200);
        // 压缩是"按比例"，两行应当近似相等。
        expect(Math.abs(fitted[1]!.heightPx - fitted[2]!.heightPx)).toBeLessThanOrEqual(1);
    });

    it("不指定被拖的行时，所有行一起压", () => {
        const lanes = [
            lane("lane-1", { kind: "velocity" }, 200),
            lane("lane-2", { kind: "pitch_bend" }, 200),
        ];
        const fitted = fitMidiLaneHeights(lanes, 200);
        expect(midiLaneStackHeightPx(fitted)).toBeLessThanOrEqual(200);
        expect(fitted[0]!.heightPx).toBe(fitted[1]!.heightPx);
    });

    it("预算连 N × min 都不够时：先到 min，再退到 tight（绝不溢出面板）", () => {
        /*
         * 3 条行的 min 下限是 138px，而预算只有 60px。此时**不能**死守 min：
         * 行栈会溢出面板被裁掉，用户看到最后一条行少一截、还抓不到它们的抓手。
         * 也不能压到 0：那等于"这条行消失了，但配置还在"。
         *
         * 两档分工：min 是**拖动**的下限（用户不该把它拖成一条缝），tight 是
         * **渲染**的下限（面板太小是环境，不是用户的意图）。
         */
        const lanes = [
            lane("lane-1", { kind: "velocity" }, 320),
            lane("lane-2", { kind: "pitch_bend" }, 320),
            lane("lane-3", { kind: "control_change", controller: 11 }, 320),
        ];
        const fitted = fitMidiLaneHeights(lanes, 60, "lane-1");
        for (const item of fitted) {
            expect(item.heightPx).toBeGreaterThanOrEqual(MIDI_LANE_HEIGHT.tight);
            expect(item.heightPx).toBeLessThanOrEqual(MIDI_LANE_HEIGHT.min);
        }
        /*
         * N × tight = 90 仍然大于 60：面板比"三条行能存在的最小高度"还矮，这已经是
         * 退化环境（100px 高的面板）。此时压到 tight 就停 —— 再往下就是把行压成 0，
         * 而那等于"行消失了，配置还在"。
         */
        expect(midiLaneStackHeightPx(fitted)).toBe(3 * MIDI_LANE_HEIGHT.tight);
    });

    it("220px 的面板放得下四条行（V-17：行栈不溢出）", () => {
        const lanes = [
            lane("lane-1", { kind: "velocity" }, 96),
            lane("lane-2", { kind: "pitch_bend" }, 96),
            lane("lane-3", { kind: "control_change", controller: 11 }, 96),
            lane("lane-4", { kind: "control_change", controller: 74 }, 96),
        ];
        const budget = midiLaneHeightBudget(220, 88);
        const fitted = fitMidiLaneHeights(lanes, budget);
        expect(midiLaneStackHeightPx(fitted)).toBeLessThanOrEqual(budget);
        for (const item of fitted) {
            expect(item.heightPx).toBeGreaterThanOrEqual(MIDI_LANE_HEIGHT.tight);
        }
    });

    it("每行不低于 min（折叠 ≠ 消失）", () => {
        const lanes = [lane("lane-1", { kind: "velocity" }, 1)];
        expect(fitMidiLaneHeights(lanes, 400)[0]!.heightPx).toBe(MIDI_LANE_HEIGHT.min);
    });

    it("行栈总高就是各行之和（每条行高含它自己的 1px 上边线）", () => {
        expect(midiLaneStackHeightPx([])).toBe(0);
        expect(
            midiLaneStackHeightPx([
                lane("lane-1", { kind: "velocity" }, 40),
                lane("lane-2", { kind: "pitch_bend" }, 60),
            ]),
        ).toBe(100);
    });
});
