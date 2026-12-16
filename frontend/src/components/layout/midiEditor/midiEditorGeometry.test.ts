/**
 * 空间契约的门禁（I301）。
 *
 * 【为什么这几条值得写】它们是「打开编辑器」这件事唯一被量过的判据。
 * 此前没有人问过「卷帘有多高」，于是 90px 的卷帘与 96px 的力度行共存了很久。
 *
 * 【为什么这里没有「面板至少多高」】那个数曾经存在（420，由"20 行 × 12px"反解），
 * 而它的唯一用途是"低于它就最大化" —— 也就是**把时间轴关掉**。编辑器现在只回答
 * "这块面板里谁让谁"，不再回答"我应该有多大"（见 `midiEditorGeometry` 模块头）。
 */
import { describe, expect, it } from "vitest";

import { midiLaneHeightBudget } from "../../../features/midiEditor/lanes";
import {
    MIDI_LANE_MAX_SHARE,
    laneStackBudget,
    laneStackFitsRoll,
    rollHeightAfter,
} from "./midiEditorGeometry";

/** 实测的 chrome：标尺 69（含 tempo 行）+ 底部自绘滚动条 8（见 `MidiEditorArea`）。 */
const CHROME_PX = 77;
const available = (panel: number) => midiLaneHeightBudget(panel, CHROME_PX);

/** 卷帘默认的一行（12px，见视口 `rowHeightPx` 的出厂值）。 */
const NOTE_ROW_PX = 12;

describe("laneStackBudget", () => {
    it("永远不返回负数", () => {
        for (const panel of [0, -100, 50, Number.NaN, Number.POSITIVE_INFINITY]) {
            for (const chrome of [0, -1, 77, Number.NaN]) {
                expect(
                    laneStackBudget({ panelHeightPx: panel, chromePx: chrome }),
                ).toBeGreaterThanOrEqual(0);
            }
        }
    });

    it("面板越高，预算越大（单调不减）", () => {
        let previous = -1;
        for (const panel of [200, 300, 420, 600, 900]) {
            const budget = laneStackBudget({ panelHeightPx: panel, chromePx: CHROME_PX });
            expect(budget).toBeGreaterThanOrEqual(previous);
            previous = budget;
        }
    });
});

describe("默认布局（296px 面板）本身就够用 —— 这正是「不需要最大化」的证据", () => {
    /*
     * 1440×900、未最大化时 MIDI 面板实测 296px（计划 §0.1）。修复前那 219px 的
     * 可分配高度会被四条 96px 的行吃光，卷帘剩 0 —— 那才是"打开就要最大化"的
     * 真实动机。行栈预算落地之后同一个面板给出 13 行卷帘，动机消失。
     */
    it("卷帘拿到 13 行，行栈只剩零头", () => {
        const budget = laneStackBudget({ panelHeightPx: 296, chromePx: CHROME_PX });
        const roll = rollHeightAfter(available(296), budget);
        expect(budget).toBe(62);
        expect(roll).toBe(157);
        expect(Math.floor(roll / NOTE_ROW_PX)).toBeGreaterThanOrEqual(13);
    });

    it("行栈占可分配高度的比例永远不超过 share / (1 + share)", () => {
        for (const panel of [220, 296, 420, 900]) {
            const budget = laneStackBudget({ panelHeightPx: panel, chromePx: CHROME_PX });
            expect(budget).toBeLessThanOrEqual(available(panel) * MIDI_LANE_MAX_SHARE + 0.5);
        }
    });
});

describe("laneStackFitsRoll（I301）", () => {
    it("四条 96px 的行在 420px 面板里：压到预算之后仍然满足 stack ≤ roll × 0.4", () => {
        const budget = laneStackBudget({ panelHeightPx: 420, chromePx: CHROME_PX });
        // 四条行各 96px = 384 > 预算 ⇒ 必须被压到预算。
        const stackPx = Math.min(384, budget);
        expect(laneStackFitsRoll(available(420), stackPx)).toBe(true);
    });

    it("按 available × share 直接算的那份预算**不**满足判据（反证：必须解固定点）", () => {
        const naive = Math.floor(available(420) * MIDI_LANE_MAX_SHARE);
        expect(laneStackFitsRoll(available(420), naive)).toBe(false);
    });

    it("任何面板上压到预算都满足判据", () => {
        for (const panel of [220, 296, 420, 640, 900, 1400]) {
            const budget = laneStackBudget({ panelHeightPx: panel, chromePx: CHROME_PX });
            expect(laneStackFitsRoll(available(panel), budget)).toBe(true);
        }
    });

    it("四条 96px 的行在 900px 面板上仍然超出预算 —— 40% 是比例，不是「够大就行」", () => {
        // 384px 的行栈要成立，可分配高度得 ≥ 384 × 1.4 / 0.4 = 1344。
        expect(laneStackBudget({ panelHeightPx: 900, chromePx: CHROME_PX })).toBeLessThan(384);
    });

    it("未量到（available = 0）时判据不炸，且只有 0 高度算通过", () => {
        expect(laneStackFitsRoll(0, 0)).toBe(true);
        expect(laneStackFitsRoll(0, 30)).toBe(false);
    });
});
