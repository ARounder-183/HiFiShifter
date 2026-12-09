/**
 * 空间契约的门禁（I300 / I301）。
 *
 * 【为什么这几条值得写】它们是「打开编辑器」这件事唯一被量过的判据。
 * 此前没有人问过「卷帘有多高」，于是 90px 的卷帘与 96px 的力度行共存了很久。
 */
import { describe, expect, it } from "vitest";

import { midiLaneHeightBudget } from "../../../features/midiEditor/lanes";
import {
    MIDI_EDITOR_CHROME_PX,
    MIDI_EDITOR_MIN_PANEL_PX,
    MIDI_EDITOR_MIN_ROLL_PX,
    MIDI_LANE_MAX_SHARE,
    laneStackBudget,
    laneStackFitsRoll,
    needsMaximize,
    rollHeightAfter,
} from "./midiEditorGeometry";

/** 实测的 chrome：标尺 69（含 tempo 行）+ 底部自绘滚动条 8。 */
const CHROME_PX = MIDI_EDITOR_CHROME_PX;
const available = (panel: number) => midiLaneHeightBudget(panel, CHROME_PX);

describe("needsMaximize", () => {
    it("420 是门槛：419 要最大化，420 不要", () => {
        expect(needsMaximize(419)).toBe(true);
        expect(needsMaximize(420)).toBe(false);
    });

    it("量不到就不动布局（0 / 负数 / NaN / Infinity）", () => {
        expect(needsMaximize(0)).toBe(false);
        expect(needsMaximize(-10)).toBe(false);
        expect(needsMaximize(Number.NaN)).toBe(false);
        expect(needsMaximize(Number.POSITIVE_INFINITY)).toBe(false);
    });

    it("实测的 296px 默认面板确实低于门槛", () => {
        // 1440×900 未最大化时 MIDI 面板实测 296px（见计划 §0.1）。
        expect(needsMaximize(296)).toBe(true);
    });

    it("MIN_PANEL 是由 MIN_ROLL × (1 + share) + chrome 反解的（不是拍的）", () => {
        const derived =
            Math.ceil((CHROME_PX + MIDI_EDITOR_MIN_ROLL_PX * (1 + MIDI_LANE_MAX_SHARE)) / 20) * 20;
        expect(MIDI_EDITOR_MIN_PANEL_PX).toBe(derived);
        expect(MIDI_EDITOR_MIN_PANEL_PX).toBe(420);
    });
});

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

    it("MIN_PANEL 上取满预算之后，卷帘仍拿得到 MIN_ROLL", () => {
        // 这就是 420 的来历：它不是选的，是由 MIN_ROLL × (1 + share) + chrome 反解的。
        const budget = laneStackBudget({
            panelHeightPx: MIDI_EDITOR_MIN_PANEL_PX,
            chromePx: CHROME_PX,
        });
        expect(rollHeightAfter(available(MIDI_EDITOR_MIN_PANEL_PX), budget)).toBeGreaterThanOrEqual(
            MIDI_EDITOR_MIN_ROLL_PX,
        );
    });
});

describe("laneStackFitsRoll（I301）", () => {
    it("四条 96px 的行在 420px 面板里：压到预算之后仍然满足 stack ≤ roll × 0.4", () => {
        const budget = laneStackBudget({
            panelHeightPx: MIDI_EDITOR_MIN_PANEL_PX,
            chromePx: CHROME_PX,
        });
        // 四条行各 96px = 384 > 98 的预算 ⇒ 必须被压到预算。
        const stackPx = Math.min(384, budget);
        expect(laneStackFitsRoll(available(MIDI_EDITOR_MIN_PANEL_PX), stackPx)).toBe(true);
    });

    it("按 available × share 直接算的那份预算**不**满足判据（反证：必须解固定点）", () => {
        const naive = Math.floor(available(MIDI_EDITOR_MIN_PANEL_PX) * MIDI_LANE_MAX_SHARE);
        expect(laneStackFitsRoll(available(MIDI_EDITOR_MIN_PANEL_PX), naive)).toBe(false);
    });

    it("任何面板上压到预算都满足判据", () => {
        for (const panel of [220, 420, 640, 900, 1400]) {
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
