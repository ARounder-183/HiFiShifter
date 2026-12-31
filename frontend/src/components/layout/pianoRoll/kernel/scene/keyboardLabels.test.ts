/**
 * 键盘音名生成器：**参数编辑器与 MIDI 卷帘共用**的唯一规则。
 *
 * 旧实现两处各写一套：参数编辑器给每个白键/黑键写音名、C 加粗；MIDI 只标 C。
 * 并排时两架钢琴一眼就能看出不是同一个东西。
 */
import { describe, expect, it } from "vitest";

import { buildKeyboardLabelRequests, KEYBOARD_LABEL_MIN_KEY_HEIGHT_PX } from "./keyboardLabels";

const rgba = [1, 1, 1, 1] as const;

function build(rowHeightPx: number, low = 60, high = 72) {
    return buildKeyboardLabelRequests({
        lowPitch: low,
        highPitch: high,
        heightPx: 1000,
        // 音高 p 的行占 [p, p+1)，因此 p 的上缘是 (high + 1 - p) × 行高。
        valueToY: (pitch) => (high + 1 - pitch) * rowHeightPx,
        fontFamily: "Inter, sans-serif",
        colors: { whiteKeyLabel: rgba, blackKeyLabel: rgba, cLabel: rgba },
    });
}

describe("buildKeyboardLabelRequests", () => {
    it("每个键都写音名（不只标 C）", () => {
        const labels = build(12);
        const texts = labels.map((label) => label.text);
        expect(texts).toContain("C4");
        expect(texts).toContain("D4");
        expect(texts).toContain("F#4");
    });

    it("黑键 9px、白键 10px、C 加粗", () => {
        const labels = build(12);
        const byText = (text: string) => labels.find((label) => label.text === text);
        expect(byText("C#4")?.fontKey).toBe("9px Inter, sans-serif");
        expect(byText("D4")?.fontKey).toBe("10px Inter, sans-serif");
        expect(byText("C4")?.fontKey).toBe("bold 10px Inter, sans-serif");
    });

    it("键高不足 6px 时不画（相邻行会重叠）", () => {
        expect(build(KEYBOARD_LABEL_MIN_KEY_HEIGHT_PX - 1)).toHaveLength(0);
        expect(build(KEYBOARD_LABEL_MIN_KEY_HEIGHT_PX).length).toBeGreaterThan(0);
    });

    it("垂直锚点是键行中心", () => {
        const labels = build(10, 60, 60);
        expect(labels[0]?.y).toBe(5);
        expect(labels[0]?.baseline).toBe("middle");
    });
});
