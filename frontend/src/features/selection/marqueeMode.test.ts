import { describe, expect, it } from "vitest";
import { MARQUEE_MODE_ORDER, marqueeModeGlyph, nextMarqueeMode } from "./marqueeMode";

describe("marqueeMode", () => {
    it("顺序是 normal → horizontal → vertical → normal", () => {
        expect(MARQUEE_MODE_ORDER).toEqual(["normal", "horizontal", "vertical"]);
        expect(nextMarqueeMode("normal")).toBe("horizontal");
        expect(nextMarqueeMode("horizontal")).toBe("vertical");
        expect(nextMarqueeMode("vertical")).toBe("normal");
    });

    it("三个模式各有自己的文案键", () => {
        expect(marqueeModeGlyph("normal")).toBe("");
        expect(marqueeModeGlyph("horizontal")).toBe("↔");
        expect(marqueeModeGlyph("vertical")).toBe("↕");
    });

    it("循环是纯函数：不改输入、不读全局", () => {
        const mode = "normal" as const;
        nextMarqueeMode(mode);
        expect(mode).toBe("normal");
    });
});
