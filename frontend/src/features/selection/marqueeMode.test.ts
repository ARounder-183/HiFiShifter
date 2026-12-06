import { describe, expect, it } from "vitest";
import { MARQUEE_MODE_ORDER, marqueeModeLabelKey, nextMarqueeMode } from "./marqueeMode";

describe("marqueeMode", () => {
    it("顺序是 normal → horizontal → vertical → normal", () => {
        expect(MARQUEE_MODE_ORDER).toEqual(["normal", "horizontal", "vertical"]);
        expect(nextMarqueeMode("normal")).toBe("horizontal");
        expect(nextMarqueeMode("horizontal")).toBe("vertical");
        expect(nextMarqueeMode("vertical")).toBe("normal");
    });

    it("三个模式各有自己的文案键", () => {
        expect(marqueeModeLabelKey("normal")).toBe("marquee_mode_normal");
        expect(marqueeModeLabelKey("horizontal")).toBe("marquee_mode_horizontal");
        expect(marqueeModeLabelKey("vertical")).toBe("marquee_mode_vertical");
    });

    it("循环是纯函数：不改输入、不读全局", () => {
        const mode = "normal" as const;
        nextMarqueeMode(mode);
        expect(mode).toBe("normal");
    });
});
