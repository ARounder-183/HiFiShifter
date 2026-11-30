import { describe, expect, it } from "vitest";

import type { Keybinding } from "../../../features/keybindings/types";
import { classifyMidiWheel, wheelDeltaFor, wheelZoomFactor } from "./midiWheel";

function modifier(key: string, flags: Partial<Keybinding> = {}): Keybinding {
    return { key, modifierOnly: true, ...flags } as Keybinding;
}

const DEFAULTS = {
    horizontalZoom: modifier("__none__"),
    verticalZoom: modifier("control", { ctrl: true }),
    scrollHorizontal: modifier("shift", { shift: true }),
    scrollVertical: modifier("alt", { alt: true }),
};

function wheel(
    overrides: Partial<Record<"ctrlKey" | "shiftKey" | "altKey" | "metaKey", boolean>> = {},
) {
    return { ctrlKey: false, shiftKey: false, altKey: false, metaKey: false, ...overrides };
}

describe("classifyMidiWheel", () => {
    it("无修饰键不命中任何绑定（纵向滚动交给原生）", () => {
        expect(classifyMidiWheel(wheel(), DEFAULTS)).toBeNull();
    });

    it("Ctrl 命中纵向缩放（与参数编辑器同一个绑定）", () => {
        expect(classifyMidiWheel(wheel({ ctrlKey: true }), DEFAULTS)).toBe("vertical-zoom");
    });

    it("Shift 命中横向滚动，Alt 命中纵向滚动", () => {
        expect(classifyMidiWheel(wheel({ shiftKey: true }), DEFAULTS)).toBe("horizontal-scroll");
        expect(classifyMidiWheel(wheel({ altKey: true }), DEFAULTS)).toBe("vertical-scroll");
    });

    it("「无绑定」不占用无修饰键滚轮", () => {
        // horizontalZoom 出厂就是 none-binding；若把它当成命中，
        // 无修饰键滚轮会变成横向缩放，纵向就再也滚不动了。
        expect(DEFAULTS.horizontalZoom.key).toBe("__none__");
        expect(classifyMidiWheel(wheel(), DEFAULTS)).toBeNull();
    });

    it("绑定可改：把 horizontalZoom 绑到 Shift 后 Shift 变缩放", () => {
        const bindings = {
            ...DEFAULTS,
            horizontalZoom: modifier("shift", { shift: true }),
            scrollHorizontal: modifier("__none__"),
        };
        expect(classifyMidiWheel(wheel({ shiftKey: true }), bindings)).toBe("horizontal-zoom");
    });

    it("缺绑定（null）时不命中", () => {
        expect(
            classifyMidiWheel(wheel({ ctrlKey: true }), {
                horizontalZoom: null,
                verticalZoom: null,
                scrollHorizontal: null,
                scrollVertical: null,
            }),
        ).toBeNull();
    });

    it("⌘ 与 Ctrl 同义（macOS）", () => {
        expect(classifyMidiWheel(wheel({ metaKey: true }), DEFAULTS)).toBeNull();
        const bindings = {
            ...DEFAULTS,
            verticalZoom: modifier("meta", { ctrl: true }),
        };
        // ctrl 字段在 macOS 上映射为 ⌘（见 platform.ts），事件侧读的是 ctrlKey。
        expect(classifyMidiWheel(wheel({ ctrlKey: true }), bindings)).toBe("vertical-zoom");
    });
});

describe("wheelDeltaFor / wheelZoomFactor", () => {
    it("横向滚动优先取 deltaX，纵向取 deltaY", () => {
        expect(wheelDeltaFor("horizontal-scroll", { deltaX: 40, deltaY: 5 })).toBe(40);
        expect(wheelDeltaFor("horizontal-scroll", { deltaX: 0, deltaY: 120 })).toBe(120);
        expect(wheelDeltaFor("vertical-scroll", { deltaX: 40, deltaY: 120 })).toBe(120);
    });

    it("缩放按方向给固定档位", () => {
        expect(wheelZoomFactor("horizontal-zoom", { deltaY: -100 })).toBeGreaterThan(1);
        expect(wheelZoomFactor("horizontal-zoom", { deltaY: 100 })).toBeLessThan(1);
        expect(wheelZoomFactor("vertical-zoom", { deltaY: -100 })).toBeGreaterThan(1);
    });
});
