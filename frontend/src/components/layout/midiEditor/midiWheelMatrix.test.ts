import { describe, expect, it } from "vitest";

import type { Keybinding } from "../../../features/keybindings/types";
import {
    midiWheelConsumesIntent,
    midiWheelDelta,
    resolveMidiWheel,
    type MidiWheelBindings,
    type MidiWheelEventLike,
    type MidiWheelIntent,
    type MidiWheelSurface,
} from "./midiWheelMatrix";

const NONE: Keybinding = { key: "__none__", modifierOnly: true };
const CTRL: Keybinding = { key: "control", modifierOnly: true, ctrl: true };
const SHIFT: Keybinding = { key: "shift", modifierOnly: true, shift: true };
const ALT: Keybinding = { key: "alt", modifierOnly: true, alt: true };

const bindings: MidiWheelBindings = {
    horizontalZoom: NONE,
    verticalZoom: CTRL,
    scrollHorizontal: SHIFT,
    scrollVertical: ALT,
    keysVerticalScroll: NONE,
    keysVerticalZoom: ALT,
    keysHorizontalZoom: CTRL,
    scrollbarZoom: ALT,
};

const plain: MidiWheelEventLike = { ctrlKey: false, shiftKey: false, altKey: false };
const shift: MidiWheelEventLike = { ctrlKey: false, shiftKey: true, altKey: false };
const ctrl: MidiWheelEventLike = { ctrlKey: true, shiftKey: false, altKey: false };
const alt: MidiWheelEventLike = { ctrlKey: false, shiftKey: false, altKey: true };
const shiftAlt: MidiWheelEventLike = { ctrlKey: false, shiftKey: true, altKey: true };

/**
 * 出厂矩阵的**唯一真值表**。
 *
 * 每个表面 × 五列修饰键。任何一格变了，这张表都会先红 —— 而不是等到用户在
 * 某个表面上“滚了没反应”才发现。
 */
const MATRIX: ReadonlyArray<{
    surface: MidiWheelSurface;
    expected: ReadonlyArray<[string, MidiWheelEventLike, MidiWheelIntent]>;
}> = [
    {
        surface: "ruler",
        expected: [
            ["none", plain, "horizontal-zoom"],
            ["shift", shift, "horizontal-scroll"],
            ["ctrl", ctrl, "vertical-zoom"],
            ["alt", alt, "vertical-scroll"],
            ["shift+alt", shiftAlt, "free-scroll"],
        ],
    },
    {
        surface: "keys",
        expected: [
            ["none", plain, "vertical-scroll"],
            ["shift", shift, "horizontal-scroll"],
            ["ctrl", ctrl, "horizontal-zoom"],
            ["alt", alt, "vertical-zoom"],
            ["shift+alt", shiftAlt, "free-scroll"],
        ],
    },
    {
        surface: "roll",
        expected: [
            ["none", plain, "horizontal-zoom"],
            ["shift", shift, "horizontal-scroll"],
            ["ctrl", ctrl, "vertical-zoom"],
            ["alt", alt, "vertical-scroll"],
            ["shift+alt", shiftAlt, "free-scroll"],
        ],
    },
    {
        surface: "controllerLane",
        expected: [
            ["none", plain, "horizontal-zoom"],
            ["shift", shift, "horizontal-scroll"],
            ["ctrl", ctrl, "vertical-zoom"],
            ["alt", alt, "vertical-scroll"],
            ["shift+alt", shiftAlt, "free-scroll"],
        ],
    },
    {
        surface: "hScrollbar",
        expected: [
            ["none", plain, "horizontal-scroll"],
            ["shift", shift, "horizontal-scroll"],
            ["ctrl", ctrl, "horizontal-scroll"],
            ["alt", alt, "horizontal-zoom"],
            ["shift+alt", shiftAlt, "horizontal-zoom"],
        ],
    },
    {
        surface: "vScrollbar",
        expected: [
            ["none", plain, "vertical-scroll"],
            ["shift", shift, "vertical-scroll"],
            ["ctrl", ctrl, "vertical-scroll"],
            ["alt", alt, "vertical-zoom"],
            ["shift+alt", shiftAlt, "vertical-zoom"],
        ],
    },
];

describe("resolveMidiWheel — 六表面 × 五修饰键", () => {
    for (const row of MATRIX) {
        for (const [label, event, expected] of row.expected) {
            it(row.surface + " / " + label + " → " + expected, () => {
                expect(resolveMidiWheel({ surface: row.surface, event, bindings })).toBe(expected);
            });
        }
    }
});

describe("resolveMidiWheel — 优先级与边界", () => {
    it("未命中返回 none（自定义成互相不重叠的绑定）", () => {
        const sparse: MidiWheelBindings = {
            horizontalZoom: NONE,
            verticalZoom: NONE,
            scrollHorizontal: NONE,
            scrollVertical: NONE,
            keysVerticalScroll: NONE,
            keysVerticalZoom: NONE,
            keysHorizontalZoom: NONE,
            scrollbarZoom: NONE,
        };
        expect(resolveMidiWheel({ surface: "roll", event: shift, bindings: sparse })).toBe("none");
    });

    it("none 意图不拦截默认行为", () => {
        expect(midiWheelConsumesIntent("none")).toBe(false);
        expect(midiWheelConsumesIntent("vertical-scroll")).toBe(true);
    });

    it("滚动条悬停优先于一切表面规则", () => {
        expect(
            resolveMidiWheel({
                surface: "roll",
                event: plain,
                bindings,
                scrollbarZone: "vertical",
            }),
        ).toBe("vertical-scroll");
        expect(
            resolveMidiWheel({
                surface: "roll",
                event: alt,
                bindings,
                scrollbarZone: "horizontal",
            }),
        ).toBe("horizontal-zoom");
    });

    it("缩放优先于滚动（Ctrl+Shift 在卷帘上是纵向缩放）", () => {
        expect(
            resolveMidiWheel({
                surface: "roll",
                event: { ctrlKey: true, shiftKey: true, altKey: false },
                bindings,
            }),
        ).toBe("vertical-zoom");
    });
});

describe("midiWheelDelta", () => {
    it("横向滚动优先取绝对值更大的轴", () => {
        expect(midiWheelDelta("horizontal-scroll", { x: 30, y: -10 })).toBe(30);
        expect(midiWheelDelta("horizontal-scroll", { x: 4, y: -40 })).toBe(-40);
    });

    it("纵向语义只取 y", () => {
        expect(midiWheelDelta("vertical-scroll", { x: 100, y: 12 })).toBe(12);
        expect(midiWheelDelta("free-scroll", { x: 100, y: 12 })).toBe(12);
    });
});
