/**
 * 滚轮缩放的**锚点表**（纯函数）。
 *
 * 三处错误各对应一条断言：
 * 1. 琴键列在卷帘左侧 —— 直接拿 clientX 会得到负数锚点（缩放中心跑到 0 秒）；
 * 2. 标尺在卷帘上方 —— 直接拿 clientY 会得到负数锚点（中心跑到视口上方）；
 * 3. 控制器行在卷帘下方 —— 直接拿 clientY 会落在面板底部。
 */
import { describe, expect, it } from "vitest";

import { resolveMidiWheelAnchor, type MidiWheelAnchorRect } from "./midiWheelAnchor";
import type { MidiWheelSurface } from "./midiWheelMatrix";

/** 卷帘的滚动容器：左边 56px 是琴键列、上方 24px 是标尺、下方是控制器行。 */
const RECT: MidiWheelAnchorRect = { left: 56, top: 24, width: 800, height: 400 };

const SURFACES: readonly MidiWheelSurface[] = [
    "roll",
    "ruler",
    "keys",
    "controllerLane",
    "hScrollbar",
    "vScrollbar",
];

/** 指针在卷帘左缘 / 右缘 / 上缘 / 下缘 / 正中（含明显越界的两个）。 */
const POINTERS = [
    { clientX: 56, clientY: 24, label: "左上角" },
    { clientX: 856, clientY: 424, label: "右下角" },
    { clientX: 456, clientY: 224, label: "正中" },
    { clientX: 0, clientY: 0, label: "面板外（左上）" },
    { clientX: 2000, clientY: 2000, label: "面板外（右下）" },
    { clientX: 10, clientY: 300, label: "琴键列上" },
    { clientX: 400, clientY: 10, label: "标尺上" },
    { clientX: 400, clientY: 600, label: "控制器行上" },
];

describe("resolveMidiWheelAnchor", () => {
    it("六个表面 × 八个指针：结果恒落在滚动容器内", () => {
        for (const surface of SURFACES) {
            for (const pointer of POINTERS) {
                const anchor = resolveMidiWheelAnchor({ surface, event: pointer, rect: RECT });
                expect(anchor.clientX, surface + " @ " + pointer.label).toBeGreaterThanOrEqual(
                    RECT.left,
                );
                expect(anchor.clientX, surface + " @ " + pointer.label).toBeLessThanOrEqual(
                    RECT.left + RECT.width,
                );
                expect(anchor.clientY, surface + " @ " + pointer.label).toBeGreaterThanOrEqual(
                    RECT.top,
                );
                expect(anchor.clientY, surface + " @ " + pointer.label).toBeLessThanOrEqual(
                    RECT.top + RECT.height,
                );
            }
        }
    });

    it("卷帘：两轴都按指针", () => {
        const anchor = resolveMidiWheelAnchor({
            surface: "roll",
            event: { clientX: 300, clientY: 200 },
            rect: RECT,
        });
        expect(anchor).toEqual({ clientX: 300, clientY: 200 });
    });

    it("琴键列：横向锚在视口中心，不是负数", () => {
        const anchor = resolveMidiWheelAnchor({
            surface: "keys",
            event: { clientX: 10, clientY: 200 },
            rect: RECT,
        });
        expect(anchor.clientX).toBe(RECT.left + RECT.width / 2);
        expect(anchor.clientY).toBe(200);
    });

    it("标尺：纵向锚在视口中心，不是上方", () => {
        const anchor = resolveMidiWheelAnchor({
            surface: "ruler",
            event: { clientX: 300, clientY: 10 },
            rect: RECT,
        });
        expect(anchor.clientX).toBe(300);
        expect(anchor.clientY).toBe(RECT.top + RECT.height / 2);
    });

    it("控制器行：纵向锚在视口中心，不是面板底部", () => {
        const anchor = resolveMidiWheelAnchor({
            surface: "controllerLane",
            event: { clientX: 300, clientY: 600 },
            rect: RECT,
        });
        expect(anchor.clientX).toBe(300);
        expect(anchor.clientY).toBe(RECT.top + RECT.height / 2);
    });

    it("滚动条：只有自己那一轴跟指针", () => {
        const horizontal = resolveMidiWheelAnchor({
            surface: "hScrollbar",
            event: { clientX: 300, clientY: 600 },
            rect: RECT,
        });
        expect(horizontal.clientX).toBe(300);
        expect(horizontal.clientY).toBe(RECT.top + RECT.height / 2);
        const vertical = resolveMidiWheelAnchor({
            surface: "vScrollbar",
            event: { clientX: 10, clientY: 200 },
            rect: RECT,
        });
        expect(vertical.clientX).toBe(RECT.left + RECT.width / 2);
        expect(vertical.clientY).toBe(200);
    });
});
