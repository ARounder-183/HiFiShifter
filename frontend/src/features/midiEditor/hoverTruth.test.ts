import { describe, expect, it } from "vitest";
import { resolveHoverAfterGesture } from "./hoverTruth";

const event = { clientX: 120, clientY: 40, pointerId: 7 } as PointerEvent;
const last = { clientX: 10, clientY: 20, pointerId: 3 };

describe("resolveHoverAfterGesture", () => {
    it("有收尾事件时用事件坐标，不用最后一次移动", () => {
        expect(
            resolveHoverAfterGesture({
                event,
                lastMove: last,
                insideCanvas: true,
                cancelled: false,
            }),
        ).toEqual({ clientX: 120, clientY: 40, pointerId: 7 });
    });

    it("取消一律不重算", () => {
        expect(
            resolveHoverAfterGesture({
                event,
                lastMove: last,
                insideCanvas: true,
                cancelled: true,
            }),
        ).toBeNull();
    });

    it("指针不在画布内不显示悬停", () => {
        expect(
            resolveHoverAfterGesture({
                event,
                lastMove: last,
                insideCanvas: false,
                cancelled: false,
            }),
        ).toBeNull();
    });

    it("没有事件（失焦 / 系统抢占）才退回最后移动", () => {
        expect(
            resolveHoverAfterGesture({
                event: null,
                lastMove: last,
                insideCanvas: false,
                cancelled: false,
            }),
        ).toEqual(last);
    });

    it("没有事件也没有最后移动 ⇒ null", () => {
        expect(
            resolveHoverAfterGesture({
                event: null,
                lastMove: null,
                insideCanvas: true,
                cancelled: false,
            }),
        ).toBeNull();
    });

    it("多指针：收尾事件的 pointerId 原样带出", () => {
        const second = { clientX: 1, clientY: 2, pointerId: 99 } as PointerEvent;
        expect(
            resolveHoverAfterGesture({
                event: second,
                lastMove: last,
                insideCanvas: true,
                cancelled: false,
            })?.pointerId,
        ).toBe(99);
    });
});
