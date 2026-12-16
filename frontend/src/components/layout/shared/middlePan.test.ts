// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { beginMiddlePan, resolveMiddlePanRegion, type MiddlePanRegion } from "./middlePan";

function region(axis: "x" | "y" | "xy", selector: string): MiddlePanRegion {
    return {
        axis,
        matches: (target) => target.closest(selector) != null,
        onPan: () => undefined,
    };
}

describe("middlePan", () => {
    it("第一个命中的区域决定轴", () => {
        const root = document.createElement("div");
        root.innerHTML = '<div data-hs-time-ruler><span id="t"></span></div>';
        const target = root.querySelector("#t")!;
        expect(resolveMiddlePanRegion(target, [region("x", "[data-hs-time-ruler]")])?.axis).toBe(
            "x",
        );
    });

    it("找不到区域 ⇒ null（工具条 / 空白不启动）", () => {
        const root = document.createElement("div");
        root.innerHTML = "<span id='t'></span>";
        expect(
            resolveMiddlePanRegion(root.querySelector("#t"), [region("x", "[data-x]")]),
        ).toBeNull();
    });

    it("只接受鼠标中键；其它按键返回 null", () => {
        const root = document.createElement("div");
        const event = new PointerEvent("pointerdown", {
            button: 0,
            pointerType: "mouse",
            clientX: 0,
            clientY: 0,
        });
        expect(beginMiddlePan({ event, root, regions: [region("xy", "*")] })).toBeNull();
    });

    it("可编辑元素不启动平移", () => {
        const root = document.createElement("div");
        root.innerHTML = "<input id='i' />";
        const event = new PointerEvent("pointerdown", {
            button: 1,
            pointerType: "mouse",
            clientX: 0,
            clientY: 0,
        });
        expect(
            beginMiddlePan({
                event,
                root,
                regions: [region("xy", "*")],
            }),
        ).toBeNull();
    });
});
