// @vitest-environment jsdom
/*
 * 滚轮归属判据（`wheelPolicy`）的契约。
 *
 * 判据是「控件 × 容器」：没有可纵向滚动的祖先 → 与今天的 always 等价；
 * 有 → 只有控件拥有焦点时才允许（否则事件原样冒泡给容器）。
 */
import { afterEach, describe, expect, test } from "vitest";

import { hasVerticalScrollableAncestor, ownsFocus, wheelPolicyAllows } from "./wheelPolicy";

afterEach(() => {
    document.body.innerHTML = "";
});

/** jsdom 没有布局引擎：用 defineProperty 模拟「可滚」的两个读数。 */
function makeScrollable(
    el: HTMLElement,
    overflowY: string,
    scrollHeight = 300,
    clientHeight = 100,
) {
    el.style.overflowY = overflowY;
    Object.defineProperty(el, "scrollHeight", { configurable: true, value: scrollHeight });
    Object.defineProperty(el, "clientHeight", { configurable: true, value: clientHeight });
    return el;
}

function makeControl(): HTMLButtonElement {
    const control = document.createElement("button");
    document.body.appendChild(control);
    return control;
}

describe("hasVerticalScrollableAncestor", () => {
    test("没有祖先 → false", () => {
        const control = makeControl();
        expect(hasVerticalScrollableAncestor(control)).toBe(false);
    });

    test("overflow-y:auto 且真的能滚 → true", () => {
        const box = makeScrollable(document.createElement("div"), "auto");
        document.body.appendChild(box);
        const control = document.createElement("button");
        box.appendChild(control);
        expect(hasVerticalScrollableAncestor(control)).toBe(true);
    });

    test("overflow-y:scroll → true（滚动条常驻）", () => {
        const box = makeScrollable(document.createElement("div"), "scroll");
        document.body.appendChild(box);
        const control = document.createElement("button");
        box.appendChild(control);
        expect(hasVerticalScrollableAncestor(control)).toBe(true);
    });

    test("overflow-y:hidden 的裁切盒不算容器", () => {
        const box = makeScrollable(document.createElement("div"), "hidden");
        document.body.appendChild(box);
        const control = document.createElement("button");
        box.appendChild(control);
        expect(hasVerticalScrollableAncestor(control)).toBe(false);
    });

    test("scrollHeight 没超过 clientHeight（滚不动）不算容器", () => {
        const box = makeScrollable(document.createElement("div"), "auto", 100, 100);
        document.body.appendChild(box);
        const control = document.createElement("button");
        box.appendChild(control);
        expect(hasVerticalScrollableAncestor(control)).toBe(false);
    });

    test("body 的整页滚动不算容器", () => {
        makeScrollable(document.body, "auto");
        const control = makeControl();
        expect(hasVerticalScrollableAncestor(control)).toBe(false);
    });
});

describe("ownsFocus", () => {
    test("焦点在元素自身 / 其后代 → true", () => {
        const box = document.createElement("div");
        const input = document.createElement("input");
        box.appendChild(input);
        document.body.appendChild(box);
        input.focus();
        expect(ownsFocus(box)).toBe(true);
        expect(ownsFocus(input)).toBe(true);
    });

    test("焦点不在元素内 → false", () => {
        const box = document.createElement("div");
        const other = document.createElement("button");
        document.body.appendChild(box);
        document.body.appendChild(other);
        other.focus();
        expect(ownsFocus(box)).toBe(false);
    });
});

describe("wheelPolicyAllows", () => {
    test("auto：没有可滚动祖先 ⇒ 允许（与 always 等价）", () => {
        const control = makeControl();
        expect(wheelPolicyAllows(control, "auto")).toBe(true);
    });

    test("auto：有可滚动祖先且没有焦点 ⇒ 拒绝", () => {
        const box = makeScrollable(document.createElement("div"), "auto");
        document.body.appendChild(box);
        const control = document.createElement("button");
        box.appendChild(control);
        expect(wheelPolicyAllows(control, "auto")).toBe(false);
    });

    test("auto：有可滚动祖先但焦点在控件内（含后代 input）⇒ 允许", () => {
        const box = makeScrollable(document.createElement("div"), "auto");
        document.body.appendChild(box);
        const wrapper = document.createElement("div");
        const input = document.createElement("input");
        wrapper.appendChild(input);
        box.appendChild(wrapper);
        input.focus();
        expect(wheelPolicyAllows(wrapper, "auto")).toBe(true);
    });

    test("always 直接短路：即使有可滚动祖先且无焦点也允许", () => {
        const box = makeScrollable(document.createElement("div"), "auto");
        document.body.appendChild(box);
        const control = document.createElement("button");
        box.appendChild(control);
        expect(wheelPolicyAllows(control, "always")).toBe(true);
    });

    test("never 直接短路：即使没有可滚动祖先也拒绝", () => {
        const control = makeControl();
        expect(wheelPolicyAllows(control, "never")).toBe(false);
    });
});
