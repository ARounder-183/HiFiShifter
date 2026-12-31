// @vitest-environment jsdom
/*
 * 菜单项的"为什么点不了"必须**看得见**。
 *
 * 【为什么这条必须有】`AppTooltipProvider` 在菜单弹出期间全局抑制气泡
 * （`components/AppTooltip.tsx`，见 `docs/i18n/style-guide.md` §3.5）。于是挂在菜单项
 * 上的 `data-tooltip` **一次都不会显示** —— 而 `dawControlledReason()` 与整族"插件里
 * 为什么不能做这件事"的解释正是挂在那里的。它们从来没被渲染过，没人发现。
 *
 * 修法是把通道换成正立文本：禁用项的第二行弱化小字。本用例钉住三件事：
 * 1. 禁用 + 有理由 ⇒ 理由可见；
 * 2. 可用项 ⇒ 不渲染第二行（否则每张菜单都变高）；
 * 3. 理由**不再**走 `data-tooltip`（那条通道是死的，留着只会让下一个人以为它在工作）。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test } from "vitest";

import { AppContextMenu, type AppMenuItemSpec } from "./Menu";
import { collapseMenuSeparators } from "./menuSpecs";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(() => {
    act(() => root.unmount());
    document.body.innerHTML = "";
});

function mountMenu(items: AppMenuItemSpec[]): void {
    act(() => {
        root.render(
            <AppContextMenu
                x={10}
                y={10}
                items={items}
                onClose={() => {
                    /* 本用例不触发关闭 */
                }}
            />,
        );
    });
}

function menuItems(): HTMLButtonElement[] {
    return [...document.body.querySelectorAll<HTMLButtonElement>(".hs-menu__item")];
}

function hover(element: Element): void {
    // React 的 onMouseEnter 由 mouseover/mouseout 合成，因此派发 mouseover 即可。
    element.dispatchEvent(new MouseEvent("mouseover", { bubbles: true, relatedTarget: null }));
}

test("禁用项把理由渲染成第二行，而不是挂在死掉的 tooltip 通道上", () => {
    mountMenu([
        { key: "a", label: "Delete track", disabled: true, description: "The host owns this" },
    ]);
    const [item] = menuItems();
    // 原语用 `aria-disabled`（原生 `disabled` 不派发 mouseenter —— 见下面的用例）。
    expect(item.disabled).toBe(false);
    expect(item.getAttribute("aria-disabled")).toBe("true");
    expect(item.querySelector(".hs-menu__description")?.textContent).toBe("The host owns this");
    // 通道换过之后不能再往 data-tooltip 上写：那条路在菜单里永远不显示。
    expect(item.getAttribute("data-tooltip")).toBeNull();
});

test("可用项不渲染第二行（理由只在点不了的时候才有意义）", () => {
    mountMenu([{ key: "a", label: "Delete track", description: "The host owns this" }]);
    const [item] = menuItems();
    expect(item.disabled).toBe(false);
    expect(item.getAttribute("aria-disabled")).toBeNull();
    expect(item.querySelector(".hs-menu__description")).toBeNull();
});

test("禁用但没有理由时不留空行", () => {
    mountMenu([{ key: "a", label: "Delete track", disabled: true }]);
    const [item] = menuItems();
    expect(item.querySelector(".hs-menu__description")).toBeNull();
});

/*
 * ── 菜单项的三态模型 ────────────────────────────────────────────────────────
 *
 *   命令     │ 正常文字 │ 悬停：--qt-menu-item-hover 底 │ 可点
 *   禁用命令 │ 弱化文字 │ 悬停：同一底色（文字仍弱化）  │ 不可点
 *   分组标题 │ 11px 半粗│ 无悬停                        │ 不可点
 *
 * 【为什么禁用项必须可高亮】菜单里"标题"与"命令"的差别**只能**靠"能不能被
 * 指到"表达 —— 两者都是灰字。把禁用项做成标题，用户就再也分不清"这一段没有
 * 命令"与"这一段有命令但现在不能用"。原生菜单（Windows / macOS / REAPER /
 * Ableton）全部是"禁用项可高亮、不可激活"。
 *
 * 【为什么不能只改 CSS】原生 `<button disabled>` 在 Chromium 上**根本不派发**
 * mouseenter / mousemove —— CSS 改了也不会触发。所以 DOM 必须改。
 */
test("禁用项仍能被指针点亮（悬停带 = 这是一行）", () => {
    mountMenu([
        { key: "a", label: "Cut" },
        { key: "b", label: "Delete track", disabled: true, description: "The host owns this" },
    ]);
    const [, disabledItem] = menuItems();
    act(() => hover(disabledItem!));
    expect(disabledItem!.getAttribute("data-active")).toBe("1");
    // 高亮只说"指针在这一行"，不说"这一行能点"：禁用标记必须同时还在。
    expect(disabledItem!.getAttribute("aria-disabled")).toBe("true");
});

test("禁用项的三条激活路径都不触发命令", () => {
    let selected = 0;
    mountMenu([
        {
            key: "a",
            label: "Delete track",
            disabled: true,
            onSelect: () => {
                selected += 1;
            },
        },
    ]);
    const [item] = menuItems();

    // ① 点击。`aria-disabled` 不会让浏览器拦住 click，必须自己早退。
    act(() => {
        item!.click();
    });
    expect(selected, "点击").toBe(0);

    // ② / ③ 回车与空格。焦点真的落在项上时（手写菜单、子面板就是这种形态），
    //        原生 `<button>` 会用 Enter / Space 合成一次 click —— 必须先拦下默认行为。
    for (const key of ["Enter", " "]) {
        const event = new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true });
        act(() => {
            item!.dispatchEvent(event);
        });
        expect(event.defaultPrevented, `${key} 必须被拦下`).toBe(true);
        expect(selected, key).toBe(0);
    }

    // 指针停在它上面时按回车：走的是 `AppContextMenu` 的 activeIndex 激活路径
    // （焦点在菜单壳上，不在项上）。那条路径同样必须在 disabled 处早退。
    act(() => hover(item!));
    const fromShell = new KeyboardEvent("keydown", {
        key: "Enter",
        bubbles: true,
        cancelable: true,
    });
    act(() => {
        document.body.dispatchEvent(fromShell);
    });
    expect(selected, "菜单壳上的回车").toBe(0);
});

test("标题行不参与高亮（它不是一条命令）", () => {
    mountMenu([
        { key: "h", label: "Group", heading: true },
        { key: "a", label: "Cut" },
    ]);
    const heading = document.body.querySelector(".hs-menu__label");
    expect(heading).toBeTruthy();
    act(() => hover(heading!));
    expect(document.body.querySelector('[data-active="1"]')).toBeNull();
});

/*
 * 分隔线的收敛：三个菜单模型（片段 / 轨道 / MIDI）都踩过同一组坑 ——
 * 段首悬空线、两条线连在一起、子菜单空了却仍然画出"点不开的箭头"。
 * 规则只有一份，所以测试也只有一份。
 */
test("段首不带分隔线，连续两条只留一条", () => {
    const collapsed = collapseMenuSeparators([
        { key: "a", label: "A", separatorBefore: true },
        { key: "b", label: "B", separatorBefore: true },
        { key: "c", label: "C" },
        { key: "d", label: "D", separatorBefore: true },
    ]);
    expect(collapsed.map((item) => item.separatorBefore)).toEqual([false, true, false, true]);
});

test("空子菜单被整体丢弃（不会留下一个点不开的箭头）", () => {
    const collapsed = collapseMenuSeparators([
        { key: "a", label: "A" },
        { key: "empty", label: "E", items: [] },
        { key: "b", label: "B" },
    ]);
    expect(collapsed.map((item) => item.key)).toEqual(["a", "b"]);
});

test("嵌套的空子菜单也会被丢弃", () => {
    const collapsed = collapseMenuSeparators([
        { key: "a", label: "A" },
        { key: "outer", label: "O", items: [{ key: "inner", label: "I", items: [] }] },
    ]);
    expect(collapsed.map((item) => item.key)).toEqual(["a"]);
});

test("收敛不丢条目字段（onSelect / checked / disabled 原样保留）", () => {
    const onSelect = (): void => undefined;
    const collapsed = collapseMenuSeparators([
        { key: "a", label: "A", onSelect, checked: true, disabled: false, danger: true },
    ]);
    expect(collapsed[0]).toMatchObject({ checked: true, danger: true });
    expect(collapsed[0]!.onSelect).toBe(onSelect);
});

test("右键菜单无高亮项时仍吞掉 Space / Enter，不让原对象向下滚动", () => {
    let selected = 0;
    mountMenu([
        {
            key: "a",
            label: "Cut",
            onSelect: () => {
                selected += 1;
            },
        },
    ]);
    // 右键打开后没有悬停高亮项（activeIndex === -1）。
    expect(document.querySelector('[data-active="1"]')).toBeNull();
    for (const key of [" ", "Enter"]) {
        const event = new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true });
        act(() => document.dispatchEvent(event));
        expect(event.defaultPrevented, `${key} 必须被菜单吞掉`).toBe(true);
    }
    expect(selected, "没有高亮项时不得激活任何命令").toBe(0);
});
