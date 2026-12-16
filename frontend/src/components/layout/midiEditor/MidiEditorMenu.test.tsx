// @vitest-environment jsdom
/**
 * MIDI 菜单**渲染层**的契约。
 *
 * 条目本身由 `midiMenuModel` 的纯函数算好（能力位、情境禁用、分隔线收敛都在那边
 * 有单测）。这里只钉渲染层的四件事 —— 它们都是"数据对了但画面还是错"的地方：
 *
 * 1. **挂载位置**：菜单必须进 `menuPortalContainer()`。渲染在面板内部会被
 *    `overflow: hidden` 的滚动区裁掉（右键靠近底部时只露半行），而这类缺陷在
 *    数据层完全看不出来。
 * 2. **快捷键列**：`entry.shortcut` 必须真的画出来。它是"命令只有一份词汇表"的
 *    可见证据 —— 用户改了键，菜单上的提示跟着变。
 * 3. **不解释原因**：禁用项只有灰态，没有第二行说明 —— 与 ClipContextMenu 同一约定。
 * 4. **关闭与派发**：Esc 走 `onClose`；点条目把 `command` + `payload` 原样交回。
 */
import { act, type ComponentProps } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { menuPortalContainer } from "../../../ui/portalContainer";
import { MidiEditorMenu } from "./MidiEditorMenu";
import { clearMidiLayers, popTopMidiLayer } from "./midiLayerStack";
import type { AppMenuItemSpec } from "../../../ui/Menu";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    localStorage.setItem("hifishifter.locale", "en-US");
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
    // 层栈是模块级的：一个用例留下的层会让下一个用例的 Esc 去关它。
    clearMidiLayers();
});

/**
 * 条目自带 `onSelect`（模型产出 `AppMenuItemSpec`，见 `midiMenuModel`）。
 *
 * 【为什么用 spy 包一层】这里要验证的是"点了之后确实把命令派发出去"，
 * 而不是"渲染端把两个 props 拼对了" —— 后者正是适配层消失的原因。
 */
function makeItems(onCommand: (command: string, payload?: string) => void): AppMenuItemSpec[] {
    return [
        { key: "cut", label: "Cut", shortcut: "Ctrl+X", onSelect: () => onCommand("cut") },
        { key: "copy", label: "Copy", shortcut: "Ctrl+C", onSelect: () => onCommand("copy") },
        {
            key: "quantize",
            label: "Quantize...",
            disabled: true,
            onSelect: () => onCommand("quantize", "1/16"),
        },
        {
            key: "lane",
            label: "Lane",
            items: [
                {
                    key: "lane-velocity",
                    label: "Velocity",
                    onSelect: () => onCommand("setLane", "velocity"),
                },
            ],
        },
    ];
}

async function mountMenu(overrides: Partial<ComponentProps<typeof MidiEditorMenu>> = {}) {
    const onCommand = vi.fn();
    const onClose = vi.fn();
    await act(async () => {
        root.render(
            <AppThemeProvider>
                <I18nProvider>
                    <MidiEditorMenu
                        menu={{ x: 40, y: 60 }}
                        items={makeItems(onCommand)}
                        onClose={onClose}
                        ariaLabel="MIDI menu"
                        {...overrides}
                    />
                </I18nProvider>
            </AppThemeProvider>,
        );
    });
    return { onCommand, onClose };
}

/** 菜单只在这里查 —— 它被 portal 到容器里，不在挂载点。 */
function menuEl(): HTMLElement {
    const el = document.querySelector<HTMLElement>('[role="menu"]');
    expect(el, "菜单没有渲染出 role=menu 的容器").not.toBeNull();
    return el!;
}

function itemsNamed(text: string): HTMLElement[] {
    return Array.from(document.querySelectorAll<HTMLElement>('[role="menuitem"]')).filter((node) =>
        (node.textContent ?? "").includes(text),
    );
}

test("菜单进的是弹出面容器，不是挂载点内部", async () => {
    /*
     * 【为什么在挂载**之前**取容器】`createPortal` 的目标在渲染阶段解析，那一刻
     * `.radix-themes` 还没进 DOM（主题 provider 的节点与本子树同一次提交才出现），
     * 因此这里解析到的是兜底容器 `document.body`。生产环境里主题壳早就挂好了，
     * 菜单落在 `.radix-themes` 内、能拿到完整的 `--qt-*` 令牌 —— 这条断言要验的
     * 只是"它不在挂载点里"，而不是"它一定在某个具体容器里"。
     */
    const portal = menuPortalContainer();
    await mountMenu();
    expect(portal.contains(menuEl())).toBe(true);
    // 挂载点里只剩一个空壳：菜单被裁切的前提就是它留在面板的滚动区里。
    expect(host.querySelector('[role="menu"]')).toBeNull();
});

test("快捷键列来自条目数据（用户改键后菜单跟着变）", async () => {
    await mountMenu();
    const cut = itemsNamed("Cut")[0]!;
    expect(cut.textContent).toContain("Ctrl+X");
    const copy = itemsNamed("Copy")[0]!;
    expect(copy.textContent).toContain("Ctrl+C");
});

test("禁用项只有灰态，没有第二行说明", async () => {
    await mountMenu();
    const quantize = itemsNamed("Quantize")[0]!;
    // 与 ClipContextMenu 同一条约定：情境不满足只用 disabled 表示，不解释原因。
    // 说明行会把禁用项撑成两倍高，而信息量只有一句"现在不能做"。
    expect(quantize.textContent).toBe("Quantize...");
    // 原语用 `aria-disabled`：原生 `disabled` 不派发 mouseenter，禁用项因此永远
    // 拿不到悬停带 —— 而"禁用项"与"分组标题"的区别只能靠悬停带来表达。
    // 激活由原语自己早退（onClick / onKeyDown），方向键由 MENU_ITEM_SELECTOR 跳过。
    expect(quantize.getAttribute("aria-disabled")).toBe("true");
});

test("点条目把 command 与 payload 原样交回", async () => {
    const { onCommand } = await mountMenu();
    const copy = itemsNamed("Copy")[0]!;
    await act(async () => {
        copy.click();
    });
    expect(onCommand).toHaveBeenCalledWith("copy");
});

test("Esc 走 onClose，而不是留给面板自己猜", async () => {
    const { onClose } = await mountMenu();
    const menu = menuEl();
    await act(async () => {
        menu.dispatchEvent(
            new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }),
        );
    });
    expect(onClose).toHaveBeenCalled();
});

test("menu 为 null 时什么都不渲染（关闭后不留残影）", async () => {
    await mountMenu({ menu: null });
    expect(document.querySelector('[role="menu"]')).toBeNull();
});

/*
 * 【为什么菜单也要登记成面板的一层】全局快捷键分发器在 window 捕获阶段就命中
 * 裸 Esc（`midiEditor.deselect`）并 `stopPropagation()`，菜单自己的
 * `document` 监听永远收不到 —— 用户看到的是"Esc 关不掉菜单，选区却被清空"。
 * 登记成层之后，Esc 的出口只剩面板模型那一个监听，顺序是"手势 → 层栈 → 选区"。
 */
test("菜单开着时是面板的一层：Esc 先关菜单", async () => {
    const { onClose } = await mountMenu();
    expect(popTopMidiLayer()).toBe(true);
    expect(onClose).toHaveBeenCalled();
});

test("菜单没开时层栈里没有它（Esc 不会被空层吃掉）", async () => {
    await mountMenu({ menu: null });
    expect(popTopMidiLayer()).toBe(false);
});
