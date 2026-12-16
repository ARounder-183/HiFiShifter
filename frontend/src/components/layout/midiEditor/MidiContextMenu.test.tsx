// @vitest-environment jsdom
/**
 * `MidiContextMenu`：面板里**唯一**的菜单渲染入口。
 *
 * 【为什么它值得单独一组测试】这条路径此前是"每个组件自己 portal 一次、自己决定
 * 要不要登记层"。结果：内容长度手柄的菜单**没有** portal，落在一条
 * `pointer-events: none` 的浮层里 —— 而 `pointer-events` 是继承属性，于是菜单
 * 继承了 `none`，`document.elementFromPoint` 在菜单项中心返回的是底下的画布。
 * 菜单看得见、点不到，三条命令从上线那天起没有生效过一次。
 *
 * 单测量不到 `elementFromPoint`（jsdom 没有命中测试），但能量到它的**前提**：
 * 菜单必须在调用方的布局盒之外，而且必须在面板的层栈里。这两件事就是本文件。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiContextMenu } from "./MidiContextMenu";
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

const ITEMS: AppMenuItemSpec[] = [{ key: "fit", label: "Fit to content", onSelect: () => {} }];

/**
 * 把菜单渲染在一个 `pointer-events: none` 的祖先里 —— 与生产里
 * `MidiTakeLengthHandle` 的处境**逐字同构**。
 */
async function mountInsidePointerEventsNone(onClose: () => void, id = "takeLengthMenu") {
    await act(async () => {
        root.render(
            <AppThemeProvider>
                <I18nProvider>
                    <div className="pointer-events-none" data-testid="host-box">
                        <MidiContextMenu
                            id={id}
                            x={40}
                            y={60}
                            items={ITEMS}
                            onClose={onClose}
                            ariaLabel="Take length"
                        />
                    </div>
                </I18nProvider>
            </AppThemeProvider>,
        );
    });
}

test("菜单离开调用方的布局盒（不再继承 pointer-events: none）", async () => {
    await mountInsidePointerEventsNone(vi.fn());
    const menu = document.querySelector<HTMLElement>(".hs-menu");
    expect(menu, "菜单没有渲染出来").not.toBeNull();
    /*
     * 【为什么查 closest 而不是查父节点】`pointer-events` 是继承属性：只要菜单
     * 还是那个 `.pointer-events-none` 盒子的后代，它自己算出来的值就是 `none`，
     * 不管中间隔了几层。
     */
    expect(menu!.closest(".pointer-events-none")).toBeNull();
    expect(host.querySelector(".hs-menu")).toBeNull();
});

test("登记为面板的一层：popTopMidiLayer 会关掉它", async () => {
    const onClose = vi.fn();
    await mountInsidePointerEventsNone(onClose);
    expect(popTopMidiLayer()).toBe(true);
    expect(onClose).toHaveBeenCalledTimes(1);
});

test("层 id 用调用方给的那个（琴键菜单与内容长度菜单不是同一层）", async () => {
    /*
     * 【为什么 id 必填】层栈用**身份**查找而不是 pop()：另一个层可能先自己关了。
     * 两个菜单共用同一个 id 时，"关掉最上面一层"仍然正确，但调试与门禁读到的
     * 层名会骗人 —— 而 `G-POPUP-REGISTERED` 正是按 id 数表面的。
     */
    const onClose = vi.fn();
    await mountInsidePointerEventsNone(onClose, "keysMenu");
    expect(popTopMidiLayer()).toBe(true);
    expect(onClose).toHaveBeenCalledTimes(1);
});
