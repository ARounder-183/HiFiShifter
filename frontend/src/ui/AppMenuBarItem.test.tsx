/**
 * 菜单栏下拉的三件套：点击开、点外面关、Esc 关、键盘打开时焦点进菜单。
 *
 * 【为什么这四条要单独锁】8 个下拉共用这一个小组件。任何一条错，症状都是"某一张
 * 菜单打不开 / 关不掉 / 键盘用户按了方向键界面没反应" —— 而这些都发生在真实
 * 菜单栏里，单看某一处代码看不出来。
 */
// @vitest-environment jsdom
import { act, useState } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, expect, test } from "vitest";

import { AppMenuBarItem } from "./AppMenuBarItem";
import type { AppMenuItemSpec } from "./Menu";
import {
    enterMenuKeyboardMode,
    exitMenuKeyboardMode,
    installMenuKeyboardModeGuards,
    isMenuKeyboardMode,
    resetMenuKeyboardModeForTests,
} from "./menuKeyboardMode";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const ITEMS: AppMenuItemSpec[] = [
    { key: "a", label: "Alpha" },
    { key: "b", label: "Beta" },
];

let host: HTMLDivElement | null = null;
let unmount: (() => void) | null = null;

afterEach(async () => {
    if (unmount) await act(async () => unmount?.());
    host?.remove();
    host = null;
    unmount = null;
    resetMenuKeyboardModeForTests();
    document.body.innerHTML = "";
});

/** 受控包装：真实用法里 open 住在菜单栏自己的一个 state 里。 */
function Harness({ align }: { align?: "start" | "end" }) {
    const [open, setOpen] = useState(false);
    return (
        <AppMenuBarItem
            open={open}
            onOpenChange={setOpen}
            items={ITEMS}
            ariaLabel="Menu"
            align={align}
        >
            <span>Menu</span>
        </AppMenuBarItem>
    );
}

async function render(align?: "start" | "end") {
    host = document.createElement("div");
    document.body.append(host);
    const root = createRoot(host);
    await act(async () =>
        root.render(
            <div data-hs-menu-bar="">
                <Harness align={align} />
            </div>,
        ),
    );
    unmount = () => root.unmount();
    const trigger = host.querySelector<HTMLButtonElement>("button")!;
    const menu = () => document.querySelector<HTMLElement>('[role="menu"]');
    const click = async (element: Element) => {
        await act(async () => {
            element.dispatchEvent(
                new MouseEvent("click", { bubbles: true, cancelable: true, detail: 1 }),
            );
        });
    };
    /*
     * 只在**目标元素**上派发一次。真实事件不会既在目标上派发一次、又在 document 上
     * 派发一次 —— 而"点外面关闭"用的是 document 的**捕获**监听，目标上的冒泡事件
     * 同样会经过它（捕获先于目标）。多派发一次 document 事件等于凭空造了一次
     * "点在 document 上"，那当然算外面。
     */
    const pointerDown = async (element: Element) => {
        await act(async () => {
            element.dispatchEvent(
                new PointerEvent("pointerdown", { bubbles: true, cancelable: true }),
            );
        });
    };
    const press = async (key: string) => {
        await act(async () => {
            trigger.dispatchEvent(
                new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true }),
            );
        });
    };
    return { host, trigger, menu, click, pointerDown, press };
}

test("点击触发器展开菜单，aria-expanded 如实反映状态", async () => {
    const t = await render();
    expect(t.menu()).toBeNull();
    expect(t.trigger.getAttribute("aria-haspopup")).toBe("menu");
    expect(t.trigger.getAttribute("aria-expanded")).toBe("false");

    await t.click(t.trigger);
    expect(t.menu()).not.toBeNull();
    expect(t.trigger.getAttribute("aria-expanded")).toBe("true");

    // 再点一次收起 —— 触发器是**切换**，不是"只开不关"。
    await t.click(t.trigger);
    expect(t.menu()).toBeNull();
});

test("点菜单外面关闭；点菜单里面不关闭", async () => {
    const t = await render();
    await t.click(t.trigger);
    const menu = t.menu()!;

    await t.pointerDown(menu);
    expect(t.menu(), "点菜单里面不该关掉菜单").not.toBeNull();

    await t.pointerDown(document.body);
    expect(t.menu(), "点菜单外面必须关掉菜单").toBeNull();
});

test("点触发器本身不算'点外面'（否则切换会闪一下又回来）", async () => {
    /*
     * 触发器的 pointerdown 会冒泡到 document 的捕获监听。若那里把它判成"外面"，
     * 菜单先关一次、触发器的 onClick 再开一次 —— 用户看到菜单闪一下又回来，
     * 而且永远关不掉。
     */
    const t = await render();
    await t.click(t.trigger);
    expect(t.menu()).not.toBeNull();

    await t.pointerDown(t.trigger);
    expect(t.menu(), "点触发器时菜单不该被'点外面'逻辑关掉").not.toBeNull();

    await t.click(t.trigger);
    expect(t.menu(), "触发器的切换必须真的收起菜单").toBeNull();
});

test("Escape 关闭菜单", async () => {
    const t = await render();
    await t.click(t.trigger);
    await act(async () => {
        document.dispatchEvent(
            new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }),
        );
    });
    expect(t.menu()).toBeNull();
});

test("键盘打开时焦点进菜单（鼠标打开时留在触发器上）", async () => {
    /*
     * 【为什么区分】鼠标打开时焦点留在触发器上 —— 与 VS Code / Windows 菜单栏一致，
     * 用户还要能 Tab 走开。键盘打开时焦点必须进菜单，否则方向键无处可去。
     */
    const t = await render();
    await t.click(t.trigger);
    expect(t.menu()).not.toBeNull();
    // 鼠标路径：焦点没被搬进菜单。
    expect(document.activeElement === t.trigger || document.activeElement === document.body).toBe(
        true,
    );
    await t.click(t.trigger);

    // 菜单键盘模式是显式状态：进入后焦点先落第一个触发器，再按 ArrowDown 才展
    // 开并把焦点搬进菜单。
    expect(enterMenuKeyboardMode()).toBe(true);
    await t.press("ArrowDown");
    expect(t.menu()).not.toBeNull();
    // autoFocus 走的是"下一宏任务"（避开浏览器自己的焦点收尾）。
    await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 20));
    });
    expect(document.activeElement, "键盘打开后焦点必须在菜单里").toBe(t.menu());
});

test("未进入菜单键盘模式时，键盘合成的 click 与 Space 都不打开菜单", async () => {
    const t = await render();
    // 浏览器在 keyup 产生的合成 click：detail=0。自动恢复焦点后它不能激活菜单。
    await act(async () => {
        t.trigger.dispatchEvent(
            new MouseEvent("click", { bubbles: true, cancelable: true, detail: 0 }),
        );
    });
    expect(t.menu()).toBeNull();

    await t.press(" ");
    expect(t.menu()).toBeNull();
});

test("Alt 点按进入菜单键盘模式并把焦点放到第一个菜单触发器", async () => {
    const t = await render();
    const dispose = installMenuKeyboardModeGuards();
    try {
        await act(async () => {
            document.dispatchEvent(
                new KeyboardEvent("keydown", { key: "Alt", bubbles: true, cancelable: true }),
            );
            document.dispatchEvent(
                new KeyboardEvent("keyup", { key: "Alt", bubbles: true, cancelable: true }),
            );
        });
        expect(isMenuKeyboardMode()).toBe(true);
        expect(document.activeElement).toBe(t.trigger);
    } finally {
        dispose();
        exitMenuKeyboardMode({ restoreFocus: false });
    }
});

test("菜单键盘模式只接管方向键，Space / Enter 不再打开菜单", async () => {
    const t = await render();
    expect(enterMenuKeyboardMode()).toBe(true);
    await t.press(" ");
    await t.press("Enter");
    expect(t.menu(), "菜单模式不再拥有 Space / Enter").toBeNull();
    // ArrowDown 仍打开菜单（真正的弹出表面打开后才拥有 Space / Enter）。
    await t.press("ArrowDown");
    expect(t.menu()).not.toBeNull();
    await act(async () => exitMenuKeyboardMode({ restoreFocus: false }));
});

test("Alt 拖拽 / 自动重复 / blur 都不会误入菜单键盘模式", async () => {
    const t = await render();
    const dispose = installMenuKeyboardModeGuards();
    try {
        const altDown = (repeat = false) =>
            act(async () => {
                document.dispatchEvent(
                    new KeyboardEvent("keydown", {
                        key: "Alt",
                        bubbles: true,
                        cancelable: true,
                        repeat,
                    }),
                );
            });
        const altUp = () =>
            act(async () => {
                document.dispatchEvent(
                    new KeyboardEvent("keyup", { key: "Alt", bubbles: true, cancelable: true }),
                );
            });

        // Alt + 拖拽（拖拽期间没有任何 keydown，只有 pointerdown / pointermove）。
        await altDown();
        await act(async () => {
            document.dispatchEvent(new PointerEvent("pointerdown", { bubbles: true, buttons: 1 }));
            document.dispatchEvent(new PointerEvent("pointermove", { bubbles: true, buttons: 1 }));
        });
        await altUp();
        expect(isMenuKeyboardMode(), "Alt 拖拽不是 Alt 点按").toBe(false);

        // Alt 自动重复：repeat 的 keydown 不得清掉已用过的 chord。
        await altDown();
        await act(async () => {
            document.dispatchEvent(new KeyboardEvent("keydown", { key: "a", bubbles: true }));
        });
        await altDown(true);
        await altUp();
        expect(isMenuKeyboardMode(), "Alt 自动重复不是 Alt 点按").toBe(false);

        // 窗口失焦复位后再按 Alt 才重新开始判定。
        await altDown();
        await act(async () => {
            window.dispatchEvent(new Event("blur"));
        });
        await altUp();
        expect(isMenuKeyboardMode(), "blur 后的 Alt 松开不是点按").toBe(false);

        // 真正的 Alt 点按仍然进入菜单模式。
        await altDown();
        await altUp();
        expect(isMenuKeyboardMode()).toBe(true);
        expect(document.activeElement).toBe(t.trigger);
    } finally {
        dispose();
        exitMenuKeyboardMode({ restoreFocus: false });
    }
});

test("菜单条目按声明渲染成 menuitem", async () => {
    const t = await render();
    await t.click(t.trigger);
    const items = Array.from(t.menu()!.querySelectorAll('[role="menuitem"]'));
    expect(items.map((item) => item.textContent)).toEqual(["Alpha", "Beta"]);
});

test("菜单栏下拉挂的是顶部菜单变体（hs-menu--menubar）", async () => {
    /*
     * 顶部菜单的观感（行高 / 字号 / 悬停带）由 .hs-menu--menubar 变体提供；
     * 其他菜单表面不得挂它 —— 这是"只改顶部菜单"的采纳点。
     */
    const t = await render();
    await t.click(t.trigger);
    expect(t.menu()!.classList.contains("hs-menu--menubar")).toBe(true);
});

test("菜单栏有菜单开着时，指针滑过别的标题直接切换；滑过后点一下关闭它", async () => {
    /*
     * 菜单栏的标准交互：一张菜单开着时，滑过另一个标题就把那张切换过来 ——
     * 否则用户只能先关掉当前菜单再打开另一个（菜单矮窗口下甚至被当前菜单盖住）。
     */
    const FIRST: AppMenuItemSpec[] = [{ key: "a", label: "Alpha" }];
    const SECOND: AppMenuItemSpec[] = [{ key: "b", label: "Beta" }];
    function Pair() {
        const [open, setOpen] = useState<"first" | "second" | null>(null);
        return (
            <div data-hs-menu-bar="">
                <AppMenuBarItem
                    open={open === "first"}
                    onOpenChange={(value) => setOpen(value ? "first" : null)}
                    peerMenuOpen={open !== null}
                    items={FIRST}
                    ariaLabel="First"
                >
                    <span>First</span>
                </AppMenuBarItem>
                <AppMenuBarItem
                    open={open === "second"}
                    onOpenChange={(value) => setOpen(value ? "second" : null)}
                    peerMenuOpen={open !== null}
                    items={SECOND}
                    ariaLabel="Second"
                >
                    <span>Second</span>
                </AppMenuBarItem>
            </div>
        );
    }
    host = document.createElement("div");
    document.body.append(host);
    const root = createRoot(host);
    await act(async () => root.render(<Pair />));
    unmount = () => root.unmount();
    const triggers = Array.from(host.querySelectorAll<HTMLButtonElement>("button"));
    const click = async (element: Element) => {
        await act(async () => {
            element.dispatchEvent(
                new MouseEvent("click", { bubbles: true, cancelable: true, detail: 1 }),
            );
        });
    };

    await click(triggers[0]);
    expect(triggers[0].getAttribute("aria-expanded")).toBe("true");

    // 悬停到第二个标题：React 的 onPointerEnter 由 pointerover 合成。
    await act(async () => {
        triggers[1].dispatchEvent(
            new PointerEvent("pointerover", { bubbles: true, relatedTarget: null }),
        );
    });
    expect(triggers[0].getAttribute("aria-expanded")).toBe("false");
    expect(triggers[1].getAttribute("aria-expanded")).toBe("true");

    // 滑过展开之后点一下标题：与正常点按一致，关闭当前菜单（不能像以前那样
    // 被当成"确认切换"而吃掉这一下点击，需要点两次才关）。
    await click(triggers[1]);
    expect(triggers[1].getAttribute("aria-expanded")).toBe("false");

    // 再点一下重新打开 —— 触发器始终是正常的切换。
    await click(triggers[1]);
    expect(triggers[1].getAttribute("aria-expanded")).toBe("true");
});
