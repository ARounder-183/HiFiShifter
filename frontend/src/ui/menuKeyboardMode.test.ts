// @vitest-environment jsdom
/**
 * Alt 点按状态机的边界：拖拽修饰键 / 重复 / 滚轮 / 右键 / 失焦 / 模态抑制。
 */
import { act } from "react";
import { afterEach, expect, test } from "vitest";

import {
    exitMenuKeyboardMode,
    installMenuKeyboardModeGuards,
    isMenuKeyboardMode,
    resetMenuKeyboardModeForTests,
} from "./menuKeyboardMode";
import { acquireShortcutSuppression, releaseShortcutSuppression } from "./shortcutScope";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let dispose: (() => void) | null = null;
afterEach(() => {
    dispose?.();
    dispose = null;
    exitMenuKeyboardMode({ restoreFocus: false });
    resetMenuKeyboardModeForTests();
    document.body.innerHTML = "";
});

function installBar() {
    const bar = document.createElement("div");
    bar.dataset.hsMenuBar = "";
    const trigger = document.createElement("button");
    trigger.dataset.hsMenuTrigger = "";
    bar.append(trigger);
    document.body.append(bar);
    dispose = installMenuKeyboardModeGuards();
    return trigger;
}

async function altTap() {
    await act(async () => {
        document.dispatchEvent(
            new KeyboardEvent("keydown", { key: "Alt", bubbles: true, cancelable: true }),
        );
        document.dispatchEvent(
            new KeyboardEvent("keyup", { key: "Alt", bubbles: true, cancelable: true }),
        );
    });
}

async function altWith(event: Event) {
    await act(async () => {
        document.dispatchEvent(
            new KeyboardEvent("keydown", { key: "Alt", bubbles: true, cancelable: true }),
        );
        document.dispatchEvent(event);
        document.dispatchEvent(
            new KeyboardEvent("keyup", { key: "Alt", bubbles: true, cancelable: true }),
        );
    });
}

test("Alt 按住时滚轮 / 右键 / 触摸 / 任意 pointerdown 都算修饰键和弦", async () => {
    const trigger = installBar();
    await altWith(new WheelEvent("wheel", { bubbles: true }));
    expect(isMenuKeyboardMode()).toBe(false);

    await altWith(new MouseEvent("contextmenu", { bubbles: true, cancelable: true }));
    expect(isMenuKeyboardMode()).toBe(false);

    await altWith(new Event("touchstart", { bubbles: true }));
    expect(isMenuKeyboardMode()).toBe(false);

    await altWith(new PointerEvent("pointerdown", { bubbles: true, button: 2 }));
    expect(isMenuKeyboardMode()).toBe(false);

    // 无修饰交互后，真 Alt 点按仍能进入菜单模式。
    await altTap();
    expect(isMenuKeyboardMode()).toBe(true);
    expect(document.activeElement).toBe(trigger);
});

test("模态快捷键抑制期间不进入菜单键盘模式", async () => {
    installBar();
    const token = acquireShortcutSuppression();
    try {
        await altTap();
        expect(isMenuKeyboardMode(), "模态对话框打开时不许进菜单模式").toBe(false);
    } finally {
        releaseShortcutSuppression(token);
    }
    await altTap();
    expect(isMenuKeyboardMode()).toBe(true);
});
