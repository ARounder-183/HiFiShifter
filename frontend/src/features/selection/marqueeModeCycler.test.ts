// @vitest-environment jsdom
/**
 * 框选模式切换器的两个入口。
 *
 * 钉住最容易回归的交互：**右键拖拽中按左键**。Pointer Events 不会为同一
 * pointer 的第二个按键再发 `pointerdown`，只发带新 buttons 掩码的
 * `pointermove`；切换器必须从 0→1 的跃迁认出这次左键，且后续 move 不重复切换。
 */
import { afterEach, describe, expect, it } from "vitest";

import { installMarqueeModeCycler, MARQUEE_MODE_ACTIVE_ATTR } from "./marqueeModeCycler";
import type { MarqueeMode } from "./marqueeMode";

let dispose: (() => void) | null = null;

afterEach(() => {
    dispose?.();
    dispose = null;
    document.body.removeAttribute(MARQUEE_MODE_ACTIVE_ATTR);
});

function install(initial: MarqueeMode = "normal") {
    let mode = initial;
    const changes: Array<PointerEvent | null> = [];
    dispose = installMarqueeModeCycler({
        cycleKeybinding: { key: "m" },
        fineAdjust: null,
        getMode: () => mode,
        setMode: (next) => {
            mode = next;
        },
        onChanged: (event) => {
            changes.push(event);
        },
    });
    return {
        get mode() {
            return mode;
        },
        changes,
    };
}

function pointer(type: string, init: PointerEventInit): PointerEvent {
    return new PointerEvent(type, { bubbles: true, cancelable: true, ...init });
}

describe("installMarqueeModeCycler", () => {
    it("右键拖拽中补按左键（pointermove buttons 0→1）只切换一次", () => {
        const state = install();
        document.dispatchEvent(pointer("pointerdown", { button: 2, buttons: 2 }));
        document.dispatchEvent(pointer("pointermove", { buttons: 2 }));
        expect(state.mode).toBe("normal");

        const press = pointer("pointermove", { button: 0, buttons: 3 });
        document.dispatchEvent(press);
        expect(state.mode).toBe("horizontal");
        expect(state.changes).toHaveLength(1);
        expect(state.changes[0]).toBe(press);

        // 左键保持按下时继续移动，不应重复切换。
        document.dispatchEvent(pointer("pointermove", { button: 0, buttons: 3 }));
        expect(state.mode).toBe("horizontal");
        expect(state.changes).toHaveLength(1);
    });

    it("松开左键后再按一次可以继续循环", () => {
        const state = install();
        document.dispatchEvent(pointer("pointermove", { buttons: 2 }));
        document.dispatchEvent(pointer("pointermove", { button: 0, buttons: 3 }));
        expect(state.mode).toBe("horizontal");
        document.dispatchEvent(pointer("pointermove", { buttons: 2 }));
        document.dispatchEvent(pointer("pointermove", { button: 0, buttons: 3 }));
        expect(state.mode).toBe("vertical");
    });

    it("指针空闲时的左键 pointerdown 同样切换", () => {
        const state = install();
        document.dispatchEvent(pointer("pointerdown", { button: 0, buttons: 1 }));
        expect(state.mode).toBe("horizontal");
        expect(state.changes).toHaveLength(1);
    });

    it("快捷键走同一个 cycle，onChanged 收到 null", () => {
        const state = install();
        window.dispatchEvent(new KeyboardEvent("keydown", { key: "m", bubbles: true }));
        expect(state.mode).toBe("horizontal");
        expect(state.changes).toEqual([null]);
    });

    it("安装期间标记 body，卸载后监听与标记都消失", () => {
        const state = install();
        expect(document.body.hasAttribute(MARQUEE_MODE_ACTIVE_ATTR)).toBe(true);
        dispose?.();
        dispose = null;
        expect(document.body.hasAttribute(MARQUEE_MODE_ACTIVE_ATTR)).toBe(false);
        document.dispatchEvent(pointer("pointerdown", { button: 0, buttons: 1 }));
        expect(state.mode).toBe("normal");
    });

    it("窗口失焦时清理监听与 body 标记", () => {
        const state = install();
        expect(document.body.hasAttribute(MARQUEE_MODE_ACTIVE_ATTR)).toBe(true);
        window.dispatchEvent(new Event("blur"));
        expect(document.body.hasAttribute(MARQUEE_MODE_ACTIVE_ATTR)).toBe(false);
        document.dispatchEvent(pointer("pointerdown", { button: 0, buttons: 1 }));
        expect(state.mode).toBe("normal");
    });
});
