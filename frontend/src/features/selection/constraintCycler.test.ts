// @vitest-environment jsdom
/**
 * **约束循环器**的两个入口（框选模式与音符拖动共用这一台）。
 *
 * 钉住最容易回归的交互：**右键拖拽中按左键**。Pointer Events 不会为同一
 * pointer 的第二个按键再发 `pointerdown`，只发带新 buttons 掩码的
 * `pointermove`；切换器必须从 0→1 的跃迁认出这次左键，且后续 move 不重复切换。
 */
import { afterEach, describe, expect, it } from "vitest";

import { installConstraintCycler, CONSTRAINT_CYCLER_ACTIVE_ATTR } from "./constraintCycler";
import { MARQUEE_MODE_ORDER, type MarqueeMode } from "./marqueeMode";

let dispose: (() => void) | null = null;

afterEach(() => {
    dispose?.();
    dispose = null;
    document.body.removeAttribute(CONSTRAINT_CYCLER_ACTIVE_ATTR);
});

function install(initial: MarqueeMode = "normal") {
    let mode = initial;
    const changes: Array<PointerEvent | null> = [];
    dispose = installConstraintCycler<MarqueeMode>({
        modes: MARQUEE_MODE_ORDER,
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

describe("installConstraintCycler（框选的词表）", () => {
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
        expect(document.body.hasAttribute(CONSTRAINT_CYCLER_ACTIVE_ATTR)).toBe(true);
        dispose?.();
        dispose = null;
        expect(document.body.hasAttribute(CONSTRAINT_CYCLER_ACTIVE_ATTR)).toBe(false);
        document.dispatchEvent(pointer("pointerdown", { button: 0, buttons: 1 }));
        expect(state.mode).toBe("normal");
    });

    it("窗口失焦时清理监听与 body 标记", () => {
        const state = install();
        expect(document.body.hasAttribute(CONSTRAINT_CYCLER_ACTIVE_ATTR)).toBe(true);
        window.dispatchEvent(new Event("blur"));
        expect(document.body.hasAttribute(CONSTRAINT_CYCLER_ACTIVE_ATTR)).toBe(false);
        document.dispatchEvent(pointer("pointerdown", { button: 0, buttons: 1 }));
        expect(state.mode).toBe("normal");
    });
});

/*
 * 第二个消费者：音符拖动的「自由 / 仅水平 / 仅竖直」。
 *
 * 它与框选是**同一台**机器 —— 词表与被约束的对象由调用方给。这条用例钉住"词表换一套
 * 也照样循环"，那是"一份实现、两个消费者"的最小证据。
 */
describe("installConstraintCycler（音符拖动的词表）", () => {
    it("free → x → y → free 三个循环", () => {
        let mode: "free" | "x" | "y" = "free";
        const applied: string[] = [];
        dispose = installConstraintCycler<"free" | "x" | "y">({
            modes: ["free", "x", "y"],
            cycleKeybinding: { key: "m" },
            fineAdjust: null,
            getMode: () => mode,
            setMode: (next) => {
                mode = next;
                applied.push(next);
            },
            onChanged: () => undefined,
        });
        window.dispatchEvent(new KeyboardEvent("keydown", { key: "m", bubbles: true }));
        window.dispatchEvent(new KeyboardEvent("keydown", { key: "m", bubbles: true }));
        window.dispatchEvent(new KeyboardEvent("keydown", { key: "m", bubbles: true }));
        expect(applied).toEqual(["x", "y", "free"]);
        expect(mode).toBe("free");
    });
});
