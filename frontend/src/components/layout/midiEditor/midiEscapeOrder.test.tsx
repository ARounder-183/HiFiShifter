// @vitest-environment jsdom
/**
 * Esc 的三层顺序：**手势 → 层栈 → 选区**，且消费按键时**同时**拦住默认行为与冒泡。
 *
 * 【为什么这条必须存在】它量的是"一次 Esc 只做一件事"。旧实现里选区那一支只
 * `preventDefault()`、不 `stopPropagation()`，于是"清空选区"与"菜单自己关掉"
 * 会**同时发生** —— 而且因为 `AppContextMenu` 的 Esc 监听第一条就是
 * `if (event.defaultPrevented) return;`（那是为子面板让路），事件继续冒泡到
 * `document`、被菜单自己当成"别人已经处理了"跳过。
 *
 * 实测症状：选中 1 枚音符 + 右键琴键列 → Esc → 选区变 0，**菜单还在**。
 *
 * 【为什么用真 DOM 事件量冒泡】"有没有 stopPropagation"在纯函数层看不出来 ——
 * 假事件上的 spy 只能证明"调了那个方法"，不能证明"下游真的收不到"。这里把两条
 * 监听按生产里的**同一阶段**挂上去（面板在 window 捕获、菜单在 document 冒泡），
 * 再派发一次真实按键。
 */
import { afterEach, describe, expect, it, vi } from "vitest";

import { handleMidiEscape, type MidiEscapeHandlers } from "./midiEscape";
import { clearMidiLayers, popTopMidiLayer, pushMidiLayer } from "./midiLayerStack";

afterEach(() => {
    clearMidiLayers();
});

function handlers(over: Partial<MidiEscapeHandlers> = {}): MidiEscapeHandlers {
    return {
        hasGesture: false,
        endGesture: vi.fn(),
        popLayer: vi.fn(() => false),
        selectionSize: 0,
        clearSelection: vi.fn(),
        ...over,
    };
}

/**
 * 按生产里的阶段关系派发一次 Esc。
 *
 * `chain` 就是面板那一条（window 捕获）；`reachedDocument` 代表下游
 * （`AppContextMenu` / 全局快捷键分发器），挂在 document 冒泡阶段。
 */
function dispatchThroughPanel(chain: (event: KeyboardEvent) => void) {
    const surface = document.createElement("div");
    document.body.append(surface);
    const reachedDocument = vi.fn();
    const onWindow = (event: KeyboardEvent) => chain(event);
    const onDocument = (event: KeyboardEvent) => reachedDocument(event);
    window.addEventListener("keydown", onWindow, true);
    document.addEventListener("keydown", onDocument);
    const event = new KeyboardEvent("keydown", {
        key: "Escape",
        bubbles: true,
        cancelable: true,
    });
    surface.dispatchEvent(event);
    window.removeEventListener("keydown", onWindow, true);
    document.removeEventListener("keydown", onDocument);
    surface.remove();
    return { event, reachedDocument };
}

describe("Esc 的优先级链", () => {
    it("有手势时取消手势，不碰层栈也不碰选区", () => {
        const ctx = handlers({ hasGesture: true, selectionSize: 3 });
        const consumed = handleMidiEscape(
            { preventDefault: vi.fn(), stopPropagation: vi.fn() },
            ctx,
        );
        expect(consumed).toBe(true);
        expect(ctx.endGesture).toHaveBeenCalledTimes(1);
        expect(ctx.popLayer).not.toHaveBeenCalled();
        expect(ctx.clearSelection).not.toHaveBeenCalled();
    });

    it("层栈里有菜单时，Esc 关菜单且不动选区", () => {
        const close = vi.fn();
        pushMidiLayer({ id: "keysMenu", close });
        // 用**真的**层栈弹栈：这条要验的是"关掉的是菜单，不是选区"。
        const ctx = handlers({ selectionSize: 1, popLayer: popTopMidiLayer });
        const consumed = handleMidiEscape(
            { preventDefault: vi.fn(), stopPropagation: vi.fn() },
            ctx,
        );
        expect(consumed).toBe(true);
        expect(close).toHaveBeenCalledTimes(1);
        expect(ctx.clearSelection).not.toHaveBeenCalled();
    });

    it("没有层也没有手势时，Esc 清空选区并拦住冒泡", () => {
        const ctx = handlers({ selectionSize: 1 });
        const { event, reachedDocument } = dispatchThroughPanel((keyEvent) => {
            handleMidiEscape(keyEvent, ctx);
        });
        expect(ctx.clearSelection).toHaveBeenCalledTimes(1);
        // 两件事都必须成立：默认行为被吃掉，且事件**不再往下传**。
        expect(event.defaultPrevented).toBe(true);
        expect(reachedDocument).not.toHaveBeenCalled();
    });

    it("菜单开着时事件同样不往下传（否则菜单会被下游当成'别人已处理'）", () => {
        pushMidiLayer({ id: "takeLengthMenu", close: vi.fn() });
        const ctx = handlers({ selectionSize: 1, popLayer: popTopMidiLayer });
        const { event, reachedDocument } = dispatchThroughPanel((keyEvent) => {
            handleMidiEscape(keyEvent, ctx);
        });
        expect(event.defaultPrevented).toBe(true);
        expect(reachedDocument).not.toHaveBeenCalled();
    });

    it("什么都没有时不吃按键（Esc 要能继续交给别的表面）", () => {
        const ctx = handlers();
        const { event, reachedDocument } = dispatchThroughPanel((keyEvent) => {
            handleMidiEscape(keyEvent, ctx);
        });
        expect(event.defaultPrevented).toBe(false);
        expect(reachedDocument).toHaveBeenCalledTimes(1);
    });
});
