/**
 * 层栈：**LIFO、只关一层、弹空安全**。
 *
 * 【为什么值得单独钉】Esc 的语义全靠它。旧实现里检查器与面板模型各注册了一个
 * window 捕获监听，同一 target 上 `stopPropagation` 拦不住另一个 —— 一次 Esc
 * 同时关检查器并清空选区。层栈把"关哪一层"变成一次确定性的弹栈。
 */
import { afterEach, describe, expect, it, vi } from "vitest";

import { clearMidiLayers, popTopMidiLayer, pushMidiLayer } from "./midiLayerStack";

afterEach(() => {
    clearMidiLayers();
});

describe("midiLayerStack", () => {
    it("后进先出：每次只关最上面那一层", () => {
        const order: string[] = [];
        pushMidiLayer({ id: "inspector", close: () => order.push("inspector") });
        pushMidiLayer({ id: "dialog", close: () => order.push("dialog") });

        expect(popTopMidiLayer()).toBe(true);
        expect(order).toEqual(["dialog"]);
        expect(popTopMidiLayer()).toBe(true);
        expect(order).toEqual(["dialog", "inspector"]);
        expect(popTopMidiLayer()).toBe(false);
        expect(order).toHaveLength(2);
    });

    it("清理函数按身份移除，不会误弹别人那一层", () => {
        const closeA = vi.fn();
        const closeB = vi.fn();
        const disposeA = pushMidiLayer({ id: "a", close: closeA });
        pushMidiLayer({ id: "b", close: closeB });

        // a 自己先关了（例如右轨被别处关掉），b 仍在栈顶。
        disposeA();
        expect(popTopMidiLayer()).toBe(true);
        expect(closeB).toHaveBeenCalledTimes(1);
        expect(closeA).not.toHaveBeenCalled();
        expect(popTopMidiLayer()).toBe(false);
    });

    it("重复清理同一个层是安全的", () => {
        const close = vi.fn();
        const dispose = pushMidiLayer({ id: "x", close });
        dispose();
        dispose();
        expect(popTopMidiLayer()).toBe(false);
        expect(close).not.toHaveBeenCalled();
    });

    it("clearMidiLayers 之后弹栈返回 false（面板卸载不留残余）", () => {
        pushMidiLayer({ id: "a", close: vi.fn() });
        clearMidiLayers();
        expect(popTopMidiLayer()).toBe(false);
    });
});
