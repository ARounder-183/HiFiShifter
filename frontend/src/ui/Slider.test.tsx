// @vitest-environment jsdom
/*
 * 滑块包装盒的契约：把 Radix 滑块头的**装饰溢出**收在自己的盒子里。
 *
 * 【为什么必须有】Radix 的滑块头是绝对定位的装饰：可见部分比轨道高（size 2 是
 * 16 / 8），另有放大命中区（`::before`，滑块头 × 3）与焦点环。这份溢出**不会**
 * 被任何内在尺寸计算算进去（CSS 的 intrinsic sizing 从不含 scrollable overflow），
 * 却会被祖先的滚动容器算成"可滚动" —— 表现是每个含滑块的对话框都恒定挂着一条
 * **滚不动**的竖直滚动条。
 *
 * 用户报告的正是这个：参数编辑器右键菜单里"所有功能的弹窗都出现了竖直滚动条"。
 * 实测 8 个编辑对话框里，**有滑块的 7 个全部如此**，唯一没有滑块的「添加颤音」没有 ——
 * 对照关系与内容多少无关。
 *
 * 【为什么钉契约而不是现象】jsdom 量不出 `scrollHeight`（没有布局引擎），因此这里
 * 断言的是两件可静态核对的事：包装盒带 `.hs-slider-box`（`index.css` 里的裁切规则
 * 挂在它上面）、以及按密度算出的盒高足够容下可见滑块头。现象由浏览器里实测确认。
 * 横向余量（可见滑块头在 0% / 100% 会越过轨道两端 2px）与内嵌焦点环同样在
 * `index.css`，由 `designSystemGates.test.ts` 门禁钉住 —— jsdom 读不到样式表。
 */

import { configureStore } from "@reduxjs/toolkit";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { Provider } from "react-redux";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import keybindingsReducer from "../features/keybindings/keybindingsSlice";
import { AppDensityProvider } from "./density";
import { AppSlider } from "./Slider";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

// Radix 的滑块用 `useSize` 观察轨道宽度，而 jsdom 没有 ResizeObserver。
class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

let container: HTMLDivElement;
let root: Root;

beforeEach(() => {
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
});

afterEach(() => {
    act(() => root.unmount());
    document.body.innerHTML = "";
});

function renderSlider(density: "form" | "compact") {
    const store = configureStore({ reducer: { keybindings: keybindingsReducer } });
    act(() => {
        root.render(
            <Provider store={store}>
                <AppDensityProvider value={density}>
                    <AppSlider
                        value={0}
                        unit="percent"
                        min={0}
                        max={100}
                        ariaLabel="test slider"
                        onChange={() => undefined}
                    />
                </AppDensityProvider>
            </Provider>,
        );
    });
    const box = container.querySelector<HTMLElement>(".hs-slider-box");
    expect(box, "滑块包装盒缺少 .hs-slider-box（裁切规则挂在它上面）").toBeTruthy();
    return box!;
}

test("包装盒带 hs-slider-box，且盒高容得下 size 2 的可见滑块头（16px）", () => {
    const box = renderSlider("form");
    // 16 = 滑块头 12 + 0.5 × 轨道 8（Radix 的尺寸公式，见 Slider.tsx 的推导注释）。
    expect(box.style.minHeight).toBe("16px");
    expect(box.className).toContain("hs-slider-box");
});

test("紧凑密度下用 size 1 的盒高（13px），不无谓撑高工具条", () => {
    const box = renderSlider("compact");
    // 13 = 滑块头 10 + 0.5 × 轨道 6。
    expect(box.style.minHeight).toBe("13px");
});

test("包装盒仍然铺满可用宽度（收住溢出不等于改变布局）", () => {
    const box = renderSlider("form");
    expect(box.className).toContain("flex-1");
    expect(box.className).toContain("items-center");
});

/*
 * 包装盒必须是**块级** flex 容器。
 *
 * `flex-1` / `min-w-0` 只在 flex 行里生效；浮窗（如 Clip 共振峰窗口的「强度」）
 * 把滑块直接放进普通块级卡片，那里没有 flex 上下文 —— inline-flex 会收缩到内容
 * 宽度，内层 Radix 滑块的 `width: 100%` 随之塌成很小一截（用户报告：滑块缩在
 * 左边一小块）。块级 flex 容器在块级父元素里按 `width: auto` 铺满，因此这里钉住
 * "不得退回 inline-flex"。jsdom 没有布局引擎量不出宽度，只能静态核对类名。
 */
test("包装盒是块级 flex 容器，非 flex 父元素里也能铺满", () => {
    const tokens = renderSlider("form").className.split(/\s+/);
    expect(tokens).toContain("flex");
    expect(tokens).not.toContain("inline-flex");
});

/*
 * 滚轮归属判据（wheelPolicy）的回归：可滚动祖先里未聚焦时不得吃滚轮，
 * 聚焦（焦点在 Radix 的 thumb 上）之后才步进。
 */
test("可滚动祖先里：未聚焦滚轮不改值也不 preventDefault；聚焦后步进", async () => {
    const store = configureStore({ reducer: { keybindings: keybindingsReducer } });
    const onChange = vi.fn();
    act(() => {
        root.render(
            <Provider store={store}>
                <div
                    ref={(el) => {
                        if (!el) return;
                        el.style.overflowY = "auto";
                        Object.defineProperty(el, "scrollHeight", {
                            configurable: true,
                            value: 300,
                        });
                        Object.defineProperty(el, "clientHeight", {
                            configurable: true,
                            value: 100,
                        });
                    }}
                >
                    <AppDensityProvider value="form">
                        <AppSlider
                            value={0}
                            unit="percent"
                            min={0}
                            max={100}
                            ariaLabel="test slider"
                            onChange={onChange}
                        />
                    </AppDensityProvider>
                </div>
            </Provider>,
        );
    });
    const box = container.querySelector<HTMLElement>(".hs-slider-box")!;
    const thumb = container.querySelector<HTMLElement>('[role="slider"]')!;

    const first = new WheelEvent("wheel", { deltaY: -100, bubbles: true, cancelable: true });
    act(() => {
        box.dispatchEvent(first);
    });
    await nextFrame();
    expect(onChange).not.toHaveBeenCalled();
    expect(first.defaultPrevented).toBe(false);

    act(() => {
        thumb.focus();
    });
    const second = new WheelEvent("wheel", { deltaY: -100, bubbles: true, cancelable: true });
    act(() => {
        box.dispatchEvent(second);
    });
    await nextFrame();
    expect(second.defaultPrevented).toBe(true);
    expect(onChange).toHaveBeenCalled();
});

/** 等两帧，让帧合并提交器落地（与 wheelThrottle.test.tsx 同一手法）。 */
async function nextFrame() {
    await act(async () => {
        await new Promise((resolve) => requestAnimationFrame(() => resolve(null)));
        await new Promise((resolve) => requestAnimationFrame(() => resolve(null)));
    });
}

test("显式 step=0.01 时方向键以 0.01 前进", () => {
    const store = configureStore({ reducer: { keybindings: keybindingsReducer } });
    const onChange = vi.fn();
    act(() => {
        root.render(
            <Provider store={store}>
                <AppDensityProvider value="compact">
                    <AppSlider
                        value={0.2}
                        unit="curvature"
                        min={-1}
                        max={1}
                        step={0.01}
                        ariaLabel="curvature"
                        onChange={onChange}
                    />
                </AppDensityProvider>
            </Provider>,
        );
    });
    const thumb = container.querySelector<HTMLElement>('[role="slider"]');
    expect(thumb).toBeTruthy();
    act(() => {
        thumb!.focus();
        thumb!.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
    });
    expect(onChange).toHaveBeenCalled();
    expect(onChange.mock.calls.at(-1)?.[0]).toBeCloseTo(0.21, 6);
});
