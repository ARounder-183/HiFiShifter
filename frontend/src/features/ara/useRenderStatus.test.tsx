// @vitest-environment jsdom
/*
 * ★ 回归：状态栏的「渲染中」片不得为**一次采样**闪烁。
 *
 * ## 缺陷形态（现场：REAPER ARA，缩放 / 滚动时状态栏一直闪 Rendering）
 *
 * 后端把"有没有渲染任务"报成 `render_task.is_some()`。空轮（宿主拖动 clip 时
 * 每几百毫秒发布一次空模型）十几毫秒就返回，于是这个布尔以 ~7 Hz 生灭；而状态
 * 快照只在命令收尾刷新 —— 用户一动界面（缩放 / 滚动）就恰好采到其中几次。
 * 状态片直接接这个布尔，于是"一闪一闪"。
 *
 * ## 本用例钉住什么
 *
 * 1. 短于亮起门槛的"真"**不点亮**状态片（单拍采样不是工作）；
 * 2. 持续为真的渲染在门槛之后点亮，并在结束后按熄灭延迟熄灭；
 * 3. 门槛之内反复翻转（模拟空轮节奏）**全程不亮**；
 * 4. 独立 App 仍读 Redux。
 */
import { act, useEffect, useRef } from "react";
import { createRoot, type Root } from "react-dom/client";
import { Provider } from "react-redux";
import { combineReducers, configureStore } from "@reduxjs/toolkit";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import sessionReducer, { setPlaybackRenderingState } from "../session/sessionSlice";
import {
    publishPluginApplyStateForTests,
    resetPluginApplyStoreForTests,
    type PluginApplyState,
} from "./pluginApplyStore";
import {
    RENDER_CHIP_HIDE_DELAY_MS,
    RENDER_CHIP_SHOW_DELAY_MS,
    useRenderStatus,
    type RenderStatus,
} from "./useRenderStatus";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const capture: { current: RenderStatus | null } = { current: null };
let container: HTMLDivElement;
let root: Root;
let store: ReturnType<typeof buildStore>;

function buildStore() {
    return configureStore({
        reducer: combineReducers({ session: sessionReducer }),
        middleware: (getDefault) => getDefault({ serializableCheck: false, immutableCheck: false }),
    });
}

function Probe() {
    const value = useRenderStatus();
    const latest = useRef(value);
    latest.current = value;
    useEffect(() => {
        capture.current = latest.current;
    });
    return null;
}

function state(overrides: Partial<PluginApplyState> = {}): PluginApplyState {
    return {
        generation: 1,
        applied_generation: 1,
        pending: false,
        connected: true,
        ready: true,
        error: null,
        ...overrides,
    };
}

async function render(): Promise<void> {
    await act(async () => {
        root.render(
            <Provider store={store}>
                <Probe />
            </Provider>,
        );
    });
}

async function advance(ms: number): Promise<void> {
    await act(async () => {
        vi.advanceTimersByTime(ms);
    });
}

beforeEach(() => {
    vi.useFakeTimers();
    resetPluginApplyStoreForTests();
    (window as { __HFS_PLUGIN_BOOTSTRAP__?: unknown }).__HFS_PLUGIN_BOOTSTRAP__ = {
        version: 1,
        viewId: "test",
    };
    store = buildStore();
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
});

afterEach(() => {
    act(() => root.unmount());
    container.remove();
    document.body.innerHTML = "";
    vi.useRealTimers();
    delete (window as { __HFS_PLUGIN_BOOTSTRAP__?: unknown }).__HFS_PLUGIN_BOOTSTRAP__;
    capture.current = null;
});

describe("状态栏渲染片的延迟语义", () => {
    it("单拍为真不点亮（一次 250 ms 采样不足以说明在工作）", async () => {
        await render();
        act(() => publishPluginApplyStateForTests(state({ rendering_active: true })));
        await advance(120);
        expect(capture.current?.active).toBe(false);
        act(() => publishPluginApplyStateForTests(state({ rendering_active: false })));
        await advance(2_000);
        expect(capture.current?.active).toBe(false);
    });

    it("持续为真超过门槛才点亮，结束后按熄灭延迟熄灭", async () => {
        await render();
        act(() => publishPluginApplyStateForTests(state({ rendering_active: true })));
        await advance(RENDER_CHIP_SHOW_DELAY_MS + 20);
        expect(capture.current?.active).toBe(true);
        act(() => publishPluginApplyStateForTests(state({ rendering_active: false })));
        // 熄灭延迟之内仍然亮着（不"亮一下立刻灭"）。
        await advance(RENDER_CHIP_HIDE_DELAY_MS - 100);
        expect(capture.current?.active).toBe(true);
        await advance(200);
        expect(capture.current?.active).toBe(false);
    });

    it("空轮节奏（门槛内反复翻转）全程不点亮", async () => {
        await render();
        for (let round = 0; round < 6; round += 1) {
            act(() => publishPluginApplyStateForTests(state({ rendering_active: true })));
            await advance(150);
            act(() => publishPluginApplyStateForTests(state({ rendering_active: false })));
            await advance(150);
            expect(capture.current?.active).toBe(false);
        }
    });

    it("进度只在片亮着的时候报", async () => {
        await render();
        act(() =>
            publishPluginApplyStateForTests(
                state({ rendering_active: true, render_progress: 0.42 }),
            ),
        );
        await advance(50);
        expect(capture.current?.progress).toBeNull();
        await advance(RENDER_CHIP_SHOW_DELAY_MS);
        expect(capture.current?.progress).toBeCloseTo(0.42, 5);
    });

    it("独立 App 仍读 Redux 的 playbackRenderingActive", async () => {
        delete (window as { __HFS_PLUGIN_BOOTSTRAP__?: unknown }).__HFS_PLUGIN_BOOTSTRAP__;
        await render();
        act(() =>
            store.dispatch(
                setPlaybackRenderingState({ active: true, target: "background", blocking: false }),
            ),
        );
        await advance(RENDER_CHIP_SHOW_DELAY_MS + 20);
        expect(capture.current?.active).toBe(true);
        expect(capture.current?.pluginMode).toBe(false);
    });
});
