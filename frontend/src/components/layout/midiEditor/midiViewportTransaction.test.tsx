// @vitest-environment jsdom
/**
 * **视口事务**的契约（用户报告的第 1 条：缩放时网格/标尺先跳到错误偏移）。
 *
 * # 它防的是什么
 *
 * 旧实现在滚轮事件里**直接改内核**（`kernel.zoomBy`），再让 React 去追刻度几何。
 * 于是必然存在一个"内核已新、刻度还旧"的窗口，而面板模型有三千行、底下挂着上百条
 * SVG path 与三块 canvas —— 这次更新越过一帧预算、被 React 让出，浏览器就把混合帧
 * 画了出来。
 *
 * 现在与参数编辑器同构：事件只记意图 → rAF 合帧 → `flushSync` 提交 → layout effect
 * 把同一个目标写进内核。本用例钉住这条链的三个可观测性质。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useMidiViewportState, type MidiEditorViewportApi } from "./useMidiViewportState";
import type { MidiViewportCommit } from "./midiViewport";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

const WHEEL_BINDINGS = {
    horizontalZoom: { key: "Control", ctrl: true, shift: false, alt: false },
    verticalZoom: { key: "Alt", ctrl: false, shift: false, alt: true },
    scrollHorizontal: { key: "Shift", ctrl: false, shift: true, alt: false },
    scrollVertical: { key: "", ctrl: false, shift: false, alt: false },
    keysVerticalScroll: { key: "", ctrl: false, shift: false, alt: false },
    keysVerticalZoom: { key: "Alt", ctrl: false, shift: false, alt: true },
    keysHorizontalZoom: { key: "Control", ctrl: true, shift: false, alt: false },
    scrollbarZoom: { key: "Control", ctrl: true, shift: false, alt: false },
};

/** 面板根节点（活跃实例判定的输入；本用例不涉及聚焦缩放）。 */
const ROOT_REF = { current: null } as React.RefObject<HTMLElement | null>;

/** 只挂 hook 的宿主：把 API 暴露到外部，便于直接驱动。 */
function Harness({ onReady }: { onReady: (api: MidiEditorViewportApi) => void }) {
    const api = useMidiViewportState({
        lengthSec: 30,
        primaryUnit: "seconds",
        secondaryUnit: "none",
        bpm: 120,
        beatsPerBar: 4,
        grid: "1/16",
        minLabelSpacingPx: 60,
        minGridSpacingPx: 8,
        swingPercent: 0,
        tempoMap: null,
        wheelBindings: WHEEL_BINDINGS as never,
        initialViewport: null,
        restoreKey: "k",
        // 锚点策略：默认锚在指针上（「基于播放光标缩放」关闭），播放头不在片段内。
        playheadZoomEnabled: false,
        readPlayheadSourceSec: () => null,
        rootRef: ROOT_REF,
    });
    onReady(api);
    return (
        <div>
            <div ref={api.setScroller} style={{ width: 800, height: 400 }}>
                <div ref={api.setSpacer} />
            </div>
        </div>
    );
}

let host: HTMLDivElement;
let root: Root;
let api: MidiEditorViewportApi | null = null;

beforeEach(() => {
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
    api = null;
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
    vi.restoreAllMocks();
});

async function mount(): Promise<MidiEditorViewportApi> {
    await act(async () => {
        root.render(<Harness onReady={(value) => (api = value)} />);
    });
    if (!api) throw new Error("harness did not mount");
    return api;
}

/**
 * 让 rAF 与随后的 React 提交都跑完。
 *
 * 【为什么不是固定睡 32ms】那是在赌"jsdom 的 rAF 定时器一定在 32ms 内跑完"。
 * 整份套件并行跑、机器满载时这个赌注会输：内核一次都没提交，断言看到
 * `commits` 为空 —— 失败的样子像"事务没生效"，其实是调度运气。这里改成
 * **等真实的一帧**（上限 250ms 兜底），再让出一个宏任务给 React 提交。
 */
async function settle(): Promise<void> {
    await act(async () => {
        await new Promise<void>((resolve) => {
            const cap = setTimeout(resolve, 250);
            requestAnimationFrame(() => {
                clearTimeout(cap);
                resolve();
            });
        });
        await new Promise((resolve) => setTimeout(resolve, 0));
    });
}

/**
 * 手动泵帧：把 `requestAnimationFrame` 换成一个**只在测试要求时**才跑的队列。
 *
 * 【为什么必须这样】"同一帧内 12 次缩放只产生 1 次内核写入"有两条断言：
 * 帧**之前**是 0 次、帧**之后**是 1 次。前一条依赖"帧还没到"，而 jsdom 的
 * rAF 是定时器，`await act(...)` 内部的让出足以让它提前触发 —— 于是这条
 * 门禁偶发失败，测的是调度运气而不是产品。接管 rAF 之后，"帧还没到"变成
 * 一个可以断言的事实。
 */
function installFramePump(): { pump(): void } {
    const queue: FrameRequestCallback[] = [];
    vi.spyOn(globalThis, "requestAnimationFrame").mockImplementation((callback) => {
        queue.push(callback);
        return queue.length;
    });
    vi.spyOn(globalThis, "cancelAnimationFrame").mockImplementation(() => undefined);
    return {
        pump() {
            const pending = queue.splice(0);
            for (const callback of pending) callback(performance.now());
        },
    };
}

describe("MIDI 视口事务", () => {
    it("同一帧内 12 次缩放只产生 1 次内核写入", async () => {
        const viewport = await mount();
        const commits: MidiViewportCommit[] = [];
        const original = viewport.kernel.commit.bind(viewport.kernel);
        viewport.kernel.commit = (target) => {
            commits.push(target);
            return original(target);
        };

        const frames = installFramePump();

        await act(async () => {
            for (let index = 0; index < 12; index += 1) viewport.zoomBy(1.02);
        });
        // 还没到下一帧：一次都不该写。
        expect(commits).toHaveLength(0);
        // 一帧：12 次意图合成 1 次写入。
        await act(async () => {
            frames.pump();
        });
        expect(commits).toHaveLength(1);
        expect(commits[0]?.reason).toBe("zoom");
    });

    it("写入内核的缩放与 React 侧提交的是同一个值（没有混合帧）", async () => {
        const viewport = await mount();
        const seen: Array<{ commit: number; react: number }> = [];
        const original = viewport.kernel.commit.bind(viewport.kernel);
        viewport.kernel.commit = (target) => {
            const frame = original(target);
            // 此刻 React 已经提交完（layout effect 在子组件之后执行）。读**最新一次
            // 渲染**暴露的 API —— `onReady` 在每次渲染都刷新它，因此它带着新缩放。
            if (!api) throw new Error("harness lost its api");
            seen.push({ commit: frame.pxPerSec, react: api.pxPerSec });
            return frame;
        };

        await act(async () => {
            viewport.zoomBy(1.5);
        });
        await settle();
        expect(seen).toHaveLength(1);
        expect(seen[0]!.commit).toBeCloseTo(seen[0]!.react, 9);
    });

    /*
     * 工具条缩放按钮 / 缩放快捷键走 `hifi:zoomTimelineFocus`。
     *
     * 【为什么这条曾经是"面板聚焦在 MIDI 上，缩放的却是时间轴"】这个事件只有两个
     * 监听者（时间轴、参数编辑器）。MIDI 面板没有接，于是用户按放大键时看到的是
     * 另一块界面在动。
     */
    it("hifi:zoomTimelineFocus 在活跃面板上真的缩放", async () => {
        // 活跃实例判定要求一个真实节点（null 一律返回 false）。
        ROOT_REF.current = document.createElement("div");
        await mount();
        const before = api!.pxPerSec;
        await act(async () => {
            window.dispatchEvent(
                new CustomEvent("hifi:zoomTimelineFocus", { detail: { factor: 2 } }),
            );
        });
        await settle();
        // 读**最新一次渲染**暴露的 API（mount 返回的那个是挂载那一帧的快照）。
        expect(api!.pxPerSec).toBeGreaterThan(before);
    });

    it("hifi:zoomTimelineFocus 忽略非法 factor，也不在非活跃实例上生效", async () => {
        ROOT_REF.current = null;
        await mount();
        const before = api!.pxPerSec;
        await act(async () => {
            window.dispatchEvent(
                new CustomEvent("hifi:zoomTimelineFocus", { detail: { factor: 2 } }),
            );
            window.dispatchEvent(
                new CustomEvent("hifi:zoomTimelineFocus", { detail: { factor: 0 } }),
            );
        });
        await settle();
        expect(api!.pxPerSec).toBe(before);
    });

    it("纯滚动不走事务：位置立刻落到内核，且不改缩放", async () => {
        const viewport = await mount();
        const before = viewport.pxPerSec;
        await act(async () => {
            viewport.scrollBy(120, 0);
        });
        expect(viewport.readViewport().scrollLeftPx).toBeCloseTo(120, 3);
        expect(viewport.pxPerSec).toBe(before);
    });

    it("reason=scroll 却改缩放 ⇒ dev 下当场抛错（I1 的守门人）", async () => {
        const viewport = await mount();
        expect(() =>
            viewport.kernel.commit({
                pxPerSec: viewport.pxPerSec * 2,
                scrollLeftPx: 0,
                scrollTopPx: 0,
                reason: "scroll",
            }),
        ).toThrow(/must not change the horizontal scale/);
    });
});
