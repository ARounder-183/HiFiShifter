// @vitest-environment jsdom
import { afterEach, expect, test, vi } from "vitest";

const { emitWindowEvent, state } = vi.hoisted(() => ({
    emitWindowEvent: vi.fn(),
    state: {
        dock: {
            layout: {
                forms: {
                    timeline: {
                        id: "timeline",
                        panelId: "timeline",
                        floating: true,
                        floatMode: "osWindow",
                    },
                },
            },
        },
    },
}));

vi.mock("../app/store", () => ({ store: { getState: () => state } }));
vi.mock("../services/hostCapabilities", () => ({ isPluginMode: () => false }));
vi.mock("../features/dock/detachBridge", () => ({
    isSatelliteWindow: () => false,
    resolveWindowLabel: () => "main",
}));
vi.mock("../features/dock/windowEventBridge", () => ({ emitWindowEvent }));

import {
    hasOsWindowEditorForm,
    installTimelineViewportBridge,
    TIMELINE_VIEWPORT_EVENT,
    TIMELINE_VIEWPORT_REQUEST_EVENT,
} from "./timelineViewportBridge";
import { timelineViewportSync } from "./timelineViewportSync";

afterEach(() => {
    timelineViewportSync.reset();
    emitWindowEvent.mockClear();
});

/**
 * 手动帧泵：帧什么时候到由用例说了算。
 *
 * 【为什么不"等真实的一帧"】桥的广播是 rAF 合并 + 30Hz 上限，一次 rAF 未必就是
 * 广播落地的那一帧；而"等到条件成立"的轮询把结论绑在机器负载上 —— 满载时帧可以
 * 晚到任意长时间。手动泵让"帧前不广播、帧后广播一次"变成两个都能断言的事实。
 */
function installFramePump(): { flush(): void; pending(): number; restore(): void } {
    const queue: FrameRequestCallback[] = [];
    const original = globalThis.requestAnimationFrame;
    globalThis.requestAnimationFrame = ((callback: FrameRequestCallback) => {
        queue.push(callback);
        return queue.length;
    }) as typeof globalThis.requestAnimationFrame;
    return {
        flush(): void {
            for (const callback of queue.splice(0)) callback(0);
        },
        pending(): number {
            return queue.length;
        },
        restore(): void {
            globalThis.requestAnimationFrame = original;
        },
    };
}

test("只有 osWindow 的编辑器窗体才算需要跨窗口视口桥", () => {
    expect(hasOsWindowEditorForm(state.dock.layout as never)).toBe(true);
    expect(
        hasOsWindowEditorForm({
            forms: { timeline: { id: "timeline", panelId: "timeline", floating: true } },
        } as never),
    ).toBe(false);
});

test("安装后本地视口变化会广播一次，收到 remote 事件应用但不回声", () => {
    const pump = installFramePump();
    const dispose = installTimelineViewportBridge();
    try {
        timelineViewportSync.setViewport({ scrollLeft: 120, pxPerSec: 240 });
        // 帧还没到：只排了一帧，且什么都没广播（rAF 合并）。
        expect(pump.pending()).toBe(1);
        expect(emitWindowEvent).not.toHaveBeenCalled();
        pump.flush();
        expect(emitWindowEvent).toHaveBeenCalledWith(
            "all",
            TIMELINE_VIEWPORT_EVENT,
            expect.objectContaining({ scrollLeft: 120, pxPerSec: 240 }),
        );
        emitWindowEvent.mockClear();
        window.dispatchEvent(
            new CustomEvent(TIMELINE_VIEWPORT_EVENT, {
                detail: { origin: "satellite-a", scrollLeft: 900, pxPerSec: 300 },
            }),
        );
        // 远端来的值直接应用，但**不回广播**（否则两个窗口互相转发）。
        expect(timelineViewportSync.get().scrollLeft).toBe(900);
        pump.flush();
        expect(emitWindowEvent).not.toHaveBeenCalled();
    } finally {
        dispose();
        pump.restore();
    }
});

test("卫星请求时主窗口若已播种会回发当前视口", () => {
    timelineViewportSync.setViewport({ scrollLeft: 77, pxPerSec: 155 });
    const dispose = installTimelineViewportBridge();
    emitWindowEvent.mockClear();
    window.dispatchEvent(
        new CustomEvent(TIMELINE_VIEWPORT_REQUEST_EVENT, {
            detail: { origin: "satellite-b" },
        }),
    );
    expect(emitWindowEvent).toHaveBeenCalledWith(
        "all",
        TIMELINE_VIEWPORT_EVENT,
        expect.objectContaining({ scrollLeft: 77, pxPerSec: 155 }),
    );
    dispose();
});
