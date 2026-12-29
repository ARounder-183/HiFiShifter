// @vitest-environment jsdom
/**
 * 参数编辑器标尺拖拽 · 水平边缘自动滚屏。
 *
 * 标尺按下后把指针拖到视口右缘，必须按帧滚动并重放落点；单纯点击 / 未越过拖拽
 * 阈值不得把视口滚走（与内核 seek 手势同一套规则）。
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { handleRulerPointerDown } from "./rulerPointerDown";
import { createTimelineAxis } from "../../renderKernel/timelineAxis";
import { setPlayheadSec } from "../../../../features/session/sessionSlice";

/** 手动 rAF：让一帧在测试里可精确推进（驱动与预览合帧共用）。 */
class FrameScheduler {
    private nextId = 1;
    private readonly pending = new Map<number, FrameRequestCallback>();

    readonly request = (callback: FrameRequestCallback): number => {
        const id = this.nextId++;
        this.pending.set(id, callback);
        return id;
    };

    readonly cancel = (id: number): void => {
        this.pending.delete(id);
    };

    flush(): void {
        const batch = [...this.pending.values()];
        this.pending.clear();
        for (const callback of batch) callback(0);
    }

    get size(): number {
        return this.pending.size;
    }
}

const realRequestAnimationFrame = globalThis.requestAnimationFrame;
const realCancelAnimationFrame = globalThis.cancelAnimationFrame;

let scheduler: FrameScheduler;
let ruler: HTMLDivElement;
let scrollLeft = 0;
let dispatch: ReturnType<typeof vi.fn>;
let deps: Parameters<typeof handleRulerPointerDown>[0];
let nowSpy: ReturnType<typeof vi.spyOn>;

function press(clientX: number): void {
    handleRulerPointerDown(deps, {
        button: 0,
        clientX,
        clientY: 10,
        currentTarget: ruler,
    } as unknown as Parameters<typeof handleRulerPointerDown>[1]);
}

beforeEach(() => {
    scheduler = new FrameScheduler();
    (globalThis as { requestAnimationFrame?: unknown }).requestAnimationFrame = scheduler.request;
    (globalThis as { cancelAnimationFrame?: unknown }).cancelAnimationFrame = scheduler.cancel;
    nowSpy = vi.spyOn(performance, "now").mockReturnValue(0);
    scrollLeft = 0;
    dispatch = vi.fn();
    ruler = document.createElement("div");
    ruler.getBoundingClientRect = () =>
        ({
            left: 0,
            top: 0,
            right: 800,
            bottom: 48,
            width: 800,
            height: 48,
            x: 0,
            y: 0,
            toJSON: () => ({}),
        }) as DOMRect;
    document.body.append(ruler);
    deps = {
        axisFromRefs: () => createTimelineAxis({ pxPerSec: 1000, scrollLeftPx: scrollLeft }),
        dispatch: dispatch as unknown as Parameters<typeof handleRulerPointerDown>[0]["dispatch"],
        applyEdgeScrollLeft: (next: number) => {
            scrollLeft = next;
            (deps.scrollLeftRef as { current: number }).current = next;
        },
        getViewportTruth: () => ({ pxPerSec: 1000, scrollLeft }),
        scrollLeftRef: { current: 0 },
        scrollerRef: { current: { clientWidth: 800 } as unknown as HTMLDivElement },
        dynamicProjectSec: 100,
        framePeriodMs: 5,
        syncTimelineEnabled: false,
        timelineOffsetRef: { current: 0 },
    };
});

afterEach(() => {
    window.dispatchEvent(new MouseEvent("mouseup", { clientX: 0 }));
    vi.restoreAllMocks();
    document.body.innerHTML = "";
    globalThis.requestAnimationFrame = realRequestAnimationFrame;
    globalThis.cancelAnimationFrame = realCancelAnimationFrame;
});

describe("handleRulerPointerDown · 拖拽边缘自动滚屏", () => {
    it("单纯点击在边缘也不滚视口", () => {
        press(790);
        expect(scheduler.size).toBe(0);
        expect(scrollLeft).toBe(0);
    });

    it("低于拖拽阈值时不启动自动滚屏", () => {
        press(400);
        window.dispatchEvent(new MouseEvent("mousemove", { clientX: 402, clientY: 10 }));
        scheduler.flush();
        expect(scrollLeft).toBe(0);
    });

    it("拖到右缘后按帧滚动，并按同一指针重放落点", () => {
        press(400);
        window.dispatchEvent(new MouseEvent("mousemove", { clientX: 790, clientY: 10 }));
        scheduler.flush(); // 复位帧：frameMs=0，不位移
        expect(scrollLeft).toBe(0);
        nowSpy.mockReturnValue(16);
        scheduler.flush(); // 真实帧时长 ⇒ 位移
        expect(scrollLeft).toBeGreaterThan(0);
        expect(deps.getViewportTruth()?.scrollLeft).toBe(scrollLeft);
        const expectedSec = (790 + scrollLeft) / 1000;
        scheduler.flush(); // 视口滚动后重放预览
        expect(dispatch).toHaveBeenCalledWith(setPlayheadSec(expectedSec));
    });
});
