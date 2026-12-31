// @vitest-environment jsdom
/**
 * 轨道时间轴标尺拖拽 · 水平边缘自动滚屏。
 *
 * 标尺按下后把指针拖到视口右缘，必须按帧滚动并按同一指针重放落点；单纯点击 /
 * 未越过拖拽阈值不得把视口滚走（与内核 seek 手势同一套规则）。
 */
import React from "react";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("../../../../app/store", () => ({
    store: { getState: () => ({ session: { runtime: { isPlaying: false } } }) },
}));

import { useTimelineRuler } from "./useTimelineRuler";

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

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const realRequestAnimationFrame = globalThis.requestAnimationFrame;
const realCancelAnimationFrame = globalThis.cancelAnimationFrame;

let scheduler: FrameScheduler;
let scrollLeft = 0;
let calls: Array<{ clientX: number; scrollLeft: number; commit: boolean }>;
let handleRulerMouseDown: ((e: React.MouseEvent<HTMLDivElement>) => void) | null = null;
let ruler: HTMLDivElement;
let root: Root;
let container: HTMLDivElement;
let nowSpy: ReturnType<typeof vi.spyOn>;

const host = {
    getViewport: () => ({
        scrollLeft,
        scrollTop: 0,
        pxPerSec: 1000,
        viewportWidth: 800,
        viewportHeight: 100,
    }),
    setScrollLeft: (next: number) => {
        scrollLeft = next;
    },
};
const kernelHostRef = { current: host };

const state = {
    dynamicProjectSec: 100,
    setPlayheadFromClientX: (
        clientX: number,
        _rect: DOMRect,
        scrollLeftArg: number,
        commit: boolean,
    ) => {
        calls.push({ clientX, scrollLeft: scrollLeftArg, commit });
        return (clientX + scrollLeftArg) / 1000;
    },
};

const s = {
    bpm: 120,
    beats: 4,
    grid: "1/4",
    tempoMap: null,
    primaryTimeUnit: "seconds",
    secondaryTimeUnit: { kind: "none" },
    project: { useCustomScale: false, customScale: null, baseScale: null },
};

function Harness(): null {
    const { handleRulerMouseDown: handler } = useTimelineRuler({
        state: state as never,
        s: s as never,
        dispatch: vi.fn() as never,
        kernelHostRef: kernelHostRef as never,
        setTimeDisplaySettingsOpen: vi.fn(),
    });
    React.useEffect(() => {
        handleRulerMouseDown = handler;
        return () => {
            handleRulerMouseDown = null;
        };
    }, [handler]);
    return null;
}

function down(clientX: number): void {
    handleRulerMouseDown?.({
        button: 0,
        clientX,
        clientY: 10,
        currentTarget: ruler,
    } as unknown as React.MouseEvent<HTMLDivElement>);
}

beforeEach(() => {
    scheduler = new FrameScheduler();
    (globalThis as { requestAnimationFrame?: unknown }).requestAnimationFrame = scheduler.request;
    (globalThis as { cancelAnimationFrame?: unknown }).cancelAnimationFrame = scheduler.cancel;
    nowSpy = vi.spyOn(performance, "now").mockReturnValue(0);
    scrollLeft = 0;
    calls = [];
    handleRulerMouseDown = null;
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
    container = document.createElement("div");
    document.body.append(container);
    root = createRoot(container);
    act(() => root.render(<Harness />));
    expect(handleRulerMouseDown).not.toBeNull();
});

afterEach(() => {
    window.dispatchEvent(new MouseEvent("mouseup", { clientX: 0 }));
    act(() => root.unmount());
    vi.restoreAllMocks();
    document.body.innerHTML = "";
    globalThis.requestAnimationFrame = realRequestAnimationFrame;
    globalThis.cancelAnimationFrame = realCancelAnimationFrame;
});

describe("useTimelineRuler · 拖拽边缘自动滚屏", () => {
    it("单纯点击在边缘也不滚视口", () => {
        down(790);
        expect(scheduler.size).toBe(0);
        expect(scrollLeft).toBe(0);
    });

    it("低于拖拽阈值时不启动自动滚屏", () => {
        down(400);
        window.dispatchEvent(new MouseEvent("mousemove", { clientX: 402, clientY: 10 }));
        scheduler.flush();
        expect(scrollLeft).toBe(0);
    });

    it("拖到右缘后按帧滚动，并按同一指针重放落点", () => {
        down(400);
        window.dispatchEvent(new MouseEvent("mousemove", { clientX: 790, clientY: 10 }));
        scheduler.flush(); // 复位帧：frameMs=0，不位移
        expect(scrollLeft).toBe(0);
        nowSpy.mockReturnValue(16);
        scheduler.flush(); // 真实帧时长 ⇒ 位移
        expect(scrollLeft).toBeGreaterThan(0);
        const scrolled = scrollLeft;
        calls.length = 0;
        scheduler.flush(); // 视口滚动后按同一指针重放落点
        expect(calls.at(-1)).toMatchObject({ clientX: 790, scrollLeft: scrolled, commit: false });
    });
});
