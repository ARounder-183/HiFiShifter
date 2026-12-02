// @vitest-environment jsdom
/**
 * 标尺拖动的阶段语义、rAF 合帧、视口重放与失焦收尾。
 *
 * 这些都是"看起来能用、实际会脱开"的缺陷：一次 dispatch 的 mousedown 无法
 * 表达拖动；不重放会让光标与指针在滚轮之后错位；不取消会让切窗后监听器泄漏。
 */
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { testGrid } from "../../../test/midiGrid";

import { midiRulerSourceSecAt, startMidiRulerSeek } from "./midiRulerSeek";
import type { ClipInfo } from "../../../features/session/sessionTypes";

const CLIP = {
    id: "c1",
    trackId: "t1",
    startSec: 10,
    lengthSec: 4,
    sourceStartSec: 0,
    sourceEndSec: 4,
    playbackRate: 1,
    reversed: false,
    loopEnabled: false,
    loopPeriodSec: null,
} as unknown as ClipInfo;

/** 手动 rAF：让"一帧"在测试里可精确推进。 */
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

let scheduler: FrameScheduler;
let ruler: HTMLDivElement;
let viewport: { scrollLeftPx: number; pxPerSec: number };
let listeners: Set<() => void>;
let writes: Array<{ sec: number; commit: boolean }>;

function notifyViewport(): void {
    for (const listener of listeners) listener();
}

function start(args: { playing?: boolean; clientX?: number; noSnap?: boolean } = {}) {
    return startMidiRulerSeek({
        clientX: args.clientX ?? 0,
        ruler,
        clip: CLIP,
        // 有片段时草稿原点不参与映射（用例里恒为 0）。
        draftStartSec: 0,
        grid: testGrid(0.25),
        snapEnabled: true,
        noSnapAtPress: args.noSnap ?? false,
        noSnapAt: () => false,
        isPlaying: () => args.playing ?? false,
        readViewport: () => ({ ...viewport }),
        applyPlayhead: (sec, commit) => writes.push({ sec, commit }),
        subscribeViewport: (listener) => {
            listeners.add(listener);
            return () => listeners.delete(listener);
        },
    });
}

beforeEach(() => {
    scheduler = new FrameScheduler();
    (globalThis as { requestAnimationFrame?: unknown }).requestAnimationFrame = scheduler.request;
    (globalThis as { cancelAnimationFrame?: unknown }).cancelAnimationFrame = scheduler.cancel;
    ruler = document.createElement("div");
    ruler.getBoundingClientRect = () =>
        ({
            left: 0,
            top: 0,
            width: 800,
            height: 48,
            right: 800,
            bottom: 48,
            x: 0,
            y: 0,
            toJSON: () => ({}),
        }) as DOMRect;
    document.body.append(ruler);
    viewport = { scrollLeftPx: 0, pxPerSec: 100 };
    listeners = new Set();
    writes = [];
});

afterEach(() => {
    document.body.innerHTML = "";
});

describe("midiRulerSourceSecAt", () => {
    it("与 TimeRuler 同一公式：clientX - left + scrollLeft，再除以 pxPerSec", () => {
        expect(
            midiRulerSourceSecAt({
                clientX: 250,
                boundsLeft: 50,
                scrollLeftPx: 100,
                pxPerSec: 100,
            }),
        ).toBe(3);
    });

    it("pxPerSec 非法时不让结果变成 Infinity", () => {
        const value = midiRulerSourceSecAt({
            clientX: 10,
            boundsLeft: 0,
            scrollLeftPx: 0,
            pxPerSec: 0,
        });
        expect(Number.isFinite(value)).toBe(true);
    });
});

describe("startMidiRulerSeek", () => {
    it("非播放：按下提交一次，拖动只 preview，松手提交最终落点", () => {
        start({ clientX: 100 });
        expect(writes).toEqual([{ sec: 11, commit: true }]);

        window.dispatchEvent(new MouseEvent("mousemove", { clientX: 200 }));
        scheduler.flush();
        expect(writes.at(-1)).toEqual({ sec: 12, commit: false });

        window.dispatchEvent(new MouseEvent("mouseup", { clientX: 300 }));
        expect(writes.at(-1)).toEqual({ sec: 13, commit: true });
    });

    it("播放中：按下与拖动都不写播放头，松手才提交（防闪回）", () => {
        start({ clientX: 100, playing: true });
        expect(writes).toEqual([]);

        window.dispatchEvent(new MouseEvent("mousemove", { clientX: 200 }));
        scheduler.flush();
        expect(writes).toEqual([]);

        window.dispatchEvent(new MouseEvent("mouseup", { clientX: 300 }));
        expect(writes).toEqual([{ sec: 13, commit: true }]);
    });

    it("rAF 合帧：一帧内的 60 次 mousemove 只写一次", () => {
        start({ clientX: 0 });
        writes.length = 0;
        for (let index = 1; index <= 60; index += 1) {
            window.dispatchEvent(new MouseEvent("mousemove", { clientX: index }));
        }
        expect(scheduler.size).toBe(1);
        scheduler.flush();
        expect(writes).toHaveLength(1);
        // 指针 60px ⇒ 源 0.6s ⇒ 吸到 0.25 网格 = 0.5s ⇒ 工程 10.5s。
        expect(writes[0]).toEqual({ sec: 10.5, commit: false });
    });

    it("视口重放：拖动中滚动后，按最后指针重算落点", () => {
        start({ clientX: 100 });
        writes.length = 0;
        viewport = { scrollLeftPx: 100, pxPerSec: 100 };
        notifyViewport();
        scheduler.flush();
        // 指针仍在 100，但内容左移了 1s ⇒ 落点 12s（片段 10s + 源 2s）。
        expect(writes.at(-1)).toEqual({ sec: 12, commit: false });
    });

    it("失焦收尾：不提交最后坐标，并摘掉全部监听", () => {
        start({ clientX: 100 });
        writes.length = 0;
        window.dispatchEvent(new Event("blur"));
        expect(writes).toEqual([]);
        window.dispatchEvent(new MouseEvent("mousemove", { clientX: 400 }));
        scheduler.flush();
        expect(writes).toEqual([]);
    });

    it("免吸附修饰键在按下时冻结：源域不吸收网格", () => {
        start({ clientX: 113, noSnap: true });
        expect(writes[0]!.sec).toBeCloseTo(11.13, 9);
    });
});
