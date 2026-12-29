// @vitest-environment jsdom
/**
 * 标尺拖动的阶段语义、rAF 合帧、视口重放与失焦收尾。
 *
 * 这些都是"看起来能用、实际会脱开"的缺陷：一次 dispatch 的 mousedown 无法
 * 表达拖动；不重放会让光标与指针在滚轮之后错位；不取消会让切窗后监听器泄漏。
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { midiRulerSourceSecAt, startMidiRulerSeek } from "./midiRulerSeek";
import { resolveDraftConsumption } from "../../../features/timeline/clipConsumption";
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
/** 播放头此刻的工程域秒（"保留当前圈"的输入）。 */
let playheadSec = 0;

function notifyViewport(): void {
    for (const listener of listeners) listener();
}

/**
 * 当前用例还没收尾的拖动。
 *
 * 【为什么必须记着它】`startMidiRulerSeek` 在 window 上挂三个捕获监听，收尾函数
 * 是**返回给调用方**的 —— 用例不调用它，监听器就活到文件结束，于是下一条用例
 * 派发的 mousemove 会被**上一条**的拖动一起处理（它闭包里的 `writes` 读的是
 * 模块级绑定，写的就是本条用例的数组）。默认顺序下每条用例恰好先 start 再断言，
 * 掩盖了它；shuffle 换一次种子就变成「凭空多出一次写入」。
 */
let dispose: ((commitRelease?: boolean) => void) | null = null;

function start(args: { playing?: boolean; clientX?: number; clip?: ClipInfo | null } = {}) {
    dispose?.();
    dispose = startMidiRulerSeek({
        clientX: args.clientX ?? 0,
        ruler,
        clip: args.clip === undefined ? CLIP : args.clip,
        // 有片段时草稿消费描述不参与映射。
        draftConsumption: null,
        isPlaying: () => args.playing ?? false,
        readPlayheadSec: () => playheadSec,
        readViewport: () => ({ ...viewport }),
        applyPlayhead: (sec, commit) => writes.push({ sec, commit }),
        subscribeViewport: (listener) => {
            listeners.add(listener);
            return () => listeners.delete(listener);
        },
        scrollBy: (deltaLeftPx) => {
            viewport = { ...viewport, scrollLeftPx: viewport.scrollLeftPx + deltaLeftPx };
        },
        readMaxScrollLeft: () => 1e9,
    });
    return dispose;
}

/**
 * 真帧调度器的引用。
 *
 * 【为什么必须自己记】这个文件把 `requestAnimationFrame` 换成 `FrameScheduler`（只在
 * 用例显式 `flush()` 时推进）。文件结束时不放回去，同一个 worker 里后面的用例就再也
 * 等不到一帧 —— 这类残留只在单 worker / 乱序跑时显形，排查成本极高。
 */
const realRequestAnimationFrame = globalThis.requestAnimationFrame;
const realCancelAnimationFrame = globalThis.cancelAnimationFrame;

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
    playheadSec = 0;
});

afterEach(() => {
    // 收尾（不提交）→ 摘掉 window 上的三个捕获监听，别让它们活到下一条用例。
    dispose?.(false);
    dispose = null;
    vi.restoreAllMocks();
    document.body.innerHTML = "";
    globalThis.requestAnimationFrame = realRequestAnimationFrame;
    globalThis.cancelAnimationFrame = realCancelAnimationFrame;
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
        // 指针 60px ⇒ 源 0.6s ⇒ 工程 10.6s（导航不吸附，见 I30）。
        expect(writes[0]).toEqual({ sec: 10.6, commit: false });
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

    /*
     * ★ 导航不吸附（I30）：1.13 秒原样落点，不是 1.25。
     *
     * 这条曾经需要按住"免吸附"修饰键才能通过 —— 而导航根本不该有吸附这回事。
     */
    it("标尺落点是连续的（不吸附）", () => {
        start({ clientX: 113 });
        expect(writes[0]!.sec).toBeCloseTo(11.13, 9);
    });
});

/*
 * ★ 2026-12-09：**标尺与卷帘空白必须给出同一个答案**（I302 / I300）。
 *
 * 旧实现没有把播放头传给 seek，于是永远走"播放头不在片段里 ⇒ 第 1 圈"这条分支：
 * 播放头在第 3 圈时点标尺会跳回第 1 圈，而同样的点在卷帘空白上保留第 3 圈 ——
 * 同一句话，两个入口，两个答案。
 */
describe("startMidiRulerSeek · 圈号与窗口", () => {
    /** 放置 16 秒、周期 4 秒的 Loop 片段：4 圈。 */
    const LOOP = {
        id: "c2",
        trackId: "t1",
        startSec: 4,
        lengthSec: 16,
        sourceStartSec: 0,
        sourceEndSec: 4,
        playbackRate: 1,
        reversed: false,
        loopEnabled: true,
        loopPeriodSec: 4,
        midiTakeLengthSec: 4,
    } as unknown as ClipInfo;

    it("播放头在第 3 圈时，标尺点源域 1 秒落在第 3 圈（工程 13，不是 5）", () => {
        playheadSec = 12.5;
        start({ clientX: 100, clip: LOOP });
        expect(writes).toEqual([{ sec: 13, commit: true }]);
    });

    it("播放头不在片段里时落第 1 圈", () => {
        playheadSec = 0;
        start({ clientX: 100, clip: LOOP });
        expect(writes).toEqual([{ sec: 5, commit: true }]);
    });

    it("窗口之外的点击不写播放头，但下一次进入窗口的移动照常生效", () => {
        start({ clientX: 600 }); // 源 6 秒，片段窗口 [0,4]
        expect(writes).toEqual([]);
        window.dispatchEvent(new MouseEvent("mousemove", { clientX: 200 }));
        scheduler.flush();
        expect(writes.at(-1)).toEqual({ sec: 12, commit: false });
    });

    it("松手落点在窗口之外时同样不提交", () => {
        start({ clientX: 100 });
        writes.length = 0;
        window.dispatchEvent(new MouseEvent("mouseup", { clientX: 900 }));
        expect(writes).toEqual([]);
    });

    it("草稿态：窗口之外不跳，窗口之内相对草稿原点", () => {
        const draft = resolveDraftConsumption(8, 20);
        startMidiRulerSeek({
            clientX: 100,
            ruler,
            clip: null,
            draftConsumption: draft,
            isPlaying: () => false,
            readPlayheadSec: () => 0,
            readViewport: () => ({ ...viewport }),
            applyPlayhead: (sec, commit) => writes.push({ sec, commit }),
            subscribeViewport: (listener) => {
                listeners.add(listener);
                return () => listeners.delete(listener);
            },
            scrollBy: () => {},
            readMaxScrollLeft: () => 1e9,
        });
        // 源 1 秒 ⇒ 草稿原点 20 + 1 = 21。
        expect(writes).toEqual([{ sec: 21, commit: true }]);
        writes.length = 0;
        // 源 9 秒在 8 秒的草稿窗口之外 ⇒ 不写。
        window.dispatchEvent(new MouseEvent("mousemove", { clientX: 900 }));
        scheduler.flush();
        expect(writes).toEqual([]);
    });
});

/*
 * ★ 拖拽到标尺边缘：水平自动滚屏 + 按同一指针重放落点（与内核 seek 手势同一套规则）。
 */
describe("startMidiRulerSeek · 拖拽边缘自动滚屏", () => {
    it("单纯点击（未越过阈值）不滚视口", () => {
        viewport = { scrollLeftPx: 0, pxPerSec: 1000 };
        start({ clientX: 790 });
        expect(scheduler.size).toBe(0);
        expect(viewport.scrollLeftPx).toBe(0);
    });

    it("越过阈值后在右缘按帧滚屏，并重放同一指针的落点", () => {
        const now = vi.spyOn(performance, "now").mockReturnValue(0);
        viewport = { scrollLeftPx: 0, pxPerSec: 1000 };
        start({ clientX: 400 });
        writes.length = 0;
        // 指针移到右缘（进入 32px 触发带）——同时越过 4px 拖拽阈值。
        window.dispatchEvent(new MouseEvent("mousemove", { clientX: 790 }));
        scheduler.flush(); // 复位帧：frameMs=0，只排帧不位移
        expect(viewport.scrollLeftPx).toBe(0);
        now.mockReturnValue(16);
        scheduler.flush(); // 真实帧时长 ⇒ 位移
        expect(viewport.scrollLeftPx).toBeGreaterThan(0);
        const afterScroll = viewport.scrollLeftPx;
        scheduler.flush(); // 视口滚动后按同一指针重放预览
        expect(writes.at(-1)?.commit).toBe(false);
        expect(writes.at(-1)?.sec).toBeCloseTo(10 + (790 + afterScroll) / 1000, 6);
    });

    it("指针停在边缘不动时持续滚（不依赖 mousemove）", () => {
        const now = vi.spyOn(performance, "now").mockReturnValue(0);
        viewport = { scrollLeftPx: 0, pxPerSec: 1000 };
        start({ clientX: 400 });
        window.dispatchEvent(new MouseEvent("mousemove", { clientX: 790 }));
        scheduler.flush();
        now.mockReturnValue(16);
        scheduler.flush();
        const first = viewport.scrollLeftPx;
        now.mockReturnValue(32);
        scheduler.flush();
        expect(viewport.scrollLeftPx).toBeGreaterThan(first);
    });

    it("松手后停止自动滚屏", () => {
        const now = vi.spyOn(performance, "now").mockReturnValue(0);
        viewport = { scrollLeftPx: 0, pxPerSec: 1000 };
        start({ clientX: 400 });
        window.dispatchEvent(new MouseEvent("mousemove", { clientX: 790 }));
        scheduler.flush();
        now.mockReturnValue(16);
        scheduler.flush();
        const before = viewport.scrollLeftPx;
        window.dispatchEvent(new MouseEvent("mouseup", { clientX: 790 }));
        now.mockReturnValue(32);
        scheduler.flush();
        expect(viewport.scrollLeftPx).toBe(before);
    });
});
