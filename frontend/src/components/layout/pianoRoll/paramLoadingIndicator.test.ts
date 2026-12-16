import { describe, expect, it } from "vitest";

import {
    PARAM_LOADING_DELAY_MS,
    PARAM_LOADING_RELEASE_MS,
    createParamLoadingIndicator,
} from "./paramLoadingIndicator";

/** 手动推进的定时器：让"哪一拍点亮、哪一拍熄灭"可以被逐拍断言。 */
class FakeTimers {
    private nextHandle = 1;
    private now = 0;
    private pending = new Map<number, { at: number; callback: () => void }>();

    setTimer = (callback: () => void, ms: number): number => {
        const handle = this.nextHandle++;
        this.pending.set(handle, { at: this.now + ms, callback });
        return handle;
    };

    clearTimer = (handle: number): void => {
        this.pending.delete(handle);
    };

    advance(ms: number): void {
        const target = this.now + ms;
        for (;;) {
            let dueHandle: number | null = null;
            let dueAt = Number.POSITIVE_INFINITY;
            for (const [handle, entry] of this.pending) {
                if (entry.at <= target && entry.at < dueAt) {
                    dueHandle = handle;
                    dueAt = entry.at;
                }
            }
            if (dueHandle === null) break;
            const entry = this.pending.get(dueHandle)!;
            this.pending.delete(dueHandle);
            this.now = entry.at;
            entry.callback();
        }
        this.now = target;
    }

    get pendingCount(): number {
        return this.pending.size;
    }
}

function harness() {
    const timers = new FakeTimers();
    const changes: boolean[] = [];
    const indicator = createParamLoadingIndicator({
        setTimer: timers.setTimer,
        clearTimer: timers.clearTimer,
        onChange: (visible) => changes.push(visible),
    });
    return { timers, changes, indicator };
}

describe("param loading indicator", () => {
    /**
     * 正常交互：IPC 往返 1~5 ms，提示必须**一次都不出现**。
     *
     * 【为什么这条是底线】取数由缩放 / 滚动逐帧驱动。如果这里点亮，用户看到的
     * 就是"任何操作都闪一下加载中" —— 那正是现场报障的形状。
     */
    it("a fast fetch never lights the chip", () => {
        const { timers, changes, indicator } = harness();
        indicator.begin();
        timers.advance(5);
        indicator.end();
        timers.advance(5_000);
        expect(changes).toEqual([]);
        expect(indicator.visible).toBe(false);
        expect(timers.pendingCount).toBe(0);
    });

    /** 真的慢到会被察觉的取数才点亮，并且只翻转两次。 */
    it("a slow fetch lights the chip once and clears it once", () => {
        const { timers, changes, indicator } = harness();
        indicator.begin();
        timers.advance(PARAM_LOADING_DELAY_MS + 1);
        expect(indicator.visible).toBe(true);
        indicator.end();
        expect(indicator.visible).toBe(true);
        timers.advance(PARAM_LOADING_RELEASE_MS + 1);
        expect(indicator.visible).toBe(false);
        expect(changes).toEqual([true, false]);
    });

    /**
     * **回归：一次手势里的一串取数不得让提示闪烁。**
     *
     * 旧实现只有"显示延迟"：每个请求结束后计数归零就立刻熄灭，下一个请求要再等
     * 150 ms 才点亮 —— 于是缩放 / 滚动期间状态栏一直在闪"加载中"。熄灭延迟把
     * 这些空隙吃掉之后，整段手势只留一次点亮、一次熄灭。
     */
    it("a burst of slow fetches does not strobe", () => {
        const { timers, changes, indicator } = harness();
        for (let round = 0; round < 5; round += 1) {
            indicator.begin();
            timers.advance(PARAM_LOADING_DELAY_MS + 60);
            indicator.end();
            // 两个请求之间只隔一帧（16 ms），远小于熄灭延迟。
            timers.advance(16);
        }
        expect(indicator.visible).toBe(true);
        // 最后一个请求结束之后才允许熄灭。
        timers.advance(PARAM_LOADING_RELEASE_MS - 20);
        expect(indicator.visible).toBe(true);
        timers.advance(30);
        expect(indicator.visible).toBe(false);
        expect(changes).toEqual([true, false]);
    });

    /** 并发取数（主曲线 + 副参数 + 参考线）：还有一条在途就不能灭。 */
    it("concurrent fetches keep the chip lit until the last one ends", () => {
        const { timers, changes, indicator } = harness();
        indicator.begin();
        indicator.begin();
        timers.advance(PARAM_LOADING_DELAY_MS + 1);
        expect(indicator.visible).toBe(true);
        indicator.end();
        timers.advance(PARAM_LOADING_RELEASE_MS * 4);
        expect(indicator.visible).toBe(true);
        indicator.end();
        timers.advance(PARAM_LOADING_RELEASE_MS + 1);
        expect(indicator.visible).toBe(false);
        expect(changes).toEqual([true, false]);
    });

    /** 卸载后不得再有任何悬挂定时器（否则会在已卸载的组件上 setState）。 */
    it("dispose drops every pending timer", () => {
        const { timers, changes, indicator } = harness();
        indicator.begin();
        timers.advance(PARAM_LOADING_DELAY_MS + 1);
        expect(indicator.visible).toBe(true);
        indicator.dispose();
        expect(timers.pendingCount).toBe(0);
        timers.advance(PARAM_LOADING_RELEASE_MS * 10);
        expect(changes).toEqual([true]);
    });
});
