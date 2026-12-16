/**
 * 看门狗安装器：接线是否正确。
 *
 * 【为什么必须用假 Worker 测】真实 Worker 需要浏览器线程，而这里要验的是
 * 「**什么时候**发消息、收到 recovered 之后**做**什么」。这两件事与线程无关，
 * 用假 Worker 可以精确断言顺序。
 */
import { afterEach, describe, expect, it, vi } from "vitest";

import { resetMainThreadBeaconForTests } from "./mainThreadBeacon";
import { createMemoryHangJournal, type HangRecord } from "./hangReport";
import { installMainThreadWatchdog, type WatchdogWorkerLike } from "./mainThreadWatchdog";

class FakeWorker implements WatchdogWorkerLike {
    readonly posted: unknown[] = [];
    terminated = false;
    private readonly listeners: Array<(event: MessageEvent) => void> = [];

    postMessage(message: unknown): void {
        this.posted.push(message);
    }

    terminate(): void {
        this.terminated = true;
    }

    addEventListener(_type: "message", listener: (event: MessageEvent) => void): void {
        this.listeners.push(listener);
    }

    emit(data: unknown): void {
        for (const listener of this.listeners) {
            listener({ data } as MessageEvent);
        }
    }
}

const sample: HangRecord = {
    stage: "timeline.buildModel",
    stageId: 4,
    depth: 1,
    detectedAt: 1_700_000_000_000,
    elapsedMs: 2_000,
    recovered: false,
};

async function settle(): Promise<void> {
    for (let i = 0; i < 4; i += 1) {
        await new Promise((resolve) => setTimeout(resolve, 0));
    }
}

afterEach(() => {
    resetMainThreadBeaconForTests();
    vi.restoreAllMocks();
});

describe("installMainThreadWatchdog", () => {
    it("★ 安装时把上一次进程残留的挂起记录报出来（这是唯一能让崩溃开口的机制）", async () => {
        const worker = new FakeWorker();
        const journal = createMemoryHangJournal([sample]);
        const log = vi.fn();
        const stop = installMainThreadWatchdog({
            createWorker: () => worker,
            journal,
            log,
        });
        await settle();
        stop();
        expect(log).toHaveBeenCalledTimes(1);
        expect(log.mock.calls[0][0]).toBe("error");
        expect(log.mock.calls[0][1]).toBe("ui.hang.forensic");
        expect(log.mock.calls[0][2]).toMatchObject({
            stage: "timeline.buildModel",
            elapsedMs: 2_000,
            recovered: false,
        });
        // 报完即清。
        expect(await journal.takeAll()).toEqual([]);
    });

    it("没有共享内存时，信标快照通过 postMessage 转发（Tauri 的常态路径）", () => {
        const worker = new FakeWorker();
        const stop = installMainThreadWatchdog({
            createWorker: () => worker,
            journal: createMemoryHangJournal(),
            log: () => {},
        });
        stop();
        const beats = worker.posted.filter(
            (message) => (message as { kind?: string }).kind === "beacon",
        );
        // 订阅时会立即推一次当前快照，因此即使主线程尚未心跳也有一条。
        expect(beats.length).toBeGreaterThanOrEqual(1);
        expect((beats[0] as { snapshot: { stageId: number } }).snapshot.stageId).toBe(0);
    });

    it("★ Worker 报告 recovered ⇒ 就地读记录、上报、清空（不留历史遗留）", async () => {
        const worker = new FakeWorker();
        const journal = createMemoryHangJournal();
        const log = vi.fn();
        const stop = installMainThreadWatchdog({
            createWorker: () => worker,
            journal,
            log,
        });
        await settle();
        log.mockClear();
        // 模拟 Worker 在阻塞期间写下的记录。
        journal.append({ ...sample, recovered: false });
        worker.emit({ kind: "recovered", elapsedMs: 1_500 });
        await settle();
        stop();
        expect(log).toHaveBeenCalledTimes(1);
        expect(log.mock.calls[0][2]).toMatchObject({ recovered: true });
        expect(await journal.takeAll()).toEqual([]);
    });

    it("停止函数会终止 Worker（不留一条永远在跑的线程）", () => {
        const worker = new FakeWorker();
        const stop = installMainThreadWatchdog({
            createWorker: () => worker,
            journal: createMemoryHangJournal(),
            log: () => {},
        });
        expect(worker.terminated).toBe(false);
        stop();
        expect(worker.terminated).toBe(true);
    });

    it("本环境不支持 Worker 时仍然安装心跳（降级而不是失效）", () => {
        const stop = installMainThreadWatchdog({
            createWorker: () => null,
            journal: createMemoryHangJournal(),
            log: () => {},
        });
        expect(() => stop()).not.toThrow();
    });
});
