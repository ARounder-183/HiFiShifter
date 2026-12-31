/**
 * 主线程看门狗 Worker。
 *
 * # 为什么它必须是一条独立的线程
 *
 * 上一轮的探针用 `setInterval` 跑在主线程上，于是「主线程永久阻塞」这个被观测
 * 现象恰好让观测者自己失效 —— 23 秒的挂起上报 0 条。Worker 有自己的事件循环，
 * 主线程卡死时它照常醒来。
 *
 * # 它做两件事
 *
 * 1. **判定**（`hangDetector`）：连续 `missLimit` 次没看到 `seq` 前进 ⇒ 挂起；
 * 2. **落盘**（`hangReport`）：判定当下就写 IndexedDB，并在仍然挂起时每 5 秒
 *    刷新一次时长。进程随后被任务管理器杀掉也不影响 —— 记录已经不在内存里了。
 *
 * # 为什么它同时支持两种输入
 *
 * 跨源隔离可用时读 `SharedArrayBuffer`（零延迟、零消息）；不可用时靠主线程
 * `postMessage` 的心跳（Tauri 的默认情况）。**降级路径才是常态**，所以它必须
 * 和共享内存路径一样完整，而不是一个「理论上存在」的分支。
 */
import { readSharedBeacon, type BeaconSnapshot } from "./beaconWire";
import { createHangDetector, HANG_DETECT_TICK_MS } from "./hangDetector";
import { createIdbHangJournal, createMemoryHangJournal } from "./hangReport";

interface WatchdogScope {
    postMessage(message: unknown): void;
    addEventListener(type: "message", listener: (event: MessageEvent) => void): void;
}

interface WatchdogMessage {
    readonly kind?: string;
    readonly buffer?: SharedArrayBuffer;
    readonly snapshot?: BeaconSnapshot;
}

const scope = self as unknown as WatchdogScope;

/*
 * 日志本不可用（隐私模式 / 受限 WebView）时退化为内存日志本：至少本次进程内
 * 主线程恢复后还能上报一次，而不是彻底失明。
 */
const journal = createIdbHangJournal() ?? createMemoryHangJournal();
const detector = createHangDetector();

let sharedView: Int32Array | null = null;
let lastSnapshot: BeaconSnapshot | null = null;

scope.addEventListener("message", (event: MessageEvent) => {
    const data = event.data as WatchdogMessage | null;
    if (data === null || typeof data !== "object") return;
    if (
        data.kind === "attach" &&
        typeof SharedArrayBuffer === "function" &&
        data.buffer instanceof SharedArrayBuffer
    ) {
        sharedView = new Int32Array(data.buffer);
        return;
    }
    if (data.kind === "beacon" && data.snapshot !== undefined) {
        lastSnapshot = data.snapshot;
    }
});

function currentSnapshot(): BeaconSnapshot | null {
    if (sharedView !== null) return readSharedBeacon(sharedView);
    return lastSnapshot;
}

function monotonicNow(): number {
    return typeof performance !== "undefined" && typeof performance.now === "function"
        ? performance.now()
        : Date.now();
}

setInterval(() => {
    const snapshot = currentSnapshot();
    if (snapshot === null) return;
    const event = detector.observe(snapshot, monotonicNow());
    if (event === null) return;
    if (event.kind === "recovered") {
        scope.postMessage({ kind: "recovered", elapsedMs: event.elapsedMs });
        return;
    }
    journal.append(event.record);
    if (event.kind === "hang") {
        scope.postMessage({ kind: "hang", record: event.record });
    }
}, HANG_DETECT_TICK_MS);
