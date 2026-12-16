/**
 * 主线程看门狗：把 `mainThreadBeacon` + `mainThreadWatchdog.worker` + `hangReport`
 * 装成一个「装一次就够」的入口。
 *
 * # 它同时负责**开机取证**
 *
 * 上一次进程如果是被任务管理器杀掉的，那么挂起记录还躺在 IndexedDB 里，而它
 * 描述的是**已经过去**的事件。安装时先把它读出来、打成 `ui.hang.forensic`、
 * 然后清掉 —— 这是唯一能让「拖一下就没了」在下一次启动时开口说话的机制。
 *
 * # 两种上报时机
 *
 * | 时机 | recovered | 含义 |
 * |---|---|---|
 * | 安装时读到残留记录 | false | 上一次进程**没能活到恢复** |
 * | 运行中收到 Worker 的 recovered | true | 这一次挂了，但活过来了 |
 *
 * 两者用同一条消息名：现场只需要搜 `ui.hang.forensic`。
 */
import { frontendLog, type FrontendLevel } from "./frontendLog";
import { reportUiBlock } from "./uiHealth";
import {
    attachSharedBeacon,
    setSlowStageReporter,
    sharedBeaconSupported,
    startMainThreadBeating,
    subscribeBeacon,
} from "./mainThreadBeacon";
import type { StageName } from "./beaconWire";
import {
    createIdbHangJournal,
    reportPendingHangs,
    type HangJournal,
    type HangRecord,
} from "./hangReport";

/** 看门狗 Worker 的最小接口（单测注入假 Worker）。 */
export interface WatchdogWorkerLike {
    postMessage(message: unknown): void;
    terminate(): void;
    addEventListener(type: "message", listener: (event: MessageEvent) => void): void;
}

export interface MainThreadWatchdogOptions {
    /** 覆盖 Worker 创建（单测注入；返回 null 表示本环境不支持 Worker）。 */
    readonly createWorker?: () => WatchdogWorkerLike | null;
    /** 覆盖日志本（单测注入内存实现）。 */
    readonly journal?: HangJournal | null;
    /** 覆盖日志出口（单测注入断言器）。 */
    readonly log?: (level: FrontendLevel, message: string, detail?: unknown) => void;
    /** 心跳周期（毫秒）。 */
    readonly beatMs?: number;
}

function defaultCreateWorker(): WatchdogWorkerLike | null {
    try {
        return new Worker(new URL("./mainThreadWatchdog.worker.ts", import.meta.url), {
            type: "module",
        }) as unknown as WatchdogWorkerLike;
    } catch {
        // 不支持 module worker 的宿主：信标仍然心跳（卡顿探针照旧可用），
        // 但没有跨线程判定 —— 这是降级，不是崩溃。
        return null;
    }
}

/**
 * 安装主线程看门狗。返回停止函数。
 *
 * 重复安装是安全的：每次调用创建自己的 Worker 与心跳，停止函数只回收自己那份。
 */
export function installMainThreadWatchdog(options?: MainThreadWatchdogOptions): () => void {
    const log = options?.log ?? frontendLog;
    const journal = options?.journal !== undefined ? options.journal : createIdbHangJournal();
    const logRecord = (message: string, detail: Record<string, unknown>) => {
        log("error", message, detail);
        // 【上一次进程的卡死必须让用户看见】`recovered=false` 的含义是"界面线程一直
        // 停在那里，直到进程被结束" —— 那段时间里用户做的所有编辑都没有保存。此前
        // 它只进日志，于是用户唯一能感知到的是"刚才拖一下就没了"。
        if (detail.recovered === false) {
            reportUiBlock({
                kind: "hang",
                stage: typeof detail.stage === "string" ? detail.stage : "unknown",
                elapsedMs: Number(detail.elapsedMs) || 0,
                at: Date.now(),
            });
        }
    };

    // ① 开机取证：上一次进程留下的记录。
    void reportPendingHangs(journal, logRecord, false);

    // ② 心跳：无论有没有 Worker，主线程都要写「我在哪」。
    const stopBeating = startMainThreadBeating(options?.beatMs);

    /*
     * 慢阶段：**每个阶段每 5 秒最多一条**。
     *
     * 【为什么要节流】Slip 期间 `midi.preview.rebuild` 每帧都会超阈值；不节流就是
     * 每秒几十条，把真正有用的日志挤掉 —— 而"日志里什么都看不到"正是上一轮的病。
     * 5 秒一条仍然能证明"这个阶段一直在超预算"，同时只占极小篇幅。
     */
    const slowStageReportedAt = new Map<StageName, number>();
    const SLOW_STAGE_REPEAT_MS = 5_000;
    setSlowStageReporter((stage, elapsedMs) => {
        const now = Date.now();
        const last = slowStageReportedAt.get(stage);
        if (last !== undefined && now - last < SLOW_STAGE_REPEAT_MS) return;
        slowStageReportedAt.set(stage, now);
        log("warn", "ui.stage.slow", { stage, elapsedMs: Math.round(elapsedMs) });
    });

    // ③ 判定：交给另一条线程。
    const worker = (options?.createWorker ?? defaultCreateWorker)();
    if (worker === null) {
        return () => {
            setSlowStageReporter(null);
            stopBeating();
        };
    }

    let stopListening: (() => void) | null = null;
    const shared = sharedBeaconSupported() ? attachSharedBeacon() : null;
    if (shared !== null) {
        worker.postMessage({ kind: "attach", buffer: shared });
    } else {
        // 降级路径：每次心跳 / 阶段切换都转发一份快照。Worker 靠「多久没收到」
        // 判定，因此这里的消息本身就是心跳。
        stopListening = subscribeBeacon((snapshot) => {
            try {
                worker.postMessage({ kind: "beacon", snapshot });
            } catch {
                // 传输失败不影响主线程。
            }
        });
    }

    worker.addEventListener("message", (event: MessageEvent) => {
        const data = event.data as { kind?: string; record?: HangRecord } | null;
        if (data === null || typeof data !== "object") return;
        if (data.kind === "recovered") {
            // 挂起已经结束：把记录读出来就地报掉，别留到下次启动变成"历史遗留"。
            void reportPendingHangs(journal, logRecord, true);
        }
    });

    return () => {
        stopListening?.();
        setSlowStageReporter(null);
        stopBeating();
        try {
            worker.terminate();
        } catch {
            // 同上。
        }
    };
}
