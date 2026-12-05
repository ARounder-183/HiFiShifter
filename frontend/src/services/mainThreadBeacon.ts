/**
 * 主线程信标：把「主线程现在在哪个阶段」写进一块**另一条线程能读**的地方。
 *
 * # 它解决什么
 *
 * 上一轮的卡顿探针（`services/uiStallWatchdog`）用 `setInterval` 测「心跳晚到多久」，
 * 而心跳跑在**被告者自己的线程**上：主线程一旦永久阻塞，定时器就永远不会触发，
 * 于是 23 秒的挂起上报了 0 条。这不是阈值调得不对，是**结构性不可能**。
 *
 * 信标把问题换成另一半：主线程只负责「写下我在哪」，判定交给另一条线程
 * （见 `mainThreadWatchdog.worker.ts`）。主线程写不下去的时刻，就是它卡住的时刻。
 *
 * # 三条纪律
 *
 * 1. **写入必须零分配**。Slip 期间每条片段每帧都会进一次 `withStage`，
 *    这里的一次分配会变成 GC 压力，而 GC 停顿会被误读成挂起。
 * 2. **`withStage` 必须 `try/finally`**。只有「begin 了但没有 end」才能定位到具体块；
 *    异常路径漏掉 end 会把深度永久抬高，之后所有归因都指向错误的位置。
 * 3. **信标本身不得抛错**。它是观测设施；观测设施把被观测者弄崩是最坏的失败模式。
 */
import {
    BEACON_SLOT_COUNT,
    packMonotonicMs,
    readSharedBeacon,
    stageIdFor,
    STAGE_ID_IDLE,
    writeSharedBeacon,
    type BeaconSnapshot,
    type StageName,
} from "./beaconWire";

/** 心跳周期（毫秒）：Worker 侧的判定窗口由它决定（见 `hangDetector`）。 */
export const BEACON_BEAT_INTERVAL_MS = 200;

/**
 * 阶段切换的**立即**通知最小间隔（毫秒）。
 *
 * 【为什么要节流】`withStage("midi.preview.rebuild")` 在 Slip 期间是「每条片段每帧」
 * 一次，一次进出就是两次顶层切换。不节流的话 30 条片段 × 60 fps = 每秒 3600 条
 * 消息，把 Worker 唤醒 3600 次只为了说「我又进来了」。
 *
 * 【代价是什么】一次挂起最多被归因到「上一个阶段」，误差 ≤ 本值。对一次 23 秒的
 * 挂起，50 ms 的归因误差是噪声；而每秒 3600 次唤醒会真的干扰测量。
 */
export const BEACON_STAGE_NOTIFY_MIN_INTERVAL_MS = 8;

/** 嵌套栈上限：超过后不再入栈（深度被截断，但不会无限增长）。 */
const MAX_STAGE_DEPTH = 8;

/**
 * 超过这个时长的阶段会被上报。
 *
 * 【为什么是 16 ms】一帧的预算。低于它的阶段在用户眼里不存在；高于它的每一次都
 * 意味着"这一帧掉了一格"。
 */
export const SLOW_STAGE_THRESHOLD_MS = 16;

/**
 * 慢阶段的上报出口（由 `mainThreadWatchdog` 安装）。
 *
 * 【为什么是一个可注入的回调而不是直接调用日志层】信标要被 Slip、渲染模型、曲线
 * 这些热路径模块 import。让它依赖日志层（连带宿主桥接）会把一个"写三个整数"的
 * 模块变成一个有 IPC 依赖的模块，而它每帧都要跑。
 */
let slowStageReporter: ((stage: StageName, elapsedMs: number) => void) | null = null;

export function setSlowStageReporter(
    reporter: ((stage: StageName, elapsedMs: number) => void) | null,
): void {
    slowStageReporter = reporter;
}

const stack: number[] = [];
/** `markStage` 写入的「粘性」阶段：栈空时信标停在这里，而不是回到 idle。 */
let markedStageId = STAGE_ID_IDLE;
let seq = 0;
let lastStageId = STAGE_ID_IDLE;
let stageStartedAtMs = 0;
let sharedView: Int32Array | null = null;
let sharedBuffer: SharedArrayBuffer | null = null;
let beatTimer: ReturnType<typeof setInterval> | null = null;
let lastNotifiedAt = Number.NEGATIVE_INFINITY;
let lastNotifiedStageId = Number.NaN;
const listeners = new Set<(snapshot: BeaconSnapshot) => void>();

function monotonicNowMs(): number {
    if (typeof performance !== "undefined" && typeof performance.now === "function") {
        return performance.now();
    }
    return Date.now();
}

function currentStageId(): number {
    return stack.length > 0 ? stack[stack.length - 1] : markedStageId;
}

function syncStageClock(): void {
    const next = currentStageId();
    if (next === lastStageId) return;
    lastStageId = next;
    stageStartedAtMs = monotonicNowMs();
}

/** 当前信标快照（读本地副本；Worker 读共享内存副本，两者内容一致）。 */
export function beaconSnapshot(): BeaconSnapshot {
    return {
        seq,
        stageId: lastStageId,
        depth: stack.length,
        stageStartedAtMs: packMonotonicMs(stageStartedAtMs),
    };
}

function publish(): void {
    if (sharedView === null) return;
    writeSharedBeacon(sharedView, beaconSnapshot());
}

function emitToListeners(snapshot: BeaconSnapshot): void {
    for (const listener of Array.from(listeners)) {
        try {
            listener(snapshot);
        } catch {
            // 信标不得抛错：一个坏订阅者不能拖垮主线程。
        }
    }
}

/**
 * **无条件**推送当前快照（不受节流限制）。
 *
 * 【为什么必须有这一条 —— 它是一次真实的误归因】节流原本是为了压住"每帧每条片段"
 * 的进入/退出。但它也吞掉了**一次顶层任务的开始**：如果 `history.checkpoint` 之后
 * 50 ms 内又进了 `timeline.buildModel`，那次进入不会推送，Worker 记下的快照就停在
 * `history.checkpoint`。主线程随后卡死，转储于是把**上一个**阶段报成了现场 ——
 * 2026-12-05 03:48 那份记录正是这个样子。
 *
 * 顶层进入（深度 0 → 1）是"一个任务开始了"这个信号，每秒最多一次量级，不构成洪泛；
 * 被节流保护的嵌套进入仍然走 `notifyIfStageChanged`。
 *
 * 【同一条理由适用于顶层**退出**】见 `endStage` —— 那里少了同样的一次推送，
 * 于是"进入过又结束了"的阶段会留在 Worker 的最后一份快照里。
 */
function notifyNow(): void {
    if (listeners.size === 0) return;
    lastNotifiedAt = monotonicNowMs();
    lastNotifiedStageId = lastStageId;
    emitToListeners(beaconSnapshot());
}

function notifyIfStageChanged(): void {
    if (listeners.size === 0) return;
    if (lastStageId === lastNotifiedStageId) return;
    const now = monotonicNowMs();
    if (now - lastNotifiedAt < BEACON_STAGE_NOTIFY_MIN_INTERVAL_MS) return;
    lastNotifiedAt = now;
    lastNotifiedStageId = lastStageId;
    emitToListeners(beaconSnapshot());
}

/**
 * 一次心跳：`seq` +1 并**无条件**通知订阅者。
 *
 * 【为什么无条件】Worker 的判定依据是「多久没有前进」，不是「阶段有没有变」。
 * 阶段不变的 200 ms 同样必须让 Worker 看到 seq 在动，否则「闲着」会被判成「挂了」。
 */
export function beat(): void {
    seq = (seq + 1) & 0x7fff_ffff;
    publish();
    lastNotifiedAt = monotonicNowMs();
    lastNotifiedStageId = lastStageId;
    emitToListeners(beaconSnapshot());
}

/** 进入一个阶段（必须与 `endStage` 成对；优先用 `withStage`）。 */
export function beginStage(stage: StageName): void {
    const id = stageIdFor(stage);
    // 深度 0 → 1 是一次**任务开始**：它必须立刻可见，不能被节流吞掉（见 `notifyNow`）。
    const startsTask = stack.length === 0;
    if (stack.length < MAX_STAGE_DEPTH) stack.push(id);
    syncStageClock();
    publish();
    if (startsTask) notifyNow();
    else notifyIfStageChanged();
}

/**
 * 退出一个阶段。栈里找不到同名帧时退一格 —— 异常路径也不能把深度留在高处。
 *
 * 【顶层退出必须**无条件**推送 —— 这又是一次真实的误归因】节流原本对称地加在
 * 进入与退出上，于是"深度 0 → 1 推送了、1 → 0 被节流吞掉"成为常态：Worker 手里
 * 的最后一份快照说"主线程在 `midi.preview.rebuild`"，而那个阶段其实几毫秒前就
 * 结束了。主线程随后在**任何未被 `withStage` 覆盖的地方**卡住，转储都会把那次
 * 几毫秒的重建报成现场。
 *
 * 2026-12-05 07:03 那份记录正是这个样子：`stage=midi.preview.rebuild`、
 * `depth=1`、`elapsedMs=113996` —— 而该阶段实测只有几毫秒（它的预算是有限的），
 * 真正占满主线程的是同一条渲染链上**没有阶段标签**的部分。
 *
 * 顶层退出的频率与顶层进入同量级（每个任务一次），而顶层进入本来就无条件推送；
 * 因此这里只是把一条对称的规则补全，不引入新的洪泛源。
 */
export function endStage(stage: StageName): void {
    const id = stageIdFor(stage);
    let index = stack.lastIndexOf(id);
    if (index < 0) index = stack.length - 1;
    if (index >= 0) stack.splice(index, 1);
    const endsTask = stack.length === 0;
    syncStageClock();
    publish();
    if (endsTask) notifyNow();
    else notifyIfStageChanged();
}

/** 用 `try/finally` 包住的阶段：异常也会退出，慢阶段会被上报。 */
export function withStage<T>(stage: StageName, fn: () => T): T {
    // 没有订阅者时连两次读时钟都不做：这条路径每帧每条片段都会走。
    const startedAt = slowStageReporter === null ? 0 : monotonicNowMs();
    beginStage(stage);
    try {
        return fn();
    } finally {
        endStage(stage);
        if (slowStageReporter !== null) {
            const elapsedMs = monotonicNowMs() - startedAt;
            if (elapsedMs >= SLOW_STAGE_THRESHOLD_MS) {
                try {
                    slowStageReporter(stage, elapsedMs);
                } catch {
                    // 同上：上报不得抛错。
                }
            }
        }
    }
}

/**
 * 只贴标签，不入栈。
 *
 * 【什么时候用它而不是 `withStage`】热路径上「一次调用 = 一整帧的开始」的地方
 * （Slip 的指针帧）。那里没有天然的 `try/finally` 边界，而真正耗时的几何重建发生在
 * 之后的渲染里 —— 那个渲染自己会用 `withStage` 报出更精确的位置。
 */
export function markStage(stage: StageName): void {
    markedStageId = stageIdFor(stage);
    syncStageClock();
    publish();
    notifyIfStageChanged();
}

/** 订阅信标变化；立即回调一次当前快照（Worker 侧要知道「现在在哪」）。 */
export function subscribeBeacon(listener: (snapshot: BeaconSnapshot) => void): () => void {
    listeners.add(listener);
    try {
        listener(beaconSnapshot());
    } catch {
        // 同上：不得抛错。
    }
    return () => {
        listeners.delete(listener);
    };
}

/**
 * 共享内存可用吗。
 *
 * `SharedArrayBuffer` 需要跨源隔离（COOP/COEP）。Tauri 的自定义协议默认不带这两个
 * 头，因此**降级路径（postMessage 心跳）才是常态**，共享内存只是加分项。
 */
export function sharedBeaconSupported(): boolean {
    if (typeof SharedArrayBuffer !== "function") return false;
    const isolated = (globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated;
    return isolated === true;
}

/** 创建并挂上一块共享内存（仅当 `sharedBeaconSupported()` 为真时调用）。 */
export function attachSharedBeacon(): SharedArrayBuffer | null {
    if (!sharedBeaconSupported()) return null;
    if (sharedBuffer === null) {
        sharedBuffer = new SharedArrayBuffer(BEACON_SLOT_COUNT * 4);
        sharedView = new Int32Array(sharedBuffer);
    }
    publish();
    return sharedBuffer;
}

/** 读当前共享内存里的快照（仅测试 / 诊断用；主线程侧读本地副本即可）。 */
export function readBeaconFromShared(): BeaconSnapshot | null {
    return sharedView === null ? null : readSharedBeacon(sharedView);
}

/** 开始心跳定时器；返回停止函数。重复调用会替换上一个定时器。 */
export function startMainThreadBeating(intervalMs?: number): () => void {
    stopMainThreadBeating();
    const period = Math.max(16, Number(intervalMs) || BEACON_BEAT_INTERVAL_MS);
    beatTimer = setInterval(() => beat(), period);
    beat();
    return stopMainThreadBeating;
}

function stopMainThreadBeating(): void {
    if (beatTimer === null) return;
    clearInterval(beatTimer);
    beatTimer = null;
}

/** 仅测试用：把信标恢复到「未安装、idle」的初始态。 */
export function resetMainThreadBeaconForTests(): void {
    stopMainThreadBeating();
    stack.length = 0;
    markedStageId = STAGE_ID_IDLE;
    seq = 0;
    lastStageId = STAGE_ID_IDLE;
    stageStartedAtMs = 0;
    sharedView = null;
    sharedBuffer = null;
    lastNotifiedAt = Number.NEGATIVE_INFINITY;
    lastNotifiedStageId = Number.NaN;
    slowStageReporter = null;
    listeners.clear();
}
