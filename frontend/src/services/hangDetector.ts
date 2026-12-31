/**
 * hangDetector — 「主线程多久没有前进」的纯判定器。
 *
 * # 为什么判定逻辑必须与线程无关
 *
 * 它跑在 Worker 里，但**不能**依赖 Worker 的任何东西（`self`、定时器、IndexedDB）：
 * 一旦依赖，单测就只能测「接没接线」，测不到「连续 3 次没前进时会不会误报」这类
 * 真正会出错的判定。时间由调用方注入，于是可以在单测里逐毫秒驱动。
 *
 * # 判定依据为什么是 seq 而不是时间戳
 *
 * 主线程每 200 ms 心跳一次，每次都让 `seq` +1。Worker 每 250 ms 看一次：
 * - `seq` 变了 ⇒ 主线程还活着；
 * - `seq` 连续 `missLimit` 次没变 ⇒ 至少 `tickMs × missLimit` 毫秒没有任何心跳。
 *
 * 用「连续错过次数」而不是「now − lastSeen > 阈值」，是因为后者对时钟跳变
 * （系统休眠唤醒、NTP 校正）敏感，而前者只依赖「看见了几次」。
 *
 * # 为什么阈值是 1 秒而不是 5 秒
 *
 * Windows 判定「停止与 Windows 交互」大约在 5 秒；用户感知「卡住了」大约在 0.3 秒。
 * 1 秒已经远超任何合法的单次同步任务（本仓的纪律是单片 ≤ 8 ms），落在这个区间里
 * 的记录一定是真事件，不是噪声。
 */
import { stageNameFor, type BeaconSnapshot } from "./beaconWire";
import type { HangRecord } from "./hangReport";

/** Worker 的观察周期（毫秒）。 */
export const HANG_DETECT_TICK_MS = 250;
/** 连续错过多少次心跳判定为挂起（4 × 250 ms ≈ 1 s）。 */
export const HANG_DETECT_MISS_LIMIT = 4;
/** 仍然挂起时刷新记录里的时长（毫秒）：进程被杀之前留下「挂了多久」。 */
export const HANG_DETECT_REFRESH_MS = 5_000;

export type HangDetectorEvent =
    /** 首次判定挂起。 */
    | { readonly kind: "hang"; readonly record: HangRecord }
    /** 仍然挂起（刷新时长）。 */
    | { readonly kind: "hang-tick"; readonly record: HangRecord }
    /** 主线程恢复。 */
    | { readonly kind: "recovered"; readonly elapsedMs: number };

export interface HangDetector {
    /** 观察一次信标。返回 null = 无事发生。 */
    observe(snapshot: BeaconSnapshot, now: number): HangDetectorEvent | null;
    /** 当前是否判定为挂起。 */
    readonly hung: boolean;
}

export interface HangDetectorOptions {
    readonly tickMs?: number;
    readonly missLimit?: number;
    readonly refreshMs?: number;
    /** 判定挂起时用来打时间戳的墙钟（测试可注入）。 */
    readonly wallClock?: () => number;
}

export function createHangDetector(options?: HangDetectorOptions): HangDetector {
    const tickMs = Math.max(16, Number(options?.tickMs) || HANG_DETECT_TICK_MS);
    const missLimit = Math.max(1, Math.floor(Number(options?.missLimit) || HANG_DETECT_MISS_LIMIT));
    const refreshMs = Math.max(tickMs, Number(options?.refreshMs) || HANG_DETECT_REFRESH_MS);
    const wallClock = options?.wallClock ?? (() => Date.now());

    let lastSeq = Number.NaN;
    let lastAdvanceAt = Number.NaN;
    let misses = 0;
    let hung = false;
    let hungSince = 0;
    let lastRefreshAt = 0;
    let detectedAt = 0;
    let elapsedMs = 0;
    let stageId = 0;
    let depth = 0;

    const record = (recovered: boolean): HangRecord => ({
        stage: stageNameFor(stageId) ?? "unknown",
        stageId,
        depth,
        detectedAt,
        elapsedMs: Math.max(0, Math.round(elapsedMs)),
        recovered,
    });

    return {
        get hung() {
            return hung;
        },
        observe(snapshot: BeaconSnapshot, now: number) {
            if (!Number.isFinite(now)) return null;
            // 阶段信息**每 tick 都刷新**：挂起时看到的是最后一次读到的阶段，
            // 而那正是主线程卡住的地方。
            stageId = snapshot.stageId;
            depth = snapshot.depth;

            if (snapshot.seq !== lastSeq) {
                lastSeq = snapshot.seq;
                lastAdvanceAt = now;
                misses = 0;
                if (!hung) return null;
                /*
                 * 恢复时刻的时长才是**总时长**：判定时的 elapsedMs 只是「发现它的
                 * 那一刻挂了多久」，而主线程可能又过了几秒才活过来。
                 */
                elapsedMs = Math.max(0, now - hungSince);
                hung = false;
                return { kind: "recovered", elapsedMs: Math.max(0, Math.round(elapsedMs)) };
            }
            if (!Number.isFinite(lastAdvanceAt)) {
                // 第一次观察就拿到 NaN 基准：以「现在」为基准，不误报。
                lastAdvanceAt = now;
                return null;
            }
            misses += 1;
            if (!hung) {
                if (misses < missLimit) return null;
                hung = true;
                hungSince = lastAdvanceAt;
                detectedAt = wallClock();
                elapsedMs = Math.max(0, now - hungSince);
                lastRefreshAt = now;
                return { kind: "hang", record: record(false) };
            }
            elapsedMs = Math.max(0, now - hungSince);
            if (now - lastRefreshAt < refreshMs) return null;
            lastRefreshAt = now;
            return { kind: "hang-tick", record: record(false) };
        },
    };
}
