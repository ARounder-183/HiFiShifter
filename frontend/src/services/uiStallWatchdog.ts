/**
 * 主线程卡顿探针：把「程序死了」变成一行可归因的日志。
 *
 * # 它解决什么
 *
 * Alt+Slip 一条长 MIDI Take 会让整个窗口卡死，Windows 判定「停止与 Windows 交互」
 * 之后直接关闭进程。而**应用日志里连一行都没有**：后端正常收尾（`reason=shutdown`），
 * 前端没有任何异常。于是「用户说拖一下就没了」与「日志说什么都没发生」之间没有
 * 任何可以对齐的证据，定位只能靠猜 —— 这正是本次调查最花时间的地方。
 *
 * 现成的 `useGestureSessionWatchdog` 管不了这一类：它检测的是 `_gestureDepth`
 * 卡住（逻辑死锁），对「一次任务跑了 8 秒」完全无感。
 *
 * # 原理
 *
 * 心跳定时器每 `intervalMs` 触发一次。主线程被占住时定时器**不会**被抢占，
 * 它只会晚到 —— 晚到多少就是主线程被占住了多久。把「实际间隔 − 期望间隔」记成
 * `driftMs`，超过阈值就上报一次，并带上最后一次 `markUiAction` 的动作名。
 *
 * # 为什么不只在 dev 启用
 *
 * 这类故障只在真实工程、真实素材、真实指针设备上出现。dev 档里「没复现」等于
 * 「没有信息」。release 档保留上报、不打印控制台 —— 与其它诊断读数同一口径。
 */
import { frontendLog } from "./frontendLog";
import { reportUiBlock } from "./uiHealth";

export interface UiStallReport {
    /** 实际间隔 − 期望间隔（毫秒）。 */
    readonly driftMs: number;
    /** 由 `markUiAction` 写入的「主线程当时在干什么」。 */
    readonly lastAction: string;
    /**
     * 这个动作名**有多旧**（毫秒）。
     *
     * 【为什么必须报它】`lastAction` 是一个**粘性**标签：只在埋点处被改写，做完
     * 之后没有任何人清它。于是一次与埋点毫无关系的卡顿也会被归到那个名字上 ——
     * 现场就出现过 `lastAction=pianoroll.fetch` 而那次取数已经是**二十八分钟前**
     * 的事。有了这个数，读者一眼就能判断这条归因还算不算数（几毫秒 = 就是它；
     * 几十秒以上 = 标签过期，别顺着它查）。
     */
    readonly lastActionAgeMs: number;
    /** 心跳的期望间隔（毫秒）：`driftMs` 只有相对它才有意义。 */
    readonly intervalMs: number;
    /** 上报时刻（`Date.now()`，便于与后端日志对齐）。 */
    readonly at: number;
}

export interface UiStallMonitor {
    /** 记录「当前正在做什么」，供卡顿报告归因。 */
    markAction(action: string): void;
    /** 心跳：安装器每 `intervalMs` 调一次（`now` 用单调时钟）。 */
    tick(now: number): void;
    /** 重新对齐基准（页面从后台回来 / 定时器被节流之后调用，避免误报）。 */
    reset(now: number): void;
    /** 最近一次动作名（诊断用）。 */
    readonly lastAction: string;
}

export const UI_STALL_DEFAULT_INTERVAL_MS = 250;
export const UI_STALL_DEFAULT_THRESHOLD_MS = 1500;
/** 同一动作的重复上报间隔：一次卡顿会连续错过好几个心跳，不能每条都报。 */
export const UI_STALL_REPEAT_MS = 10_000;

/**
 * 纯逻辑版本（时间由调用方注入），因此可以在单测里逐毫秒驱动。
 *
 * @param args.report 上报回调；由安装器接到 `frontendLog` 上。
 */
export function createUiStallMonitor(args: {
    readonly intervalMs?: number;
    readonly thresholdMs?: number;
    readonly repeatMs?: number;
    readonly report: (report: UiStallReport) => void;
    /** 上报时刻的来源（测试可注入固定时钟）。 */
    readonly wallClock?: () => number;
}): UiStallMonitor {
    const intervalMs = Math.max(16, Number(args.intervalMs) || UI_STALL_DEFAULT_INTERVAL_MS);
    const thresholdMs = Math.max(
        intervalMs,
        Number(args.thresholdMs) || UI_STALL_DEFAULT_THRESHOLD_MS,
    );
    const repeatMs = Math.max(0, Number(args.repeatMs) || UI_STALL_REPEAT_MS);
    const wallClock = args.wallClock ?? (() => Date.now());
    let lastAction = "idle";
    /** `lastAction` 被写入的墙钟时刻（见 `UiStallReport.lastActionAgeMs`）。 */
    let lastActionAt = Number.NEGATIVE_INFINITY;
    let lastTick = Number.NaN;
    let lastReportAt = Number.NEGATIVE_INFINITY;
    let lastReportedAction = "";

    return {
        get lastAction() {
            return lastAction;
        },
        markAction(action: string) {
            lastAction = action;
            lastActionAt = wallClock();
        },
        reset(now: number) {
            lastTick = now;
        },
        tick(now: number) {
            if (!Number.isFinite(now)) return;
            if (!Number.isFinite(lastTick)) {
                lastTick = now;
                return;
            }
            const driftMs = now - lastTick - intervalMs;
            lastTick = now;
            if (driftMs < thresholdMs) return;
            /*
             * 【为什么按动作去重】一次 8 秒的卡顿会让接下来的心跳连续晚到；不去重
             * 就会刷出十几条同样的报告，把真正有用的那一条挤掉。
             */
            const at = wallClock();
            if (lastAction === lastReportedAction && at - lastReportAt < repeatMs) return;
            lastReportedAction = lastAction;
            lastReportAt = at;
            // 【标签的年龄与心跳的间隔都要报】见 `UiStallReport.lastActionAgeMs`：
            // 没有年龄，一个二十八分钟前的标签会被当成这一次卡顿的现场。
            const lastActionAgeMs = Number.isFinite(lastActionAt) ? at - lastActionAt : -1;
            args.report({ driftMs, lastAction, lastActionAgeMs, intervalMs, at });
        },
    };
}

/** 当前安装的监视器（未安装时 `markUiAction` 是空操作）。 */
let activeMonitor: UiStallMonitor | null = null;

/**
 * 记录「主线程现在在做什么」。
 *
 * 【为什么是全局函数而不是 hook】埋点位置在纯函数与事件回调里（`applyTimelineState`、
 * Slip 的每帧预览、预览几何重建），它们拿不到 React 上下文。一次赋值的代价可以
 * 忽略，因此可以直接放在热路径上。
 */
export function markUiAction(action: string): void {
    activeMonitor?.markAction(action);
}

/**
 * 安装心跳。返回停止函数（组件卸载 / 测试清理时调用）。
 *
 * 默认上报：`frontendLog("warn", "ui.stall", …)` —— 与其它诊断读数同一出口，
 * 因此它会进现场日志、诊断包与日志级别策略。
 */
export function installUiStallWatchdog(args?: {
    readonly intervalMs?: number;
    readonly thresholdMs?: number;
    readonly repeatMs?: number;
    readonly report?: (report: UiStallReport) => void;
    readonly now?: () => number;
}): () => void {
    const now = args?.now ?? (() => performance.now());
    const report =
        args?.report ??
        ((entry: UiStallReport) => {
            frontendLog("warn", "ui.stall", {
                driftMs: Math.round(entry.driftMs),
                intervalMs: entry.intervalMs,
                lastAction: entry.lastAction,
                lastActionAgeMs: Math.round(entry.lastActionAgeMs),
                at: entry.at,
            });
            // 【这条读数必须同时进界面】只写日志的话，用户看到的仍然是"窗口卡住、
            // 什么都没有"—— 而那正是这条探针要消灭的体验。
            reportUiBlock({
                kind: "stall",
                stage: entry.lastAction,
                elapsedMs: entry.driftMs,
                at: entry.at,
            });
        });
    const monitor = createUiStallMonitor({
        intervalMs: args?.intervalMs,
        thresholdMs: args?.thresholdMs,
        repeatMs: args?.repeatMs,
        report,
    });
    monitor.reset(now());
    activeMonitor = monitor;

    const timer = setInterval(() => monitor.tick(now()), monitorIntervalMs(args?.intervalMs));

    /*
     * 页面从后台回来时重新对齐基准：后台标签页的定时器会被节流到秒级甚至分钟级，
     * 不重置的话「切回来」会被误报成一次卡顿 —— 那会把这条探针变成噪音源。
     */
    const onVisibility = () => {
        if (typeof document === "undefined" || document.visibilityState !== "visible") return;
        monitor.reset(now());
    };
    if (typeof document !== "undefined") {
        document.addEventListener("visibilitychange", onVisibility);
    }

    return () => {
        clearInterval(timer);
        if (typeof document !== "undefined") {
            document.removeEventListener("visibilitychange", onVisibility);
        }
        if (activeMonitor === monitor) activeMonitor = null;
    };
}

function monitorIntervalMs(intervalMs: number | undefined): number {
    return Math.max(16, Number(intervalMs) || UI_STALL_DEFAULT_INTERVAL_MS);
}

/** 仅测试用：清掉全局监视器（避免用例之间互相影响）。 */
export function resetUiStallWatchdogForTests(): void {
    activeMonitor = null;
}
