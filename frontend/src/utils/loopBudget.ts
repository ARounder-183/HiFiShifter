/**
 * loopBudget — 主线程上「放大到够大」这类循环的**上限与证人**。
 *
 * # 它解决什么
 *
 * 2026-12-05 03:48 的现场：JS 主线程连续 **42 秒**没有发出一次心跳，最后停在被标记为
 * `history.checkpoint` 的位置（`depth=0`，也就是不在任何 `withStage` 作用域里）。
 * 那一次之后进程再没恢复。
 *
 * 「主线程被一次同步计算按住」在 JS 里**无法被打断**：没有抢占、没有超时、没有取消。
 * 因此能做的只有两件事，本模块负责第二件：
 *
 * 1. 让每一次长任务**有名字**（`withStage`，见 `services/mainThreadBeacon`）；
 * 2. 让每一处「一直放大到满足条件」的循环**必然终止**，并在被上限截断时留下读数。
 *
 * # 为什么这一族循环特别危险
 *
 * 它们的写法都是 `while (step * unit < target) step *= 2`。看起来有界，因为
 * `step` 在指数增长 —— 但只要 `unit <= 0` 或 `unit` 是 `NaN`，乘积**永远不会**
 * 达到 `target`：
 *
 * - `unit === 0` ⇒ 乘积恒为 0（`step` 涨到 `Infinity` 后 `Infinity * 0` 才是
 *   `NaN`，才恰好退出 —— 靠巧合终止）；
 * - `unit < 0` ⇒ 乘积恒为 `-Infinity` ⇒ **真正的死循环**；
 * - `unit === NaN` ⇒ 条件恒假，一次都不进（看起来"没事"，其实缩放已经坏了）。
 *
 * 而 `unit` 的来路里就有缩放系数与视口宽度。把"必然终止"从**巧合**变成**性质**，
 * 就是本模块存在的全部理由。
 */
import { frontendLog } from "../services/frontendLog";

/**
 * 放大次数的上限。
 *
 * 【为什么是 64】合法场景里最多需要 ~40 次（8 px 间距 / 1e-9 的每拍像素 ⇒ 需要
 * `step ≈ 8e9`，从 1e-9 起翻倍是 2^43）。64 给出两个数量级的余量，同时保证
 * 任何一次被截断都意味着入参已经退化 —— 那时"再翻一倍"不会有任何帮助。
 */
export const MAX_DOUBLINGS = 64;

/** 同一处循环的截断读数最短重复间隔（毫秒）。 */
const REPORT_INTERVAL_MS = 5_000;

const reportedAt = new Map<string, number>();

/**
 * 记一次「循环被上限截断」。
 *
 * 【为什么要留读数而不是静默返回】被截断说明**入参已经退化**（缩放为 0 / 负 / NaN）。
 * 静默返回会让界面停在一个看起来正常、实际错误的密度上；留一条 `ui.loop.guard`
 * 才能把"画得怪"与"算错了"连起来。按处去重，避免每帧一条。
 */
export function reportLoopGuard(label: string, detail: Record<string, unknown>): void {
    const now = Date.now();
    const last = reportedAt.get(label);
    if (last !== undefined && now - last < REPORT_INTERVAL_MS) return;
    reportedAt.set(label, now);
    frontendLog("warn", "ui.loop.guard", { label, ...detail });
}

/** 只给单测用：清掉去重表，让同一处可以再次上报。 */
export function resetLoopGuardReportsForTests(): void {
    reportedAt.clear();
}

/**
 * 把 `step` 按 2 的幂放大，直到 `step * unit >= target`；**永远有界**。
 *
 * 与 `while (step * unit < target) step *= 2` 逐字等价，区别只有两个：退化入参
 * 直接返回并留读数，放大次数有硬上限。
 */
export function growStepUntilSpacing(args: {
    step: number;
    /** 每单位 `step` 对应的像素数（或任何线性系数）。 */
    unit: number;
    /** 目标间距。 */
    target: number;
    /** 读数里的位置标签（`文件.函数`）。 */
    label: string;
}): number {
    const { unit, target, label } = args;
    let step = Number.isFinite(args.step) && args.step > 0 ? args.step : 1e-9;

    // 【先挡退化入参】见模块文档：`unit <= 0` 时这个循环在数学上不可能终止。
    if (!Number.isFinite(unit) || unit <= 0) {
        reportLoopGuard(label, { reason: "unit-not-positive", unit, target });
        return step;
    }
    if (!Number.isFinite(target)) {
        reportLoopGuard(label, { reason: "target-not-finite", unit, target });
        return step;
    }

    for (let guard = 0; guard < MAX_DOUBLINGS; guard += 1) {
        if (step * unit >= target) return step;
        step *= 2;
    }
    reportLoopGuard(label, { reason: "doubling-cap", unit, target, step });
    return step;
}
