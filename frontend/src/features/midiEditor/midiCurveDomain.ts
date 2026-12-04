/**
 * 逐帧音高曲线的**投影层**：音符区间 → 每帧音高。
 *
 * # 它解决什么
 *
 * 旧实现把「内容 → 逐帧值」写成一个双层循环：外层走音符，内层把该音符覆盖的
 * **每一帧**写一遍。于是代价是 `Σ 音符长度（帧）`，而且 Loop 源还要乘上回绕轮数。
 * 一条 115 s 的片段配 1 万音符 = 每次重建几十万到上千万次写入，而它在 Slip 期间
 * **每一帧**都要重跑一次。
 *
 * 这里把同一件事拆成两步：
 *
 * 1. **区间**：每枚音符只产出一个（Loop 下最多两个）`[startFrame, endFrame)` + 音高。
 *    这一步是 O(音符数)，与音符多长无关。
 * 2. **填充**：逐帧扫描，维护一个「当前覆盖该帧的音符音高最大值」的堆。
 *    代价 O(音符数 log 音符数 + 帧数) —— **与音符长度彻底无关**。
 *
 * # 为什么这是等价重写而不是「另一种近似」
 *
 * 旧实现的写入语义是 `curve[f] = max(curve[f], noteValue)`（遇到 NaN 直接写）。
 * 逐帧取覆盖它的全部音符的最大音高，与「逐音符把区间刷一遍取最大」是同一件事
 * —— 只是遍历顺序不同。因此两边的结果**逐帧相同**，包括 NaN 的位置。
 * `pitchCurve.loopTiling.test.ts` 用旧实现当参照逐帧对拍，就是钉这一条。
 *
 * # 与其他模块的关系
 *
 * 上游：`pitchCurve.generateMidiCurveFromNotes`（唯一生产消费者）。
 * 下游：无（纯函数）。
 */
import { modEuclid } from "../../utils/loopRender";
// 只取类型：`pitchCurve` 反过来要 import 本模块的函数，运行期不能再依赖它的常量。
import type { LoopCycleDescriptor } from "./pitchCurve";

/**
 * 默认帧周期（毫秒）。
 *
 * 【为什么这里另写一份常量】本模块与 `pitchCurve` 互相引用（那边要调本模块的
 * 投影，本模块要用那边的类型），运行期再读它的常量会踩到模块初始化的时序。
 * 因此这里保留同值常量，并由对拍门禁断言两者相等 —— 复制常量本身不可怕，
 * **没有测试**才是。
 */
export const CURVE_BASE_FRAME_PERIOD_MS = 5;

/** 一段「这一帧区间内取这个音高」的区间（左闭右开，帧单位）。 */
export interface CurveInterval {
    readonly startFrame: number;
    readonly endFrame: number;
    readonly value: number;
}

/** 音符的最小形状（与 `generateMidiCurveFromNotes` 的入参一致）。 */
export interface CurveNote {
    readonly startSec: number;
    readonly endSec: number;
    readonly note: number;
}

export interface CurveProjectionArgs {
    readonly notes: readonly CurveNote[];
    readonly clipLengthSec: number;
    readonly sourceStartSec: number;
    readonly sourceEndSec: number;
    readonly playbackRate: number;
    readonly reversed: boolean;
    readonly fillGaps: boolean;
    readonly loopCycle: LoopCycleDescriptor | null;
    /** 帧周期预算（毫秒）；缺省 `CURVE_BASE_FRAME_PERIOD_MS`。 */
    readonly framePeriodMs?: number;
    /**
     * 可选的代价计数（测试注入）。
     *
     * 【为什么要显式计数】「代价与音符长度无关」这条不变量没法靠墙钟时间钉住
     * （CI 机器快慢差十倍）。区间数与帧数是**结构**，两者都由输入规模决定，
     * 与音符多长无关 —— 用它们做门禁才是可复现的。
     */
    readonly stats?: CurveProjectionStats;
}

/** 投影过程的代价计数（只增不减，由调用方持有）。 */
export interface CurveProjectionStats {
    intervals: number;
    frames: number;
}

/**
 * 用区间并集填一条逐帧曲线：每帧取覆盖它的区间里**最大**的音高。
 *
 * 实现要点：
 * - 按 `startFrame` 计数排序（帧号是 `[0, frameCount)` 的整数，无需比较排序）；
 * - 扫描帧号，进入新帧时把在该帧开始的区间压进**大顶堆**；
 * - 堆顶的区间已经结束就弹出（惰性删除：其它过期条目留在堆里不影响结果，
 *   等它们浮到堆顶时再弹）。
 *
 * @param frameCount 输出帧数。
 * @param intervals 区间（可重叠、可乱序、可越界 —— 会被夹到 `[0, frameCount)`）。
 * @returns 逐帧音高数组；`NaN` = 该帧没有音高。
 */
export function fillCurveFromIntervals(
    frameCount: number,
    intervals: readonly CurveInterval[],
    stats?: CurveProjectionStats,
): number[] {
    const frames = Math.max(1, Math.floor(frameCount) || 1);
    if (stats) {
        stats.intervals += intervals.length;
        stats.frames += frames;
    }
    const out = new Array<number>(frames).fill(Number.NaN);
    if (intervals.length === 0) return out;

    const head = new Int32Array(frames + 1).fill(-1);
    const next = new Int32Array(intervals.length).fill(-1);
    const startOf = new Int32Array(intervals.length);
    const endOf = new Int32Array(intervals.length);
    const valueOf = new Float64Array(intervals.length);
    let kept = 0;
    for (const interval of intervals) {
        const start = Math.max(0, Math.trunc(interval.startFrame));
        const end = Math.min(frames, Math.trunc(interval.endFrame));
        if (!Number.isFinite(interval.value) || end <= start) continue;
        startOf[kept] = start;
        endOf[kept] = end;
        valueOf[kept] = interval.value;
        next[kept] = head[start]!;
        head[start] = kept;
        kept += 1;
    }
    if (kept === 0) return out;

    // 大顶堆（按音高），只存「堆内位置 → 区间下标」。
    const heap = new Int32Array(kept);
    let size = 0;
    const higher = (a: number, b: number): boolean => valueOf[a]! > valueOf[b]!;
    const push = (index: number): void => {
        let position = size;
        heap[position] = index;
        size += 1;
        while (position > 0) {
            const parent = (position - 1) >> 1;
            if (!higher(heap[position]!, heap[parent]!)) break;
            const swap = heap[parent]!;
            heap[parent] = heap[position]!;
            heap[position] = swap;
            position = parent;
        }
    };
    const pop = (): void => {
        size -= 1;
        if (size <= 0) {
            size = 0;
            return;
        }
        heap[0] = heap[size]!;
        let position = 0;
        for (;;) {
            const left = position * 2 + 1;
            if (left >= size) break;
            const right = left + 1;
            const child = right < size && higher(heap[right]!, heap[left]!) ? right : left;
            if (!higher(heap[child]!, heap[position]!)) break;
            const swap = heap[position]!;
            heap[position] = heap[child]!;
            heap[child] = swap;
            position = child;
        }
    };

    for (let frame = 0; frame < frames; frame += 1) {
        for (let index = head[frame]!; index >= 0; index = next[index]!) push(index);
        while (size > 0 && endOf[heap[0]!]! <= frame) pop();
        if (size > 0) out[frame] = valueOf[heap[0]!]!;
    }
    return out;
}

function positiveRate(value: number): number {
    return Number.isFinite(value) && value > 0 ? value : 1;
}

/**
 * 把源域音符投影成 clip 的逐帧音高。
 *
 * 语义与旧实现逐条一致（见 `pitchCurve.generateMidiCurveFromNotes` 的文档）：
 * 帧索引一律 `round(sec / rate × 1000 / fp)`；Loop 按锚点回绕；倒放在窗口内镜像；
 * `fillGaps` 用前一个有效音高填满首尾之间的空隙。
 *
 * 【Loop 为什么要「两个周期 + 平铺」】旧实现的写入是线性的：跨周期边界的音符
 * 会写到下一周期的开头。于是第 0 个周期没有「上一周期溢回」的那一段，而第 1 个
 * 周期及之后都有 —— 两个周期之后就完全周期化了。
 */
export function projectCurveToClip(args: CurveProjectionArgs): number[] {
    const budgetPeriod = Number(args.framePeriodMs);
    const fp = Math.max(
        CURVE_BASE_FRAME_PERIOD_MS,
        Number.isFinite(budgetPeriod) && budgetPeriod > 0 ? budgetPeriod : 0.1,
    );
    const targetFrames = Math.max(1, Math.round((args.clipLengthSec * 1000) / fp));
    const pr = positiveRate(args.playbackRate);
    const srcTotalLen = args.sourceEndSec - args.sourceStartSec;

    const curve = args.loopCycle
        ? projectLoop(args, fp, pr, targetFrames)
        : projectLinear(args, fp, pr, srcTotalLen, targetFrames);

    if (args.fillGaps && curve.length > 0) {
        let first = -1;
        for (let index = 0; index < curve.length; index += 1) {
            if (Number.isFinite(curve[index])) {
                first = index;
                break;
            }
        }
        let last = -1;
        for (let index = curve.length - 1; index >= 0; index -= 1) {
            if (Number.isFinite(curve[index])) {
                last = index;
                break;
            }
        }
        if (first >= 0 && last > first) {
            let lastPitch = Number.NaN;
            for (let index = first; index <= last; index += 1) {
                if (Number.isFinite(curve[index])) lastPitch = curve[index]!;
                else if (Number.isFinite(lastPitch)) curve[index] = lastPitch;
            }
        }
    }
    return curve;
}

/** 非 Loop：按消费窗口裁剪 + 倒放镜像，一枚音符一个区间。 */
function projectLinear(
    args: CurveProjectionArgs,
    fp: number,
    pr: number,
    srcTotalLen: number,
    targetFrames: number,
): number[] {
    const intervals: CurveInterval[] = [];
    for (const note of args.notes) {
        if (note.endSec <= args.sourceStartSec || note.startSec >= args.sourceEndSec) continue;
        const relStart = Math.max(0, note.startSec - args.sourceStartSec);
        const relEnd = Math.min(srcTotalLen, note.endSec - args.sourceStartSec);
        if (relEnd <= relStart) continue;
        const [effStart, effEnd] = args.reversed
            ? [Math.max(0, srcTotalLen - relEnd), Math.min(srcTotalLen, srcTotalLen - relStart)]
            : [relStart, relEnd];
        if (effEnd <= effStart) continue;
        const startFrame = Math.round(((effStart / pr) * 1000) / fp);
        const endFrame = Math.round(((effEnd / pr) * 1000) / fp);
        if (endFrame <= startFrame) continue;
        intervals.push({
            startFrame,
            endFrame: Math.min(endFrame, targetFrames),
            value: note.note,
        });
    }
    return fillCurveFromIntervals(targetFrames, intervals, args.stats);
}

/** Loop：一个周期内写完（含跨边界溢出），第 0 周期单独一份，然后平铺。 */
function projectLoop(
    args: CurveProjectionArgs,
    fp: number,
    pr: number,
    targetFrames: number,
): number[] {
    const loopCycle = args.loopCycle!;
    const { cycleSec, fwdAnchorSec, revAnchorEndSec } = loopCycle;
    const period = Math.max(1, Math.round(((cycleSec / pr) * 1000) / fp));
    const head: CurveInterval[] = [];
    const pattern: CurveInterval[] = [];
    for (const note of args.notes) {
        if (!(note.endSec - note.startSec > 1e-9)) continue;
        const u0 = args.reversed
            ? modEuclid(revAnchorEndSec - note.endSec, cycleSec)
            : modEuclid(note.startSec - fwdAnchorSec, cycleSec);
        const firstStartFrame = Math.round(((u0 / pr) * 1000) / fp);
        if (firstStartFrame >= targetFrames) continue;
        const lenFrames = Math.max(
            1,
            Math.round((((note.endSec - note.startSec) / pr) * 1000) / fp),
        );
        const offset = ((firstStartFrame % period) + period) % period;
        pushWrapped(pattern, offset, lenFrames, period, note.note);
        if (firstStartFrame < period) {
            patternPushLinear(head, offset, lenFrames, period, note.note);
        }
    }
    const headCurve = fillCurveFromIntervals(period, head, args.stats);
    const patternCurve = fillCurveFromIntervals(period, pattern, args.stats);
    const curve = new Array<number>(targetFrames).fill(Number.NaN);
    for (let offset = 0; offset < targetFrames; offset += period) {
        const source = offset === 0 ? headCurve : patternCurve;
        const count = Math.min(period, targetFrames - offset);
        for (let index = 0; index < count; index += 1) curve[offset + index] = source[index]!;
    }
    return curve;
}

/** 把一段长度写到环上（可能折成两段）。 */
function pushWrapped(
    out: CurveInterval[],
    offset: number,
    length: number,
    period: number,
    value: number,
): void {
    if (length >= period) {
        out.push({ startFrame: 0, endFrame: period, value });
        return;
    }
    const end = offset + length;
    if (end <= period) {
        out.push({ startFrame: offset, endFrame: end, value });
        return;
    }
    out.push({ startFrame: offset, endFrame: period, value });
    out.push({ startFrame: 0, endFrame: end - period, value });
}

/** 把一段长度线性写进 `[0, period)`（不环绕；用于第 0 个周期）。 */
function patternPushLinear(
    out: CurveInterval[],
    offset: number,
    length: number,
    period: number,
    value: number,
): void {
    const end = Math.min(period, offset + length);
    if (end <= offset) return;
    out.push({ startFrame: offset, endFrame: end, value });
}
