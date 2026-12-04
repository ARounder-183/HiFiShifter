/**
 * MIDI 音符 -> Clip 局部时间块的唯一几何实现。
 *
 * 时间轴绘制、命中密度与后续 piano-roll 预览都必须走这里，否则
 * “Loop 重复 / 倒放镜像 / 速率缩放 / 裁剪窗口”会在几个组件里各算一份。
 */
import { modEuclid, resolvePlaybackWindowSec } from "../../../../utils/loopRender";

export interface MidiNoteLike {
    startSec: number;
    endSec: number;
    note: number;
    velocity?: number;
    channel?: number;
    muted?: boolean;
}

export interface MidiNoteOccurrence {
    startSec: number;
    endSec: number;
    note: number;
    velocity: number;
    channel: number;
    muted: boolean;
}

export interface MidiNoteLoopCycle {
    cycleSec: number;
    fwdAnchorSec: number;
    revAnchorEndSec: number;
}

/**
 * 把源域音符铺到 Clip 局部时间。
 *
 * - 非 Loop：按真实消费窗口投影，倒放从窗口末端反向镜像；
 * - Loop：每个音符按回绕锚点求首个出现位置，再以 cycle/rate 重复；
 *   横跨回绕边界的音符保持为一段连续块（听到的也是连续尾音）。
 */
export function buildMidiNoteOccurrences(args: {
    notes: ReadonlyArray<MidiNoteLike>;
    clipLengthSec: number;
    playbackRate: number;
    reversed: boolean;
    loopEnabled: boolean;
    sourceStartSec: number;
    sourceEndSec: number;
    loopCycle?: MidiNoteLoopCycle | null;
    maxOccurrences?: number;
    /**
     * **迭代**上限（含 Loop 重复）：超预算时按均匀步长抽稀重复轮次。
     *
     * 【为什么它与 `maxOccurrences` 是两件事】后者约束**输出**条数，前者约束
     * **循环次数**。旧实现只有前者，而后者才是会挂死的那一项：一个 0.1 s 的
     * Loop 源配 115 s 的片段，每枚音符要转 1151 轮 —— 降采样发生在转完之后。
     * 缺省 `Infinity`（保持既有行为），生产路径由 `midiPreviewBudget` 给值。
     */
    maxIterations?: number;
    /** 可见通道掩码（bit i = 通道 i）；缺省 = 全部通道。 */
    visibleChannels?: number;
}): MidiNoteOccurrence[] {
    const clipLength = Math.max(0, Number(args.clipLengthSec) || 0);
    if (clipLength <= 1e-9 || args.notes.length === 0) return [];
    const rateRaw = Math.abs(Number(args.playbackRate) || 1);
    const rate = rateRaw > 1e-6 ? rateRaw : 1;
    const loopCycle = args.loopEnabled ? args.loopCycle : null;
    const cycle = loopCycle && loopCycle.cycleSec > 1e-9 ? loopCycle.cycleSec : null;
    const period = cycle != null ? cycle / rate : 0;
    const window = resolvePlaybackWindowSec({
        loopEnabled: Boolean(args.loopEnabled),
        reversed: args.reversed,
        sourceStartSec: Number(args.sourceStartSec) || 0,
        sourceEndSec: Number(args.sourceEndSec) || 0,
        playbackRate: rate,
        lengthSec: clipLength,
    });
    const maxOccurrences = Math.max(1, Math.floor(args.maxOccurrences ?? 50_000));
    /*
     * 通道过滤在**最前面**做：被隐藏的通道既不进密度统计也不进几何。
     * 放在渲染期过滤会让「密度」与「可见内容」用两套口径 —— 缩小后明明
     * 只看得见一个通道，LOD 却仍按全部通道的密度降级。
     */
    const visibleMask =
        args.visibleChannels == null
            ? 0xffff
            : Math.max(0, Math.min(0xffff, Math.round(args.visibleChannels)));
    const sourceNotes =
        visibleMask === 0xffff
            ? args.notes
            : args.notes.filter((note) => {
                  const channel = Math.max(
                      0,
                      Math.min(15, Math.round(Number(note.channel ?? 0) || 0)),
                  );
                  return (visibleMask & (1 << channel)) !== 0;
              });

    interface Repetition {
        readonly note: MidiNoteLike;
        readonly firstSec: number;
        readonly count: number;
        /** 实际迭代的轮次数（≤ count；超预算时按均匀步长抽稀，首尾都保留）。 */
        readonly iterations: number;
        readonly durationSec: number;
        readonly periodic: boolean;
    }

    /*
     * 先算每枚音符会铺出多少次，而不是一边 push 一边在预算处 return。
     * 后者会硬截断长片段的**尾部**：用户滚到右边看到空白，以为内容丢了。
     */
    /*
     * 每枚音符允许的重复轮次上限。
     *
     * 【为什么按音符数均分】预算是「总迭代次数」，而每枚音符的轮次数由 Loop
     * 周期决定。均分之后「1 万音符 × 1151 轮」与「10 音符 × 1151 轮」得到同量级
     * 的总代价，而前者正是现在会挂死的输入。
     */
    const maxIterations = Number.isFinite(args.maxIterations)
        ? Math.max(1, Math.floor(args.maxIterations as number))
        : Number.POSITIVE_INFINITY;
    const perNoteBudget = Number.isFinite(maxIterations)
        ? Math.max(1, Math.floor(maxIterations / Math.max(1, sourceNotes.length)))
        : Number.POSITIVE_INFINITY;

    const repetitions: Repetition[] = [];
    let total = 0;
    for (const note of sourceNotes) {
        const nStart = Number(note.startSec);
        const nEnd = Number(note.endSec);
        if (!Number.isFinite(nStart) || !Number.isFinite(nEnd) || nEnd <= nStart + 1e-9) {
            continue;
        }
        if (!Number.isFinite(Number(note.note))) continue;
        if (loopCycle && cycle != null && period > 1e-9) {
            const duration = (nEnd - nStart) / rate;
            const first = args.reversed
                ? modEuclid(loopCycle.revAnchorEndSec - nEnd, cycle) / rate
                : modEuclid(nStart - loopCycle.fwdAnchorSec, cycle) / rate;
            const count =
                first < clipLength - 1e-9
                    ? Math.max(0, Math.ceil((clipLength - first) / period - 1e-9))
                    : 0;
            if (count > 0) {
                const iterations = Math.min(count, perNoteBudget);
                repetitions.push({
                    note,
                    firstSec: first,
                    count,
                    iterations,
                    durationSec: duration,
                    periodic: true,
                });
                total += iterations;
            }
            continue;
        }
        const start = args.reversed
            ? (window.winEndSec - nEnd) / rate
            : (nStart - window.winStartSec) / rate;
        const end = args.reversed
            ? (window.winEndSec - nStart) / rate
            : (nEnd - window.winStartSec) / rate;
        repetitions.push({
            note,
            firstSec: start,
            count: 1,
            iterations: 1,
            durationSec: end - start,
            periodic: false,
        });
        total += 1;
    }
    if (total === 0) return [];

    /*
     * 均匀步长：保留第一枚与最后一枚（首尾都可见），中间按等距取样。
     * 目标是“这一分辨率下仍然有内容”，不是“把第 50001 枚之后丢掉”。
     */
    /*
     * 超预算时的降采样：**按桶保留首尾**，不是每隔 stride 取一个点。
     *
     * 旧实现取的是等距单点，等于把每段连续音群的**长度**随机砍短（同一段内容
     * 在不同缩放下被砍的位置不同）—— 用户看到的是「密度随缩放跳变」。
     * 保留每个桶的首尾两枚，音群的起止与断点都还在，只有中间被抽稀。
     */
    const bucketSize = total > maxOccurrences ? Math.ceil(total / maxOccurrences) : 0;
    const selected =
        bucketSize <= 1
            ? null
            : new Set<number>(
                  Array.from({ length: Math.ceil(total / bucketSize) }, (_, bucket) => [
                      bucket * bucketSize,
                      Math.min(total - 1, (bucket + 1) * bucketSize - 1),
                  ]).flat(),
              );

    const out: MidiNoteOccurrence[] = [];
    let occurrenceIndex = 0;
    for (const repetition of repetitions) {
        for (let iteration = 0; iteration < repetition.iterations; iteration += 1) {
            const index = occurrenceIndex;
            occurrenceIndex += 1;
            if (selected !== null && !selected.has(index)) continue;
            /*
             * 抽稀后的轮次下标：**首尾都保留**（`iteration = 0` 映射到第 0 轮，
             * 最后一轮映射到 `count - 1`）。用「按比例映射」而不是「每 stride
             * 取一个」，否则尾部的最后一段永远落不到采样点上 —— 用户滚到右边
             * 会看到一段空白，以为内容丢了。
             */
            const repeat =
                repetition.iterations <= 1
                    ? 0
                    : Math.round(
                          (iteration * (repetition.count - 1)) / (repetition.iterations - 1),
                      );
            const startSec = repetition.periodic
                ? repetition.firstSec + repeat * period
                : repetition.firstSec;
            const start = Math.max(0, startSec);
            const end = Math.min(clipLength, startSec + repetition.durationSec);
            if (end <= start + 1e-9) continue;
            out.push({
                startSec: start,
                endSec: end,
                note: Number(repetition.note.note),
                velocity: Math.max(0, Math.min(127, Number(repetition.note.velocity ?? 100) || 0)),
                channel: Math.max(0, Math.min(15, Number(repetition.note.channel ?? 0) || 0)),
                muted: Boolean(repetition.note.muted),
            });
        }
    }
    return out;
}
