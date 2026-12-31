/**
 * MIDI 音符 -> Clip 局部时间块的唯一几何实现。
 *
 * 时间轴绘制、命中密度与后续 piano-roll 预览都必须走这里，否则
 * “Loop 重复 / 倒放镜像 / 速率缩放 / 裁剪窗口”会在几个组件里各算一份。
 */
import { modEuclid, resolvePlaybackWindowSec } from "../../../../utils/loopRender";
import { clampNoteVelocity } from "../../../../features/midiEditor/clamps";

/**
 * 平铺迭代的**安全缺省**：任何调用点不传预算都得到这个值。
 *
 * 【为什么缺省不能是 Infinity】上一轮的预算只加在**调用点**上，于是
 * `buildMidiSourceLine` 那个漏掉的调用点在退化周期下无界平铺 —— 而"漏掉一个
 * 调用点"这件事本身无法被代码阻止。把缺省改成有限值之后，新增调用点**默认安全**；
 * 想要无界必须显式写 `Number.POSITIVE_INFINITY`，而那种写法会被门禁扫出来。
 *
 * 【为什么是 20 万】与 `midiPreviewBudget.MIDI_PREVIEW_MAX_OCCURRENCE_ITERATIONS`
 * 同值：一条 4 000 音符的片段在 5 ms 帧下铺满 115 s 需要 4 000 次迭代，
 * 20 万给足了 50 倍余量，同时把"退化周期"那种天文数字挡在外面。
 */
export const MIDI_OCCURRENCE_ITERATIONS_DEFAULT = 200_000;

/**
 * 把调用方给的迭代预算规约成一个可用的数。
 *
 * 三种输入必须分开处理，否则"显式无界"这个逃生口会被缺省值吞掉：
 * - `undefined` ⇒ 安全缺省；
 * - 显式 `Infinity` ⇒ 真的无界（当前没有合法用例，门禁要求白名单化）；
 * - `NaN` / 负数 ⇒ 安全缺省（坏输入不该变成"什么都不画"，也不该变成"无界"）。
 */
export function resolveOccurrenceIterationBudget(requested: number | undefined): number {
    if (requested === undefined) return MIDI_OCCURRENCE_ITERATIONS_DEFAULT;
    if (requested === Number.POSITIVE_INFINITY) return Number.POSITIVE_INFINITY;
    if (!Number.isFinite(requested)) return MIDI_OCCURRENCE_ITERATIONS_DEFAULT;
    return Math.max(1, Math.floor(requested));
}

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
 *   横跨回绕边界的音符保持为一段连续块（听到的也是连续尾音）；
 *   **片段起点已在响的尾音也算一次出现**（相位 + 长度越过周期 ⇒ 上一圈溢回）
 *   —— 判据是"源位置落在音符内部就发声"，与试听 `midi_preview::note_age`
 *   同一把尺子。少了它，左缘修剪一点点就会让"刚被越过"的音符整块消失。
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
    /**
     * **输出**条数上限的桶数。
     *
     * 【注意它是"桶"不是"条"】超限时按桶保留**首尾两枚**（见下方降采样说明），
     * 因此真实输出最多是本值的 2 倍。保留首尾是有意的：只留一个点会让每段连续
     * 音群的**长度**随缩放跳变。
     */
    maxOccurrences?: number;
    /**
     * **迭代**上限（含 Loop 重复）：超预算时按均匀步长抽稀重复轮次。
     *
     * 【为什么它与 `maxOccurrences` 是两件事】后者约束**输出**条数，前者约束
     * **循环次数**。旧实现只有前者，而后者才是会挂死的那一项：一个 0.1 s 的
     * Loop 源配 115 s 的片段，每枚音符要转 1151 轮 —— 降采样发生在转完之后。
     * 缺省 = {@link MIDI_OCCURRENCE_ITERATIONS_DEFAULT}（**有限**）。
     * 生产路径由 `midiPreviewBudget` 给值；无界必须显式传 `Infinity`。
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
    const maxIterations = resolveOccurrenceIterationBudget(args.maxIterations);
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
            // 一枚音符在**一个周期内**的相位（正放 / 倒放同一条式子）。
            const phase = args.reversed
                ? modEuclid(loopCycle.revAnchorEndSec - nEnd, cycle) / rate
                : modEuclid(nStart - loopCycle.fwdAnchorSec, cycle) / rate;
            /*
             * 【上一圈溢回】相位回答的是"这一圈它从哪儿开始"，**不是**"片段起点
             * 有没有在响"。判据是源位置落不落在音符内部 —— 与内核试听的
             * `note_age`（年龄 ∈ [0, 长度) 即发声）逐字同一条。
             *
             * 于是当"相位 + 长度"越过周期时，**上一圈**的那一次出现仍有尾音压在
             * 片段起点之后，必须一起铺出来。漏掉它的症状极其具体：把片段左缘向
             * 右修剪一点点，恰好落在"刚被越过"的那一段里的音符会**整块从预览里
             * 消失**，而试听照常在响（它的年龄仍然 < 长度）。那不是"画少了"，
             * 是预览与声音不一致。
             *
             * 只补 k = -1 这一圈就够：更早的圈次都结束在它之前，而它与后面的
             * k ≥ 0 圈次拼起来正好覆盖整条片段。
             */
            const lead = phase - period + duration > 1e-9 ? 1 : 0;
            const firstSec = phase - lead * period;
            const count =
                firstSec < clipLength - 1e-9
                    ? Math.max(0, Math.ceil((clipLength - firstSec) / period - 1e-9))
                    : 0;
            if (count > 0) {
                const iterations = Math.min(count, perNoteBudget);
                repetitions.push({
                    note,
                    firstSec,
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
                velocity: clampNoteVelocity(Number(repetition.note.velocity ?? 100) || 0),
                channel: Math.max(0, Math.min(15, Number(repetition.note.channel ?? 0) || 0)),
                muted: Boolean(repetition.note.muted),
            });
        }
    }
    return out;
}
