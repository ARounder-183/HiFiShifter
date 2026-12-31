/**
 * 笔画**提交前**的后处理链。
 *
 * # 它解决什么
 *
 * 手绘后的自动平滑原本是一个**独立步骤**：`applyPostStrokeSmoothing` 在
 * `commitStroke` 之后读一次后端（`getParamFrames`）、在内存里平滑、再写一次后端
 * （`setParamFrames`），最后把结果补丁进 `pv.edit` 让画布重画。
 *
 * 这条"提交后再补一次写"的路径有三个必然的后果：
 *
 * 1. **预览与提交是两条数据路径**（R-11）。覆盖层里留着的是**平滑前**的值，后端
 *    是**平滑后**的值，于是 `liveEditCaughtUp(覆盖层, 回读快照)` 永远不成立 ——
 *    占位层永远撤不下来，松手之后屏幕上仍是那条"毛边"的线，直到下一次刷新。
 * 2. **一次读回**。读帧是网络/内核往返，而且读到的值可能已经被别的编辑动过。
 * 3. **多一次 IPC 写**，但它不开检查点，所以撤销栈里它是提交的附属品 —— 只要
 *    提交与后处理之间有任何一次失败，两者就会分叉。
 *
 * 现在后处理是**提交的一个阶段**：先取缓冲里的整段、跑链、**把结果写回缓冲**、
 * 再分段提交。于是"松手那一帧看到的曲线"就是"提交上去的曲线"，读回次数为 0。
 *
 * # 为什么是"链"而不是"一个平滑函数"
 *
 * 平滑只是第一个消费者。量化 / 人性化 / 限幅都会需要"提交前改一遍"，而它们的
 * 正确位置是**同一条**链上的不同环节。做成链之后，新增一个处理器不需要再碰
 * `commitStroke` 一行 —— 也就不需要有人"记得"去同步预览层。
 */
import {
    drawSmoothSigmaMsFromStrength,
    editablePitchValue,
    smoothCurveGaussian,
} from "./paramSmoothing";
import type { ParamName } from "./types";

/** 后处理器看到的上下文。 */
export interface StrokePostProcessContext {
    /** 正在编辑的参数（决定哨兵语义，例如 pitch 的 0 = 未浊）。 */
    readonly param: ParamName;
    /** 帧周期（毫秒）。σ 以毫秒定义，必须换算成帧。 */
    readonly framePeriodMs: number;
    /** 本笔画的帧区间（闭区间，绝对帧号）。 */
    readonly minFrame: number;
    readonly maxFrame: number;
    /** 用户当前的强度（0..100）；0 = 不做。 */
    readonly strength: number;
    /** 与后端同构的值域钳制（写回缓冲时必须与提交同一口径）。 */
    readonly clamp: (value: number) => number;
}

/**
 * 一个后处理环节。
 *
 * @returns `null` = 不改变；返回新数组 = 用它的值重写缓冲。
 */
export type StrokePostProcessor = (
    dense: readonly number[],
    ctx: StrokePostProcessContext,
) => number[] | null;

/**
 * 平滑：单次高斯核（σ = 强度% × 40ms，毫秒定标）。
 *
 * 只作用于绘制范围本身（旧实现会外溢 1% 并把绘制曲线整体替换为 101 帧窗 ×3 遍的
 * box 均值 —— 手势细节被抹平）；trend 延拓消除端点内拉；pitch=0 哨兵帧不参与
 * 也不被改写；长未浊缺口不跨段桥接。这些性质都由 `smoothCurveGaussian` 提供，
 * 本函数只负责"强度 → σ"与"哨兵语义"两件编排。
 */
export function gaussianSmoothingProcessor(
    dense: readonly number[],
    ctx: StrokePostProcessContext,
): number[] | null {
    const strength = Math.min(100, Math.max(0, Number(ctx.strength) || 0));
    const sigmaMs = drawSmoothSigmaMsFromStrength(strength);
    if (!(sigmaMs > 0)) return null;
    // 少于两帧时"平滑"没有定义；直接不改（也避免 σ 半径把单点抹成邻值）。
    if (dense.length < 2) return null;
    const smoothed = smoothCurveGaussian([...dense], {
        sigmaMs,
        framePeriodMs: ctx.framePeriodMs > 0 ? ctx.framePeriodMs : 5,
        valueFilter: ctx.param === "pitch" ? editablePitchValue : undefined,
    });
    return smoothed.map((value) => ctx.clamp(value));
}

/**
 * 绘制工具声明的后处理链。**顺序即语义**：前一个的输出是后一个的输入。
 */
export const DRAW_POST_PROCESSORS: readonly StrokePostProcessor[] = [gaussianSmoothingProcessor];

/**
 * 依次跑完链。
 *
 * @returns 最终结果；整条链都没有改变时返回 `null`（调用方据此跳过写回，
 *          强度 0 时的行为与"没有后处理"逐值相同）。
 */
export function runStrokePostProcessors(
    dense: readonly number[],
    ctx: StrokePostProcessContext,
    processors: readonly StrokePostProcessor[] = DRAW_POST_PROCESSORS,
): number[] | null {
    let result: number[] | null = null;
    let input: readonly number[] = dense;
    for (const processor of processors) {
        const next = processor(input, ctx);
        if (next === null) continue;
        result = next;
        input = next;
    }
    return result;
}

/** 只要"按帧取值"这一个能力，因此不绑死 `StrokeBuffer`（单测可以传一个数组壳）。 */
export interface DenseFrameSource {
    valueAt(frame: number): number | undefined;
}

/**
 * 取出 `[minFrame, maxFrame]` 的逐帧值，并标出"这一帧确实被笔画覆盖"。
 *
 * 【为什么要填洞】步长 > 1 的取数窗口上，笔画只落在栅格帧上，缓冲里因此**有洞**
 * （`StrokeBuffer.write` 按"最大连续有值区间"切分，不在中间造假值）。高斯核需要
 * 连续输入，否则每一小段都各自做 trend 延拓，接缝会被抹平成一格一格的台阶。
 * 这里用最近的前一个已知值填洞（前缀用第一个已知值回填），并且**只把它当作平滑的
 * 上下文**：写回时仍按 `defined` 掩码，绝不给没画过的帧发明值。
 *
 * @returns `null` = 这一区间里没有任何已覆盖的帧（不该跑后处理）。
 */
export function readDenseRange(
    source: DenseFrameSource,
    minFrame: number,
    maxFrame: number,
): { dense: number[]; defined: boolean[] } | null {
    const count = Math.floor(maxFrame) - Math.floor(minFrame) + 1;
    if (!(count > 0)) return null;
    const start = Math.floor(minFrame);
    const dense = new Array<number>(count).fill(Number.NaN);
    const defined = new Array<boolean>(count).fill(false);
    let any = false;
    let last = Number.NaN;
    for (let index = 0; index < count; index += 1) {
        const value = source.valueAt(start + index);
        if (value !== undefined && Number.isFinite(value)) {
            dense[index] = value;
            defined[index] = true;
            last = value;
            any = true;
        } else if (Number.isFinite(last)) {
            dense[index] = last;
        }
    }
    if (!any) return null;
    // 前缀（第一个已知值之前）回填成第一个已知值，否则高斯核会吃到 NaN。
    const firstKnown = defined.indexOf(true);
    for (let index = 0; index < firstKnown; index += 1) dense[index] = dense[firstKnown]!;
    return { dense, defined };
}
