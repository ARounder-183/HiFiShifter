import {
    logicalBlockKey,
    averageParamValueInSpan,
    modeCenterOfValuesInSamples,
    projectParamBlockDragDisplayValue,
    type ParamBlock,
} from "./paramBlocks";
import type { ParamViewSegment } from "./types";
import { reportParamBlockDiagnostic } from "./paramBlockDiagnostics";
import { paramWindowScope } from "./paramWindowKey";
import { extendCurveViewToViewport, projectLiveEdit } from "./strokeBuffer";
import type { CurveViewport, LiveEditOverride } from "./strokeBuffer";

/** Block boundaries are shared; every non-auto block may carry an explicit center. */
export function resolveParamBlockPanelValues(args: {
    readonly blocks: readonly ParamBlock[];
    readonly param: string;
    readonly paramView: ParamViewSegment | null;
    /** Viewport midpoint; only used by previews that explicitly opt in. */
    readonly fallbackValue: number;
    /** Last known value per run, used while a refresh is in flight. */
    readonly previousValues?: ReadonlyMap<
        string,
        { readonly value: number; readonly startSec: number; readonly endSec: number }
    >;
    /** Canonical blocks must never guess a center from the viewport. */
    readonly allowFallback?: boolean;
    /** Parameter default; the last display-only fallback for unvalued blocks. */
    readonly currentParamDefaultValue?: number | null;
}): ParamBlock[] {
    /*
     * 【为什么按「最近邻」还要分桶 —— 这是第二个 O(块数²) 的卡死点】
     *
     * 原实现对**每一个**块都线性扫一遍全部块找同源最近邻。一条 115 s、4000 枚
     * 音符的 MIDI Take 会生成约 4000 个 auto 块 ⇒ 1600 万次距离计算 + 上百万次
     * 临时对象分配，而它**每帧**都跑一次（Slip 期间逐帧）。Chromium CPU profile
     * 里它加上 `nearestValue` 自耗时占 26 %。
     *
     * 判据窗口只有 2 秒，因此按 2 秒分桶后每个块只需看相邻三个桶：O(块数)。
     * 距离相同时仍取**下标更小**者 —— 与旧实现的遍历顺序一致，行为逐值不变。
     */
    const NEAREST_WINDOW_SEC = 2;
    /*
     * 【索引与求值都必须**惰性**】最近邻是兜底链的**倒数第二级**：只有前面五级
     * （手动值 / 采样 / 上一份 / 预览均值 / 音符本身）**全部**缺失时才会被读到。
     * 而从 MIDI Take 铺出来的基块几乎总有 `sourceNote` —— 也就是说这份索引与
     * 这趟扫描对绝大多数块是**纯浪费**。
     *
     * 实测（4000 块、Chromium CPU profile）：`nearestValue` 自耗时 7 %、整条
     * `resolveParamBlockPanelValues` 11 %，而它们的结果一枚都没被用上。惰性化
     * 之后这两项在"有采样值"与"有音符"的常见输入上归零，行为逐值不变。
     */
    let neighborIndex: Map<number, number[]> | null = null;
    const bucketIndex = (): Map<number, number[]> => {
        if (neighborIndex !== null) return neighborIndex;
        const built = new Map<number, number[]>();
        for (let index = 0; index < args.blocks.length; index += 1) {
            const block = args.blocks[index]!;
            const center = (block.startSec + block.endSec) / 2;
            if (!Number.isFinite(center)) continue;
            const key = Math.floor(center / NEAREST_WINDOW_SEC);
            const bucket = built.get(key);
            if (bucket === undefined) built.set(key, [index]);
            else bucket.push(index);
        }
        neighborIndex = built;
        return built;
    };
    const nearestValue = (index: number): number | null => {
        const buckets = bucketIndex();
        const block = args.blocks[index];
        if (block === undefined) return null;
        const center = (block.startSec + block.endSec) / 2;
        if (!Number.isFinite(center)) return null;
        let best: { distance: number; value: number; index: number } | null = null;
        const key = Math.floor(center / NEAREST_WINDOW_SEC);
        for (let bucketKey = key - 1; bucketKey <= key + 1; bucketKey += 1) {
            const bucket = buckets.get(bucketKey);
            if (bucket === undefined) continue;
            for (const other of bucket) {
                if (other === index) continue;
                const candidate = args.blocks[other]!;
                if (candidate.sourceKey !== block.sourceKey || candidate.sourceKey === undefined)
                    continue;
                const value = candidate.averageValue;
                if (value === null || !Number.isFinite(value)) continue;
                const distance = Math.abs((candidate.startSec + candidate.endSec) / 2 - center);
                if (distance > NEAREST_WINDOW_SEC) continue;
                if (
                    best === null ||
                    distance < best.distance ||
                    (distance === best.distance && other < best.index)
                ) {
                    best = { distance, value, index: other };
                }
            }
        }
        return best?.value ?? null;
    };
    return args.blocks.map((block, index) => {
        // volume / dyn 的拖动落点同样写在 `value` 里；只对 pitch 生效会让块高
        // 在下一次曲线刷新时跳回主簇。auto 块没有持久化中心，保持 null。
        const manualValue =
            block.kind === "auto" && args.param !== "pitch" ? null : (block.manualValue ?? null);
        const pv = args.paramView;
        const sampled =
            pv === null
                ? null
                : averageParamValueInSpan({
                      startSec: block.startSec,
                      endSec: block.endSec,
                      values: pv.edit,
                      startFrame: pv.startFrame,
                      stride: pv.stride,
                      framePeriodMs: pv.framePeriodMs,
                      isPitch: args.param === "pitch",
                      param: args.param,
                  });
        const key = logicalBlockKey(block);
        const cached = args.previousValues?.get(key) ?? args.previousValues?.get(block.id);
        // Geometry changes (trim/slip) are not a new logical block: reuse the
        // last known value instead of hiding the block during a refresh.
        const previous =
            cached !== undefined && Number.isFinite(cached.value) ? cached.value : null;
        /*
         * 只读一次：写成「条件里读一遍、分支里再读一遍」会让这一条兜底成为整条
         * 取值链上唯一读了两次的字段，而它是每块每帧都会走到的位置。
         */
        const previewAverageRaw = pv === null && args.param === "pitch" ? block.averageValue : null;
        const previewAverage = Number.isFinite(previewAverageRaw) ? previewAverageRaw : null;
        const sourceNote =
            args.param === "pitch" && block.members.length === 1 && block.sourceNote != null
                ? block.sourceNote
                : null;
        const defaultValue =
            typeof args.currentParamDefaultValue === "number" &&
            Number.isFinite(args.currentParamDefaultValue)
                ? args.currentParamDefaultValue
                : null;
        /*
         * 兜底链的求值顺序**就是**优先级：`??` 短路求值，因此 `nearestValue`
         * 只在前面五级全空时才被调用。把它写成链上的一级而不是先算好一个变量，
         * 是这条惰性唯一的实现方式 —— 提前求值会让"结果没被用到"的那部分
         * 代价重新出现，而那正是这里要消除的东西。
         */
        const derived =
            manualValue ??
            sampled ??
            previous ??
            previewAverage ??
            sourceNote ??
            nearestValue(index) ??
            defaultValue;
        const usedFallback =
            manualValue === null &&
            sampled === null &&
            previous === null &&
            previewAverage === null &&
            derived !== null;
        return {
            ...block,
            manualValue,
            averageValue:
                manualValue ??
                sampled ??
                previous ??
                previewAverage ??
                (args.allowFallback === true ? args.fallbackValue : derived),
            ...(usedFallback ? { fallbackValue: derived, centerPolicy: "fallback" as const } : {}),
        };
    });
}

/**
 * One visual frame can expose several caches for the same parameter window.
 * The block gesture owns the frame while it exists; after it ends, an
 * uncommitted live edit is the next local response; the authoritative window is
 * the final fallback.
 */
export function resolveParamBlockFrameView(args: {
    readonly interaction: ParamViewSegment | null;
    readonly live: LiveEditOverride | null;
    readonly paramView: ParamViewSegment | null;
    readonly param?: string;
    /**
     * 视口覆盖的帧区间。给了它，返回的就是**曲线用**的扩展视图：窗口之外、被笔画覆盖
     * 的帧由缓冲直接供给（见 `extendCurveViewToViewport`）。
     *
     * 【为什么挂在同一个解析器上】曲线、块高、拖动中心都从这里取视图。渲染域只对
     * **曲线**扩展：块的中心值必须只在"有真实采样"的区间里算，把窗口外的帧喂进去会让
     * 块高在滚动时抖动。所以调用方按用途各取一份：给 `viewport` = 画线，不给 = 取块值。
     */
    readonly viewport?: CurveViewport;
}): ParamViewSegment | null {
    const interaction = args.interaction;
    const sameScope =
        interaction !== null &&
        args.paramView !== null &&
        paramWindowScope(interaction.key) === paramWindowScope(args.paramView.key);
    if (
        interaction !== null &&
        sameScope &&
        (!args.param ||
            !interaction.key.startsWith("v2|") ||
            interaction.key.split("|")[2] === args.param)
    )
        return interaction;
    // live 覆盖是绝对帧缓冲：只要作用域对得上，就按**当前窗口**投影出来。
    // 旧实现要求 key 完全相同，于是"取数回包换了窗口"会让正在画的曲线整条消失。
    if (
        args.live !== null &&
        args.paramView !== null &&
        args.live.scope === paramWindowScope(args.paramView.key)
    ) {
        const projected = {
            ...args.paramView,
            edit: projectLiveEdit(args.live, args.paramView),
        } as ParamViewSegment;
        if (args.viewport === undefined) return projected;
        // 取样域 = 视口 ∩ (窗口 ∪ 笔画域)。窗口够不着视口时，由缓冲把那一段补上；
        // 补不上（缓冲没覆盖）的帧写 NaN，折线在缺口处断开 —— 不画假线、也不画 0。
        return (
            extendCurveViewToViewport({
                view: projected,
                live: args.live,
                viewport: args.viewport,
            }) ?? projected
        );
    }
    return args.paramView;
}

/**
 * Gesture centers and explicit user placements survive asynchronous resampling.
 * Automatic blocks without an explicit placement still follow their curve.
 */
export function resolveParamBlockFrameValue(args: {
    readonly curveOwned?: boolean;
    readonly param?: string;
    readonly block: {
        readonly startSec: number;
        readonly endSec: number;
        readonly averageValue?: number | null;
        readonly logicalCenterValue?: number | null;
        readonly displayCenterValue?: number | null;
        /** Explicit center policy; locked previews must not fall back to curve sampling. */
        readonly centerPolicy?: "live" | "locked" | "fallback";
        readonly sourceNote?: number | null;
        readonly fallbackValue?: number | null;
        readonly members?: readonly unknown[];
        /** Center produced by the active block gesture, in the same frame as its curve. */
        readonly frameCenterValue?: number | null;
    };
    readonly samples: {
        readonly values: readonly number[];
        readonly startFrame: number;
        readonly stride: number;
        readonly framePeriodMs: number;
        readonly isPitch: boolean;
        readonly param: string;
    } | null;
    /** Fallback chains used by the host when no sampled value exists. */
    readonly fallbackValue?: number | null;
    readonly currentParamDefaultValue?: number | null;
}): number | null {
    if (
        args.block.frameCenterValue !== null &&
        args.block.frameCenterValue !== undefined &&
        Number.isFinite(args.block.frameCenterValue)
    ) {
        return args.block.frameCenterValue;
    }
    if (args.block.centerPolicy === "locked") {
        if (
            args.block.displayCenterValue !== null &&
            args.block.displayCenterValue !== undefined &&
            Number.isFinite(args.block.displayCenterValue)
        ) {
            return args.block.displayCenterValue;
        }
        if (
            (args.param ?? args.samples?.param ?? "pitch") === "pitch" &&
            args.block.logicalCenterValue != null &&
            Number.isFinite(args.block.logicalCenterValue)
        ) {
            return args.block.logicalCenterValue;
        }
        if (args.block.averageValue == null) {
            reportParamBlockDiagnostic({
                code: "drag_center_missing",
                gesture: "drag",
                rootTrackId: null,
                blockId: null,
                frame: null,
            });
        }
        return args.block.averageValue ?? null;
    }
    if (
        !args.curveOwned &&
        (args.param ?? args.samples?.param ?? "pitch") === "pitch" &&
        args.block.logicalCenterValue != null &&
        Number.isFinite(args.block.logicalCenterValue)
    ) {
        return args.block.logicalCenterValue;
    }
    if (
        !args.curveOwned &&
        args.block.displayCenterValue != null &&
        Number.isFinite(args.block.displayCenterValue)
    ) {
        return args.block.displayCenterValue;
    }
    const sampled =
        args.samples === null
            ? null
            : modeCenterOfValuesInSamples(args.block.startSec, args.block.endSec, args.samples);
    const param = args.param ?? args.samples?.param ?? "pitch";
    const sourceNote =
        param === "pitch" && args.block.members?.length === 1 && args.block.sourceNote != null
            ? args.block.sourceNote
            : null;
    const fallback = args.block.fallbackValue ?? sourceNote ?? args.fallbackValue ?? null;
    const defaultValue =
        typeof args.currentParamDefaultValue === "number" &&
        Number.isFinite(args.currentParamDefaultValue)
            ? args.currentParamDefaultValue
            : null;
    return sampled ?? args.block.averageValue ?? fallback ?? defaultValue;
}

/**
 * Projects all selected block centers for one gesture frame. The caller applies
 * the same value delta to the curve, so the handles cannot lag behind the line
 * while a sampled parameter window is being rebuilt.
 */
export function buildParamBlockFrameCenters(args: {
    readonly blocks: readonly {
        readonly id: string;
        readonly anchorValue: number | null;
    }[];
    readonly valueDelta: number;
    readonly param: string;
    readonly snapToSemitone: boolean;
}): Map<string, number> {
    const centers = new Map<string, number>();
    for (const block of args.blocks) {
        const center = projectParamBlockDragDisplayValue({
            startValue: block.anchorValue,
            valueDelta: args.valueDelta,
            param: args.param,
            snapToSemitone: args.snapToSemitone,
        });
        if (center !== null && Number.isFinite(center)) {
            centers.set(block.id, center);
        }
    }
    return centers;
}
