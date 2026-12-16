/**
 * MIDI 预览的**预算层**：所有几何计算的迭代次数从这里取上界。
 *
 * # 它解决什么
 *
 * 旧实现里所有的上限都是「**输出**上限」：`MAX_SCAN_OCCURRENCES = 50_000`、
 * `MIDI_PREVIEW_MAX_GRID_CELLS = 128 * 4096`、`MIDI_PREVIEW_MAX_BLOCKS = 2048`。
 * 而真正会挂死的是「**输入侧**的迭代」—— `buildMidiNoteOccurrences` 的
 * `for (repeat = 0; repeat < repetition.count; ...)` 在降采样**之前**就转满了
 * `total` 次；`generateMidiCurveFromNotes` 的 Loop 分支按回绕周期重复写入，
 * 一个 0.1 s 的 Loop 源配 115 s 的片段就是 1150 倍放大。
 *
 * 于是「按住 Alt 拖一下 MIDI Take」= 每帧把整条时间线的 MIDI 几何重建一次，
 * 而这条路径上没有任何一处说过「最多算多少」。主线程被占满 5 秒之后 Windows
 * 判定「停止与 Windows 交互」并关闭进程 —— 用户看到的就是「直接崩溃」。
 *
 * # 三条规则（全部可测）
 *
 * 1. **帧周期是唯一允许被放大的量**。曲线仍然覆盖整条片段，只是采样更粗；
 *    消费方必须用同一个 `framePeriodMs` 做 x 投影，否则曲线会横向缩放错位。
 * 2. **超预算时只降分辨率，不截断内容**。首尾必须保留 —— 「滚到右边看到空白」
 *    比「曲线粗一点」严重得多。
 * 3. **预算是一个纯函数**。planner 不得自己算阈值：两份阈值迟早会分叉，
 *    而分叉的症状是「某一种片段特别卡」，没有任何报错。
 *
 * # 与其他模块的关系
 *
 * - 上游：`clipPreview.buildMidiClipPreview`（预览几何）、
 *   `timelineCanvasModel.buildMidiPitchCurvePx`（逐帧曲线）。
 * - 下游：`midiNoteGeometry.buildMidiNoteOccurrences`（迭代上限）、
 *   `midiNotePreview.planMidiNotePreview`（单元格访问上限）、
 *   `pitchCurve.generateMidiCurveFromNotes`（帧周期）。
 */
import { emitEditTelemetry } from "../session/editTelemetry";

/** 基础帧周期（毫秒）：与后端 `emit_clip_pitch_data_for_clip` 的 5.0 一致。 */
export const MIDI_PREVIEW_BASE_FRAME_PERIOD_MS = 5;

/** 逐帧曲线的槽位上限（= 600 s @ 5 ms）。超过就按 2 的幂放大帧周期。 */
export const MIDI_PREVIEW_MAX_CURVE_FRAMES = 120_000;

/** 铺音符时允许的最大迭代次数（含 Loop 重复）。 */
export const MIDI_PREVIEW_MAX_OCCURRENCE_ITERATIONS = 200_000;

/** 栅格允许的最大「音符 × 列」访问次数。 */
export const MIDI_PREVIEW_MAX_CELL_VISITS = 2_000_000;

/**
 * 帧周期最多放大多少次（5 ms × 2^20 ≈ 87 分钟）。
 *
 * 【为什么必须有这个上界】放大循环的终止条件此前是 `curveFrames > MAX`，而
 * `curveFrames` 由 `clipLengthSec` 算出 —— 上游一旦给出 `Infinity`（或
 * `1e300`），循环就永远不终止，而"永远不终止"发生在主线程上。
 * 20 次放大足以覆盖任何真实片段，超出说明输入已经不可信。
 */
export const MIDI_PREVIEW_MAX_FRAME_PERIOD_DOUBLINGS = 20;

/** 降级原因：只有三种，且每一种都对应一条可以单独验证的规则。 */
export type PreviewBudgetReason = "curve-frames" | "occurrences" | "cells";

export interface PreviewBudgetInput {
    readonly clipLengthSec: number;
    readonly contentDurSec: number | null;
    readonly playbackRate: number;
    readonly noteCount: number;
    readonly widthPx: number;
    /**
     * 本次窗口的列数（`projection/previewWindow` 给出）。
     *
     * 【为什么优先读它】预算里的「栅格访问」一格估的是 `occurrences × columns`。
     * 列数曾经由 `widthPx` 推（`min(4096, ceil(widthPx))`），而 `widthPx` 是**整条
     * 片段**的宽度 —— 于是"预算够不够"取决于片段有多长，而不是屏幕有多宽。
     * 给了 `columns` 就用它；没给才退回旧推导（参考线那条路径仍然按片段宽估）。
     */
    readonly columns?: number;
    readonly heightPx: number;
    readonly loopEnabled: boolean;
}

export interface PreviewBudget {
    /** 帧周期（毫秒）：基础 5 ms，预算不足时按 2 的幂放大。 */
    readonly framePeriodMs: number;
    /** 逐帧曲线的最大槽位数（= clipLength / framePeriod × 1000）。 */
    readonly maxCurveFrames: number;
    /** 铺音符时允许的最大迭代次数（含 Loop 重复）。 */
    readonly maxOccurrenceIterations: number;
    /** 栅格允许的最大「音符 × 列」访问次数。 */
    readonly maxCellVisits: number;
    /** 预计的 occurrence 数量（已按迭代预算截断）；栅格预算用它估代价。 */
    readonly estimatedOccurrences: number;
    /** 是否发生了降级；用于遥测，不影响语义。 */
    readonly degraded: boolean;
    /** 降级原因；null = 未降级。 */
    readonly reason: PreviewBudgetReason | null;
}

/** 预览栅格的列数上限（与 `midiNotePreview` 的 4096 同源）。 */
const MAX_COLUMNS = 4096;

function positive(value: number, fallback: number): number {
    const n = Number(value);
    return Number.isFinite(n) && n > 0 ? n : fallback;
}

/**
 * `clipLengthSec` 在给定帧周期下有多少帧。
 *
 * 【为什么单独成一个函数】它是放大循环的**唯一**进展量：循环体必须让它变小，
 * 而"变小"这件事必须在一个地方被证明（`framePeriodMs` 每次翻倍 ⇒ 帧数减半）。
 * 分散在两处写过两次的除法，第二次迟早会写错。
 */
function frameCountFor(clipLengthSec: number, framePeriodMs: number): number {
    const frames = Math.round((clipLengthSec * 1000) / framePeriodMs);
    return Number.isFinite(frames) && frames > 0 ? frames : 1;
}

/**
 * 计算一份预览预算。
 *
 * 【为什么帧周期按 2 的幂放大】放大后的周期必须仍然是「整数帧」关系：
 * 5 → 10 → 20 → 40 让任意两档之间都是整数倍，x 投影换算不会引入累积误差。
 * 若按「刚好够用」的连续值放大，同一片段在不同缩放下会得到不同的帧边界，
 * 表现为「缩放时曲线左右抖动」。
 */
export function planPreviewBudget(input: PreviewBudgetInput): PreviewBudget {
    /*
     * 非有限长度按 0 处理，而不是原样往下传：长度是这个 planner 的**唯一**进展量
     * （帧周期翻倍 ⇒ 帧数减半），一个 Infinity 会让它算出 Infinity 帧，
     * 下游 `new Array(Infinity)` 直接抛 RangeError。0 让整条预算退化成
     * "1 帧、不降级"，调用方随后按"没有内容"处理。
     */
    const rawLength = Number(input.clipLengthSec);
    const clipLengthSec = Number.isFinite(rawLength) && rawLength > 0 ? rawLength : 0;
    const rate = positive(input.playbackRate, 1);
    const noteCount = Math.max(0, Math.floor(Number(input.noteCount) || 0));

    // ── 规则 1：帧周期 ─────────────────────────────────────────────
    let framePeriodMs = MIDI_PREVIEW_BASE_FRAME_PERIOD_MS;
    let curveFrames = frameCountFor(clipLengthSec, framePeriodMs);
    let reason: PreviewBudgetReason | null = null;
    let doublings = 0;
    while (
        curveFrames > MIDI_PREVIEW_MAX_CURVE_FRAMES &&
        doublings < MIDI_PREVIEW_MAX_FRAME_PERIOD_DOUBLINGS
    ) {
        framePeriodMs *= 2;
        curveFrames = frameCountFor(clipLengthSec, framePeriodMs);
        doublings += 1;
        reason = "curve-frames";
    }

    // ── 规则 2：occurrence 迭代 ─────────────────────────────────────
    /*
     * 每个音符会被铺出多少次：非 Loop 恒为 1；Loop 为 `ceil(clipLength / 周期)`。
     * 周期 = 内容时长 / 速率（与 `buildMidiNoteOccurrences` 的 `period` 同一公式）。
     * 再加 1 是为了覆盖「首个出现位置不在 0」时多出来的那一轮。
     */
    const contentDurSec =
        input.contentDurSec != null &&
        Number.isFinite(input.contentDurSec) &&
        input.contentDurSec > 1e-9
            ? Number(input.contentDurSec)
            : null;
    const repeats =
        input.loopEnabled && contentDurSec != null
            ? Math.max(1, Math.ceil(clipLengthSec / Math.max(1e-9, contentDurSec / rate))) + 1
            : 1;
    const rawIterations = noteCount * repeats;
    if (reason === null && rawIterations > MIDI_PREVIEW_MAX_OCCURRENCE_ITERATIONS) {
        reason = "occurrences";
    }

    // ── 规则 3：栅格访问 ───────────────────────────────────────────
    const estimatedOccurrences = Math.min(rawIterations, MIDI_PREVIEW_MAX_OCCURRENCE_ITERATIONS);
    const explicitColumns = Number(input.columns);
    const columns =
        Number.isFinite(explicitColumns) && explicitColumns > 0
            ? Math.max(1, Math.min(MAX_COLUMNS, Math.floor(explicitColumns)))
            : Math.max(1, Math.min(MAX_COLUMNS, Math.ceil(positive(input.widthPx, 1))));
    if (reason === null && estimatedOccurrences * columns > MIDI_PREVIEW_MAX_CELL_VISITS) {
        reason = "cells";
    }

    return {
        framePeriodMs,
        maxCurveFrames: curveFrames,
        maxOccurrenceIterations: MIDI_PREVIEW_MAX_OCCURRENCE_ITERATIONS,
        maxCellVisits: MIDI_PREVIEW_MAX_CELL_VISITS,
        estimatedOccurrences,
        degraded: reason !== null,
        reason,
    };
}

/*
 * 降级遥测：**每个 clip 每次降级只报一次**。
 *
 * 【为什么要去重】预览在每次窗口变化时都会重算；Slip 期间那是每帧一次。
 * 不去重的话一条 115 s 的片段拖两秒就能刷出上百条 `midi.preview.budget`，
 * 把真正有用的那几行日志挤掉 —— 而这正是「日志里什么都看不到」的成因。
 */
const reportedDegradations = new Set<string>();
const MAX_REPORTED = 512;

/** 记录一次降级（按 `clipId + reason` 去重）。 */
export function reportPreviewBudgetDegradation(clipId: string, budget: PreviewBudget): void {
    if (!budget.degraded || budget.reason === null) return;
    const key = clipId + "|" + budget.reason;
    if (reportedDegradations.has(key)) return;
    if (reportedDegradations.size >= MAX_REPORTED) reportedDegradations.clear();
    reportedDegradations.add(key);
    emitEditTelemetry("debug", "midi.preview.budget", {
        clipId,
        reason: budget.reason,
        framePeriodMs: budget.framePeriodMs,
    });
}

/** 仅测试用：清空去重表。 */
export function resetPreviewBudgetTelemetryForTests(): void {
    reportedDegradations.clear();
}
