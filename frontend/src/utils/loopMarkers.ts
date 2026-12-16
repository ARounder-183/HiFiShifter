/**
 * Loop 回绕 / 媒体边界标记：**一份数学，两个消费者**（I409）。
 *
 * # 为什么必须只有一份
 *
 * 同一条 Clip 的"循环节倒三角"会同时出现在两个表面上：
 *
 * - **波形面**（WebGL）：`waveform/sceneBuilder` 把标记推成顶点线段；
 * - **细节层**（Canvas2D）：`timeline/runtime/timelineCanvasRenderer` 逐条 fillRect。
 *
 * 两份实现曾经各自算一遍"头部进入段 + k 个周期"，而且**恰好**相等。没有任何
 * 门禁保证它们永远相等 —— 一边改了锚点语义（倒放 / slip / 宿主 loop period），
 * 另一边就整体错位一个周期，而这种错位只在"Loop + 裁剪"的片段上出现。
 *
 * 现在两边都调用 `resolveLoopMarkerSpecs`，只有"标记落在哪"在这里，"
 * 标记画多宽"在 `loopMarkerGeometry`。
 *
 * # 锚点语义（不要"等价重写"）
 *
 * - **Loop**：标记锚定在**实际回绕点**上。周期来自媒体时，头部进入段耗尽处是
 *   第一个回绕点（`headDur`），此后每 `cycleSec / rate` 一个；
 *   纯 MIDI 窗口（窗口相对域）则入口即窗口起点，首个回绕点在一个完整周期之后。
 *   一律用 `modEuclid`（floor mod）归一化锚点：存储在域外的锚点（slip / 左延伸）
 *   必须环绕，否则标记与音频相位错开。
 * - **非 Loop**：返回 0 与 D 的媒体边界（落在 clip 内部才算），与波形面的
 *   `media-boundary` 完全一致。
 */
import { modEuclid, resolveClipContentDurationSec, resolveLoopCycleDescriptor } from "./loopRender";

export type LoopMarkerKind = "loop" | "media-boundary";

/** 一个标记：clip **局部**时间 + 它是什么。 */
export interface LoopMarkerSpec {
    readonly localSec: number;
    readonly kind: LoopMarkerKind;
}

/** 标记数量上限（与搬迁前同值）：极端循环周期下防止产出爆炸。 */
export const LOOP_MARKER_LIMIT = 4096;

/**
 * 求一条 Clip 的标记位置（clip 局部秒，升序）。
 *
 * @param args.fromLocalSec 只从该局部时间开始产出（默认 0）—— 调用方用它跳过
 *        视口左侧的整周期，避免长循环 Clip 逐周期空转。
 * @param args.toLocalSec 只产出严格早于该局部时间的标记（默认 = `lengthSec`）。
 */
export function resolveLoopMarkerSpecs(args: {
    loopEnabled: boolean;
    reversed: boolean;
    lengthSec: number;
    playbackRate: number;
    sourceStartSec: number;
    sourceEndSec: number;
    sourcePath?: string | null;
    midiNoteData?: ReadonlyArray<{ endSec: number }> | null;
    midiTakeNoteData?: ReadonlyArray<{ endSec: number }> | null;
    midiTakeLengthSec?: number | null;
    loopPeriodSec?: number | null;
    durationFrames?: number | null;
    sourceSampleRate?: number | null;
    durationSec?: number | null;
    fromLocalSec?: number;
    toLocalSec?: number;
}): LoopMarkerSpec[] {
    const lengthSec = Math.max(0, Number(args.lengthSec) || 0);
    if (!(lengthSec > 1e-9)) return [];
    const toLocalSec = Math.min(
        lengthSec,
        Number.isFinite(args.toLocalSec) ? Number(args.toLocalSec) : lengthSec,
    );
    const fromLocalSec = Math.max(0, Number(args.fromLocalSec ?? 0) || 0);
    const markers: LoopMarkerSpec[] = [];

    const resolvedContentDurSec = resolveClipContentDurationSec({
        sourcePath: args.sourcePath,
        midiNoteData: args.midiNoteData ?? null,
        midiTakeNoteData: args.midiTakeNoteData ?? null,
        midiTakeLengthSec: args.midiTakeLengthSec ?? null,
        durationFrames: args.durationFrames,
        sourceSampleRate: args.sourceSampleRate,
        durationSec: args.durationSec,
    });
    const hostLoopPeriod = Number(args.loopPeriodSec);
    const contentDurSec =
        Number.isFinite(hostLoopPeriod) && hostLoopPeriod > 1e-9
            ? hostLoopPeriod
            : resolvedContentDurSec;
    const rateRaw = Math.abs(Number(args.playbackRate ?? 1) || 1);
    const rate = rateRaw < 1e-6 ? 1 : rateRaw;

    // ── Loop：按回绕周期铺标记 ──
    const markerCycle = resolveLoopCycleDescriptor({
        loopEnabled: Boolean(args.loopEnabled),
        contentDurationSec: contentDurSec,
        sourceStartSec: args.sourceStartSec,
        sourceEndSec: Number(args.sourceEndSec) || 0,
    });
    const markerBodyDur = markerCycle ? markerCycle.cycleSec / rate : 0;
    if (markerBodyDur > 0 && lengthSec > markerBodyDur + 1e-6) {
        const desc = markerCycle!;
        const headDur = desc.cycleFromMedia
            ? (args.reversed
                  ? desc.revAnchorEndSec
                  : desc.cycleSec - modEuclid(desc.fwdAnchorSec, desc.cycleSec)) / rate
            : markerBodyDur;
        // 直接跳到起点之后的第一个回绕点：既避免从 clip 入口逐周期空转数千次，
        // 也修复"深入长循环 clip 后标记消失"（旧实现受 guard 上限限制）。
        const k0 = Math.max(0, Math.ceil((fromLocalSec - headDur - 1e-6) / markerBodyDur));
        for (
            let markerT = headDur + k0 * markerBodyDur;
            markerT < toLocalSec - 1e-6 && markers.length < LOOP_MARKER_LIMIT;
            markerT += markerBodyDur
        ) {
            // 恰好在 clip 起点的回绕点不绘制（`drawLoopMarkers` 约定；倒放整文件
            // Loop 的 revAnchor=D 时 headDur=0 会命中）。
            if (markerT <= 1e-6) continue;
            markers.push({ localSec: markerT, kind: "loop" });
        }
        return markers;
    }

    // ── 非 Loop：媒体 / 内容边界标记 ──
    if (contentDurSec == null) return markers;
    const srcEndResolved = Number(args.sourceEndSec) || 0;
    for (const boundarySec of [0, contentDurSec]) {
        const localSec = args.reversed
            ? (srcEndResolved - boundarySec) / rate
            : (boundarySec - (Number(args.sourceStartSec) || 0)) / rate;
        if (localSec <= 1e-6 || localSec >= toLocalSec - 1e-6) continue;
        markers.push({ localSec, kind: "media-boundary" });
    }
    // 倒放会把两端边界反序产出；契约是**升序**（与 Loop 分支一致）。
    markers.sort((a, b) => a.localSec - b.localSec);
    return markers;
}
