/**
 * 时间轴吸附引擎（对标 REAPER Snap/Grid Settings 的行为矩阵）。
 *
 * 设计目标：
 * - 吸附规则与网格显示使用同一套 Swing/间距规则，保证“看到哪里、吸到哪里”。
 * - 候选目标可组合：网格、媒体项（Clip）边缘、选区边缘、播放光标、采样率边界。
 * - 所有候选按像素距离选择最近者；`snapToGridAnyDistance` 会让网格无条件胜出。
 * - `snapRelativeToGrid` 保留拖动起点相对网格的偏移（REAPER 语义）。
 */
import type { ClipInfo, GridSize, TimelineSnapSettings } from "../features/session/sessionTypes";
import type { TrackInfo } from "../features/session/sessionTypes";
import type { TempoMap } from "./tempoMap";
import { pointIndexAtSec, snapSecToTempoGrid } from "./tempoMap";
import { gridStepBeats } from "../components/layout/timeline/grid";
import { modEuclid, resolveClipContentDurationSec, resolvePlaybackWindowSec } from "./loopRender";
import { clearSnapHighlights } from "./snapHighlight";

export type SnapObjectKind = "clip" | "selection" | "cursor";
export type SnapCandidateKind =
    | "grid"
    | "clipStart"
    | "clipEnd"
    | "snapOffset"
    | "sourceStart"
    | "sourceEnd"
    | "selection"
    | "cursor"
    | "sampleRate";

export interface SnapCandidate {
    sec: number;
    kind: SnapCandidateKind;
    /** 候选优先级，数值越小越优先（tie-break 用）。 */
    priority: number;
    clipId?: string;
    trackId?: string;
}

export interface TimelineSnapContext {
    settings: TimelineSnapSettings;
    /** 当前显示网格（工程网格设置）。 */
    grid: GridSize;
    bpm: number;
    beatsPerBar: number;
    tempoMap: TempoMap | null;
    pxPerSec: number;
    clips: readonly ClipInfo[];
    tracks: readonly TrackInfo[];
    selectedClipIds: readonly string[];
    playheadSec: number;
    /** 正在拖动的对象类型。 */
    object: SnapObjectKind;
    /** 拖动起点（用于 snapRelativeToGrid 与 selection 倍数）。 */
    originSec?: number;
    /**
     * 是否把播放光标作为候选。参数块点击分割传 false：分割点不是播放头，
     * 吸到播放头会画出一条与操作无关的竖线。
     */
    includePlayhead?: boolean;
    /** 拖动锚点所在轨道。 */
    anchorTrackId?: string | null;
    /** 从候选集中排除的 clip id（通常是正在移动的 clip 自身）。 */
    excludeClipIds?: ReadonlySet<string>;
    /**
     * 调用方补充的**冻结候选**（坐标按拖动开始时的几何算好，不随预览变化）。
     *
     * 【为什么需要】有的手势会同时移动"候选来源"本身。典型是交叉点抓手：它一次
     * 拖动两侧 clip，而用户真正想对齐的目标正是这两个 clip 的边界（前块的终止位置、
     * 后块的起始位置）。若把这些边界当**实时**候选，拖动就在追自己的尾巴——实测
     * 反向模式：吸附目标随指针一起漂移，最终落点比目标偏 0.14s。因此调用方把这些
     * clip 放进 `excludeClipIds`（排除实时边界），再用本字段给出按拖动起点冻结的
     * 边界；两者共用同一套距离 / 优先级判定与高亮发布。
     */
    extraCandidates?: readonly SnapCandidate[];
    /** 工程采样率；snapToProjectSampleRate 时使用，默认 48000。 */
    projectSampleRate?: number;
    /**
     * 只允许吸附到该区间内的候选（秒，顺序无关）。
     *
     * 【为什么需要】被吸附对象本身可能有**活动范围**。典型是 Clip 的吸附偏移
     * 手柄：它必须留在 Clip 内部（`[clipStart, clipStart + clipLen]`）。若不过滤，
     * 最近的候选可能落在 Clip 之外 —— 吸附会把"落点"算到外面，调用方再把它钳回
     * 边界，于是**高亮线画在 Clip 外、手柄却停在边界**，看起来像"范围外也生效"。
     * 过滤掉范围外候选后，命中即落点，高亮与实际位置一致。
     */
    candidateRangeSec?: { readonly lo: number; readonly hi: number };
}

export interface SnapResult {
    sec: number;
    candidate: SnapCandidate | null;
    distancePx: number;
    snapped: boolean;
}

/** 拖拽移动 Clip 的多源吸附结果。 */
export interface SnapClipMoveResult extends SnapResult {
    /**
     * 命中吸附的被吸附位置：
     * - start = 前缘对齐；
     * - end = 后缘（结束位置）对齐；
     * - snap_offset = Clip 自身吸附偏移点（起点 + snapOffset）对齐。
     */
    edgeSide: "start" | "end" | "snap_offset";
}

/**
 * 拖拽移动 Clip 的吸附：前缘、后缘与**自身吸附偏移点**同时作为被吸附
 * 对象参与候选匹配（对标 REAPER —— 移动 item 时 item 的起点/终点/
 * snap offset 都可吸附），取像素距离更近者；完全平手时按
 * start → snap_offset → end 优先。
 *
 * 返回的 `sec` 恒为调整后的 Clip 起点；`edgeSide` 标识哪个位置命中，
 * 供竖线高亮把被吸附边标记放到正确位置。
 */
export function snapTimelineClipMove(
    ctx: TimelineSnapContext,
    rawStartSec: number,
    clipLengthSec: number,
    clipSnapOffsetSec = 0,
): SnapClipMoveResult {
    const safeLen = Number.isFinite(clipLengthSec) ? Math.max(0, clipLengthSec) : 0;
    const safeOffset = Number.isFinite(clipSnapOffsetSec)
        ? Math.min(Math.max(0, clipSnapOffsetSec), safeLen)
        : 0;

    // 三次探测（前缘 / 偏移点 / 后缘）共用同一份轨道过滤结果：同一 ctx 下
    // 结果恒同，重建只是重复扫描（见 visibleClipsForSnap 的说明）。吸附总
    // 开关关闭时 snapTimelinePosition 内部直接早退，这里也保持惰性——不
    // 为注定早退的探测付一次过滤。
    let sharedVisibleClips: readonly ClipInfo[] | null = null;
    const probe = (rawSec: number): SnapResult => {
        sharedVisibleClips ??= visibleClipsForSnap(ctx);
        return snapTimelinePosition(ctx, rawSec, sharedVisibleClips);
    };

    const candidates: Array<{
        result: SnapResult;
        side: SnapClipMoveResult["edgeSide"];
        shift: number;
    }> = [];
    const startResult = probe(rawStartSec);
    candidates.push({ result: startResult, side: "start", shift: 0 });
    if (safeOffset > 1e-9 && Math.abs(safeOffset - safeLen) > 1e-9) {
        const offsetResult = probe(rawStartSec + safeOffset);
        candidates.push({ result: offsetResult, side: "snap_offset", shift: safeOffset });
    }
    if (safeLen > 1e-9) {
        // 后缘；偏移恰等于长度（两位置重合）时跳过，避免重复候选。
        if (!(safeOffset > 1e-9 && Math.abs(safeOffset - safeLen) <= 1e-9)) {
            const endResult = probe(rawStartSec + safeLen);
            candidates.push({ result: endResult, side: "end", shift: safeLen });
        }
    }

    let best = candidates[0];
    for (const candidate of candidates.slice(1)) {
        const a = candidate.result;
        const b = best.result;
        // 更近者胜出；严格相等保持先入（start > snap_offset > end）。
        if (a.snapped && (!b.snapped || a.distancePx < b.distancePx - 1e-9)) {
            best = candidate;
        }
    }

    return {
        ...best.result,
        sec: best.result.sec - best.shift,
        edgeSide: best.side,
    };
}

export const DEFAULT_PROJECT_SAMPLE_RATE = 48000;

function clampSec(sec: number): number {
    return Number.isFinite(sec) ? Math.max(0, sec) : 0;
}

function snapSpacingGrid(settings: TimelineSnapSettings, grid: GridSize): GridSize {
    return settings.useIndependentSnapSpacing ? settings.snapSpacing : grid;
}

/** 当前生效的吸附步长（拍）。 */
export function snapStepBeats(settings: TimelineSnapSettings, grid: GridSize): number {
    return Math.max(1e-9, gridStepBeats(snapSpacingGrid(settings, grid)));
}

/** 考虑当前缩放后的最小像素间距，返回最终吸附步长（拍）。 */
export function snapStepBeatsForZoom(
    settings: TimelineSnapSettings,
    grid: GridSize,
    bpm: number,
    pxPerSec: number,
    tempoMap: TempoMap | null = null,
    rawSec = 0,
): number {
    let step = snapStepBeats(settings, grid);
    if (!settings.useIndependentSnapSpacing) return step;
    const minPx = Math.max(2, settings.snapSpacingMinPx);
    const effectiveBpm =
        tempoMap && tempoMap.points.length > 0
            ? Math.max(1, tempoMap.points[pointIndexAtSec(tempoMap, rawSec)].bpm)
            : Math.max(1, bpm);
    const secPerBeat = 60 / effectiveBpm;
    let guard = 0;
    while (step * secPerBeat * Math.max(1e-9, pxPerSec) < minPx - 1e-9 && guard < 16) {
        step *= 2;
        guard += 1;
    }
    return step;
}

function swingOffsetSec(bpm: number, stepBeats: number, swingPercent: number): number {
    if (!(swingPercent > 0)) return 0;
    return (swingPercent / 100) * 0.5 * stepBeats * (60 / Math.max(1, bpm));
}

/**
 * 生成 rawSec 附近的 Swing 网格候选（偶数拍在格上，奇数拍按 Swing 偏移）。
 * 返回升序且去重的候选位置。
 */
function swingGridCandidatesAround(
    rawSec: number,
    tempoMap: TempoMap | null,
    stepBeats: number,
    fallbackBpm: number,
    swingPercent: number,
): number[] {
    const safeRaw = clampSec(rawSec);
    const safeStep = Math.max(1e-9, stepBeats);
    const out: number[] = [];

    if (!tempoMap || tempoMap.points.length === 0) {
        const bpm = Math.max(1, fallbackBpm || 120);
        const stepSec = (safeStep * 60) / bpm;
        const center = Math.round(safeRaw / stepSec);
        const swing = swingOffsetSec(bpm, safeStep, swingPercent);
        for (let idx = center - 3; idx <= center + 3; idx += 1) {
            if (idx < 0) continue;
            const sec = idx * stepSec + (idx % 2 === 0 ? 0 : swing);
            out.push(Math.max(0, sec));
        }
    } else {
        const idx = pointIndexAtSec(tempoMap, safeRaw);
        const currentPoint = tempoMap.points[idx];
        const currentBpm = Math.max(1, currentPoint.bpm);
        const currentStepSec = (safeStep * 60) / currentBpm;
        const currentSegStart = currentPoint.positionSec;
        // 接近变化点边界时把上一段最后几个候选也纳入，避免边界处漏掉更近的网格线。
        const segmentIndices =
            idx > 0 && safeRaw - currentSegStart < currentStepSec * 3 ? [idx - 1, idx] : [idx];
        for (const segmentIndex of segmentIndices) {
            const point = tempoMap.points[segmentIndex];
            const bpm = Math.max(1, point.bpm);
            const stepSec = (safeStep * 60) / bpm;
            const swing = swingOffsetSec(bpm, safeStep, swingPercent);
            const segStart = point.positionSec;
            const nextSec =
                segmentIndex + 1 < tempoMap.points.length
                    ? tempoMap.points[segmentIndex + 1].positionSec
                    : Number.POSITIVE_INFINITY;
            const localStep = Math.round((safeRaw - segStart) / stepSec);
            for (let k = localStep - 3; k <= localStep + 3; k += 1) {
                if (k < 0) continue;
                const sec = segStart + k * stepSec + (k % 2 === 0 ? 0 : swing);
                if (sec > nextSec + 1e-6) break;
                out.push(Math.max(0, sec));
            }
            // 段起点与下一段起点永远都是合法候选。
            out.push(segStart);
            if (Number.isFinite(nextSec)) out.push(nextSec);
        }
    }

    out.sort((a, b) => a - b);
    const deduped: number[] = [];
    for (const sec of out) {
        if (deduped.length === 0 || Math.abs(deduped[deduped.length - 1] - sec) > 1e-9) {
            deduped.push(sec);
        }
    }
    return deduped;
}

/** 吸附到（可选 Swing）网格；关闭 Swing 时等价于普通网格对齐。 */
export function snapToConfiguredGrid(
    rawSec: number,
    tempoMap: TempoMap | null,
    stepBeats: number,
    fallbackBpm: number,
    settings: Pick<TimelineSnapSettings, "swingEnabled" | "swingPercent">,
): number {
    if (!settings.swingEnabled || settings.swingPercent <= 0) {
        return snapSecToTempoGrid(rawSec, tempoMap, stepBeats, fallbackBpm);
    }
    const candidates = swingGridCandidatesAround(
        rawSec,
        tempoMap,
        stepBeats,
        fallbackBpm,
        settings.swingPercent,
    );
    let best = candidates[0] ?? Math.max(0, rawSec);
    let bestDelta = Math.abs(best - rawSec);
    for (const sec of candidates) {
        const delta = Math.abs(sec - rawSec);
        if (delta < bestDelta - 1e-9) {
            best = sec;
            bestDelta = delta;
        }
    }
    return best;
}

/**
 * 网格候选（含 Swing）。`rawSec` 附近 ±3 个周期。
 */
function collectGridCandidates(ctx: TimelineSnapContext, rawSec: number): SnapCandidate[] {
    const { settings } = ctx;
    if (!settings.gridVisible && settings.snapFollowsGridVisibility) return [];
    const step = snapStepBeatsForZoom(
        settings,
        ctx.grid,
        ctx.bpm,
        ctx.pxPerSec,
        ctx.tempoMap,
        rawSec,
    );
    const positions = swingGridCandidatesAround(
        rawSec,
        ctx.tempoMap,
        step,
        ctx.bpm,
        settings.swingEnabled ? settings.swingPercent : 0,
    );
    const originOffset = settings.snapRelativeToGrid
        ? ctx.originSec != null
            ? ctx.originSec -
              snapToConfiguredGrid(ctx.originSec, ctx.tempoMap, step, ctx.bpm, settings)
            : 0
        : 0;
    const out: SnapCandidate[] = [];
    for (const sec of positions) {
        const shifted = clampSec(sec + originOffset);
        if (out.some((c) => Math.abs(c.sec - shifted) < 1e-9)) continue;
        out.push({ sec: shifted, kind: "grid", priority: 10 });
    }
    return out;
}

/**
 * Clip 吸附偏移（snap offset）在时间线上的绝对位置。
 *
 * SnapOffset 是 Clip 自身的显式属性：相对 Clip 起点的偏移（秒），
 * 默认 0（= 与 Clip 起点重合）；与倒放无关 —— 倒放时它依然标记
 * "距 Clip 起点偏移 X" 的位置。对标 REAPER / VEGAS 的 item snap offset。
 */
export function clipSnapOffsetSec(clip: Pick<ClipInfo, "startSec" | "snapOffsetSec">): number {
    const offset = Number(clip.snapOffsetSec);
    return clampSec(Number(clip.startSec) + (Number.isFinite(offset) ? Math.max(0, offset) : 0));
}

/** 轨道 id → 下标（与 `Array.findIndex` 同语义：重复 id 取首次出现）。 */
function buildTrackIndex(tracks: readonly TrackInfo[]): Map<string, number> {
    const index = new Map<string, number>();
    for (let i = 0; i < tracks.length; i += 1) {
        if (!index.has(tracks[i].id)) index.set(tracks[i].id, i);
    }
    return index;
}

function clipTrackDistance(
    ctx: TimelineSnapContext,
    clip: ClipInfo,
    trackIndex: Map<string, number>,
    anchorIndex: number,
): number {
    if (ctx.anchorTrackId == null) return 0;
    const b = trackIndex.get(clip.trackId);
    if (anchorIndex < 0 || b === undefined) return Number.POSITIVE_INFINITY;
    return Math.abs(anchorIndex - b);
}

/**
 * 轨道距离过滤后的可见 clip 列表（供各候选组共用）。
 *
 * 【为什么把轨道索引提出来】`snapAcrossTracks` 默认开启，于是每个 clip 都要
 * 按轨道距离过滤；此前每个 clip 各做两次 `findIndex`（锚点轨道是**循环不变量**，
 * 却每 clip 重算一次）。索引与锚点下标一次算好，候选结果也由调用方共用一份。
 *
 * 【为什么还要共用过滤结果本身】`snapTimelineClipMove` 每次指针移动最多调用
 * 3 次 `snapTimelinePosition`，每次又会调用本函数一次 —— 同一 ctx 的过滤结果
 * 恒同，重复的只是整套索引重建 + 全 clip 扫描。clip-move 路径因此把结果算一次
 * 后经 `precomputedVisibleClips` 传入三次探测。
 */
function visibleClipsForSnap(ctx: TimelineSnapContext): ClipInfo[] {
    const excluded = ctx.excludeClipIds ?? new Set<string>();
    const trackIndex = buildTrackIndex(ctx.tracks);
    const anchorIndex = ctx.anchorTrackId == null ? -1 : (trackIndex.get(ctx.anchorTrackId) ?? -1);
    const out: ClipInfo[] = [];
    for (const clip of ctx.clips) {
        if (excluded.has(clip.id)) continue;
        if (!settings_gateAcrossTracks(ctx, clip, trackIndex, anchorIndex)) continue;
        out.push(clip);
    }
    return out;
}

function settings_gateAcrossTracks(
    ctx: TimelineSnapContext,
    clip: ClipInfo,
    trackIndex: Map<string, number>,
    anchorIndex: number,
): boolean {
    if (ctx.settings.snapAcrossTracks) {
        const distance = clipTrackDistance(ctx, clip, trackIndex, anchorIndex);
        return distance <= ctx.settings.snapTrackDistance;
    }
    return clip.trackId === (ctx.anchorTrackId ?? clip.trackId);
}

/** "吸附到选择/标记/光标"族：其他（或已选）Clip 的起点候选。 */
function addSelectionCandidates(
    ctx: TimelineSnapContext,
    out: SnapCandidate[],
    visibleClips: readonly ClipInfo[],
    opts: { includeSelection?: boolean; excludeSelected?: boolean },
) {
    const selectedSet = new Set(ctx.selectedClipIds);
    for (const clip of visibleClips) {
        const isSelected = selectedSet.has(clip.id);
        if (opts.excludeSelected && isSelected) continue;
        if (opts.includeSelection && !isSelected) {
            out.push({
                sec: clampSec(clip.startSec),
                kind: "selection",
                priority: 30,
                clipId: clip.id,
                trackId: clip.trackId,
            });
        }
    }
}

/**
 * "Clip 边缘 / 内容起点 / 源素材首尾"三组独立目标候选。
 *
 * 源素材首尾的投影按**消费方向**取窗口模型（与 loopRender /
 * WaveformTrackCanvas 的边界标记同一套公式）：
 *   正放 t(source=b) = startSec + (b − winStart) / rate
 *   倒放 t(source=b) = startSec + (winEnd  − b) / rate
 * Loop Clip 的媒体边界呈 mod-D 等差回绕族 —— 取 clip 内的前两个回绕点。
 * 投影落在 clip 可见范围之外的候选不生成（避免幻影目标）。
 */
function addClipEdgeCandidates(
    ctx: TimelineSnapContext,
    out: SnapCandidate[],
    visibleClips: readonly ClipInfo[],
) {
    const { settings } = ctx;
    for (const clip of visibleClips) {
        if (settings.snapClipEdges) {
            out.push({
                sec: clampSec(clip.startSec),
                kind: "clipStart",
                priority: 20,
                clipId: clip.id,
                trackId: clip.trackId,
            });
            out.push({
                sec: clampSec(clip.startSec + Math.max(0, clip.lengthSec)),
                kind: "clipEnd",
                priority: 21,
                clipId: clip.id,
                trackId: clip.trackId,
            });
        }
        if (settings.snapClipSnapOffset) {
            // 显式 SnapOffset（相对 Clip 起点的偏移）。为 0 时与 clipStart
            // 候选完全重合，跳过以免冗余；非 0 时是独立吸附目标。
            // 越界偏移（offset > length）不生成候选：该点在屏幕上不可见，
            // 吸附到它会表现为"吸向空处"（幻影目标）。
            const offset = Number(clip.snapOffsetSec);
            const lengthSecRaw = Math.max(0, Number(clip.lengthSec) || 0);
            if (Number.isFinite(offset) && offset > 1e-9 && offset <= lengthSecRaw + 1e-6) {
                out.push({
                    sec: clipSnapOffsetSec(clip),
                    kind: "snapOffset",
                    priority: 22,
                    clipId: clip.id,
                    trackId: clip.trackId,
                });
            }
        }
        if (!settings.snapClipsToSourceMedia) continue;

        const rateRaw = Number(clip.playbackRate);
        const rate = Number.isFinite(rateRaw) && rateRaw > 1e-6 ? rateRaw : 1;
        const startSec = Number(clip.startSec) || 0;
        const lengthSec = Math.max(0, Number(clip.lengthSec) || 0);
        const windowArgs = {
            loopEnabled: Boolean(clip.loopEnabled),
            reversed: Boolean(clip.reversed),
            sourceStartSec: Number(clip.sourceStartSec) || 0,
            playbackRate: rate,
            lengthSec,
            sourceEndSec: Number(clip.sourceEndSec ?? clip.durationSec ?? 0) || 0,
        };
        const { winStartSec, winEndSec } = resolvePlaybackWindowSec(windowArgs);
        // 内容时长：frames/采样率精确链优先，durationSec 兜底，纯 MIDI
        // 回退音符内容范围（与后端 clip_source_media_duration_sec 一致）。
        // 未知时正放/倒放只保留 s=0 候选，Loop 无法确定周期则整体跳过。
        const mediaDur = resolveClipContentDurationSec({
            sourcePath: clip.sourcePath,
            midiNoteData: clip.midiNoteData ?? null,
            midiTakeNoteData: clip.midiTakeNoteData ?? null,
            midiTakeLengthSec: clip.midiTakeLengthSec,
            durationFrames: clip.durationFrames,
            sourceSampleRate: clip.sourceSampleRate,
            durationSec: clip.durationSec,
        });

        /** 把源坐标 b 投影为时间线秒；仅保留落在 clip 范围内的目标。 */
        const pushProjected = (b: number, kind: SnapCandidateKind) => {
            const sec = clip.reversed
                ? startSec + (winEndSec - b) / rate
                : startSec + (b - winStartSec) / rate;
            if (!Number.isFinite(sec)) return;
            if (sec < startSec - 1e-6 || sec > startSec + lengthSec + 1e-6) return;
            out.push({
                sec: clampSec(sec),
                kind,
                priority: 24,
                clipId: clip.id,
                trackId: clip.trackId,
            });
        };

        if (!clip.loopEnabled) {
            pushProjected(0, "sourceStart");
            if (mediaDur != null && mediaDur > 1e-9) pushProjected(mediaDur, "sourceEnd");
        } else {
            if (mediaDur == null || !(mediaDur > 1e-9)) continue;
            // 回绕点相位：正放锚点 ss（t·r ≡ −ss mod D）、倒放锚点
            // min(se, D)（t·r ≡ +φ mod D，与引擎/波形标记的锚点约定一致）；
            // b∈{0,D} 两边界投影到同一 mod-D 相位族。
            const anchorSrc = clip.reversed ? Math.min(winEndSec, mediaDur) : winStartSec;
            const firstWrapLocal =
                (clip.reversed ? modEuclid(anchorSrc, mediaDur) : modEuclid(-anchorSrc, mediaDur)) /
                rate;
            for (let k = 0; k <= 1; k += 1) {
                const sec = startSec + firstWrapLocal + k * (mediaDur / rate);
                if (sec < startSec - 1e-6 || sec > startSec + lengthSec + 1e-6) continue;
                out.push({
                    sec,
                    kind: k === 0 ? "sourceStart" : "sourceEnd",
                    priority: 24,
                    clipId: clip.id,
                    trackId: clip.trackId,
                });
            }
        }
    }
}

function collectSampleRateCandidates(ctx: TimelineSnapContext, rawSec: number): SnapCandidate[] {
    if (!ctx.settings.snapToProjectSampleRate) return [];
    const rate = Math.max(1, ctx.projectSampleRate ?? DEFAULT_PROJECT_SAMPLE_RATE);
    const step = 1 / rate;
    const lo = Math.floor(rawSec / step) * step;
    const hi = Math.ceil(rawSec / step) * step;
    return [
        { sec: clampSec(lo), kind: "sampleRate", priority: 40 },
        { sec: clampSec(hi), kind: "sampleRate", priority: 40 },
    ];
}

/**
 * 把调用方补充的**冻结候选**并入候选集（坐标现钳制一次，见 `extraCandidates` 说明）。
 */
function pushExtraCandidates(ctx: TimelineSnapContext, out: SnapCandidate[]): void {
    const extra = ctx.extraCandidates;
    if (extra === undefined || extra.length === 0) return;
    for (const candidate of extra) {
        out.push({ ...candidate, sec: clampSec(candidate.sec) });
    }
}

/**
 * 计算 rawSec 的吸附结果。
 *
 * @param precomputedVisibleClips 调用方预计算的轨道过滤结果（同一 ctx 的
 *        多次探测共用一份，见 `visibleClipsForSnap` 的说明）；缺省时内部
 *        现算。传入的列表必须与 `visibleClipsForSnap(ctx)` 的结果一致——
 *        即同一 ctx、未变更 tracks/clips/settings 的快照。
 */
export function snapTimelinePosition(
    ctx: TimelineSnapContext,
    rawSec: number,
    precomputedVisibleClips?: readonly ClipInfo[],
): SnapResult {
    const settings = ctx.settings;
    const safeRaw = clampSec(rawSec);
    if (!settings.enabled) {
        return { sec: safeRaw, candidate: null, distancePx: 0, snapped: false };
    }

    let candidates: SnapCandidate[] = [];

    // 轨道过滤后的可见 clip 一次算好，选择族与 Clip 边缘族共用（两族候选顺序
    // 都来自同一个 `ctx.clips` 过滤结果，合并后与各自独立过滤逐项一致）。
    const visibleClips = precomputedVisibleClips ?? visibleClipsForSnap(ctx);

    // ── 网格候选 ──
    const wantsGrid =
        (ctx.object === "clip" && settings.snapClipsToGrid) ||
        (ctx.object === "selection" && settings.snapSelectionToGrid) ||
        (ctx.object === "cursor" && settings.snapCursorToGrid);
    let gridCandidates = wantsGrid ? collectGridCandidates(ctx, safeRaw) : [];
    candidates.push(...gridCandidates);

    // ── 选择 / 标记 / 光标 ──
    const wantsSelMarkerCursor =
        (ctx.object === "clip" && settings.snapClipsToSelectionMarkersCursor) ||
        (ctx.object === "selection" && settings.snapSelectionToSelectionMarkersCursor) ||
        (ctx.object === "cursor" && settings.snapCursorToSelectionMarkersCursor);
    if (wantsSelMarkerCursor) {
        addSelectionCandidates(ctx, candidates, visibleClips, {
            includeSelection: ctx.object !== "selection",
            excludeSelected: ctx.object === "selection",
        });
        if (ctx.object !== "cursor" && ctx.includePlayhead !== false) {
            candidates.push({ sec: clampSec(ctx.playheadSec), kind: "cursor", priority: 5 });
        }
    }

    // ── Clip 边缘 / 内容起点 / 源素材首尾 ──
    // 三组各自独立的目标开关，不隶属于"选择/标记/光标"族：
    // 任意拖动对象在对应开关开启时都可吸附到这些候选。
    addClipEdgeCandidates(ctx, candidates, visibleClips);
    pushExtraCandidates(ctx, candidates);

    candidates.push(...collectSampleRateCandidates(ctx, safeRaw));

    if (ctx.object === "selection" && settings.forceSelectionsToMultiples) {
        const multiple = gridStepBeats(settings.selectionMultiple);
        const origin = ctx.originSec ?? 0;
        const originGrid = snapToConfiguredGrid(origin, ctx.tempoMap, multiple, ctx.bpm, {
            swingEnabled: false,
            swingPercent: 0,
        });
        const offset = origin - originGrid;
        const snapped =
            snapToConfiguredGrid(safeRaw - offset, ctx.tempoMap, multiple, ctx.bpm, {
                swingEnabled: false,
                swingPercent: 0,
            }) + offset;
        candidates.push({ sec: clampSec(snapped), kind: "grid", priority: 15 });
    }

    // ── 候选范围过滤（在"激进模式"与距离判定之前统一生效）──
    // 见 `candidateRangeSec` 的说明：范围外的候选不参与吸附，保证"命中即落点"。
    if (ctx.candidateRangeSec !== undefined) {
        const lo = Math.min(ctx.candidateRangeSec.lo, ctx.candidateRangeSec.hi) - 1e-9;
        const hi = Math.max(ctx.candidateRangeSec.lo, ctx.candidateRangeSec.hi) + 1e-9;
        const inRange = (candidate: SnapCandidate): boolean =>
            candidate.sec >= lo && candidate.sec <= hi;
        candidates = candidates.filter(inRange);
        gridCandidates = gridCandidates.filter(inRange);
    }

    if (candidates.length === 0) {
        return { sec: safeRaw, candidate: null, distancePx: 0, snapped: false };
    }

    // 激进模式：任意距离吸附网格。
    if (settings.snapToGridAnyDistance && gridCandidates.length > 0) {
        let best = gridCandidates[0];
        for (const candidate of gridCandidates) {
            if (Math.abs(candidate.sec - safeRaw) < Math.abs(best.sec - safeRaw) - 1e-9) {
                best = candidate;
            }
        }
        return {
            sec: best.sec,
            candidate: best,
            distancePx: Math.abs(best.sec - safeRaw) * Math.max(1e-9, ctx.pxPerSec),
            snapped: true,
        };
    }

    const thresholdSec = settings.snapDistancePx / Math.max(1e-9, ctx.pxPerSec);
    let best: SnapCandidate | null = null;
    let bestDistance = Number.POSITIVE_INFINITY;
    for (const candidate of candidates) {
        const distance = Math.abs(candidate.sec - safeRaw);
        if (distance > thresholdSec + 1e-12) continue;
        if (
            distance < bestDistance - 1e-12 ||
            (Math.abs(distance - bestDistance) <= 1e-12 &&
                candidate.priority < (best?.priority ?? Infinity))
        ) {
            best = candidate;
            bestDistance = distance;
        }
    }

    if (!best) {
        return {
            sec: safeRaw,
            candidate: null,
            distancePx: thresholdSec * Math.max(1e-9, ctx.pxPerSec),
            snapped: false,
        };
    }

    return {
        sec: best.sec,
        candidate: best,
        distancePx: bestDistance * Math.max(1e-9, ctx.pxPerSec),
        snapped: true,
    };
}

/**
 * 将全部 clips 对齐到当前 Swing 网格（“Adjust all items when changing swing”）。
 * 返回 clipId → startSec 更新表。
 */
export function alignClipsToSwingGrid(args: {
    clips: readonly ClipInfo[];
    settings: TimelineSnapSettings;
    grid: GridSize;
    tempoMap: TempoMap | null;
    bpm: number;
}): Record<string, number> {
    const step = snapStepBeats(args.settings, args.grid);
    const updates: Record<string, number> = {};
    for (const clip of args.clips) {
        const next = snapToConfiguredGrid(
            clip.startSec,
            args.tempoMap,
            step,
            args.bpm,
            args.settings,
        );
        if (Math.abs(next - clip.startSec) > 1e-9) {
            updates[clip.id] = next;
        }
    }
    return updates;
}

// ── "拖动时切换吸附"（modifier.clipNoSnap）────────────────────────────

/**
 * "拖动时切换吸附"语义：修饰键按住时把吸附总开关临时取反。
 *   总开关开 + 修饰键 → 不吸附；总开关关 + 修饰键 → 吸附。
 */
export function computeEffectiveSnap(snapEnabled: boolean, toggleModifierActive: boolean): boolean {
    return toggleModifierActive ? !snapEnabled : snapEnabled;
}

// ── 吸附手势登记（带主人）──
//
// 拖拽期间工具条上的"吸附"按钮要临时翻转高亮。登记表按**主人**分域：时间轴与
// MIDI 编辑器各自有自己的一次拖拽，两边的按钮各自跟随自己那一次。
//
// 【为什么必须分域】不分域时，MIDI 的手势结束会把深度降到 0，于是顺手清掉
// **时间轴**的吸附竖线高亮 —— 用户正在时间轴上拖着片段，MIDI 面板里恰好松了一次
// 手，高亮就没了。反过来也一样。这是"瞬态没有主人"的典型症状（I24）。

/** 谁在拖。 */
export type SnapGestureOwner = "timeline" | "midi";

const snapGestureDepth: Record<SnapGestureOwner, number> = { timeline: 0, midi: 0 };
const snapGestureListeners = new Set<() => void>();

function emitSnapGestureChange(): void {
    for (const listener of snapGestureListeners) listener();
}

/** 一次吸附感知的拖拽开始（默认时间轴，既有调用点一行不改）。 */
export function beginSnapGesture(owner: SnapGestureOwner = "timeline"): void {
    snapGestureDepth[owner] += 1;
    emitSnapGestureChange();
}

/** 一次吸附感知的拖拽结束。 */
export function endSnapGesture(owner: SnapGestureOwner = "timeline"): void {
    snapGestureDepth[owner] = Math.max(0, snapGestureDepth[owner] - 1);
    /*
     * 时间轴深度归零 = 时间轴上所有吸附感知的拖拽都已结束：清空吸附竖线高亮，
     * 保证任何路径（含异常卸载）都不会残留上一手势的高亮。
     *
     * 【为什么 MIDI 不清】那组高亮是**时间轴**的全局组，MIDI 没有第二份；
     * MIDI 的手势结束去清它，等于替别人擦桌子。
     */
    if (owner === "timeline" && snapGestureDepth.timeline === 0) {
        clearSnapHighlights();
    }
    emitSnapGestureChange();
}

/** 这个主人是否有吸附感知的拖拽手势进行中（默认时间轴）。 */
export function isSnapGestureActive(owner: SnapGestureOwner = "timeline"): boolean {
    return snapGestureDepth[owner] > 0;
}

/**
 * 订阅手势状态变化；返回取消订阅函数。
 *
 * 【为什么订阅不按主人过滤】通知的语义是"某个主人的深度变了"，读者自己用
 * `isSnapGestureActive(owner)` 问"是不是我"。按主人过滤只会让订阅方多背一份
 * 账，而多收到一次无害通知的代价是零。
 */
export function subscribeSnapGesture(listener: () => void): () => void {
    snapGestureListeners.add(listener);
    return () => {
        snapGestureListeners.delete(listener);
    };
}
