/**
 * Take lane 的**唯一投影**：一条 lane 一份几何 + 一份内容身份。
 *
 * # 为什么需要它
 *
 * "展开全部 Take"之后，同一条 Clip 的 lane 会被三个消费者各读一遍：
 *
 * | 消费者 | 它要什么 |
 * |---|---|
 * | `TimelineWaveformSurface`（WebGL） | 音频 lane 的波形场景 clip |
 * | `timelineCanvasModel`（Canvas2D） | MIDI lane 的音符预览 / 音高折线 |
 * | 点击命中 | lane 的 top / height |
 *
 * 三个消费者各自 `for (const take of clip.takes)` 是最容易分叉的形状：一个
 * 用 `take.playbackRate`、另一个用 `clipRate × takeRate`；一个过滤 MIDI、
 * 另一个不过滤 —— 于是"同一排 lane"的上下边界与横向比例各不相同。
 *
 * 这里只做**一次**分类：哪条 lane 是音频、哪条是 MIDI、各自的消费窗口是什么、
 * 谁是非活跃。像素级的预览（音符块 / 波形顶点）仍由各自的消费者生成，但它们
 * 拿到的是同一份 lane 与同一个窗口。
 *
 * `takeLanes.ts` 现在只是本模块的转发层（保留旧 import 路径）。
 */
import { clipTakeWaveformGain, clipWaveformGain } from "./clipGain";
import type { ClipInfo } from "../../../features/session/sessionTypes";
import type { MidiClipBoundary } from "../midiEditor/midiItemTarget";
import { projectClipForTake } from "../midiEditor/midiEditorTarget";
import {
    resolveTakeContentKind,
    takeMidiNotes,
    type TakeContentKind,
} from "../../../utils/takeContentKind";
import type { WaveformSceneClip } from "../../../waveform/sceneBuilder";

export interface TakeLaneLayout {
    takeId: string;
    index: number;
    count: number;
    /** 相对 Clip body 顶部的像素位置 */
    top: number;
    height: number;
    inactive: boolean;
}

export const MIN_TAKE_LANE_HEIGHT_PX = 14;

/*
 * 音频 Take 判据统一在 `utils/takeContentKind`（`resolveTakeContentKind === "audio"`）。
 *
 * 【为什么不看 `sourcePath`】插件里的 Take 由宿主枚举得到，**从不携带** `sourcePath`
 * （PCM 只能经 ARA 授权取得，见后端 `present_host_inventory` 的安全不变式）。用
 * `sourcePath` 当判据会让插件里的多 Take item 一条 lane 都展不开 —— 而"这个 item 有
 * 3 个 take、哪个是 active、哪个倒放"恰恰是宿主已经告诉我们、用户最想看到的信息。
 */

/**
 * 计算一个 Clip 的全部 Take lane；空间不足或非多 Take 时返回 null。
 *
 * 【为什么含 MIDI Take】lane 是"这条 Clip 里有哪些 Take"的结构，不是"哪些
 * Take 有波形"的投影。MIDI Take 与音频 Take 是平级的 —— 过滤掉它会让含 MIDI
 * 的多 Take Clip 退化成单 Take，用户永远看不到其余 Take。
 */
export function resolveTakeLaneLayouts(
    clip: ClipInfo,
    showAllTakes: boolean,
    bodyHeightPx: number,
): TakeLaneLayout[] | null {
    if (!showAllTakes) return null;
    const takes = clip.takes ?? [];
    if (takes.length <= 1) return null;
    if (takes.length * MIN_TAKE_LANE_HEIGHT_PX > bodyHeightPx + 1e-6) return null;

    /*
     * **所有 lane 等高**（I406）。
     *
     * 旧实现把最后一条拉高到 body 底部。视觉上"填满了"，代价是**同一音高在
     * 不同 lane 落在不同 y** —— 因为音高轴是按 lane 高度归一化的，而 lane 高度
     * 不等。混合 Take 的 Clip 上，用户看到的正是"MIDI 音符与音频波形对不上"。
     *
     * 除不尽时余数留在 body 底部作为空白：空白是诚实的，错位不是。
     */
    const laneHeight = Math.max(MIN_TAKE_LANE_HEIGHT_PX, Math.floor(bodyHeightPx / takes.length));
    return takes.map((take, index) => ({
        takeId: take.id,
        index,
        count: takes.length,
        top: index * laneHeight,
        height: laneHeight,
        inactive: take.id !== clip.activeTakeId,
    }));
}

/** 一条 lane 的内容投影。 */
export interface TakeLaneProjection {
    readonly takeId: string;
    readonly index: number;
    readonly count: number;
    /** lane 顶部（相对 Clip body 顶部，CSS px）。 */
    readonly topPx: number;
    /** lane 高度（CSS px）：**所有 lane 相等**。 */
    readonly heightPx: number;
    readonly inactive: boolean;
    readonly contentKind: TakeContentKind;
    /**
     * 这条 lane 的消费窗口：速率已合成 `clipRate × takeRate`。
     *
     * 波形面与 MIDI 预览都读它，因此"Clip 拉伸 2×"在两种 lane 上是同一个缩放。
     */
    readonly boundary: MidiClipBoundary;
    /** 音频 lane 的波形源；MIDI lane 为 null。 */
    readonly sourcePath: string | null;
    /** 这条 lane 的音符（MIDI lane 才有内容；音频 lane 为空）。 */
    readonly notes: ReturnType<typeof takeMidiNotes>;
}

/**
 * 展开全部 Take 时，把 Clip 投影成逐 lane 的内容描述。
 *
 * @returns 未展开 / 单 Take / 行高放不下时为 null（调用方回退整块 body 预览）。
 */
export function resolveTakeLaneProjections(args: {
    readonly clip: ClipInfo;
    readonly showAllTakes: boolean;
    readonly bodyHeightPx: number;
}): TakeLaneProjection[] | null {
    const layouts = resolveTakeLaneLayouts(args.clip, args.showAllTakes, args.bodyHeightPx);
    if (layouts === null) return null;
    const takes = args.clip.takes ?? [];
    const projections: TakeLaneProjection[] = [];
    for (const [index, take] of takes.entries()) {
        const layout = layouts[index];
        if (layout === undefined) continue;
        const contentKind = resolveTakeContentKind(take);
        projections.push({
            takeId: take.id,
            index: layout.index,
            count: layout.count,
            topPx: layout.top,
            heightPx: layout.height,
            inactive: layout.inactive,
            contentKind,
            boundary: projectClipForTake(args.clip, take),
            sourcePath: contentKind === "audio" ? (take.sourcePath ?? null) : null,
            notes: contentKind === "audio" ? [] : takeMidiNotes(take),
        });
    }
    return projections.length > 0 ? projections : null;
}

/** 根据事件相对 Clip body 的本地 Y 坐标命中 inactive take。 */
export function hitInactiveTakeLane(
    clip: ClipInfo,
    showAllTakes: boolean,
    bodyHeightPx: number,
    localY: number,
): TakeLaneLayout | null {
    const lanes = resolveTakeLaneLayouts(clip, showAllTakes, bodyHeightPx);
    if (!lanes) return null;
    // 负值来自 Clip 头部/边框区域（body 上方），不得映射进 lane 0 ——
    // 否则点击头部空白会误触 inactive take 切换。
    if (!(localY >= 0)) return null;
    // 半开区间 [top, top+height)：±1px 双侧容差会让相邻 lane 边界处
    // 同时命中两个区间，find() 恒取上面的 lane，与视觉分界线不符。
    const clampedY = Math.min(bodyHeightPx - 1e-6, localY);
    const lane = lanes.find(
        (entry) => entry.inactive && clampedY >= entry.top && clampedY < entry.top + entry.height,
    );
    return lane ?? null;
}

/** Clip → 共享波形场景 clip（active-take 投影）；无音频源路径返回 null。 */
export function clipToSceneClip(clip: ClipInfo): WaveformSceneClip | null {
    if (!clip.sourcePath) return null;
    return sceneClipProjection(clip, clip.sourcePath);
}

/** active/inactive take共用clip淡化定义，原始宿主轴仅透传到UI场景。 */
function sceneClipProjection(clip: ClipInfo, sourcePath: string): WaveformSceneClip {
    return {
        id: clip.id,
        sourcePath,
        startSec: clip.startSec,
        lengthSec: clip.lengthSec,
        sourceStartSec: clip.sourceStartSec,
        sourceEndSec: clip.sourceEndSec,
        durationSec: clip.durationSec,
        durationFrames: clip.durationFrames,
        sourceSampleRate: clip.sourceSampleRate,
        playbackRate: clip.playbackRate,
        reversed: clip.reversed,
        loopEnabled: clip.loopEnabled,
        amplitudeGain: clipWaveformGain(clip),
        muted: clip.muted,
        fadeInSec: clip.fadeInSec,
        hostFades: clip.hostFades,
        fadeOutSec: clip.fadeOutSec,
        autoFadeInSec: clip.autoFadeInSec,
        autoFadeOutSec: clip.autoFadeOutSec,
        fadeInShape: Number.isFinite(clip.fadeInShape) ? clip.fadeInShape : 0,
        fadeInDir: clip.fadeInDir ?? 0,
        fadeOutShape: Number.isFinite(clip.fadeOutShape) ? clip.fadeOutShape : 0,
        fadeOutDir: clip.fadeOutDir ?? 0,
        channelMode: clip.channelMode ?? 0,
        sourceChannels: clip.sourceChannels ?? 0,
    };
}

/**
 * 把多 Take Clip 展开为每个**音频** Take 一个场景 clip。
 *
 * 场景 clip 只产出有波形源的音频 lane，因此混合 Take 的 Clip 里音频波形仍与
 * MIDI 音符预览逐 lane 对齐。开关关闭、单 Take 或行波形带放不下全部 lane 时
 * 返回 null，调用方回退为单 active-take 投影渲染。
 *
 * 播放倍率、源窗口、方向、Loop 全部来自 `TakeLaneProjection.boundary` ——
 * 与 MIDI lane 的预览**同一个投影函数**（`projectClipForTake`）。合成 id
 * （`clip::take::takeId`）使 lane 不命中 leadingOverlap 高亮表。
 */
export function expandClipToTakeSceneClips(
    clip: ClipInfo,
    showAllTakes: boolean,
    bodyHeightPx: number,
): WaveformSceneClip[] | null {
    const lanes = resolveTakeLaneProjections({ clip, showAllTakes, bodyHeightPx });
    if (lanes === null) return null;
    const takes = clip.takes ?? [];
    const expanded: WaveformSceneClip[] = [];
    for (const lane of lanes) {
        if (lane.contentKind !== "audio" || !lane.sourcePath) continue;
        const take = takes.find((entry) => entry.id === lane.takeId);
        if (!take) continue;
        const rate = Number(lane.boundary.playbackRate) || 1;
        expanded.push({
            ...sceneClipProjection(clip, lane.sourcePath),
            id: `${clip.id}::take::${lane.takeId}`,
            durationSec: take.durationSec,
            durationFrames: take.durationFrames,
            sourceSampleRate: take.sourceSampleRate,
            amplitudeGain: clipTakeWaveformGain(clip, take.gain),
            sourceStartSec: lane.boundary.sourceStartSec ?? 0,
            sourceEndSec: lane.boundary.sourceEndSec ?? 0,
            playbackRate: Number.isFinite(rate) && rate > 0.1 ? Math.min(10, rate) : 1,
            reversed: lane.boundary.reversed ?? false,
            loopEnabled: lane.boundary.loopEnabled ?? false,
            channelMode: take.channelMode ?? 0,
            sourceChannels: take.sourceChannels ?? 0,
            laneTopPx: lane.topPx,
            laneHeightPx: lane.heightPx,
            inactive: lane.inactive,
        });
    }
    return expanded.length > 0 ? expanded : null;
}
