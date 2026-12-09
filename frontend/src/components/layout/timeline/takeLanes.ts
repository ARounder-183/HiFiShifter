// 原/插件共享take波形投影；宿主淡化元数据只影响UI，不能重复处理声音。
import { clipTakeWaveformGain, clipWaveformGain } from "./clipGain";
import type { ClipInfo, ClipTakeInfo } from "../../../features/session/sessionTypes";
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

/**
 * 音频 Take 判据：没有音符内容即为音频。
 *
 * 【为什么不看 `sourcePath`】插件里的 Take 由宿主枚举得到，**从不携带** `sourcePath`
 * （PCM 只能经 ARA 授权取得，见后端 `present_host_inventory` 的安全不变式）。用
 * `sourcePath` 当判据会让插件里的多 Take item 一条 lane 都展不开 —— 而"这个 item 有
 * 3 个 take、哪个是 active、哪个倒放"恰恰是宿主已经告诉我们、用户最想看到的信息。
 *
 * 音符判据同时覆盖 `midiNoteData`（旧音高参考镜像）与 `midiTakeNoteData`（新 MIDI Take），
 * 并显式拒绝带 MIDI 角色/内容长度的空 take；空 MIDI item 不能退化成音频 lane。
 */
function isAudioTake(take: ClipTakeInfo): boolean {
    return (
        take.midiContentKind !== "pitch_reference" &&
        take.midiContentKind !== "midi_take" &&
        (!take.midiNoteData || take.midiNoteData.length === 0) &&
        (!take.midiTakeNoteData || take.midiTakeNoteData.length === 0) &&
        (take.midiTakeLengthSec ?? 0) <= 1e-9
    );
}

/**
 * 计算一个 Clip 的全部 Take lane；空间不足或非多 Take 时返回 null。
 *
 * 【为什么含 MIDI Take】lane 是"这条 Clip 里有哪些 Take"的结构，不是"哪些
 * Take 有波形"的投影。MIDI Take 与音频 Take 是平级的 —— 过滤掉它会让含 MIDI
 * 的多 Take Clip 退化成单 Take，用户永远看不到其余 Take。音频 Take 的波形与
 * MIDI Take 的音符预览各自消费同一份 lane 几何（见本文件底部与
 * `timelineCanvasModel`）。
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

    const laneHeight = Math.max(MIN_TAKE_LANE_HEIGHT_PX, Math.floor(bodyHeightPx / takes.length));
    return takes.map((take, index) => ({
        takeId: take.id,
        index,
        count: takes.length,
        top: index * laneHeight,
        height:
            index === takes.length - 1
                ? Math.max(MIN_TAKE_LANE_HEIGHT_PX, bodyHeightPx - index * laneHeight)
                : laneHeight,
        inactive: take.id !== clip.activeTakeId,
    }));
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
 * 把多 Take Clip 展开为每个**音频** Take 一个场景 clip：lane 布局覆盖全部
 * Take（含 MIDI），场景 clip 只产出有波形源的音频 lane，因此混合 Take 的
 * Clip 里音频波形仍与 MIDI 音符预览逐 lane 对齐。开关关闭、单 Take 或行波形带
 * 放不下全部 lane 时返回 null，调用方回退为单 active-take 投影渲染。
 *
 * active take 消费 Clip 上的乐观投影（slip / trim 的实时预览写在 flat
 * sourceStartSec/sourceEndSec 上），inactive take 用 take 自身窗口；播放倍率
 * 按 clipPlaybackRate × take.playbackRate 组合（与后端合成一致）。合成 id
 * （clip::take::takeId）使 lane 不命中 leadingOverlap 高亮表，与旧 Canvas
 * 多 Take 实现一致。
 */
export function expandClipToTakeSceneClips(
    clip: ClipInfo,
    showAllTakes: boolean,
    bodyHeightPx: number,
): WaveformSceneClip[] | null {
    const layouts = resolveTakeLaneLayouts(clip, showAllTakes, bodyHeightPx);
    if (!layouts) return null;

    const takes = clip.takes ?? [];
    const clipRate =
        Number.isFinite(clip.clipPlaybackRate) && (clip.clipPlaybackRate ?? 0) > 0
            ? Number(clip.clipPlaybackRate)
            : 1;

    const expanded: WaveformSceneClip[] = [];
    for (const [index, take] of takes.entries()) {
        const layout = layouts[index];
        // MIDI Take 没有波形源；它的音符预览由画布细节层画在同一条 lane 上。
        if (!layout || !isAudioTake(take) || !take.sourcePath) continue;
        const isActiveTake = take.id === clip.activeTakeId;
        const rate = clipRate * (Number.isFinite(take.playbackRate) ? take.playbackRate : 1);
        expanded.push({
            ...sceneClipProjection(clip, take.sourcePath),
            id: `${clip.id}::take::${take.id}`,
            durationSec: take.durationSec,
            durationFrames: take.durationFrames,
            sourceSampleRate: take.sourceSampleRate,
            amplitudeGain: clipTakeWaveformGain(clip, take.gain),
            sourceStartSec: isActiveTake ? clip.sourceStartSec : take.sourceStartSec,
            sourceEndSec: isActiveTake ? clip.sourceEndSec : take.sourceEndSec,
            playbackRate: Number.isFinite(rate) && rate > 0.1 ? Math.min(10, rate) : 1,
            reversed: take.reversed,
            loopEnabled: take.loopEnabled,
            channelMode: take.channelMode ?? 0,
            sourceChannels: take.sourceChannels ?? 0,
            laneTopPx: layout.top,
            laneHeightPx: layout.height,
            inactive: layout.inactive,
        });
    }
    return expanded.length > 0 ? expanded : null;
}
