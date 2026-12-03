/**
 * MIDI 音符编辑器的**时间基**：源域 ↔ 工程域，以及 take 自己的速度映射。
 *
 * # 为什么需要这一层
 *
 * 卷帘的 x 轴是**源域秒**（take 自己的时间），播放头与工程却活在**工程域秒**。
 * 两者之间隔着片段的消费窗口：起播偏移、播放速率、反向、循环、裁剪。
 * 旧实现把标尺上量到的源秒直接当成工程秒写进播放头，于是
 * "在 4 秒的片段里点 3 秒"会把播放头送到工程起点后 3 秒 —— 片段起点不在 0 时
 * 就整体错位，反向片段更是跳到相反的一端。
 *
 * 本模块只做两件纯事：
 *
 * 1. `sourceToProject`：源域 → 工程域（`projectToSource` 的逆）；
 * 2. `buildTempoMapFromTake`：把 take 自带的速度 / 拍号 / **调号**事件折成一份
 *    `TempoMap`，让卷帘的节拍网格与 MIDI 自己的小节对齐，而不是与工程的小节对齐，
 *    并让音阶高亮 / 吸附 / 量化到音阶能按**段**取音阶（调号是源域里唯一的调信息）。
 *
 * # 为什么网格必须用 take 自己的速度
 *
 * 140 BPM 的 MIDI 导入到 120 BPM 的工程里时，音符的**源域秒**是按 140 BPM 记的
 * （一拍 = 60/140 s）。若网格按工程的 120 BPM 画，每一拍都会偏移 —— 用户看到
 * 音符落在小节线之间，怎么量化都对不齐。片段在时间轴上按 playbackRate 拉伸，
 * 那是**工程侧**的事；编辑器内部只认 take 自己的音乐时间。
 *
 * @see midiEditorModel.projectToSource —— 反方向的唯一实现（后端 midi_preview.rs
 *   用同一套窗口公式），本模块不重新推导它，只做逆映射。
 */

import type { ClipInfo } from "../../../features/session/sessionTypes";
import {
    resolveMidiClipWindow,
    sourceToProject as windowSourceToProject,
    sourceToProjectClamped as windowSourceToProjectClamped,
} from "../../../features/midiEditor/itemWindow";
import type { TempoMap, TempoMapScaleData, TempoPoint } from "../../../utils/tempoMap";
import { scaleKeyForSignature } from "../../../utils/musicalScales";

/** take 自带的速度/拍号/调号信息（结构上兼容 MidiTakeData，测试可直接构造）。 */
export interface MidiTakeTempoSource {
    readonly sourceBpm: number;
    readonly tempoMap: readonly { readonly timeSec: number; readonly bpm: number }[];
    readonly timeSignatures: readonly {
        readonly timeSec: number;
        readonly numerator: number;
        readonly denominator: number;
    }[];
    /**
     * 调号事件（源域秒）。
     *
     * 【为什么速度映射要读调号】音阶高亮、音高吸附与"量化到音阶"都从
     * `TempoMap.points[].scale` 取分段音阶；而 SMF 里唯一携带"这一段是什么调"的
     * 信息就是调号。不折进来，带转调的 MIDI 永远用 0 秒那一段的音阶（F-12）。
     *
     * `minor` 不参与换算：`ScaleLike` 的键名代表音级集合，关系大小调同集合
     * （见 `scaleKeyForSignature`）。
     */
    readonly keySignatures?: readonly {
        readonly timeSec: number;
        readonly sharpsFlats: number;
    }[];
}

/** 时间比较的容差（秒）：浮点累加后的"同一个点"要算同一个点。 */
const TIME_EPSILON_SEC = 1e-6;

/**
 * 源域秒 → 工程域秒（projectToSource 的逆映射）。
 *
 * 步骤（顺序即语义，与 projectToSource 严格对称）：
 *
 * 1. 取片段实际消费的源窗口 [start, end)；
 * 2. 源秒 → 窗口内偏移（反向片段从右端量起）；
 * 3. 偏移小于 0 = 落在窗口**之前**（反向时是之后）⇒ 无法映射，返回 null；
 * 4. 循环片段把偏移折进一个周期（源域里同一个位置可能对应多个工程时刻）；
 * 5. 偏移 ÷ 播放速率 + 片段起点 = 工程秒。
 *
 * 【为什么不夹到窗口内】这个函数回答的是"这个源位置**在不在**片段的工程范围里"，
 * 可以返回范围之外的值，也可以返回 null —— **鬼影**需要它：一个 Loop 邻居的第 2 圈
 * 音符确实落在第 2 圈的工程位置上。需要"点在片段外面时该跳到哪儿"的调用方走
 * {@link sourceToProjectClamped}，那是另一个问题。
 *
 * @returns 工程域秒；源位置无法映射时为 null。
 */
export function sourceToProject(clip: ClipInfo, sourceSec: number): number | null {
    return windowSourceToProject(resolveMidiClipWindow(clip), sourceSec);
}

/**
 * 源域秒 → 工程域秒，**钳制到片段两端**（seek 用）。
 *
 * 与 {@link sourceToProject} 的唯一差别：这里回答"点在片段外面时该跳到哪儿"。
 * "片段外面"没有任何可回绕的位置 —— 回绕是播放的语义，不是定位的语义。
 *
 * @returns 工程域秒，恒在片段范围内。
 */
export function sourceToProjectClamped(clip: ClipInfo, sourceSec: number): number {
    return windowSourceToProjectClamped(resolveMidiClipWindow(clip), sourceSec);
}

/**
 * 把 take 自带的速度 / 拍号 / 调号折成一份 TempoMap。
 *
 * 规则：
 *
 * - 变化点 = {0} ∪ 速度事件位置 ∪ 拍号事件位置 ∪ 调号事件位置（升序去重，第一个点恒在 0）；
 * - 每个点的 BPM = 它之前（含）最近一次速度事件；都没有时用 sourceBpm；
 * - 每个点的拍号 = 它之前（含）最近一次拍号事件；都没有时为 null（沿用工程拍号）；
 * - 每个点的音阶 = 它之前（含）最近一次调号事件；没有调号时为 null（沿用工程音阶）。
 *
 * 【为什么调号只影响音阶、不影响变化点密度】调号不带时间之外的语义，但它是
 * 音阶的**唯一**来源。把它折进变化点之后，`buildScaleSegments` 无需任何改动
 * 就能在源域里按段切分音阶 —— 这正是"音阶固定在 0 秒"那条缺陷的正解。
 *
 * 【为什么返回 null 而不是空表】TempoMap 的语义是"工程的速度曲线"，空表会让
 * buildTimelineTicks 走"没有速度信息"的退化分支。take 既没有速度事件也没有
 * sourceBpm 时，正确的答案是"这份 take 不携带速度信息"，由调用方回落到工程值 ——
 * 那是 null，不是 {points: []}。
 *
 * @returns 折好的速度映射；take 不携带任何速度信息时为 null。
 */
export function buildTempoMapFromTake(data: MidiTakeTempoSource): TempoMap | null {
    const tempos = (data.tempoMap ?? [])
        .filter((event) => Number.isFinite(event.timeSec) && Number.isFinite(event.bpm))
        .map((event) => ({ timeSec: Math.max(0, event.timeSec), bpm: event.bpm }))
        .filter((event) => event.bpm > 0)
        .sort((a, b) => a.timeSec - b.timeSec);
    const fallbackBpm = Number.isFinite(data.sourceBpm) && data.sourceBpm > 0 ? data.sourceBpm : 0;
    if (tempos.length === 0 && fallbackBpm <= 0) return null;

    const signatures = (data.timeSignatures ?? [])
        .filter(
            (event) =>
                Number.isFinite(event.timeSec) &&
                Number.isFinite(event.numerator) &&
                Number.isFinite(event.denominator),
        )
        .map((event) => ({
            timeSec: Math.max(0, event.timeSec),
            numerator: Math.max(1, Math.round(event.numerator)),
            denominator: Math.max(1, Math.round(event.denominator)),
        }))
        .sort((a, b) => a.timeSec - b.timeSec);

    /*
     * 调号 → 音阶覆盖。
     *
     * 只认 `sharpsFlats`：`ScaleLike` 的键名是音级集合，关系大小调同集合
     * （见 `scaleKeyForSignature`）。非法数值在这里就被过滤掉，不让它变成
     * 一个 NaN 位置的变化点 —— 那会让 pointIndexAtSec 的二分查找错位。
     */
    const scales = (data.keySignatures ?? [])
        .filter((event) => Number.isFinite(event.timeSec) && Number.isFinite(event.sharpsFlats))
        .map((event) => ({
            timeSec: Math.max(0, event.timeSec),
            scale: { key: scaleKeyForSignature(event.sharpsFlats) } as TempoMapScaleData,
        }))
        .sort((a, b) => a.timeSec - b.timeSec);

    const positions: number[] = [0];
    for (const event of tempos) positions.push(event.timeSec);
    for (const event of signatures) positions.push(event.timeSec);
    for (const event of scales) positions.push(event.timeSec);
    positions.sort((a, b) => a - b);
    const unique: number[] = [];
    for (const position of positions) {
        const last = unique[unique.length - 1];
        if (last != null && Math.abs(position - last) <= TIME_EPSILON_SEC) continue;
        unique.push(position);
    }

    const bpmAt = (position: number): number => {
        let bpm = fallbackBpm > 0 ? fallbackBpm : 120;
        for (const event of tempos) {
            if (event.timeSec > position + TIME_EPSILON_SEC) break;
            bpm = event.bpm;
        }
        return bpm;
    };
    const signatureAt = (position: number): { numerator: number; denominator: number } | null => {
        let found: { numerator: number; denominator: number } | null = null;
        for (const event of signatures) {
            if (event.timeSec > position + TIME_EPSILON_SEC) break;
            found = { numerator: event.numerator, denominator: event.denominator };
        }
        return found;
    };

    const scaleAt = (position: number): TempoMapScaleData | null => {
        let found: TempoMapScaleData | null = null;
        for (const event of scales) {
            if (event.timeSec > position + TIME_EPSILON_SEC) break;
            found = event.scale;
        }
        return found;
    };

    const points: TempoPoint[] = unique.map((position, index) => ({
        // id 必须稳定：它参与 TempoMap 的相等判定，随机 id 会让 memo 每次失效。
        id: "take-tempo-" + String(index),
        positionSec: position,
        bpm: bpmAt(position),
        timeSignature: signatureAt(position),
        scale: scaleAt(position),
    }));
    return { points };
}

/**
 * take 的第一个拍号（分子），没有时返回 null。
 *
 * 卷帘的小节长度取它，而不是工程的拍号：一份 3/4 的 MIDI 放进 4/4 的工程里，
 * 小节线仍应每 3 拍一条。
 */
export function takeBeatsPerBar(data: MidiTakeTempoSource): number | null {
    const first = (data.timeSignatures ?? [])
        .filter((event) => Number.isFinite(event.timeSec) && Number.isFinite(event.numerator))
        .sort((a, b) => a.timeSec - b.timeSec)[0];
    if (!first) return null;
    const numerator = Math.round(first.numerator);
    return numerator >= 1 ? numerator : null;
}
