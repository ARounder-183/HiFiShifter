/**
 * 音阶工具（不变量：音阶按**时间**分段，不按"当前播放头"）。
 *
 * # 为什么需要这一层
 *
 * 音阶高亮、琴键着色、音高吸附、量化到音阶四处都必须回答同一个问题：
 * "**这一秒**属于哪个音阶？"。Tempo Map 里音阶是随变化点覆盖的，所以答案
 * 是一个分段函数。任何一处自己写"读工程音阶"都会在带音阶变化的工程里分叉：
 * 用户看到 C 大调的行带，吸到的却是 F 大调的音级。
 *
 * 本模块只做三件事：
 *
 * 1. `scaleSegmentAt`：给定分段，取某一秒生效的音级集合；
 * 2. `nearestScalePitch`：一个音高到音级集合的最近落点与距离（唯一实现）；
 * 3. `quantizePitchToScale`：把选中音符的音高吸到所在段的音级（可带强度与阈值）。
 *
 * 分段数据由 `utils/tempoMap.buildScaleSegments` 产出，本模块**不**重新推导它。
 */
import type { MidiNote } from "./types";

/** 一段时间内生效的音阶（音级 = 0..11，已归一到一个八度）。 */
export interface MidiScaleSegment {
    readonly startSec: number;
    readonly endSec: number;
    readonly pitchClasses: readonly number[];
}

/** 把音高归一到 0..11。 */
function pitchClassOf(pitch: number): number {
    return ((Math.round(pitch) % 12) + 12) % 12;
}

/** 把音高夹到 MIDI 合法域。 */
function clampPitch(pitch: number): number {
    return Math.max(0, Math.min(127, Math.round(pitch)));
}

/**
 * 某一秒生效的音级集合。
 *
 * 【为什么越界时取最近的段】播放头常常停在片段之外（编辑器允许音符落在片段外），
 * 而"片段外没有音阶"会让琴键与行带整块熄灭。取最近的段是 DAW 的通行做法，
 * 也让"把播放头挪回片段内"不需要用户重新找参照。
 *
 * @returns 该段；分段为空、或该段没有音阶时为 null。
 */
export function scaleSegmentAt(
    segments: readonly MidiScaleSegment[],
    sec: number,
): MidiScaleSegment | null {
    if (segments.length === 0) return null;
    const at = Number.isFinite(sec) ? sec : 0;
    for (const segment of segments) {
        if (at >= segment.startSec && at < segment.endSec) {
            return segment.pitchClasses.length > 0 ? segment : null;
        }
    }
    // 越界：取最近的一段（见函数注释）。
    const first = segments[0]!;
    const last = segments[segments.length - 1]!;
    const nearest = at < first.startSec ? first : last;
    return nearest.pitchClasses.length > 0 ? nearest : null;
}

/**
 * 一个音高到音级集合的最近落点与距离（半音）。
 *
 * 【为什么只写一次】量化（要不要动、动到哪里）与读数（差几个半音）必须同源；
 * 两处各写一遍"取最近的音级"就会出现"提示说差 1、实际动了 2"。
 *
 * 等距时**向下**取：DAW 的通行约定是降号优先，且它让结果可预测。
 *
 * @returns 落点（已夹到 0..127）与距离（半音数）；集合为空时原样返回、距离 0。
 */
export function nearestScalePitch(
    pitch: number,
    pitchClasses: readonly number[],
): { readonly pitch: number; readonly distance: number } {
    const target = clampPitch(pitch);
    if (pitchClasses.length === 0) return { pitch: target, distance: 0 };
    const octaveBase = target - pitchClassOf(target);
    let best = target;
    let bestDistance = Number.POSITIVE_INFINITY;
    for (const pitchClass of pitchClasses) {
        const normalized = ((pitchClass % 12) + 12) % 12;
        // 同一音级在 0..127 内最多出现 11 次：向上 / 向下各取最近的一次。
        for (const candidate of [
            octaveBase + normalized,
            octaveBase + normalized - 12,
            octaveBase + normalized + 12,
        ]) {
            if (candidate < 0 || candidate > 127) continue;
            const distance = Math.abs(candidate - target);
            if (distance < bestDistance || (distance === bestDistance && candidate < best)) {
                best = candidate;
                bestDistance = distance;
            }
        }
    }
    return { pitch: best, distance: Number.isFinite(bestDistance) ? bestDistance : 0 };
}

/** 一个音高到音级集合的最近距离（半音数，0 = 已在音阶上）。 */
export function distanceToScale(pitch: number, pitchClasses: readonly number[]): number {
    return nearestScalePitch(pitch, pitchClasses).distance;
}

/** 音高吸到音级集合里最近的一个（已夹到 0..127）。 */
export function snapPitchToScaleClasses(pitch: number, pitchClasses: readonly number[]): number {
    return nearestScalePitch(pitch, pitchClasses).pitch;
}

/**
 * 量化到音阶。
 *
 * 规则（与方案 §13.1 一致）：
 *
 * 1. 每枚音符按 **`startSec`** 找段（不是"当前播放头"）；
 * 2. 没有段 / 段内无音阶 ⇒ 原样返回；
 * 3. 距离超过 `maxDistanceSemitones`（非 null 时）⇒ 不动；
 * 4. `strength` 线性插值后取整（50% 时 C# 朝 C 走半个半音）；
 * 5. 结果夹到 0..127；
 * 6. 只改 `note` 一个字段。
 *
 * @returns 新数组（未选中的音符原样保留）；没有选中项或没有音阶分段时为 `null`。
 */
export function quantizePitchToScale(args: {
    readonly notes: readonly MidiNote[];
    readonly indices: readonly number[];
    readonly segments: readonly MidiScaleSegment[];
    /** 0..1；非法值按 1（完全量化）。 */
    readonly strength: number;
    /** null = 总是量化；数字 = 只量化该距离以内的音符。 */
    readonly maxDistanceSemitones: number | null;
}): MidiNote[] | null {
    const strength =
        Number.isFinite(args.strength) && args.strength >= 0 && args.strength <= 1
            ? args.strength
            : 1;
    const selected = new Set<number>();
    for (const index of args.indices) {
        if (Number.isInteger(index) && index >= 0 && index < args.notes.length) {
            selected.add(index);
        }
    }
    if (selected.size === 0) return null;
    if (args.segments.length === 0) return null;
    return args.notes.map((note, index) => {
        if (!selected.has(index)) return note;
        const segment = scaleSegmentAt(args.segments, note.startSec);
        if (!segment) return note;
        const nearest = nearestScalePitch(note.note, segment.pitchClasses);
        if (
            args.maxDistanceSemitones != null &&
            nearest.distance > args.maxDistanceSemitones + 1e-9
        ) {
            return note;
        }
        const next = clampPitch(note.note + (nearest.pitch - note.note) * strength);
        return next === note.note ? note : { ...note, note: next };
    });
}

/** 量化是否真的改变了任何音符（决定要不要提交 / 提示）。 */
export function pitchQuantizeChanged(
    before: readonly MidiNote[],
    after: readonly MidiNote[] | null,
): boolean {
    if (!after || before.length !== after.length) return false;
    for (let index = 0; index < before.length; index += 1) {
        if (before[index]!.note !== after[index]!.note) return true;
    }
    return false;
}
