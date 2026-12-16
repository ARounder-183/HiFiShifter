/**
 * 一个 Clip 的所有 MIDI lane **共享一根音高轴**（I407）。
 *
 * # 为什么必须共享
 *
 * 每条 MIDI lane 的预览都是按"这段音符的最低音..最高音"归一化到 lane 高度上的。
 * 两条音域不同的 Take 各自归一化，同一个 MIDI 音高（比如 C4）在两条 lane 上就会
 * 落在不同的 y —— 用户看到的是"这两条 lane 对不上"，而它们确实对不上：
 * 各自有一把尺子。
 *
 * 共享之后，两条 lane 的 C4 在同一条水平线上，Take 之间的音高差是**看得见**的。
 *
 * # 为什么展开与未展开都用它
 *
 * 未展开时 body 预览用的是"当前 Take 自己的音域"。一旦展开，轴换成并集 ——
 * 那条 Take 的音符会整体上下跳一次。所以只要 Clip 里有 ≥2 条 MIDI Take，
 * 未展开的 body 预览也用并集轴。
 *
 * # 缓存
 *
 * 键 = clip id + 所有 MIDI Take 的内容代次（哈希 / 音符数）。手势期间每帧都会
 * 重算模型，而这个函数的输入只有"有哪些音符"，与时间 / 窗口 / 缩放无关。
 */
import type { ClipInfo, ClipTakeInfo } from "../session/sessionTypes";
import { isMidiTake, takeMidiNotes } from "../../utils/takeContentKind";
import { normalizePitchRange } from "./clipFacts";
import type { PitchAxisSpec } from "./projection";

interface CachedAxis {
    readonly signature: string;
    readonly axis: PitchAxisSpec | null;
}

const cache = new Map<string, CachedAxis>();
const CACHE_LIMIT = 64;

/** 仅测试用：清空缓存。 */
export function clearTakeLanePitchAxisCache(): void {
    cache.clear();
}

function pitchOf(note: unknown): number | null {
    if (note == null || typeof note !== "object") return null;
    const value = Number((note as { note?: unknown }).note);
    return Number.isFinite(value) ? value : null;
}

/**
 * 这个 Clip 的 MIDI lane 共用的音高轴。
 *
 * @returns Clip 里没有 MIDI 音符时为 null（调用方回退到"该 Take 自己的音域"）。
 */
export function resolveTakeLanePitchAxis(args: { readonly clip: ClipInfo }): PitchAxisSpec | null {
    const clip = args.clip;
    const midiTakes = (clip.takes ?? []).filter((take: ClipTakeInfo) => isMidiTake(take));
    if (midiTakes.length === 0) return null;
    const signature = midiTakes
        .map(
            (take) =>
                take.id +
                ":" +
                (take.midiTakeContentHash ?? "") +
                ":" +
                (take.midiTakeNoteData?.length ?? take.midiNoteData?.length ?? 0),
        )
        .join("|");
    const cached = cache.get(clip.id);
    if (cached !== undefined && cached.signature === signature) return cached.axis;

    let low = Number.POSITIVE_INFINITY;
    let high = Number.NEGATIVE_INFINITY;
    for (const take of midiTakes) {
        for (const note of takeMidiNotes(take)) {
            const pitch = pitchOf(note);
            if (pitch === null) continue;
            if (pitch < low) low = pitch;
            if (pitch > high) high = pitch;
        }
    }
    /*
     * 与 `clipFacts.rawPitchRange` 同口径：整数对齐（行 = 半音）+ 上下各留一格
     * （音符块的块心在行心，不留白时最高 / 最低音会被 body 边缘切一半）。
     */
    const axis: PitchAxisSpec | null =
        Number.isFinite(low) && Number.isFinite(high)
            ? {
                  mode: "normalized",
                  pitchRange: normalizePitchRange({
                      min: Math.floor(low) - 1,
                      max: Math.ceil(high) + 1,
                  }),
              }
            : null;
    if (cache.size >= CACHE_LIMIT) {
        const oldest = cache.keys().next().value;
        if (oldest !== undefined) cache.delete(oldest);
    }
    cache.set(clip.id, { signature, axis });
    return axis;
}
