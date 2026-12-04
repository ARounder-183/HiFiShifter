/**
 * Clip + 源域音符 → **clip 局部** MIDI 预览的唯一入口。
 *
 * 时间轴与参数编辑器此前各解析一次 source/loop 窗口：参数编辑器直接读
 * `clip.sourceEndSec` / `clip.loopPeriodSec`，于是 trim / reverse / loop /
 * sourceStart 非零时与时间轴不是同一段内容。现在窗口只在这里解析一次，
 * 两个表面都消费 `MidiClipPreview`。
 *
 * 本模块同时是**预览缓存**的唯一所有者：缓存键必须覆盖一切影响像素的输入
 * （内容、静音掩码、音域、行高、设备像素比、缩放）。漏一项的症状不是崩溃，
 * 而是"改了却没重画" —— 比崩溃更难查。
 */
import type { ClipInfo } from "../session/sessionTypes";
import type { MidiNoteLike } from "../../components/layout/timeline/runtime/midiNoteGeometry";
import { buildMidiNoteOccurrences } from "../../components/layout/timeline/runtime/midiNoteGeometry";
import type { TimelineAxis } from "../../components/layout/renderKernel/timelineAxis";
import { resolveClipContentDurationSec, resolveSourceEndSec } from "../../utils/loopRender";
import { resolveLoopCycleDescriptor } from "./pitchCurve";
import { planMidiNotePreview, type MidiNotePreview } from "./midiNotePreview";

/** 预览只读的 clip 窗口字段（`ClipInfo` 与时间轴稀疏模型都满足）。 */
export type MidiClipPreviewClip = Pick<
    ClipInfo,
    | "id"
    | "startSec"
    | "lengthSec"
    | "playbackRate"
    | "reversed"
    | "loopEnabled"
    | "sourceStartSec"
    | "sourceEndSec"
    | "loopPeriodSec"
    | "sourcePath"
    | "durationSec"
    | "durationFrames"
    | "sourceSampleRate"
    | "midiTakeLengthSec"
    | "midiTakeContentHash"
    | "midiTakeNoteCount"
>;

export interface MidiClipPreviewRequest {
    readonly clip: MidiClipPreviewClip;
    readonly notes: readonly MidiNoteLike[];
    readonly widthPx: number;
    readonly heightPx: number;
    readonly axis: TimelineAxis;
    /** 参数编辑器：当前钢琴轴覆盖的绝对音高范围。 */
    readonly pitchRange?: { readonly min: number; readonly max: number };
    /** 参数编辑器：当前每半音行高（给了就按绝对行中心投影）。 */
    readonly rowHeightPx?: number;
    /** 设备像素比（行缝粗细）。缺省 1。 */
    readonly dpr?: number;
    /** 可见通道掩码（bit i = 通道 i）；缺省全部。 */
    readonly visibleChannels?: number;
}

/** 扫描上限：超过后由 `buildMidiNoteOccurrences` 按桶聚合（不丢音域）。 */
export const MAX_SCAN_OCCURRENCES = 50_000;

interface CacheEntry {
    readonly key: string;
    readonly preview: MidiNotePreview;
    /** 上一次的稳定音域（迟滞用）。与 key 无关，随重算一起更新。 */
    readonly pitchRange: { readonly min: number; readonly max: number } | null;
}

const previewCache = new WeakMap<object, CacheEntry>();

/**
 * 静音掩码：每 32 枚一个 bit 的十六进制串。
 *
 * 【为什么单列一项】内容哈希**理论上**包含静音位（后端 `refresh_hash` 把整个
 * `notes` 序列化进去），但前端在"本地乐观切换静音"与"后端哈希回流"之间有一段
 * 时间窗，窗口期内哈希还是旧的 —— 预览会停在旧画面上。掩码是本地立刻可得的。
 */
function mutedMask(notes: readonly MidiNoteLike[]): string {
    let out = "";
    for (let index = 0; index < notes.length; index += 32) {
        let word = 0;
        for (let bit = 0; bit < 32 && index + bit < notes.length; bit += 1) {
            if (notes[index + bit]!.muted) word |= 1 << bit;
        }
        out += word.toString(16).padStart(8, "0");
    }
    return out;
}

function noteSignature(notes: readonly MidiNoteLike[], clip: MidiClipPreviewClip): string {
    const first = notes[0];
    const last = notes[notes.length - 1];
    return [
        notes.length,
        clip.midiTakeContentHash ?? "",
        clip.midiTakeNoteCount ?? "",
        first ? `${first.startSec}:${first.note}` : "",
        last ? `${last.endSec}:${last.note}` : "",
    ].join("|");
}

/**
 * 时间轴预览的纵向音域：**整数对齐 + 迟滞**。
 *
 * 【为什么整数对齐】行 = 半音。音域边界落在半音中间时，同一行会被切成两半，
 * 相邻片段的"行"就错开了。
 *
 * 【为什么要迟滞】音域来自"当前有哪些音符"。每编辑一枚音符就重算，会让整块
 * 预览上下跳一次 —— 用户移动一个音，看到的却是整条片段在动。
 * 规则：新范围必须**窄 2 个半音以上**或**宽出 2 个半音以上**才替换旧范围。
 */
export function stablePitchRange(
    notes: readonly MidiNoteLike[],
    previous: { readonly min: number; readonly max: number } | null,
): { readonly min: number; readonly max: number } | null {
    let low = Number.POSITIVE_INFINITY;
    let high = Number.NEGATIVE_INFINITY;
    for (const note of notes) {
        const pitch = Number(note.note);
        if (!Number.isFinite(pitch)) continue;
        if (pitch < low) low = pitch;
        if (pitch > high) high = pitch;
    }
    if (!Number.isFinite(low) || !Number.isFinite(high)) return previous;
    const raw = { min: Math.floor(low) - 1, max: Math.ceil(high) + 1 };
    if (previous == null) return raw;
    const shrunk = raw.min > previous.min + 1 && raw.max < previous.max - 1;
    const grown = raw.min < previous.min - 1 || raw.max > previous.max + 1;
    return shrunk || grown ? raw : previous;
}

/**
 * 解析 clip 的唯一播放窗口，并产出预览几何。
 *
 * 缓存按 clip 对象 + 内容签名 + 静音掩码 + 分辨率/投影键；滚动不进入键
 * （预览是 clip 局部坐标），所以水平滚动不会重算。
 */
export function buildMidiClipPreview(request: MidiClipPreviewRequest): MidiNotePreview {
    const { clip, notes, widthPx, heightPx, axis } = request;
    const contentDurSec = resolveClipContentDurationSec({
        sourcePath: clip.sourcePath,
        midiTakeNoteData: notes,
        midiTakeLengthSec: clip.midiTakeLengthSec,
        durationFrames: clip.durationFrames,
        sourceSampleRate: clip.sourceSampleRate,
        durationSec: clip.durationSec,
    });
    const hostLoopPeriod = Number(clip.loopPeriodSec);
    const loopContentDur =
        Number.isFinite(hostLoopPeriod) && hostLoopPeriod > 1e-9 ? hostLoopPeriod : contentDurSec;
    const sourceStartSec = Number(clip.sourceStartSec) || 0;
    const rate = Math.abs(Number(clip.playbackRate) || 1) || 1;
    const lengthSec = Math.max(0, Number(clip.lengthSec) || 0);
    /*
     * 源末端的三级兜底（N-07）。
     *
     * 旧实现只退回 `loopContentDur`，而纯 MIDI 片段在 lite 载荷里既没有
     * `sourceEndSec`、也可能没有 `midiTakeLengthSec`（音符数组是稀疏的）⇒ 退回
     * 音频字段 `durationSec`（纯 MIDI 通常为 0）⇒ `srcEnd = 0` ⇒ 窗口跨度为 0
     * ⇒ **整块预览消失**（不是画错，是根本没有）。
     *
     * 最后一级用"这条片段自己消费的窗口末端"，它对任何片段都恒为正：
     * 正放 `ss + L×rate`，与后端 `clip_playback_window_sec` 同一公式。
     */
    const rawSourceEnd = Number(clip.sourceEndSec);
    const midiLength = Number(clip.midiTakeLengthSec);
    const sourceEndFallback =
        Number.isFinite(rawSourceEnd) && rawSourceEnd > 1e-9
            ? rawSourceEnd
            : loopContentDur != null && Number.isFinite(loopContentDur) && loopContentDur > 1e-9
              ? loopContentDur
              : Number.isFinite(midiLength) && midiLength > 1e-9
                ? midiLength
                : sourceStartSec + Math.max(1e-6, lengthSec) * rate;
    const srcEnd = resolveSourceEndSec({
        loopEnabled: Boolean(clip.loopEnabled),
        reversed: Boolean(clip.reversed),
        sourceStartSec,
        playbackRate: rate,
        lengthSec,
        sourceEndSec: sourceEndFallback,
    });
    const loopCycle = resolveLoopCycleDescriptor({
        loopEnabled: Boolean(clip.loopEnabled),
        contentDurationSec: loopContentDur,
        sourceStartSec,
        sourceEndSec: srcEnd,
    });

    const cached = previewCache.get(clip);
    const previousRange = cached?.pitchRange ?? null;
    const pitchRange = request.pitchRange ?? stablePitchRange(notes, previousRange);
    if (!pitchRange) {
        previewCache.set(clip, {
            key: "",
            preview: { mode: "blocks", blocks: [] },
            pitchRange: null,
        });
        return { mode: "blocks", blocks: [] };
    }

    const dpr =
        Number.isFinite(request.dpr) && (request.dpr as number) > 0
            ? (request.dpr as number)
            : Number.isFinite(axis.dpr) && axis.dpr > 0
              ? axis.dpr
              : 1;
    const cacheKey = [
        clip.id,
        noteSignature(notes, clip),
        mutedMask(notes),
        Math.round(Math.max(1, widthPx) * 100),
        Math.round(Math.max(1, heightPx) * 100),
        Math.round(axis.pxPerSec * 100),
        pitchRange.min,
        pitchRange.max,
        request.rowHeightPx != null ? Math.round(request.rowHeightPx * 100) : "",
        dpr,
        request.visibleChannels ?? 0xffff,
    ].join("|");
    if (cached && cached.key === cacheKey) return cached.preview;

    const occurrences = buildMidiNoteOccurrences({
        notes,
        clipLengthSec: clip.lengthSec,
        playbackRate: clip.playbackRate,
        reversed: clip.reversed,
        loopEnabled: clip.loopEnabled,
        sourceStartSec,
        sourceEndSec: srcEnd,
        loopCycle,
        maxOccurrences: MAX_SCAN_OCCURRENCES,
        visibleChannels: request.visibleChannels,
    });
    const preview = planMidiNotePreview({
        occurrences,
        widthPx,
        heightPx,
        pitchRange,
        pxPerSec: axis.pxPerSec,
        rowHeightPx: request.rowHeightPx,
        dpr,
    });
    previewCache.set(clip, { key: cacheKey, preview, pitchRange });
    return preview;
}

/** 时间轴预览的纵向音域（导出给单测；`buildMidiClipPreview` 用同一实现）。 */
export { stablePitchRange as clipPitchRangeWithHysteresis };
