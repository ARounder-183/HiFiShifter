/**
 * Clip + 源域音符 → **clip 局部** MIDI 预览的唯一入口。
 *
 * 时间轴与参数编辑器此前各解析一次 source/loop 窗口：参数编辑器直接读
 * `clip.sourceEndSec` / `clip.loopPeriodSec`，于是 trim / reverse / loop /
 * sourceStart 非零时与时间轴不是同一段内容。现在窗口只在这里解析一次，
 * 两个表面都消费 `MidiClipPreview`。
 */
import type { ClipInfo } from "../session/sessionTypes";
import type { MidiNoteLike } from "../../components/layout/timeline/runtime/midiNoteGeometry";
import {
    buildMidiNoteOccurrences,
    type MidiNoteOccurrence,
} from "../../components/layout/timeline/runtime/midiNoteGeometry";
import type { TimelineAxis } from "../../components/layout/renderKernel/timelineAxis";
import { secToSpanPx } from "../../components/layout/renderKernel/timelineAxis";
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
}

/** 扫描上限：超过后由 `buildMidiNoteOccurrences` 均匀步长预采样。 */
export const MAX_SCAN_OCCURRENCES = 50_000;

interface CacheEntry {
    readonly key: string;
    readonly preview: MidiNotePreview;
}

const previewCache = new WeakMap<object, CacheEntry>();

function noteSignature(notes: readonly MidiNoteLike[], clip: MidiClipPreviewClip): string {
    if (clip.midiTakeContentHash) return clip.midiTakeContentHash;
    const first = notes[0];
    const last = notes[notes.length - 1];
    return [
        notes.length,
        clip.midiTakeNoteCount ?? "",
        first ? `${first.startSec}:${first.note}` : "",
        last ? `${last.endSec}:${last.note}` : "",
    ].join("|");
}

/**
 * 解析 clip 的唯一播放窗口，并产出预览几何。
 *
 * 缓存按 clip 对象 + 内容哈希 + 分辨率/投影键；滚动不进入键（预览是 clip
 * 局部坐标），所以水平滚动不会重算。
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
    const rawSourceEnd = Number(clip.sourceEndSec);
    const sourceEndFallback =
        Number.isFinite(rawSourceEnd) && rawSourceEnd > 1e-9
            ? rawSourceEnd
            : (loopContentDur ?? (Number.isFinite(rawSourceEnd) ? rawSourceEnd : 0));
    const sourceStartSec = Number(clip.sourceStartSec) || 0;
    const srcEnd = resolveSourceEndSec({
        loopEnabled: Boolean(clip.loopEnabled),
        reversed: Boolean(clip.reversed),
        sourceStartSec,
        playbackRate: Math.abs(Number(clip.playbackRate) || 1) || 1,
        lengthSec: Math.max(0, Number(clip.lengthSec) || 0),
        sourceEndSec: sourceEndFallback,
    });
    const loopCycle = resolveLoopCycleDescriptor({
        loopEnabled: Boolean(clip.loopEnabled),
        contentDurationSec: loopContentDur,
        sourceStartSec,
        sourceEndSec: srcEnd,
    });

    const pitchRange = request.pitchRange ?? clipPitchRange(notes);
    if (!pitchRange) return { mode: "blocks", blocks: [] };

    const cacheKey = [
        clip.id,
        noteSignature(notes, clip),
        Math.round(Math.max(1, widthPx) * 100),
        Math.round(Math.max(1, heightPx) * 100),
        Math.round(axis.pxPerSec * 100),
        pitchRange.min,
        pitchRange.max,
        request.rowHeightPx ?? "",
    ].join("|");
    const cached = previewCache.get(clip);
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
    });
    const preview = planMidiNotePreview({
        occurrences,
        widthPx,
        heightPx,
        pitchRange,
        pxPerSec: axis.pxPerSec,
        rowHeightPx: request.rowHeightPx,
    });
    previewCache.set(clip, { key: cacheKey, preview });
    return preview;
}

/** 时间轴预览的纵向音域：来自本片段自己的音符，而不是音频 pitch_range。 */
function clipPitchRange(
    notes: readonly MidiNoteLike[],
): { readonly min: number; readonly max: number } | null {
    let min = 127;
    let max = 0;
    for (const note of notes) {
        const pitch = Number(note.note);
        if (!Number.isFinite(pitch)) continue;
        if (pitch < min) min = pitch;
        if (pitch > max) max = pitch;
    }
    if (max < min) return null;
    const pad = Math.max(1, (max - min) * 0.06);
    return { min: min - pad, max: max + pad };
}

/** 把 occurrence 的 clip 局部秒投影为像素（供测试与绘制端点使用）。 */
export function occurrenceLeftPx(axis: TimelineAxis, occurrence: MidiNoteOccurrence): number {
    return secToSpanPx(axis, occurrence.startSec);
}
