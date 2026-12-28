import type {
    PitchMidiExportRequest,
    PitchMidiExportTrack,
    PitchMidiSegmentationMode,
} from "../../../types/api";
import { resolveRootTrackId } from "../../../features/session/trackUtils";
import { SCALE_NOTES } from "../../../utils/musicalScales";
import { frameRangeEnd } from "../pianoRoll/paramSelection";
import { framesToTime } from "../pianoRoll/utils";

export interface PitchMidiExportDraftSession {
    clips: Array<{
        id: string;
        trackId: string;
        name: string;
        startSec: number;
        lengthSec: number;
    }>;
    tracks: Array<{
        id: string;
        name: string;
        parentId?: string | null;
        composeEnabled?: boolean | null;
    }>;
    bpm: number;
    project?: {
        beatsPerBar?: number | null;
        baseScale?: string | null;
    } | null;
}

export interface PitchMidiExportDraftRange {
    startFrame: number;
    frameCount: number;
}

export interface PitchMidiExportDraftSummary {
    trackCount: number;
    rangeCount: number;
    startSec: number;
    endSec: number;
}

export interface PitchMidiExportDraft {
    source: "timeline-clips" | "param-selection";
    tracks: PitchMidiExportTrack[];
    summary: PitchMidiExportDraftSummary;
    bpm: number;
    beatsPerBar: number;
    baseScale: string;
    projectScaleNotes: number[];
}

function summaryFor(tracks: PitchMidiExportTrack[]): PitchMidiExportDraftSummary {
    if (tracks.length === 0) {
        return { trackCount: 0, rangeCount: 0, startSec: 0, endSec: 0 };
    }
    let startSec = Number.POSITIVE_INFINITY;
    let endSec = Number.NEGATIVE_INFINITY;
    for (const track of tracks) {
        startSec = Math.min(startSec, track.startSec);
        endSec = Math.max(endSec, track.endSec);
    }
    return {
        trackCount: new Set(tracks.map((track) => track.trackId)).size,
        rangeCount: tracks.length,
        startSec,
        endSec,
    };
}

function musicalContext(session: PitchMidiExportDraftSession) {
    const baseScale = session.project?.baseScale ?? "C";
    const scaleNotes = SCALE_NOTES[baseScale as keyof typeof SCALE_NOTES] ?? SCALE_NOTES.C;
    return {
        bpm: session.bpm,
        beatsPerBar: session.project?.beatsPerBar ?? 4,
        baseScale,
        projectScaleNotes: scaleNotes,
    };
}

/**
 * 普通媒体 Clip 的点击范围 → 导出草稿。
 *
 * 字段与旧 handleExportMidi 的 tracks[] 完全一致：Compose 根轨按 rootTrackId
 * 去重且不带 clipId，非 Compose 条目录带 clipId。这里不弹对话框、不调导出 API。
 */
export function buildPitchMidiExportDraftFromClips(
    session: PitchMidiExportDraftSession,
    clipIds: readonly string[],
): PitchMidiExportDraft | null {
    const clipsMap = new Map(session.clips.map((clip) => [clip.id, clip]));
    const trackMap = new Map(session.tracks.map((track) => [track.id, track]));
    const entries: PitchMidiExportTrack[] = [];
    const seenComposeRoots = new Set<string>();

    for (const id of clipIds) {
        const clip = clipsMap.get(id);
        if (!clip) continue;
        const rootId = resolveRootTrackId(session.tracks, clip.trackId);
        if (!rootId) continue;
        const rootTrack = trackMap.get(rootId);
        const isComposeEnabled = rootTrack?.composeEnabled ?? false;
        if (isComposeEnabled) {
            if (seenComposeRoots.has(rootId)) continue;
            seenComposeRoots.add(rootId);
        }
        const track = trackMap.get(clip.trackId);
        entries.push({
            trackId: clip.trackId,
            rootTrackId: rootId,
            name: track?.name ?? clip.name,
            startSec: clip.startSec,
            endSec: clip.startSec + clip.lengthSec,
            ...(isComposeEnabled ? {} : { clipId: clip.id }),
        });
    }
    if (entries.length === 0) return null;
    return {
        source: "timeline-clips",
        tracks: entries,
        summary: summaryFor(entries),
        ...musicalContext(session),
    };
}

/**
 * 参数编辑器选区 → 导出草稿。每个选区段一条 track 条目（与旧 handler 同形，
 * start/end 用半开帧右缘；无 clipId）。调用方负责无选区时的隐式全选。
 */
export function buildPitchMidiExportDraftFromSelection(
    session: PitchMidiExportDraftSession,
    ranges: readonly PitchMidiExportDraftRange[],
    framePeriodMs: number,
    rootTrackId: string | null,
    selectedTrackId: string | null,
): PitchMidiExportDraft | null {
    if (!rootTrackId || ranges.length === 0) return null;
    const selectedTrack = session.tracks.find((track) => track.id === selectedTrackId);
    const trackName = selectedTrack?.name ?? "Track";
    const fp = framePeriodMs > 0 ? framePeriodMs : 5;
    const entries: PitchMidiExportTrack[] = ranges.map((range) => {
        const startSec = framesToTime(range.startFrame, fp);
        const endSec = Math.max(startSec + 0.01, framesToTime(frameRangeEnd(range), fp));
        return {
            trackId: selectedTrackId ?? rootTrackId,
            rootTrackId,
            name: trackName,
            startSec,
            endSec,
        };
    });
    return {
        source: "param-selection",
        tracks: entries,
        summary: summaryFor(entries),
        ...musicalContext(session),
    };
}

export function buildPitchMidiExportRequest(
    draft: PitchMidiExportDraft,
    outputPath: string,
    segmentationMode: PitchMidiSegmentationMode,
    exportSlidesAsPitchBend = false,
    moveExportRegionToStart = false,
): PitchMidiExportRequest {
    return {
        outputPath,
        tracks: draft.tracks,
        bpm: draft.bpm,
        beatsPerBar: draft.beatsPerBar,
        baseScale: draft.baseScale,
        projectScaleNotes: draft.projectScaleNotes,
        segmentationMode,
        exportSlidesAsPitchBend,
        moveExportRegionToStart,
    };
}

/** 摘要时间显示：mm:ss.mmm（例如 00:16.000）。 */
export function formatPitchMidiExportClock(seconds: number): string {
    const safe = Number.isFinite(seconds) ? Math.max(0, seconds) : 0;
    const totalMs = Math.round(safe * 1000);
    const minutes = Math.floor(totalMs / 60_000);
    const secs = Math.floor((totalMs % 60_000) / 1000);
    const ms = totalMs % 1000;
    return `${String(minutes).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${String(ms).padStart(3, "0")}`;
}
