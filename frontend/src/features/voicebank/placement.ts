import { gridStepBeats } from "../../components/layout/timeline/grid";
import type { TimelineSnapSettings } from "../session/sessionTypes";
import { buildTempoGridLines, pointIndexAtSec, type TempoMap } from "../../utils/tempoMap";
import type { Part } from "./model";

export function nearestVoicebankGridLine(
    time: number,
    {
        bpm,
        beats,
        grid,
        tempoMap,
        timelineSnap,
    }: {
        bpm: number;
        beats: number;
        grid: string;
        tempoMap: TempoMap | null;
        timelineSnap: Pick<TimelineSnapSettings, "swingEnabled" | "swingPercent">;
    },
): number {
    const stepBeats = gridStepBeats(grid);
    const localBpm = tempoMap?.points.length
        ? tempoMap.points[pointIndexAtSec(tempoMap, time)].bpm
        : bpm;
    const radius = (120 * stepBeats) / Math.max(1, localBpm);
    const lines = buildTempoGridLines({
        startSec: Math.max(0, time - radius),
        endSec: time + radius,
        map: tempoMap,
        stepBeats,
        fallbackBpm: bpm,
        fallbackBeatsPerBar: beats,
        swingPercent: timelineSnap.swingEnabled ? timelineSnap.swingPercent : 0,
    });
    let nearest = lines[0]?.sec ?? time;
    for (const { sec } of lines) {
        if (Math.abs(sec - time) < Math.abs(nearest - time)) nearest = sec;
    }
    return nearest;
}

export function candidateDuration(parts: Part[]): number {
    const start = Math.min(...parts.map((p) => p.offset));
    const end = Math.max(...parts.map((p) => p.offset + p.end - p.start));
    return end - start;
}

export function placementParts(parts: Part[], target: number): Part[] {
    // Audio before project time zero is unavailable. Keep the audible remainder on the
    // same timeline coordinates so trimming the pickup never moves the vowel anchor.
    return parts.flatMap((part) => {
        const trim = -(target + part.offset);
        if (trim <= 0) return [part];
        if (part.start + trim >= part.end) return [];
        return [{ ...part, start: part.start + trim, offset: -target }];
    });
}
