import { describe, expect, test } from "vitest";
import { SCALE_NOTES } from "../../../utils/musicalScales";
import {
    buildPitchMidiExportDraftFromClips,
    buildPitchMidiExportDraftFromSelection,
    buildPitchMidiExportRequest,
    formatPitchMidiExportClock,
    type PitchMidiExportDraftSession,
} from "./pitchMidiExportDraft";

const session: PitchMidiExportDraftSession = {
    bpm: 128,
    project: { beatsPerBar: 3, baseScale: "D" },
    tracks: [
        { id: "root", name: "Lead", composeEnabled: true },
        { id: "child", name: "Harmony", parentId: "root", composeEnabled: false },
        { id: "plain", name: "Plain", composeEnabled: false },
    ],
    clips: [
        {
            id: "clip-child",
            trackId: "child",
            name: "Child Clip",
            startSec: 1,
            lengthSec: 2,
        },
        {
            id: "clip-root",
            trackId: "root",
            name: "Root Clip",
            startSec: 3,
            lengthSec: 2,
        },
        {
            id: "clip-plain",
            trackId: "plain",
            name: "Plain Clip",
            startSec: 5,
            lengthSec: 1.5,
        },
    ],
};

describe("pitchMidiExportDraft", () => {
    test("clip drafts preserve compose dedupe and clipId semantics", () => {
        const draft = buildPitchMidiExportDraftFromClips(session, [
            "clip-child",
            "clip-root",
            "clip-plain",
            "missing",
        ]);
        expect(draft).not.toBeNull();
        expect(draft?.source).toBe("timeline-clips");
        expect(draft?.tracks).toEqual([
            {
                trackId: "child",
                rootTrackId: "root",
                name: "Harmony",
                startSec: 1,
                endSec: 3,
            },
            {
                trackId: "plain",
                rootTrackId: "plain",
                name: "Plain",
                startSec: 5,
                endSec: 6.5,
                clipId: "clip-plain",
            },
        ]);
        expect(draft?.summary).toEqual({
            trackCount: 2,
            rangeCount: 2,
            startSec: 1,
            endSec: 6.5,
        });
        expect(draft?.bpm).toBe(128);
        expect(draft?.beatsPerBar).toBe(3);
        expect(draft?.baseScale).toBe("D");
        expect(draft?.projectScaleNotes).toEqual(SCALE_NOTES.D);
    });

    test("selection drafts produce one entry per range without clipId", () => {
        const draft = buildPitchMidiExportDraftFromSelection(
            session,
            [
                { startFrame: 0, frameCount: 20 },
                { startFrame: 100, frameCount: 40 },
            ],
            5,
            "root",
            "child",
        );
        expect(draft?.source).toBe("param-selection");
        expect(draft?.tracks).toEqual([
            {
                trackId: "child",
                rootTrackId: "root",
                name: "Harmony",
                startSec: 0,
                endSec: 0.1,
            },
            {
                trackId: "child",
                rootTrackId: "root",
                name: "Harmony",
                startSec: 0.5,
                endSec: 0.7,
            },
        ]);
        expect(draft?.summary).toEqual({
            trackCount: 1,
            rangeCount: 2,
            startSec: 0,
            endSec: 0.7,
        });
        expect(draft?.tracks.every((track) => !("clipId" in track))).toBe(true);
        expect(buildPitchMidiExportDraftFromSelection(session, [], 5, "root", "child")).toBeNull();
    });

    test("request builder always passes the selected segmentation mode", () => {
        const draft = buildPitchMidiExportDraftFromClips(session, ["clip-plain"]);
        expect(draft).not.toBeNull();
        const request = buildPitchMidiExportRequest(draft!, "/tmp/out.mid", "legacy");
        expect(request).toMatchObject({
            outputPath: "/tmp/out.mid",
            segmentationMode: "legacy",
            exportSlidesAsPitchBend: false,
            moveExportRegionToStart: false,
            bpm: 128,
            beatsPerBar: 3,
            baseScale: "D",
        });
        expect(request.tracks).toEqual(draft!.tracks);
        expect(
            buildPitchMidiExportRequest(draft!, "/tmp/out.mid", "auto", true)
                .exportSlidesAsPitchBend,
        ).toBe(true);
        expect(
            buildPitchMidiExportRequest(draft!, "/tmp/out.mid", "auto", false, true)
                .moveExportRegionToStart,
        ).toBe(true);
    });

    test("summary clock is stable and clamped", () => {
        expect(formatPitchMidiExportClock(0)).toBe("00:00.000");
        expect(formatPitchMidiExportClock(16)).toBe("00:16.000");
        expect(formatPitchMidiExportClock(61.2345)).toBe("01:01.235");
        expect(formatPitchMidiExportClock(Number.NaN)).toBe("00:00.000");
    });
});
