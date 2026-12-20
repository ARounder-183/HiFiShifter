import { describe, expect, it } from "vitest";
import type { ClipInfo, TrackInfo } from "../../../../features/session/sessionTypes";
import type { ClipSelectionSnapshot } from "../../../../features/selection/clipSelectionModel";
import { buildTimelineA11yModel, windowTimelineA11yNodes } from "./timelineA11yModel";

const translate = (key: string, vars?: Record<string, string | number>) =>
    vars ? `${key}:${JSON.stringify(vars)}` : key;

function track(overrides: Partial<TrackInfo> = {}): TrackInfo {
    return {
        id: "track-1",
        name: "Lead",
        muted: false,
        solo: false,
        volume: 1,
        composeEnabled: false,
        pitchAnalysisAlgo: "none",
        ...overrides,
    } as TrackInfo;
}

function clip(overrides: Partial<ClipInfo> = {}): ClipInfo {
    return {
        id: "clip-1",
        trackId: "track-1",
        name: "Phrase",
        startSec: 1,
        lengthSec: 2,
        color: "blue",
        gain: 1,
        muted: false,
        sourceStartSec: 0,
        sourceEndSec: 2,
        playbackRate: 1,
        reversed: false,
        channelMode: 0,
        loopEnabled: false,
        ...overrides,
    } as ClipInfo;
}

const selection: ClipSelectionSnapshot = {
    ids: ["clip-1"],
    primaryId: "clip-1",
    intentional: true,
    anchorId: "clip-1",
};

describe("buildTimelineA11yModel", () => {
    it("builds tracks, sorted clips and selected state from the same data as the canvas", () => {
        const model = buildTimelineA11yModel({
            tracks: [track()],
            clips: [clip({ id: "clip-2", name: "Second", startSec: 5 }), clip({ id: "clip-1" })],
            selection,
            selectedTrackId: "track-1",
            translate,
        });
        expect(model.nodes.map((node) => node.kind)).toEqual(["track", "clip", "clip"]);
        expect(model.nodes[1]!.entityId).toBe("clip-1");
        expect(model.nodes[2]!.entityId).toBe("clip-2");
        expect(model.nodes[1]!.selected).toBe(true);
        expect(model.nodes[0]!.selected).toBe(true);
        expect(model.nodes[1]!.level).toBe(2);
        expect(model.nodes[1]!.posInSet).toBe(1);
        expect(model.nodes[1]!.setSize).toBe(2);
        expect(model.nodes[1]!.name).toContain("a11y_timeline_clip_name");
        expect(model.nodes[1]!.description).toContain("a11y_timeline_clip_description");
    });

    it("uses the localized unnamed fallback and empty label", () => {
        const unnamed = buildTimelineA11yModel({
            tracks: [track({ name: "   " })],
            clips: [],
            selection: { ids: [], primaryId: null, intentional: false, anchorId: null },
            selectedTrackId: null,
            translate,
        });
        expect(unnamed.nodes[0]!.name).toContain("a11y_timeline_track_unnamed");
        const empty = buildTimelineA11yModel({
            tracks: [],
            clips: [],
            selection: { ids: [], primaryId: null, intentional: false, anchorId: null },
            selectedTrackId: null,
            translate,
        });
        expect(empty.empty).toBe(true);
        expect(empty.label).toBe("a11y_timeline_empty");
    });

    it("projects takes only when requested and keeps the active take selected", () => {
        const takes = [
            {
                id: "t1",
                name: "A",
                gain: 1,
                sourceStartSec: 0,
                sourceEndSec: 2,
                playbackRate: 1,
                reversed: false,
                loopEnabled: false,
                channelMode: 0,
            },
            {
                id: "t2",
                name: "B",
                gain: 1,
                sourceStartSec: 0,
                sourceEndSec: 2,
                playbackRate: 1,
                reversed: false,
                loopEnabled: false,
                channelMode: 0,
            },
        ];
        const base = {
            tracks: [track()],
            clips: [clip({ takes, activeTakeId: "t2" })],
            selection,
            selectedTrackId: "track-1",
            translate,
        };
        expect(
            buildTimelineA11yModel(base).nodes.filter((node) => node.kind === "take"),
        ).toHaveLength(0);
        const expanded = buildTimelineA11yModel({ ...base, showAllTakes: true });
        const takeNodes = expanded.nodes.filter((node) => node.kind === "take");
        expect(takeNodes).toHaveLength(2);
        expect(takeNodes[1]!.selected).toBe(true);
        expect(takeNodes[1]!.active).toBe(true);
        expect(takeNodes[1]!.level).toBe(3);
        expect(takeNodes[1]!.setSize).toBe(2);
    });

    it("describes muted clips without losing the rest of the description", () => {
        const model = buildTimelineA11yModel({
            tracks: [track()],
            clips: [clip({ muted: true })],
            selection,
            selectedTrackId: "track-1",
            translate,
        });
        expect(model.nodes[1]!.description).toContain("a11y_timeline_clip_muted");
    });

    it("windows a large tree around the active node while preserving full-set metadata", () => {
        const nodes = Array.from({ length: 200 }, (_, index) => ({
            key: `clip:${index}`,
            posInSet: index + 1,
            setSize: 200,
        }));
        const windowed = windowTimelineA11yNodes(nodes, "clip:150", 40);
        expect(windowed).toHaveLength(40);
        expect(windowed[0]!.posInSet).toBe(131);
        expect(windowed[0]!.setSize).toBe(200);
        expect(windowed.some((node) => node.key === "clip:150")).toBe(true);
        expect(windowTimelineA11yNodes(nodes.slice(0, 10), null, 40)).toHaveLength(10);
    });
});
