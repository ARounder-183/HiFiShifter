import { expect, test } from "vitest";

import reducer, { beginInteraction, endInteraction } from "./sessionSlice";
import { setClipsStateBulkRemote } from "./thunks/timelineThunks";
import { computeAutoCrossfadeUpdates } from "../../components/layout/timeline/hooks/autoCrossfade";
import type { TimelineResult } from "../../types/api";

function timeline(start: number, revision: number): TimelineResult {
    return {
        ok: true,
        tracks: [
            {
                id: "host-track",
                name: "Track",
                volume: 1,
                muted: false,
                solo: false,
                compose_enabled: true,
                pitch_analysis_algo: "world",
                color: "#74787e",
            },
        ],
        clips: [
            {
                id: "host-clip",
                track_id: "host-track",
                name: "clip",
                color: "#74787e",
                start_sec: start,
                length_sec: 1,
                source_start_sec: 0,
                source_end_sec: 1,
                playback_rate: 1,
                gain: 1,
                muted: false,
            },
        ],
        selected_track_id: "host-track",
        selected_clip_id: "host-clip",
        playhead_sec: 0,
        project_sec: 10,
        bpm: 120,
        disabled_group_ids: [],
        revision,
    } as TimelineResult;
}

test("a gesture commit settles the bulk snapshot immediately while the lock is held", () => {
    const initial = reducer(undefined, { type: "@@INIT" });
    const locked = reducer(initial, beginInteraction());
    const arg = { updates: [] };
    const deferred = reducer(
        locked,
        setClipsStateBulkRemote.fulfilled(timeline(5, 2), "without-settle", arg),
    );
    expect(deferred.timelineRevision).toBe(locked.timelineRevision);
    expect(deferred._deferredSnapshot).not.toBeNull();

    const settled = reducer(
        locked,
        setClipsStateBulkRemote.fulfilled(timeline(5, 2), "with-settle", {
            ...arg,
            settlesGesture: true,
        }),
    );
    expect(settled.timelineRevision).toBe(2);
    expect(settled.clips[0]?.startSec).toBe(5);
});

test("an old deferred snapshot cannot revert a later settled commit", () => {
    const initial = reducer(undefined, { type: "@@INIT" });
    let state = reducer(initial, beginInteraction());
    state = reducer(
        state,
        setClipsStateBulkRemote.fulfilled(timeline(5, 1), "old", { updates: [] }),
    );
    state = reducer(
        state,
        setClipsStateBulkRemote.fulfilled(timeline(7, 2), "new", {
            updates: [],
            settlesGesture: true,
        }),
    );
    expect(state.clips[0]?.startSec).toBe(7);
    state = reducer(state, endInteraction());
    expect(state.clips[0]?.startSec).toBe(7);
    expect(state.timelineRevision).toBe(2);
});

test("auto crossfade computed from the new geometry returns non-empty updates", () => {
    const session = {
        clips: [
            {
                id: "a",
                trackId: "t",
                startSec: 0,
                lengthSec: 4,
                autoFadeInSec: 0,
                autoFadeOutSec: 0,
            },
            {
                id: "b",
                trackId: "t",
                startSec: 3,
                lengthSec: 5,
                autoFadeInSec: 0,
                autoFadeOutSec: 0,
            },
        ],
    };
    const updates = computeAutoCrossfadeUpdates(
        session as unknown as Parameters<typeof computeAutoCrossfadeUpdates>[0],
        ["a"],
    );
    expect(updates.length).toBeGreaterThan(0);
    const a = updates.find((update) => update.clipId === "a");
    const b = updates.find((update) => update.clipId === "b");
    expect(a?.autoFadeOutSec).toBeCloseTo(1);
    expect(b?.autoFadeInSec).toBeCloseTo(1);
});
