/**
 * Take 级音符缓存：补水写对应 Take，编辑快照覆盖写（F8 / F9 / I402）。
 *
 * 【为什么不是组件测试】这两条 reducer 是"lite 载荷之后 lane 还在不在"的唯一
 * 写入口。组件测试只能证明"它调了 action"，证明不了 action 真的写进了
 * `clip.takes[i].midiTakeNoteData` 而不是又写回扁平字段。
 */
import { configureStore } from "@reduxjs/toolkit";
import { describe, expect, it } from "vitest";

import sessionReducer from "./sessionSlice";

const note = (pitch: number) => ({
    note: pitch,
    startSec: 0,
    endSec: 0.5,
    velocity: 100,
    releaseVelocity: 0,
    channel: 0,
    muted: false,
});

function makeStore() {
    const store = configureStore({ reducer: { session: sessionReducer } });
    store.dispatch({
        type: "session/applyTimelinePayload",
        payload: {
            tracks: [{ id: "track-1", name: "Track 1", parent_id: null, color: "blue" }],
            clips: [
                {
                    id: "mix",
                    track_id: "track-1",
                    name: "Mix",
                    start_sec: 0,
                    length_sec: 3,
                    color: "blue",
                    active_take_id: "midi-a",
                    midi_take_content_hash: "hash-a",
                    midi_take_note_count: 1,
                    takes: [
                        {
                            id: "midi-a",
                            name: "MIDI A",
                            midi_content_kind: "midi_take",
                            midi_take_note_count: 1,
                            midi_take_content_hash: "hash-a",
                            midi_take_length_sec: 1,
                        },
                        {
                            id: "midi-b",
                            name: "MIDI B",
                            midi_content_kind: "midi_take",
                            midi_take_note_count: 1,
                            midi_take_content_hash: "hash-b",
                            midi_take_length_sec: 2,
                        },
                    ],
                },
            ],
            selected_track_id: "track-1",
            selected_clip_id: "mix",
        },
    } as never);
    return store;
}

function clip(store: ReturnType<typeof makeStore>) {
    return store.getState().session.clips.find((entry) => entry.id === "mix")!;
}

describe("hydrateMidiTakeNotes", () => {
    it("写非活跃 Take，不动扁平投影", () => {
        const store = makeStore();
        store.dispatch({
            type: "session/hydrateMidiTakeNotes",
            payload: { clipId: "mix", takeId: "midi-b", contentHash: "hash-b", notes: [note(72)] },
        });
        const take = clip(store).takes!.find((entry) => entry.id === "midi-b")!;
        expect(take.midiTakeNoteData).toHaveLength(1);
        expect(take.midiTakeNoteData![0]!.note).toBe(72);
        expect(clip(store).midiTakeNoteData ?? []).toHaveLength(0);
    });

    it("写 active Take 时同步写扁平投影", () => {
        const store = makeStore();
        store.dispatch({
            type: "session/hydrateMidiTakeNotes",
            payload: { clipId: "mix", takeId: "midi-a", contentHash: "hash-a", notes: [note(60)] },
        });
        expect(clip(store).takes![0]!.midiTakeNoteData).toHaveLength(1);
        expect(clip(store).midiTakeNoteData).toHaveLength(1);
    });

    it("哈希不匹配的响应不写入", () => {
        const store = makeStore();
        store.dispatch({
            type: "session/hydrateMidiTakeNotes",
            payload: { clipId: "mix", takeId: "midi-b", contentHash: "stale", notes: [note(72)] },
        });
        expect(clip(store).takes![1]!.midiTakeNoteData ?? []).toHaveLength(0);
    });

    it("已有内容时不覆盖（补水只补空）", () => {
        const store = makeStore();
        store.dispatch({
            type: "session/hydrateMidiTakeNotes",
            payload: { clipId: "mix", takeId: "midi-b", contentHash: "hash-b", notes: [note(72)] },
        });
        store.dispatch({
            type: "session/hydrateMidiTakeNotes",
            payload: { clipId: "mix", takeId: "midi-b", contentHash: "hash-b", notes: [note(48)] },
        });
        expect(clip(store).takes![1]!.midiTakeNoteData![0]!.note).toBe(72);
    });
});

describe("syncTakeMidiNotes", () => {
    it("编辑器权威快照覆盖 Take 与扁平投影", () => {
        const store = makeStore();
        store.dispatch({
            type: "session/syncTakeMidiNotes",
            payload: { clipId: "mix", takeId: "midi-a", contentHash: "hash-a2", notes: [note(61)] },
        });
        const current = clip(store);
        expect(current.takes![0]!.midiTakeNoteData![0]!.note).toBe(61);
        expect(current.midiTakeNoteData![0]!.note).toBe(61);
        expect(current.takes![0]!.midiTakeContentHash).toBe("hash-a2");
    });

    it("非活跃 Take 的编辑不碰扁平投影", () => {
        const store = makeStore();
        store.dispatch({
            type: "session/syncTakeMidiNotes",
            payload: { clipId: "mix", takeId: "midi-b", contentHash: "hash-b2", notes: [note(73)] },
        });
        expect(clip(store).takes![1]!.midiTakeNoteData![0]!.note).toBe(73);
        expect(clip(store).midiTakeNoteData ?? []).toHaveLength(0);
    });
});
