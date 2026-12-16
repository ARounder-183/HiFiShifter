// @vitest-environment jsdom
// 假后端的 MIDI 面必须**真的改状态**（计划 I644）。
//
// 【为什么这条门禁存在】假后端最容易写成的形状是 `return { ok: true }` —— 它让所有
// 界面门禁都变绿，却什么也没发生。于是"音高来源打开了"在验收里成立、在真机上没有。
// 这里逐条钉住：空 take、mute、音高来源、keepIndices、bake、split、非 ARA 建 item。
import { beforeEach, describe, expect, it } from "vitest";

import { installMockBackend } from "./mockBackend";

type Json = Record<string, unknown>;
type MockApi = Record<string, (...args: unknown[]) => Json>;

function api(): MockApi {
    return (window as unknown as { pywebview: { api: MockApi } }).pywebview.api;
}

function note(startSec: number, pitch: number): Record<string, unknown> {
    return {
        start_sec: startSec,
        end_sec: startSec + 0.5,
        note: pitch,
        velocity: 100,
        channel: 0,
        muted: false,
        release_velocity: 0,
    };
}

async function createClip(notes: Array<Record<string, unknown>>) {
    const created = await api().create_midi_clip({
        trackId: "track-1",
        startSec: 0,
        lengthSec: 4,
        init: { notes },
    });
    expect(created.ok).toBe(true);
    return { clipId: String(created.clipId), takeId: String(created.takeId) };
}

async function readTake(clipId: string) {
    const snapshot = await api().get_midi_take(clipId, null);
    expect(snapshot.ok).toBe(true);
    return snapshot.snapshot as unknown as {
        contentHash: string;
        data: { notes: Array<Record<string, unknown>> };
        pitch_source: { enabled: boolean; options: { channels: number } };
    };
}

beforeEach(() => {
    installMockBackend();
});

describe("假后端的 MIDI 面", () => {
    it("空 take 是正常状态：读得到、写得进", async () => {
        const { clipId, takeId } = await createClip([]);
        const empty = await readTake(clipId);
        expect(empty.data.notes).toHaveLength(0);
        const edited = await api().edit_midi_take(clipId, takeId, {
            expectedHash: empty.contentHash,
            ops: [{ type: "replace_notes", notes: [] }],
        });
        expect(edited.ok).toBe(true);
        expect((await readTake(clipId)).data.notes).toHaveLength(0);
    });

    it("mute 是标记：音符留在表里，只是 muted", async () => {
        const notes = [note(0, 60), note(1, 64)];
        const { clipId, takeId } = await createClip(notes);
        const before = await readTake(clipId);
        const edited = await api().edit_midi_take(clipId, takeId, {
            expectedHash: before.contentHash,
            ops: [
                {
                    type: "update_notes",
                    updates: [{ index: 0, note: { ...notes[0], muted: true } }],
                },
            ],
        });
        expect(edited.ok).toBe(true);
        const after = await readTake(clipId);
        expect(after.data.notes).toHaveLength(2);
        expect(after.data.notes[0].muted).toBe(true);
    });

    it("音高来源真的改状态（不是 ok:true 空操作）", async () => {
        const { clipId } = await createClip([note(0, 60)]);
        const applied = await api().set_midi_pitch_source(clipId, null, {
            enabled: true,
            options: { channels: 1 << 2, flatten: "lowest", fill_gaps: true },
        });
        expect(applied.ok).toBe(true);
        const after = await readTake(clipId);
        expect(after.pitch_source.enabled).toBe(true);
        expect(after.pitch_source.options.channels).toBe(1 << 2);
    });

    it("keepIndices 把其余音符写成 mute（不是删掉）", async () => {
        const { clipId } = await createClip([note(0, 60), note(1, 64), note(2, 67)]);
        await api().set_midi_pitch_source(clipId, null, { enabled: true }, [1]);
        const after = await readTake(clipId);
        expect(after.data.notes.map((entry) => entry.muted)).toEqual([true, false, true]);
    });

    it("bake 返回新片段，并且它出现在时间线里", async () => {
        const { clipId } = await createClip([note(0, 60), note(1, 64)]);
        await api().set_midi_pitch_source(clipId, null, {
            enabled: true,
            options: { channels: 0xffff, flatten: "highest", fill_gaps: true },
        });
        const baked = await api().bake_midi_pitch_source({
            sourceClipId: clipId,
            target: "same_track",
            name: "Baked",
        });
        expect(baked.ok).toBe(true);
        const createdIds = baked.created_clip_ids as string[];
        expect(createdIds).toHaveLength(1);
        const createdId = createdIds[0];
        const clips = baked.clips as Array<{ id: string }>;
        expect(clips.some((clip) => clip.id === createdId)).toBe(true);
    });

    it("split 用新片段替换源片段", async () => {
        const { clipId } = await createClip([note(0, 60)]);
        const split = await api().split_midi_clip_tracks(clipId, [0]);
        expect(split.ok).toBe(true);
        const createdIds = split.created_clip_ids as string[];
        expect(createdIds.length).toBeGreaterThan(0);
        const clips = split.clips as Array<{ id: string }>;
        expect(clips.some((clip) => clip.id === clipId)).toBe(false);
    });

    it("非 ARA：新建宿主 item 回执带 imported_clip_id", async () => {
        const created = await api().create_midi_item({
            trackId: "track-1",
            startSec: 1,
            lengthSec: 4,
            init: { notes: [note(0, 60)] },
        });
        expect(created.ok).toBe(true);
        expect(typeof created.imported_clip_id).toBe("string");
        const timeline = await api().get_timeline_state();
        const clips = timeline.clips as Array<{ id: string; midi_take_note_count?: number }>;
        const clip = clips.find((entry) => entry.id === created.imported_clip_id);
        expect(clip).toBeDefined();
        expect(clip?.midi_take_note_count).toBe(1);
    });
});
