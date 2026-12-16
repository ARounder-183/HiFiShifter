// 载荷规约层：缺字段 = 不动、坏形状 = 整份丢弃。
//
// 【为什么这些用例是门禁而不是"覆盖率"】事故现场是"一个没有 tracks 的载荷被当成
// 全量时间线"，它让 reduce 抛在 Immer 的 produce 内部，于是手势深度永远减不回来、
// 时间轴冻死。要防住这一类，必须对**每一种**后端形状都钉一条"不抛、且不乱铺"。
import { describe, expect, it } from "vitest";
import { isTimelinePatchEmpty, readTimelinePatch } from "./timelinePatch";

describe("readTimelinePatch", () => {
    it("全量载荷：tracks / clips / 选中 / BPM / 工程都进补丁", () => {
        const patch = readTimelinePatch({
            revision: 7,
            tracks: [{ id: "t1" }],
            clips: [{ id: "c1" }],
            selected_track_id: "t1",
            selected_clip_id: "c1",
            bpm: 128,
            playhead_sec: 3.5,
            project_sec: 120,
            project: { name: "P" },
            disabled_group_ids: ["g1"],
            tempo_map: [],
        });
        expect(patch).not.toBeNull();
        expect(patch?.revision).toBe(7);
        expect(patch?.tracks).toHaveLength(1);
        expect(patch?.clips).toHaveLength(1);
        expect(patch?.selectedTrackId).toBe("t1");
        expect(patch?.selectedClipId).toBe("c1");
        expect(patch?.bpm).toBe(128);
        expect(patch?.playheadSec).toBe(3.5);
        expect(patch?.projectSec).toBe(120);
        expect(patch?.disabledGroupIds).toEqual(["g1"]);
        expect(patch?.tempoMap).toEqual([]);
    });

    it("只有 clips 的载荷：tracks 保持 undefined（缺字段 = 不动）", () => {
        const patch = readTimelinePatch({ clips: [{ id: "c1" }], revision: 3 });
        expect(patch?.clips).toHaveLength(1);
        expect(patch?.tracks).toBeUndefined();
        expect(patch?.selectedTrackId).toBeUndefined();
    });

    it("只有 tracks 的载荷：clips 保持 undefined", () => {
        const patch = readTimelinePatch({ tracks: [], selected_track_id: null });
        expect(patch?.tracks).toEqual([]);
        expect(patch?.clips).toBeUndefined();
        expect(patch?.selectedTrackId).toBeNull();
    });

    it("瘦身载荷（无 midi_note_data / waveform_preview）照常规约", () => {
        const patch = readTimelinePatch({
            revision: "9007199254740993",
            tracks: [],
            clips: [{ id: "c1", midi_take_content_hash: "h" }],
        });
        expect(patch?.revision).toBe(9007199254740992);
        expect(patch?.clips?.[0].midi_take_content_hash).toBe("h");
    });

    it("坏形状整份丢弃：tracks 不是数组", () => {
        expect(readTimelinePatch({ tracks: "nope", clips: [] })).toBeNull();
        expect(readTimelinePatch({ tracks: null, clips: [] })).toBeNull();
    });

    it("坏形状整份丢弃：clips 不是数组", () => {
        expect(readTimelinePatch({ tracks: [], clips: { id: "c1" } })).toBeNull();
    });

    it("坏形状整份丢弃：非对象载荷", () => {
        expect(readTimelinePatch(null)).toBeNull();
        expect(readTimelinePatch(undefined)).toBeNull();
        expect(readTimelinePatch("{}")).toBeNull();
        expect(readTimelinePatch([])).toBeNull();
        expect(readTimelinePatch(42)).toBeNull();
    });

    it("标量字段类型不对只当作「没提到」，不毁掉整份载荷", () => {
        const patch = readTimelinePatch({ bpm: "fast", playhead_sec: Number.NaN, clips: [] });
        expect(patch?.clips).toEqual([]);
        expect(patch?.bpm).toBeUndefined();
        expect(patch?.playheadSec).toBeUndefined();
    });

    it("空补丁：只有版本号时 isTimelinePatchEmpty 为真", () => {
        const patch = readTimelinePatch({ revision: 1 });
        expect(patch).not.toBeNull();
        expect(isTimelinePatchEmpty(patch!)).toBe(true);
        expect(isTimelinePatchEmpty(readTimelinePatch({ clips: [] })!)).toBe(false);
    });
});
