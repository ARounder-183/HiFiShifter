/**
 * 作用域载荷（`scope_clip_ids`）的前端契约。
 *
 * 【要钉死什么】后端在一次批量编辑里只回被改过的那几条 clip（R2 的另一半）。
 * 前端必须**按 id 合并**，而且未被点名的片段要保持**对象引用不变** —— 换成新对象
 * 会让时间轴把那条片段的预览与折线全部重算，等于把「只改两条」重新放大成
 * 「整条时间线重建」。
 */
import { describe, expect, it } from "vitest";

import { applyTimelineState } from "./sessionSlice/helpersTimeline";
import { initialState } from "./sessionSlice/initialState";
import type { SessionState } from "./sessionSlice/types";
import type { TimelineState } from "../../types/api";

function clip(id: string, startSec: number) {
    return {
        id,
        track_id: "track",
        name: id,
        color: "#74787e",
        start_sec: startSec,
        length_sec: 1,
        source_start_sec: 0,
        source_end_sec: 1,
        playback_rate: 1,
        gain: 1,
        muted: false,
        pitch_range: { min: startSec, max: startSec + 12 },
    };
}

function payload(args: {
    clips: ReturnType<typeof clip>[];
    scope?: string[] | unknown;
    revision?: number;
}): TimelineState {
    const base: Record<string, unknown> = {
        ok: true,
        tracks: [
            {
                id: "track",
                name: "Track",
                volume: 1,
                muted: false,
                solo: false,
                compose_enabled: false,
                pitch_analysis_algo: "world",
                color: "#74787e",
            },
        ],
        clips: args.clips,
        selected_track_id: "track",
        selected_clip_id: null,
        playhead_sec: 0,
        project_sec: 30,
        bpm: 120,
        disabled_group_ids: [],
    };
    if (args.scope !== undefined) base.scope_clip_ids = args.scope;
    if (args.revision !== undefined) base.revision = args.revision;
    return base as unknown as TimelineState;
}

function freshState(): SessionState {
    return JSON.parse(JSON.stringify(initialState)) as SessionState;
}

function apply(state: SessionState, timeline: TimelineState): SessionState {
    const next = { ...state };
    applyTimelineState(next, timeline, {});
    return next;
}

/** 先铺一份三条片段的全量状态，作为后续作用域载荷的基线。 */
function seeded(): SessionState {
    return apply(
        freshState(),
        payload({ clips: [clip("a", 0), clip("b", 1), clip("c", 2)], revision: 1 }),
    );
}

describe("applyTimelineState · 作用域载荷", () => {
    it("只更新被点名的片段，其余片段一个都不删", () => {
        const state = seeded();
        const next = apply(state, payload({ clips: [clip("b", 5)], scope: ["b"], revision: 2 }));
        expect(next.clips.map((item) => item.id)).toEqual(["a", "b", "c"]);
        expect(next.clips.find((item) => item.id === "b")!.startSec).toBe(5);
        expect(next.clips.find((item) => item.id === "a")!.startSec).toBe(0);
        expect(next.clips.find((item) => item.id === "c")!.startSec).toBe(2);
    });

    it("★ 作用域外的片段保持**对象引用**不变（否则整条时间线会被重建）", () => {
        const state = seeded();
        const before = new Map(state.clips.map((item) => [item.id, item] as const));
        const next = apply(state, payload({ clips: [clip("b", 5)], scope: ["b"], revision: 2 }));
        for (const item of next.clips) {
            if (item.id === "b") {
                expect(item).not.toBe(before.get("b"));
            } else {
                expect(item, `片段 ${item.id} 必须保持引用`).toBe(before.get(item.id));
            }
        }
    });

    it("作用域里出现新 id 时追加，而不是忽略", () => {
        const state = seeded();
        const next = apply(state, payload({ clips: [clip("d", 9)], scope: ["d"], revision: 2 }));
        expect(next.clips.map((item) => item.id)).toEqual(["a", "b", "c", "d"]);
    });

    it("没有作用域的载荷仍然是整份替换（旧行为逐字不变）", () => {
        const state = seeded();
        const next = apply(state, payload({ clips: [clip("b", 5)], revision: 2 }));
        expect(next.clips.map((item) => item.id)).toEqual(["b"]);
    });

    it("音高范围按 id 合并，不把其余片段的条目清空", () => {
        const state = seeded();
        const next = apply(state, payload({ clips: [clip("b", 1)], scope: ["b"], revision: 2 }));
        expect(next.clipPitchRanges.a).toEqual({ min: 0, max: 12 });
        expect(next.clipPitchRanges.c).toEqual({ min: 2, max: 14 });
        expect(next.clipPitchRanges.b).toEqual({ min: 1, max: 13 });
    });

    it("scope_clip_ids 形状不对时退回全量语义（不整份丢弃）", () => {
        const state = seeded();
        const next = apply(
            state,
            payload({ clips: [clip("b", 5)], scope: "b" as unknown, revision: 2 }),
        );
        // 退回全量：只剩载荷里那一条。语义收窄失败时「多刷几条」是安全的，
        // 而丢掉整份载荷会让这次编辑在界面上消失。
        expect(next.clips.map((item) => item.id)).toEqual(["b"]);
    });
});
