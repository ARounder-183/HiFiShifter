/**
 * 适配音域（F-6）：**只**调纵向标尺。
 *
 * 【为什么这条值得单独测】它是"最小跨度 12 个半音"这条保守规则的**显式逃生门**：
 * 时间轴预览故意把单音符 take 画成细带，而用户需要一个"我知道这条只有几个音，
 * 按我的意思铺满"的动作。判据只有两条 —— 它真的按内容音域取景，且它**不碰横向**。
 */
import { describe, expect, it, vi } from "vitest";

import { fitPitchRange } from "./midiCommandActions";
import type { MidiCommandContext } from "./midiCommandActions";

function note(pitch: number, index: number) {
    return {
        startSec: index,
        endSec: index + 0.5,
        note: pitch,
        velocity: 100,
        releaseVelocity: 0,
        channel: 0,
        muted: false,
    };
}

function context(pitches: number[]) {
    const zoomToPitchRange = vi.fn();
    const zoomToRange = vi.fn();
    const ctx = {
        baseNotes: () => pitches.map(note),
        viewportRef: { current: { zoomToPitchRange, zoomToRange } },
    } as unknown as MidiCommandContext;
    return { ctx, zoomToPitchRange, zoomToRange };
}

describe("fitPitchRange", () => {
    it("按内容音域取景（最低音 → 最高音）", () => {
        const { ctx, zoomToPitchRange } = context([72, 48, 60]);
        fitPitchRange(ctx);
        expect(zoomToPitchRange).toHaveBeenCalledWith(48, 72);
    });

    it("只调纵向：横向缩放一动不动", () => {
        const { ctx, zoomToRange } = context([48, 72]);
        fitPitchRange(ctx);
        expect(zoomToRange).not.toHaveBeenCalled();
    });

    it("没有音符时什么都不做（不把标尺缩到一个无意义的跨度）", () => {
        const { ctx, zoomToPitchRange } = context([]);
        fitPitchRange(ctx);
        expect(zoomToPitchRange).not.toHaveBeenCalled();
    });

    it("单音符也照做：这是用户显式要求的「铺满」", () => {
        const { ctx, zoomToPitchRange } = context([60]);
        fitPitchRange(ctx);
        expect(zoomToPitchRange).toHaveBeenCalledWith(60, 60);
    });
});
