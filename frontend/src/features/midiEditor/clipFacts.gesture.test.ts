/**
 * ★ 手势期间的音域冻结（I47）。
 *
 * 【要钉死什么】音域来自"当前有哪些音符"。手势期间窗口逐帧变化 ⇒ 可见音符逐帧
 * 变化 ⇒ 音域跟着变 ⇒ 整块预览**上下呼吸**。它与行格栅的取整误差叠加，就是用户
 * 描述的"线在跳、粗细不一"。
 *
 * 冻结只是给"音域是多少"这个答案加一个时间维度：捕获一次、期间不变、松手即恢复。
 */
import { beforeEach, describe, expect, it } from "vitest";

import {
    freezeMidiClipPitchRange,
    frozenMidiClipPitchRange,
    readMidiClipFacts,
    releaseMidiClipPitchRange,
    resetMidiClipFactsForTests,
} from "./clipFacts";

beforeEach(() => {
    resetMidiClipFactsForTests();
});

const NARROW = [
    { startSec: 0, endSec: 1, note: 60 },
    { startSec: 1, endSec: 2, note: 64 },
];
const WIDE = [
    { startSec: 0, endSec: 1, note: 36 },
    { startSec: 1, endSec: 2, note: 84 },
];

describe("音域冻结", () => {
    it("冻结之后，内容变化不再改变音域", () => {
        const clipId = "clip-freeze";
        const first = readMidiClipFacts({ clipId, generation: "g1", notes: NARROW });
        freezeMidiClipPitchRange(clipId);
        expect(frozenMidiClipPitchRange(clipId)).toEqual(first.pitchRange);

        // 手势中途内容变宽（拖一枚音符到远处）：音域必须**不动**。
        const second = readMidiClipFacts({ clipId, generation: "g2", notes: WIDE });
        expect(second.pitchRange).toEqual(first.pitchRange);
        // 但内容音域（读数用）仍然是实时的 —— 冻结的是**绘制标尺**，不是事实。
        expect(second.contentRange).toEqual({ min: 36, max: 84 });
        expect(second.noteCount).toBe(2);
    });

    it("释放之后立刻回到实时音域", () => {
        const clipId = "clip-release";
        readMidiClipFacts({ clipId, generation: "g1", notes: NARROW });
        freezeMidiClipPitchRange(clipId);
        readMidiClipFacts({ clipId, generation: "g2", notes: WIDE });
        releaseMidiClipPitchRange(clipId);
        expect(frozenMidiClipPitchRange(clipId)).toBeNull();
        const live = readMidiClipFacts({ clipId, generation: "g2", notes: WIDE });
        expect(live.contentRange).toEqual({ min: 36, max: 84 });
        // 实时音域以内容为中心撑到最小跨度，因此比窄范围宽得多。
        expect(live.pitchRange.max - live.pitchRange.min).toBeGreaterThanOrEqual(12);
    });

    it("冻结是幂等的：手势期间每帧调用都只捕获第一次", () => {
        const clipId = "clip-idempotent";
        readMidiClipFacts({ clipId, generation: "g1", notes: NARROW });
        freezeMidiClipPitchRange(clipId);
        const snapshot = frozenMidiClipPitchRange(clipId);
        readMidiClipFacts({ clipId, generation: "g2", notes: WIDE });
        freezeMidiClipPitchRange(clipId);
        expect(frozenMidiClipPitchRange(clipId)).toEqual(snapshot);
    });

    it("没有事实时冻结是空操作（第一份事实本身就是快照）", () => {
        const clipId = "clip-no-facts";
        freezeMidiClipPitchRange(clipId);
        expect(frozenMidiClipPitchRange(clipId)).toBeNull();
        readMidiClipFacts({ clipId, generation: "g1", notes: NARROW });
        freezeMidiClipPitchRange(clipId);
        expect(frozenMidiClipPitchRange(clipId)).not.toBeNull();
    });
});
