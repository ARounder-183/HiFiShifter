/**
 * 同轨道其它 MIDI 片段的鬼影（参考层）。
 *
 * 三条契约：**只画界内的**、**坐标经过两次映射**、**映射不出来就不猜**。
 * 最后一条尤其重要：邻居被反向 / 循环 / 播放速率推到窗口之外时，
 * `projectToSource` 会返回 null —— 那时画出来的每一个音符都是错的。
 */
import { describe, expect, it } from "vitest";

import type { MidiNote } from "../../../features/midiEditor/types";
import type { ClipInfo } from "../../../features/session/sessionTypes";
import { resolveClipConsumptionFromClip } from "../../../features/timeline/clipConsumption";
import { ghostNotesFromItems } from "./midiGhostItems";

function clip(overrides: Partial<ClipInfo>): ClipInfo {
    return {
        id: "c1",
        trackId: "t1",
        startSec: 0,
        lengthSec: 16,
        sourceStartSec: 0,
        sourceEndSec: 16,
        playbackRate: 1,
        reversed: false,
        loopEnabled: false,
        loopPeriodSec: null,
        ...overrides,
    } as ClipInfo;
}

function note(startSec: number, endSec: number, pitch = 60): MidiNote {
    return {
        startSec,
        endSec,
        note: pitch,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
    };
}

describe("ghostNotesFromItems", () => {
    const target = clip({ id: "a", startSec: 0, lengthSec: 16 });
    /** 本片段的消费描述（唯一转换点：`resolveClipConsumptionFromClip`）。 */
    const targetWindow = resolveClipConsumptionFromClip(target);

    it("邻居的源域秒经工程域映射到本片段源域", () => {
        const neighbour = clip({ id: "b", startSec: 8, lengthSec: 8 });
        const ghosts = ghostNotesFromItems({
            sources: [{ window: neighbour, notes: [note(1, 2)] }],
            clip: target,
            consumption: targetWindow,
        });
        // b 的源 1s ⇒ 工程 9s ⇒ 本片段源 9s。
        expect(ghosts).toHaveLength(1);
        expect(ghosts[0]!.startSec).toBeCloseTo(9, 6);
        expect(ghosts[0]!.endSec).toBeCloseTo(10, 6);
    });

    it("落在本片段之外的邻居音符被裁掉（越界音符有专门的样式，不靠鬼影表达）", () => {
        const neighbour = clip({ id: "b", startSec: 20, lengthSec: 8 });
        expect(
            ghostNotesFromItems({
                sources: [{ window: neighbour, notes: [note(1, 2)] }],
                clip: target,
                consumption: targetWindow,
            }),
        ).toEqual([]);
    });

    it("播放速率参与映射（邻居被拉快一倍 ⇒ 工程位置减半）", () => {
        const neighbour = clip({ id: "b", startSec: 4, lengthSec: 8, playbackRate: 2 });
        const ghosts = ghostNotesFromItems({
            sources: [{ window: neighbour, notes: [note(2, 3)] }],
            clip: target,
            consumption: targetWindow,
        });
        // 源 2s ÷ 2 = 1s ⇒ 工程 5s ⇒ 本片段源 5s。
        expect(ghosts[0]!.startSec).toBeCloseTo(5, 6);
    });

    it("反向邻居的递减映射不会产生负长度鬼影", () => {
        const neighbour = clip({
            id: "b",
            startSec: 0,
            lengthSec: 8,
            sourceStartSec: 0,
            sourceEndSec: 8,
            reversed: true,
        });
        const ghosts = ghostNotesFromItems({
            sources: [{ window: neighbour, notes: [note(1, 2)] }],
            clip: target,
            consumption: targetWindow,
        });
        expect(ghosts).toHaveLength(1);
        expect(ghosts[0]!.startSec).toBeCloseTo(6, 6);
        expect(ghosts[0]!.endSec).toBeCloseTo(7, 6);
    });

    it("没有本片段（草稿态）⇒ 空：没有坐标可映射", () => {
        expect(
            ghostNotesFromItems({
                sources: [{ window: clip({ id: "b", startSec: 0 }), notes: [note(0, 1)] }],
                clip: null,
                consumption: targetWindow,
            }),
        ).toEqual([]);
    });

    it("映射不出来（窗口之外）⇒ 丢弃，不猜一个位置", () => {
        // 邻居的源窗口从 4s 开始，源 0.5s 在窗口之前。
        const neighbour = clip({ id: "b", startSec: 0, sourceStartSec: 4, sourceEndSec: 16 });
        expect(
            ghostNotesFromItems({
                sources: [{ window: neighbour, notes: [note(0.5, 1)] }],
                clip: target,
                consumption: targetWindow,
            }),
        ).toEqual([]);
    });

    it("多枚音符保持顺序，且不修改源对象", () => {
        const neighbour = clip({ id: "b", startSec: 2, lengthSec: 8 });
        const notes = [note(0, 1), note(2, 3)];
        const ghosts = ghostNotesFromItems({
            sources: [{ window: neighbour, notes }],
            clip: target,
            consumption: targetWindow,
        });
        expect(ghosts.map((entry) => entry.startSec)).toEqual([2, 4]);
        expect(notes[0]!.startSec).toBe(0);
    });
});
