/**
 * 循环试听的排程（F-10）。
 *
 * 【要钉死什么】一个周期的事件表必须**恰好**等于「把音符裁进周期」的结果：
 * 跨边界的音符被切在边界上（而不是自然延长），同一时刻先 off 再 on（同一音高
 * 相接时不能被后一枚吞掉），被隐藏 / 不可听的通道不发声。
 */
import { describe, expect, it } from "vitest";

import { clipNotesToCycle, planLoopAudition } from "./loopAudition";
import type { MidiNote } from "./types";

function note(startSec: number, endSec: number, pitch = 60, channel = 0): MidiNote {
    return {
        startSec,
        endSec,
        note: pitch,
        velocity: 100,
        channel,
        muted: false,
        releaseVelocity: 0,
    };
}

describe("clipNotesToCycle", () => {
    it("落在周期里的音符换成周期相对坐标", () => {
        const spans = clipNotesToCycle({
            notes: [note(10.5, 11)],
            regionStartSec: 10,
            cycleSec: 2,
        });
        expect(spans).toHaveLength(1);
        expect(spans[0]!.startSec).toBeCloseTo(0.5, 9);
        expect(spans[0]!.endSec).toBeCloseTo(1, 9);
    });

    it("跨过周期末尾的音符被切在边界上（那是真实的接缝）", () => {
        const spans = clipNotesToCycle({
            notes: [note(11.5, 12.5)],
            regionStartSec: 10,
            cycleSec: 2,
        });
        expect(spans[0]!.startSec).toBeCloseTo(1.5, 9);
        expect(spans[0]!.endSec).toBeCloseTo(2, 9);
    });

    it("从周期之前开始的音符被切在 0", () => {
        const spans = clipNotesToCycle({
            notes: [note(9.5, 10.4)],
            regionStartSec: 10,
            cycleSec: 2,
        });
        expect(spans[0]!.startSec).toBeCloseTo(0, 9);
        expect(spans[0]!.endSec).toBeCloseTo(0.4, 9);
    });

    it("完全在周期之外的音符不出现", () => {
        expect(
            clipNotesToCycle({ notes: [note(20, 21)], regionStartSec: 10, cycleSec: 2 }),
        ).toEqual([]);
    });

    it("静音音符不试听", () => {
        const muted = { ...note(10, 11), muted: true };
        expect(clipNotesToCycle({ notes: [muted], regionStartSec: 10, cycleSec: 2 })).toEqual([]);
    });

    it("被隐藏的通道不试听（看不见 = 听不见）", () => {
        const spans = clipNotesToCycle({
            notes: [note(10, 11, 60, 3)],
            regionStartSec: 10,
            cycleSec: 2,
            visibleChannels: 0b0001,
        });
        expect(spans).toEqual([]);
    });

    it("不可听的通道不试听（试听掩码）", () => {
        const spans = clipNotesToCycle({
            notes: [note(10, 11, 60, 0)],
            regionStartSec: 10,
            cycleSec: 2,
            audibleChannels: 0b0010,
        });
        expect(spans).toEqual([]);
    });
});

describe("planLoopAudition", () => {
    it("每枚音符一对 on / off，按时间升序", () => {
        const events = planLoopAudition({
            notes: [note(10, 10.5), note(11, 11.5)],
            regionStartSec: 10,
            cycleSec: 2,
        });
        expect(events.map((e) => [e.kind, e.atSec])).toEqual([
            ["on", 0],
            ["off", 0.5],
            ["on", 1],
            ["off", 1.5],
        ]);
    });

    it("同一时刻先 off 再 on（同一音高相接不能被吞）", () => {
        // 第一枚在 0.5 结束，第二枚在 0.5 开始，同一音高。
        const events = planLoopAudition({
            notes: [note(10, 10.5), note(10.5, 11)],
            regionStartSec: 10,
            cycleSec: 2,
        });
        const at05 = events.filter((e) => Math.abs(e.atSec - 0.5) < 1e-9);
        expect(at05.map((e) => e.kind)).toEqual(["off", "on"]);
    });

    it("周期边界处的 on 与 off 也在同一时刻（接缝本身）", () => {
        const events = planLoopAudition({
            notes: [note(10, 10.1), note(11.9, 12.1)],
            regionStartSec: 10,
            cycleSec: 2,
        });
        const last = events[events.length - 1]!;
        expect(last.kind).toBe("off");
        expect(last.atSec).toBeCloseTo(2, 9);
    });

    it("空内容产生空表（不崩）", () => {
        expect(planLoopAudition({ notes: [], regionStartSec: 0, cycleSec: 1 })).toEqual([]);
    });
});
