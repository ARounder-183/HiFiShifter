/**
 * 挂起判定器：**在单测里逐毫秒驱动**，因此可以精确断言「第几次 tick 判定」。
 *
 * 【为什么这一条比接线更重要】真实故障里最贵的错误是**误报**：一个正常但稍慢的
 * 帧被判成挂起，于是日志被噪声淹没，而真正的挂起被埋掉。这里钉的就是边界。
 */
import { describe, expect, it } from "vitest";

import { stageIdFor } from "./beaconWire";
import { createHangDetector } from "./hangDetector";

const TICK = 250;

function snapshot(seq: number, stage = "midi.preview.rebuild", depth = 1) {
    return { seq, stageId: stageIdFor(stage), depth, stageStartedAtMs: 0 };
}

describe("hangDetector", () => {
    it("连续 missLimit 次没有前进才判定挂起（前 3 次不报）", () => {
        const detector = createHangDetector({ wallClock: () => 1_700_000_000_000 });
        let seq = 0;
        let now = 0;
        expect(detector.observe(snapshot(seq), now)).toBeNull();
        // 主线程继续心跳：每次观察都看到 seq 前进。
        for (let i = 0; i < 10; i += 1) {
            now += TICK;
            seq += 1;
            expect(detector.observe(snapshot(seq), now)).toBeNull();
        }
        // 主线程停止心跳：前 3 次不报，第 4 次判定。
        for (let i = 0; i < 3; i += 1) {
            now += TICK;
            expect(detector.observe(snapshot(seq), now)).toBeNull();
        }
        now += TICK;
        const event = detector.observe(snapshot(seq), now);
        expect(event?.kind).toBe("hang");
        expect(detector.hung).toBe(true);
    });

    it("★ 挂起记录里带阶段名与深度（这是唯一的归因信息）", () => {
        const detector = createHangDetector({ wallClock: () => 42 });
        let now = 0;
        detector.observe(snapshot(0, "midi.sourceLine", 2), now);
        let event = null;
        for (let i = 0; i < 4; i += 1) {
            now += TICK;
            event = detector.observe(snapshot(0, "midi.sourceLine", 2), now);
        }
        expect(event).toEqual({
            kind: "hang",
            record: {
                stage: "midi.sourceLine",
                stageId: stageIdFor("midi.sourceLine"),
                depth: 2,
                detectedAt: 42,
                elapsedMs: 4 * TICK,
                recovered: false,
            },
        });
    });

    it("挂起后恢复：返回 recovered 与总时长", () => {
        const detector = createHangDetector();
        let now = 0;
        detector.observe(snapshot(1), now);
        for (let i = 0; i < 4; i += 1) {
            now += TICK;
            detector.observe(snapshot(1), now);
        }
        expect(detector.hung).toBe(true);
        now += TICK;
        const recovered = detector.observe(snapshot(2), now);
        expect(recovered).toEqual({ kind: "recovered", elapsedMs: 5 * TICK });
        expect(detector.hung).toBe(false);
    });

    it("仍然挂起时按 refreshMs 刷新时长（每 5 s 一条）", () => {
        const detector = createHangDetector({ refreshMs: 1_000 });
        let now = 0;
        detector.observe(snapshot(1), now);
        let hang = null;
        for (let i = 0; i < 4; i += 1) {
            now += TICK;
            hang = detector.observe(snapshot(1), now);
        }
        expect(hang?.kind).toBe("hang");
        // 未到刷新周期：什么都不报（否则一次 30 s 挂起会刷出上百条）。
        for (let i = 0; i < 3; i += 1) {
            now += TICK;
            expect(detector.observe(snapshot(1), now)).toBeNull();
        }
        // 到达刷新周期：给出更长的 elapsedMs。
        now += TICK;
        const tick = detector.observe(snapshot(1), now);
        expect(tick?.kind).toBe("hang-tick");
        if (tick?.kind === "hang-tick") {
            expect(tick.record.elapsedMs).toBeGreaterThanOrEqual(1_000);
        }
    });

    it("首次观察不会因为缺少基准而误报", () => {
        const detector = createHangDetector();
        expect(detector.observe(snapshot(0), 0)).toBeNull();
        expect(detector.observe(snapshot(0), Number.NaN)).toBeNull();
        expect(detector.hung).toBe(false);
    });

    it("非有限的时间戳被忽略（不推进也不判定）", () => {
        const detector = createHangDetector();
        detector.observe(snapshot(0), 0);
        for (let i = 0; i < 10; i += 1) {
            expect(detector.observe(snapshot(0), Number.NaN)).toBeNull();
        }
        expect(detector.hung).toBe(false);
    });
});
