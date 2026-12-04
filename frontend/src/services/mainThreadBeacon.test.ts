/**
 * 信标的线格式与生命周期。
 *
 * 【要钉死什么】主线程卡住时，另一条线程读到的必须是「卡在哪一步」，而不是
 * 「什么都没读到」。因此这里测的不是"函数能跑"，而是三条不变量：
 * 阶段名与整数 id 双向一致、`withStage` 在异常路径上也退栈、共享内存读回的内容
 * 与本地副本逐字段相同。
 */
import { afterEach, describe, expect, it } from "vitest";

import {
    BEACON_SLOT_COUNT,
    HANG_STAGES,
    packMonotonicMs,
    readSharedBeacon,
    STAGE_ID_IDLE,
    stageIdFor,
    stageNameFor,
    writeSharedBeacon,
} from "./beaconWire";
import {
    beaconSnapshot,
    beginStage,
    beat,
    endStage,
    markStage,
    resetMainThreadBeaconForTests,
    setSlowStageReporter,
    SLOW_STAGE_THRESHOLD_MS,
    subscribeBeacon,
    withStage,
} from "./mainThreadBeacon";

afterEach(() => resetMainThreadBeaconForTests());

describe("beaconWire · 阶段表", () => {
    it("下标即 id，且 idle 恒为 0", () => {
        expect(HANG_STAGES[STAGE_ID_IDLE]).toBe("idle");
        for (let id = 0; id < HANG_STAGES.length; id += 1) {
            expect(stageIdFor(HANG_STAGES[id])).toBe(id);
            expect(stageNameFor(id)).toBe(HANG_STAGES[id]);
        }
    });

    it("未知名字折到 idle，越界 id 返回 null（不抛错）", () => {
        expect(stageIdFor("no.such.stage")).toBe(STAGE_ID_IDLE);
        expect(stageNameFor(-1)).toBeNull();
        expect(stageNameFor(HANG_STAGES.length)).toBeNull();
        expect(stageNameFor(1.5)).toBeNull();
    });

    it("packMonotonicMs 恒为非负 Int32", () => {
        for (const value of [0, 1.4, -1.4, Number.NaN, 1e12, Number.POSITIVE_INFINITY]) {
            const packed = packMonotonicMs(value);
            expect(Number.isInteger(packed)).toBe(true);
            expect(packed).toBeGreaterThanOrEqual(0);
            expect(packed).toBeLessThanOrEqual(0x7fff_ffff);
        }
    });

    it("共享内存写入后能原样读回", () => {
        const view = new Int32Array(new ArrayBuffer(BEACON_SLOT_COUNT * 4));
        writeSharedBeacon(view, { seq: 7, stageId: 3, depth: 2, stageStartedAtMs: 1234 });
        expect(readSharedBeacon(view)).toEqual({
            seq: 7,
            stageId: 3,
            depth: 2,
            stageStartedAtMs: 1234,
        });
    });
});

describe("mainThreadBeacon · 阶段生命周期", () => {
    it("withStage 进入后报出阶段，退出后回到 idle", () => {
        expect(beaconSnapshot().stageId).toBe(STAGE_ID_IDLE);
        const inside = withStage("midi.preview.rebuild", () => beaconSnapshot());
        expect(inside.stageId).toBe(stageIdFor("midi.preview.rebuild"));
        expect(inside.depth).toBe(1);
        expect(beaconSnapshot().stageId).toBe(STAGE_ID_IDLE);
        expect(beaconSnapshot().depth).toBe(0);
    });

    it("★ 抛出异常也必须退栈（否则之后所有归因都指向错误的位置）", () => {
        expect(() =>
            withStage("midi.curve", () => {
                throw new Error("boom");
            }),
        ).toThrow("boom");
        expect(beaconSnapshot().depth).toBe(0);
        expect(beaconSnapshot().stageId).toBe(STAGE_ID_IDLE);
    });

    it("嵌套时报告最内层，退出内层回到外层", () => {
        withStage("timeline.buildModel", () => {
            expect(beaconSnapshot().stageId).toBe(stageIdFor("timeline.buildModel"));
            withStage("midi.curve", () => {
                expect(beaconSnapshot().stageId).toBe(stageIdFor("midi.curve"));
                expect(beaconSnapshot().depth).toBe(2);
            });
            expect(beaconSnapshot().stageId).toBe(stageIdFor("timeline.buildModel"));
        });
    });

    it("endStage 找不到同名帧时退一格，不把深度留在高处", () => {
        beginStage("slip.preview");
        expect(beaconSnapshot().depth).toBe(1);
        endStage("midi.curve");
        expect(beaconSnapshot().depth).toBe(0);
    });

    it("markStage 是粘性的：栈空后仍停在被标记的阶段", () => {
        markStage("slip.preview");
        expect(beaconSnapshot().stageId).toBe(stageIdFor("slip.preview"));
        withStage("midi.preview.rebuild", () => undefined);
        // 退出受控块后回到粘性标记，而不是 idle —— Slip 期间两帧之间不能"失去身份"。
        expect(beaconSnapshot().stageId).toBe(stageIdFor("slip.preview"));
        expect(beaconSnapshot().depth).toBe(0);
    });
});

describe("mainThreadBeacon · 慢阶段", () => {
    /** 忙等而不是 sleep：这里要的正是"主线程被占住"。 */
    function burn(milliseconds: number): void {
        const until = performance.now() + milliseconds;
        while (performance.now() < until) {
            // spin
        }
    }

    it("快阶段不上报（这条路径每帧都会走，不能变成噪音源）", () => {
        const seen: string[] = [];
        setSlowStageReporter((stage) => seen.push(stage));
        withStage("midi.curve", () => 1);
        expect(seen).toEqual([]);
    });

    it("★ 超过阈值的阶段带着时长上报", () => {
        const seen: Array<[string, number]> = [];
        setSlowStageReporter((stage, elapsedMs) => seen.push([stage, elapsedMs]));
        withStage("timeline.buildModel", () => burn(SLOW_STAGE_THRESHOLD_MS + 8));
        expect(seen).toHaveLength(1);
        expect(seen[0][0]).toBe("timeline.buildModel");
        expect(seen[0][1]).toBeGreaterThanOrEqual(SLOW_STAGE_THRESHOLD_MS);
    });

    it("异常路径同样会上报，并且仍然退栈", () => {
        const seen: string[] = [];
        setSlowStageReporter((stage) => seen.push(stage));
        expect(() =>
            withStage("midi.sourceLine", () => {
                burn(SLOW_STAGE_THRESHOLD_MS + 4);
                throw new Error("boom");
            }),
        ).toThrow("boom");
        expect(seen).toEqual(["midi.sourceLine"]);
        expect(beaconSnapshot().depth).toBe(0);
    });

    it("上报者抛错不会影响被观测的调用", () => {
        setSlowStageReporter(() => {
            throw new Error("reporter exploded");
        });
        expect(withStage("midi.curve", () => burn(SLOW_STAGE_THRESHOLD_MS + 2))).toBeUndefined();
    });

    it("卸载之后不再上报", () => {
        const seen: string[] = [];
        setSlowStageReporter((stage) => seen.push(stage));
        setSlowStageReporter(null);
        withStage("midi.curve", () => burn(SLOW_STAGE_THRESHOLD_MS + 2));
        expect(seen).toEqual([]);
    });
});

describe("mainThreadBeacon · 心跳与订阅", () => {
    it("beat 单调递增 seq", () => {
        const before = beaconSnapshot().seq;
        beat();
        beat();
        expect(beaconSnapshot().seq).toBe(before + 2);
    });

    it("订阅立即拿到当前快照，心跳与阶段切换都会推送", () => {
        const seen: number[] = [];
        const stop = subscribeBeacon((snapshot) => seen.push(snapshot.seq));
        expect(seen).toHaveLength(1);
        beat();
        expect(seen).toHaveLength(2);
        // 阶段切换的立即推送被 50 ms 节流；至少心跳是可靠的。
        withStage("midi.sourceLine", () => undefined);
        stop();
        const frozen = seen.length;
        beat();
        expect(seen).toHaveLength(frozen);
    });
});
