import { expect, test } from "vitest";

import reducer, { setClipPitchData } from "./sessionSlice.ts";

/**
 * 推送与补取是两条独立通道：一次拉伸会让两条通道各回一份曲线，到达顺序没有保证。
 *
 * 【为什么必须钉住】旧实现无条件写入 `clipPitchCurves[clipId]`，于是"先到的新曲线
 * 被后到的旧曲线覆盖"。用户看到的是参考线永久停在旧窗口上 —— overlay 判它 stale，
 * 而补取又认为"它已经有曲线"。判据只能是载荷自带的 `emitSeq` / `geometryKey`。
 */
function base() {
    return {
        ...reducer(undefined, { type: "@@INIT" }),
        paramsEpoch: 3,
    } as ReturnType<typeof reducer>;
}

function apply(
    state: ReturnType<typeof reducer>,
    payload: {
        clipId: string;
        curveStartSec: number;
        sourceWindowSec?: [number, number];
        midiCurve: number[];
        framePeriodMs: number;
        geometryKey?: number;
        emitSeq?: number;
    },
) {
    return reducer(state, setClipPitchData(payload));
}

test("晚到的旧 emitSeq 不得覆盖新曲线", () => {
    let state = apply(base(), {
        clipId: "c",
        curveStartSec: 0,
        sourceWindowSec: [0, 1],
        midiCurve: [60, 61],
        framePeriodMs: 5,
        geometryKey: 11,
        emitSeq: 9,
    });
    const epochAfterNew = state.paramsEpoch;

    // 一份**更旧**的载荷（来自另一条通道，晚到）。
    state = apply(state, {
        clipId: "c",
        curveStartSec: 0,
        sourceWindowSec: [0, 0.5],
        midiCurve: [40],
        framePeriodMs: 5,
        geometryKey: 7,
        emitSeq: 4,
    });

    expect(state.clipPitchCurves["c"]).toMatchObject({
        sourceWindowSec: [0, 1],
        midiCurve: [60, 61],
        emitSeq: 9,
        geometryKey: 11,
    });
    expect(state.paramsEpoch, "被丢弃的载荷不得触发重绘").toBe(epochAfterNew);
});

test("同一序号但不同几何指纹的载荷被丢弃", () => {
    let state = apply(base(), {
        clipId: "c",
        curveStartSec: 0,
        midiCurve: [60],
        framePeriodMs: 5,
        geometryKey: 11,
        emitSeq: 5,
    });
    state = apply(state, {
        clipId: "c",
        curveStartSec: 0,
        midiCurve: [61],
        framePeriodMs: 5,
        geometryKey: 12,
        emitSeq: 5,
    });
    expect(state.clipPitchCurves["c"]).toMatchObject({ midiCurve: [60], geometryKey: 11 });
});

test("更新的 emitSeq 必须被接受", () => {
    let state = apply(base(), {
        clipId: "c",
        curveStartSec: 0,
        midiCurve: [60],
        framePeriodMs: 5,
        emitSeq: 5,
    });
    state = apply(state, {
        clipId: "c",
        curveStartSec: 1,
        midiCurve: [70, 71],
        framePeriodMs: 5,
        emitSeq: 6,
    });
    expect(state.clipPitchCurves["c"]).toMatchObject({ curveStartSec: 1, midiCurve: [70, 71] });
});

test("没有序号的旧后端载荷保持旧行为（总是写入）", () => {
    let state = apply(base(), {
        clipId: "c",
        curveStartSec: 0,
        midiCurve: [60],
        framePeriodMs: 5,
    });
    state = apply(state, {
        clipId: "c",
        curveStartSec: 2,
        midiCurve: [61],
        framePeriodMs: 5,
    });
    expect(state.clipPitchCurves["c"]).toMatchObject({ curveStartSec: 2, midiCurve: [61] });
});
test("不带序号的载荷不得覆盖带序号的曲线（补取只能填补空缺）", () => {
    // 【为什么这条是补取通道的兜底】推送与补取共用同一个序号空间之后，带序号的那份
    // 一定是其中较新的一条通道产物；不带序号的只可能来自旧后端或别的旁路。允许它
    // 覆盖，就等于把一条**可比较**的曲线换成一份**不可比较**的 —— 连下一次比较也失效。
    let state = apply(base(), {
        clipId: "c",
        curveStartSec: 0,
        sourceWindowSec: [0, 1],
        midiCurve: [60, 61],
        framePeriodMs: 5,
        geometryKey: 11,
        emitSeq: 5,
    });
    const epochAfterNew = state.paramsEpoch;

    state = apply(state, {
        clipId: "c",
        curveStartSec: 0,
        sourceWindowSec: [0, 2],
        midiCurve: [40],
        framePeriodMs: 5,
    });

    expect(state.clipPitchCurves["c"]).toMatchObject({
        sourceWindowSec: [0, 1],
        midiCurve: [60, 61],
        emitSeq: 5,
        geometryKey: 11,
    });
    expect(state.paramsEpoch, "被丢弃的载荷不得触发重绘").toBe(epochAfterNew);
});

test("同一份曲线被重复投递时不推进 paramsEpoch（断掉自激环）", () => {
    // 【为什么必须钉住】`paramsEpoch` 会触发参数帧取数 ⇒ 会话状态再变 ⇒ 补取 effect
    // 再跑 ⇒ 又落一份曲线。推送与补取各来一次是常态，重复投递不该有代价。
    const payload = {
        clipId: "c",
        curveStartSec: 0,
        sourceWindowSec: [0, 1] as [number, number],
        midiCurve: [60, 61, 62],
        framePeriodMs: 5,
        geometryKey: 11,
        emitSeq: 5,
    };
    let state = apply(base(), payload);
    const epochAfterFirst = state.paramsEpoch;
    expect(epochAfterFirst).toBe(4);

    state = apply(state, { ...payload });
    expect(state.paramsEpoch, "同一份曲线不得再推进").toBe(epochAfterFirst);

    // 内容真的变了 ⇒ 必须推进（否则参数线不刷新）。
    state = apply(state, { ...payload, emitSeq: 6, midiCurve: [60, 61, 70] });
    expect(state.paramsEpoch).toBe(epochAfterFirst + 1);
});
