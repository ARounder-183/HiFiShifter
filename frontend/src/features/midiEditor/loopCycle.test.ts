/**
 * ★ 循环区的**写**侧：周期写 `sourceEndSec`，圈数写 `lengthSec`。
 *
 * 【要钉死什么】两个可拖的数各自只落到**一个**字段上，而且互为逆变换：
 * 拖出周期 → 写回 → 读回来的周期必须就是拖出来的那个（吸附与夹取之后）；
 * 拖出圈数 → 写回 → 读回来的圈数必须就是那个整数。
 *
 * 这三条一旦有一条不成立，用户看到的就是"拖了会弹回"或"读数在抖"——而这两种
 * 症状在旧实现里都存在（末端手柄在 Loop 上改的是圈数，却画在"内容末端"的位置）。
 */
import { describe, expect, it } from "vitest";

import { resolveMidiItemWindow, type MidiItemWindowInput } from "./itemWindow";
import { MIDI_ITEM_LENGTH } from "./settings";
import {
    MIDI_LOOP_CYCLE,
    MIDI_LOOP_REPEAT,
    atLengthCeiling,
    clampLoopCycle,
    clampLoopRepeat,
    cycleForSourceEnd,
    lengthForRepeats,
    repeatsForLength,
    resolveLoopCycleDrag,
    resolveLoopCycleState,
    resolveLoopRepeatDrag,
    sourceEndForCycle,
} from "./loopCycle";

const base: MidiItemWindowInput = {
    startSec: 10,
    lengthSec: 9,
    sourceStartSec: 2,
    sourceEndSec: 4,
    playbackRate: 1,
    reversed: false,
    loopEnabled: true,
    loopPeriodSec: null,
};

function windowOf(overrides: Partial<MidiItemWindowInput> = {}) {
    return resolveMidiItemWindow({ ...base, ...overrides });
}

describe("resolveLoopCycleState", () => {
    it("Loop 且无宿主读数：可拖，周期 = 源窗口跨度", () => {
        const state = resolveLoopCycleState(windowOf());
        expect(state.looped).toBe(true);
        expect(state.cycleSec).toBe(2);
        expect(state.repeatCount).toBe(5); // 9 s / 2 s ≈ 4.5 → 5
        expect(state.editable).toBe(true);
        expect(state.block).toBeNull();
    });

    it("非 Loop：不可拖，原因是 not-loop", () => {
        const state = resolveLoopCycleState(windowOf({ loopEnabled: false }));
        expect(state.looped).toBe(false);
        expect(state.editable).toBe(false);
        expect(state.block).toBe("not-loop");
    });

    it("宿主给了周期：不可拖，原因是 host-period（我们能改投影，改不了宿主怎么回绕）", () => {
        const state = resolveLoopCycleState(windowOf({ loopPeriodSec: 1.5 }));
        expect(state.cycleSec).toBe(1.5);
        expect(state.editable).toBe(false);
        expect(state.block).toBe("host-period");
    });

    it("只读 take：不可拖，原因是 readonly（优先于 host-period）", () => {
        expect(resolveLoopCycleState(windowOf(), { readonly: true }).block).toBe("readonly");
        expect(
            resolveLoopCycleState(windowOf({ loopPeriodSec: 1.5 }), { readonly: true }).block,
        ).toBe("readonly");
    });
});

describe("周期 ↔ sourceEndSec 是严格互逆的", () => {
    it("正放", () => {
        const window = windowOf();
        expect(sourceEndForCycle(window, 3)).toBe(5);
        expect(cycleForSourceEnd(window, 5)).toBe(3);
    });

    it("负起点（Slip 滑出媒体起点）不改变「以左缘为原点」这条", () => {
        const window = windowOf({ sourceStartSec: -54.855, sourceEndSec: -52.855 });
        expect(sourceEndForCycle(window, 2)).toBeCloseTo(-52.855, 9);
        expect(cycleForSourceEnd(window, -52.855)).toBeCloseTo(2, 9);
    });

    it("倒放同样从左缘起算（方向只影响播放，不影响窗口）", () => {
        const window = windowOf({ reversed: true });
        expect(sourceEndForCycle(window, 1.25)).toBe(3.25);
    });

    it("夹取后仍然互逆（1ms 取整是双向的）", () => {
        const window = windowOf();
        const end = sourceEndForCycle(window, 2.0004);
        expect(end).toBe(4);
        expect(cycleForSourceEnd(window, end)).toBe(2);
    });
});

describe("圈数 ↔ 长度", () => {
    it("rate = 1：K 圈 × 周期", () => {
        const window = windowOf({ sourceEndSec: 4 }); // cycle 2
        expect(lengthForRepeats(window, 3)).toBe(6);
        expect(repeatsForLength(window, 6)).toBe(3);
    });

    it("rate ≠ 1：一次循环在工程域占 cycle / rate 秒", () => {
        const window = windowOf({ sourceEndSec: 4, playbackRate: 2 });
        // 2 s 的源内容在 2× 速度下占 1 s 工程时间 ⇒ 3 圈 = 3 s。
        expect(lengthForRepeats(window, 3)).toBe(3);
        expect(repeatsForLength(window, 3)).toBe(3);
        // 同样的 3 s 长度在 1× 速度下只有 1.5 圈 —— 圈数是**工程域长度**的函数。
        expect(repeatsForLength(windowOf({ sourceEndSec: 4 }), 3)).toBe(2);
    });

    it("长度撞到 `MIDI_ITEM_LENGTH` 上界时被夹住（长度要写回宿主）", () => {
        const window = windowOf({ sourceEndSec: 4 });
        expect(lengthForRepeats(window, MIDI_LOOP_REPEAT.max)).toBe(MIDI_ITEM_LENGTH.max);
        expect(atLengthCeiling(MIDI_ITEM_LENGTH.max)).toBe(true);
        expect(atLengthCeiling(12)).toBe(false);
    });

    it("圈数至少 1（0 圈 = 不播 = 一个空片段）", () => {
        const window = windowOf();
        expect(clampLoopRepeat(0)).toBe(1);
        expect(clampLoopRepeat(-3)).toBe(1);
        expect(clampLoopRepeat(Number.NaN)).toBe(1);
        expect(repeatsForLength(window, 0)).toBe(1);
    });
});

describe("resolveLoopCycleDrag", () => {
    const window = windowOf(); // 左缘 2，周期 2

    it("不吸附：位移直接加在周期上", () => {
        expect(resolveLoopCycleDrag({ window, startCycleSec: 2, deltaSec: 0.5, snap: null })).toBe(
            2.5,
        );
    });

    it("吸附**以窗口左缘为原点**（裁剪过的片段左缘不在网格上）", () => {
        // 网格每 1 s 一个点：绝对位置吸附到整数，再减去左缘。
        const snap = (sec: number) => Math.round(sec);
        const cycle = resolveLoopCycleDrag({ window, startCycleSec: 2, deltaSec: 0.4, snap });
        // 2 + 0.4 = 2.4 → 右缘 4.4 → 吸附到 4 → 周期 2。
        expect(cycle).toBe(2);
        const cycle2 = resolveLoopCycleDrag({ window, startCycleSec: 2, deltaSec: 0.7, snap });
        // 右缘 4.7 → 吸附到 5 → 周期 3。
        expect(cycle2).toBe(3);
    });

    it("夹到下限与上限（防止一次误拖把窗口拖死）", () => {
        expect(resolveLoopCycleDrag({ window, startCycleSec: 2, deltaSec: -99, snap: null })).toBe(
            MIDI_LOOP_CYCLE.min,
        );
        expect(resolveLoopCycleDrag({ window, startCycleSec: 2, deltaSec: 1e9, snap: null })).toBe(
            MIDI_LOOP_CYCLE.max,
        );
    });

    it("非有限位移按 0 处理（指针事件偶尔给出 NaN）", () => {
        expect(
            resolveLoopCycleDrag({
                window,
                startCycleSec: 2,
                deltaSec: Number.NaN,
                snap: null,
            }),
        ).toBe(2);
    });
});

describe("resolveLoopRepeatDrag", () => {
    it("按 px 折算成整数圈", () => {
        expect(resolveLoopRepeatDrag({ startRepeat: 5, deltaPx: 0, pxPerRepeat: 16 })).toBe(5);
        expect(resolveLoopRepeatDrag({ startRepeat: 5, deltaPx: 24, pxPerRepeat: 16 })).toBe(7);
        // 对称取整：±2.5 步各自离零（`Math.round` 会让 -2.5 只走 2 步）。
        expect(resolveLoopRepeatDrag({ startRepeat: 5, deltaPx: -40, pxPerRepeat: 16 })).toBe(2);
    });

    it("夹在 [1, max]（拖到负数不会变成「零圈」）", () => {
        expect(resolveLoopRepeatDrag({ startRepeat: 1, deltaPx: -500, pxPerRepeat: 16 })).toBe(1);
        expect(
            resolveLoopRepeatDrag({
                startRepeat: MIDI_LOOP_REPEAT.max,
                deltaPx: 1e6,
                pxPerRepeat: 16,
            }),
        ).toBe(MIDI_LOOP_REPEAT.max);
    });

    it("pxPerRepeat 退化时按 1 处理（不会除零）", () => {
        expect(resolveLoopRepeatDrag({ startRepeat: 2, deltaPx: 10, pxPerRepeat: 0 })).toBe(12);
    });
});

describe("clampLoopCycle", () => {
    it("非有限值退回下限，值域两端各夹一次", () => {
        expect(clampLoopCycle(Number.NaN)).toBe(MIDI_LOOP_CYCLE.min);
        expect(clampLoopCycle(0)).toBe(MIDI_LOOP_CYCLE.min);
        expect(clampLoopCycle(1e9)).toBe(MIDI_LOOP_CYCLE.max);
    });

    it("1ms 取整（周期会写回宿主的源区间）", () => {
        expect(clampLoopCycle(2.0004)).toBe(2);
        expect(clampLoopCycle(2.0006)).toBe(2.001);
    });
});
