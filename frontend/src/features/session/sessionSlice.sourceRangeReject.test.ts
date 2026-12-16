/**
 * 源窗口写入的**跨度校验**（G-04 的前端一半）。
 *
 * 【要钉死什么】Slip 曾经把一条 115 秒 MIDI Take 的窗口写成 `(99.211, 99.211)`。
 * 零跨度是所有 Loop / 平铺数学的周期来源，归零之后代价放大 23 042 倍。reducer 是
 * 唯一的写入闸口，因此它必须拒绝这种写入 —— 而且必须是**整帧不写**，不是把跨度
 * 夹到某个最小值（后者会把一个明显的错误变成一个看起来正常的状态）。
 */
import { afterEach, describe, expect, it } from "vitest";

import sessionReducer, { setClipSourceRange } from "./sessionSlice";
import { initialState } from "./sessionSlice/initialState";
import { drainEditTelemetry, resetEditTelemetryForTests } from "./editTelemetry";
import type { ClipInfo } from "./sessionTypes";

function stateWith(overrides: Partial<ClipInfo> = {}) {
    const clip = {
        id: "clip-1",
        trackId: "track_main",
        startSec: 0,
        lengthSec: 115.211,
        sourceStartSec: 0,
        sourceEndSec: 115.211,
        playbackRate: 1,
        reversed: false,
        loopEnabled: false,
        ...overrides,
    } as unknown as ClipInfo;
    return { ...initialState, clips: [clip] };
}

function windowOf(state: { clips: ClipInfo[] }) {
    return {
        start: state.clips[0].sourceStartSec,
        end: state.clips[0].sourceEndSec,
    };
}

afterEach(() => resetEditTelemetryForTests());

describe("setClipSourceRange · 跨度校验", () => {
    it("★ 零跨度写入被拒绝，旧窗口原样保留", () => {
        const before = stateWith();
        const after = sessionReducer(
            before,
            setClipSourceRange({ clipId: "clip-1", sourceStartSec: 99.211, sourceEndSec: 99.211 }),
        );
        expect(windowOf(after)).toEqual({ start: 0, end: 115.211 });
        const events = drainEditTelemetry();
        expect(events.events.some((event) => event.kind === "clip.window.rejected")).toBe(true);
    });

    it("非有限端点同样被拒绝", () => {
        const before = stateWith();
        for (const [start, end] of [
            [Number.NaN, 10],
            [0, Number.POSITIVE_INFINITY],
        ]) {
            const after = sessionReducer(
                before,
                setClipSourceRange({ clipId: "clip-1", sourceStartSec: start, sourceEndSec: end }),
            );
            expect(windowOf(after)).toEqual({ start: 0, end: 115.211 });
        }
    });

    it("合法的两端写入照常落地（含负起点与环绕窗口）", () => {
        const cases: Array<[number, number]> = [
            [3, 7],
            [-12, -8],
            // Loop 的"环绕窗口"（end < start）是合法状态：引擎按 floor_mod 处理。
            [9, 2],
        ];
        for (const [start, end] of cases) {
            const after = sessionReducer(
                stateWith(),
                setClipSourceRange({ clipId: "clip-1", sourceStartSec: start, sourceEndSec: end }),
            );
            expect(windowOf(after)).toEqual({ start, end });
        }
    });

    it("单端写入（trim）不校验跨度：另一端与长度共同决定", () => {
        const after = sessionReducer(
            stateWith(),
            setClipSourceRange({ clipId: "clip-1", sourceEndSec: 0 }),
        );
        expect(after.clips[0].sourceEndSec).toBe(0);
    });

    it("不存在的片段静默忽略", () => {
        expect(() =>
            sessionReducer(
                stateWith(),
                setClipSourceRange({ clipId: "nope", sourceStartSec: 1, sourceEndSec: 2 }),
            ),
        ).not.toThrow();
    });
});
