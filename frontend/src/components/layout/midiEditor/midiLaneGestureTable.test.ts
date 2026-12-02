/**
 * 行栈手势表的**穷尽性契约**（node，无 DOM）。
 *
 * 一条手势表只有在"联合的每一种 kind 都有一条"时才有意义 —— 而这件事由
 * `satisfies` 在编译期检查。这里补两条运行期检查：
 *
 * 1. 表的键与 `MIDI_LANE_GESTURE_KINDS`（类型守卫的来源）完全一致；
 * 2. 每一条都同时有 `onMove` 与 `onRelease`（漏一个只会在拖到一半时暴露）。
 */
import { describe, expect, it } from "vitest";

import { testGrid } from "../../../test/midiGrid";

import {
    MIDI_LANE_GESTURE_TABLE,
    cancelMidiLaneGesture,
    type MidiLaneGestureContext,
} from "./midiLaneGestureTable";
import { MIDI_LANE_GESTURE_KINDS } from "./midiGestureState";

describe("行栈手势表", () => {
    it("表的键与种类清单一致（加一种手势必须两处都写）", () => {
        expect(Object.keys(MIDI_LANE_GESTURE_TABLE).sort()).toEqual(
            [...MIDI_LANE_GESTURE_KINDS].sort(),
        );
    });

    it("每一条都有移动与收尾", () => {
        for (const [kind, handler] of Object.entries(MIDI_LANE_GESTURE_TABLE)) {
            expect(typeof handler.onMove, kind + ".onMove").toBe("function");
            expect(typeof handler.onRelease, kind + ".onRelease").toBe("function");
        }
    });

    it("三种控制器手势都能被取消（Esc 到达同一个入口）", () => {
        for (const kind of ["expression-stroke", "expression-move", "expression-erase"]) {
            const handler = MIDI_LANE_GESTURE_TABLE[
                kind as keyof typeof MIDI_LANE_GESTURE_TABLE
            ] as { onCancel?: unknown };
            expect(typeof handler.onCancel, kind + ".onCancel").toBe("function");
        }
    });

    it("取消力度手势只丢草稿，不写任何东西", () => {
        let committed = false;
        const ctx = {
            draftRef: { current: [{ note: 60 }] },
            repaint: () => undefined,
            commitOps: async () => {
                committed = true;
                return true;
            },
            writeExpressionDraft: () => undefined,
            readExpressionDraft: () => null,
            requestFrame: () => undefined,
        } as unknown as MidiLaneGestureContext;
        cancelMidiLaneGesture(
            {
                kind: "velocity",
                pointerId: 1,
                captureTarget: null,
                startX: 0,
                startY: 0,
                downMods: {
                    altKeyDown: false,
                    shiftKeyDown: false,
                    ctrlKeyDown: false,
                    metaKeyDown: false,
                    multiSelectActive: false,
                    rangeSelectActive: false,
                },
                anchorPoint: { sec: 0, pitch: 60 },
                originSelection: new Set(),
                startLatch: { grid: testGrid(0.25), noSnap: false },
                base: [],
                laneTop: 0,
                laneHeight: 96,
                dragging: true,
                lastPoint: { sec: 0, pitch: 60 },
                lastX: 0,
                lastY: 0,
                indices: [0],
                primaryIndex: 0,
            } as never,
            ctx,
        );
        expect(ctx.draftRef.current).toBeNull();
        expect(committed).toBe(false);
    });
});
