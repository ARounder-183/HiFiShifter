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
import { MIDI_LANE_GESTURE_KINDS, type MidiLaneGestureOf } from "./midiGestureState";
import type { MidiNote } from "../../../features/midiEditor/types";
import { DEFAULT_KEYBINDINGS } from "../../../features/keybindings/defaultKeybindings";
import { firstBinding } from "../../../features/keybindings/keybindingsSlice";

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

    it("四种控制器手势都能被取消（Esc 到达同一个入口）", () => {
        for (const kind of [
            "expression-empty",
            "expression-stroke",
            "expression-point",
            "expression-erase",
        ]) {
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

/*
 * ★ 相对力度：**增量从按下点量起，逐枚夹取**（§3.1）。
 *
 * 这一组钉的是用户能看见的三件事：
 * 1. 按住柱子**中部**向下拖，柱子从原值开始下降，不是先跳到"指针高度对应的值"；
 * 2. 拖回起点精确回到原值（没有棘轮）；
 * 3. 多选时差值保持（100/80/60 → 85/65/45），不是被压成同一个数。
 */
describe("力度柱拖动是相对手势", () => {
    const laneHeight = 96;

    function noteAt(velocity: number): MidiNote {
        return {
            startSec: 0,
            endSec: 0.25,
            note: 60,
            velocity,
            channel: 0,
            muted: false,
            releaseVelocity: 0,
        };
    }

    /** 一根 96px 行里的力度手势（按下点在 y=50，柱身中部）。 */
    function velocityGesture(
        base: readonly MidiNote[],
        indices: number[],
    ): MidiLaneGestureOf<"velocity"> {
        return {
            kind: "velocity",
            pointerId: 1,
            captureTarget: null,
            startX: 20,
            startY: 50,
            downMods: {
                altKeyDown: false,
                multiSelectToggleRaw: false,
                rangeSelectRaw: false,
                multiSelectToggleActive: false,
                rangeSelectActive: false,
                shouldPrimeSelection: false,
            },
            anchorPoint: { sec: 0, pitch: 60 },
            originSelection: new Set(),
            startLatch: { grid: testGrid(0.25), enabled: false, noSnap: false },
            base,
            laneHeight,
            dragging: true,
            lastPoint: { sec: 0, pitch: 60 },
            lastX: 20,
            lastY: 50,
            indices,
            primaryIndex: indices[0] ?? -1,
        };
    }

    /** 只记录"读数写了什么"的上下文（移动路径不碰 React、不写后端）。 */
    function context(draft: { current: readonly MidiNote[] | null }) {
        const readoutLines: string[][] = [];
        const ctx = {
            draftRef: draft,
            repaint: () => undefined,
            requestFrame: () => undefined,
            t: (key: string) => (key === "midi_velocity_lane" ? "力度" : key),
            tVars: (template: string, vars: Record<string, string | number>) =>
                template === "midi_velocity_value" ? `${vars.lane} ${vars.value}` : template,
            // 与生产同一条取法：绑定表存的是**列表**，isModifierActive 只吃一条。
            kbFineAdjust: firstBinding(DEFAULT_KEYBINDINGS["modifier.noteFineAdjust"]),
            readout: {
                showPointer: (_anchor: unknown, lines: readonly string[]) => {
                    readoutLines.push([...lines]);
                },
            },
        } as unknown as MidiLaneGestureContext;
        return { ctx, readoutLines };
    }

    function pointerEvent(ctrlKey: boolean): globalThis.PointerEvent {
        return { clientX: 20, clientY: 0, ctrlKey, shiftKey: false, altKey: false } as never;
    }

    it("按住柱身中部拖动：从原值开始走，没有一帧跳到指针高度对应的值", () => {
        const base = [noteAt(100)];
        const draft: { current: readonly MidiNote[] | null } = { current: null };
        const { ctx } = context(draft);
        const gesture = velocityGesture(base, [0]);

        // 按下那一刻指针在 y=50 —— 若按绝对映射，力度会立刻变成 50 左右。
        gesture.lastY = 50;
        MIDI_LANE_GESTURE_TABLE.velocity.onMove(
            gesture,
            ctx,
            gesture.lastPoint,
            pointerEvent(false),
        );
        expect(draft.current![0]!.velocity).toBe(100);

        // 向下 10px：约 −15 力度（84 可用高度 ⇒ 10/84 × 127 ≈ 15.1）。
        gesture.lastY = 60;
        MIDI_LANE_GESTURE_TABLE.velocity.onMove(
            gesture,
            ctx,
            gesture.lastPoint,
            pointerEvent(false),
        );
        expect(draft.current![0]!.velocity).toBe(85);
    });

    it("拖回起点精确回到原值（增量从按下点量起，不是逐帧累加）", () => {
        const base = [noteAt(100)];
        const draft: { current: readonly MidiNote[] | null } = { current: null };
        const { ctx } = context(draft);
        const gesture = velocityGesture(base, [0]);

        for (const y of [60, 72, 90, 40]) {
            gesture.lastY = y;
            MIDI_LANE_GESTURE_TABLE.velocity.onMove(
                gesture,
                ctx,
                gesture.lastPoint,
                pointerEvent(false),
            );
        }
        gesture.lastY = 50;
        MIDI_LANE_GESTURE_TABLE.velocity.onMove(
            gesture,
            ctx,
            gesture.lastPoint,
            pointerEvent(false),
        );
        expect(draft.current![0]!.velocity).toBe(100);
    });

    it("多选：整组按同一个增量走，差值保持（100/80/60 → 85/65/45）", () => {
        const base = [noteAt(100), noteAt(80), noteAt(60)];
        const draft: { current: readonly MidiNote[] | null } = { current: null };
        const { ctx } = context(draft);
        const gesture = velocityGesture(base, [0, 1, 2]);

        gesture.lastY = 60;
        MIDI_LANE_GESTURE_TABLE.velocity.onMove(
            gesture,
            ctx,
            gesture.lastPoint,
            pointerEvent(false),
        );
        expect(draft.current!.map((entry) => entry.velocity)).toEqual([85, 65, 45]);
    });

    it("按住精细调整：4px = 1 力度，仍然是相对", () => {
        const base = [noteAt(100), noteAt(80)];
        const draft: { current: readonly MidiNote[] | null } = { current: null };
        const { ctx } = context(draft);
        const gesture = velocityGesture(base, [0, 1]);

        gesture.lastY = 46;
        MIDI_LANE_GESTURE_TABLE.velocity.onMove(
            gesture,
            ctx,
            gesture.lastPoint,
            pointerEvent(true),
        );
        expect(draft.current!.map((entry) => entry.velocity)).toEqual([101, 81]);
    });

    it("读数给的是音符的新力度与净位移，不是指针高度", () => {
        const base = [noteAt(100)];
        const draft: { current: readonly MidiNote[] | null } = { current: null };
        const { ctx, readoutLines } = context(draft);
        const gesture = velocityGesture(base, [0]);

        gesture.lastY = 60;
        MIDI_LANE_GESTURE_TABLE.velocity.onMove(
            gesture,
            ctx,
            gesture.lastPoint,
            pointerEvent(false),
        );
        expect(readoutLines.at(-1)).toEqual(["力度 85 [-15]"]);
    });

    it("夹取之后读数显示**净位移**（满值那枚没动时不给 [+0]）", () => {
        const base = [noteAt(127)];
        const draft: { current: readonly MidiNote[] | null } = { current: null };
        const { ctx, readoutLines } = context(draft);
        const gesture = velocityGesture(base, [0]);

        gesture.lastY = 40; // 向上拖 = 加力度，但已经 127
        MIDI_LANE_GESTURE_TABLE.velocity.onMove(
            gesture,
            ctx,
            gesture.lastPoint,
            pointerEvent(false),
        );
        expect(readoutLines.at(-1)).toEqual(["力度 127"]);
    });
});
