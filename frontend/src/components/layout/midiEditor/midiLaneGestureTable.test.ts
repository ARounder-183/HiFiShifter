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
} from "./midiLaneMenu";
import { capExpressionStroke, MAX_EXPRESSION_STROKE_SAMPLES } from "./midiLaneModel";
import {
    MIDI_LANE_GESTURE_KINDS,
    makeLaneGesture,
    type MidiLaneGestureBase,
    type MidiLaneGestureOf,
} from "./midiGestureState";
import type { MidiExpressionEvent } from "../../../features/midiEditor/types";
import { removePoints } from "./midiExpressionEdit";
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

/*
 * ★ 控制器行的**四种手势**：与卷帘音符同一套语法。
 *
 * 每条用例对应一个用户可见的缺陷：
 * - 单击空白造点（应当只是定位）；
 * - 双击空白先建后删；
 * - Alt+单击不删（松手时草稿"没有变化"）；
 * - 按下一个点就把它挪走（应当只是选中）。
 */
describe("控制器行手势：与卷帘音符同一套语法", () => {
    const CC11 = { kind: "control_change", controller: 11 } as const;

    function cc(timeSec: number, value: number): MidiExpressionEvent {
        return { timeSec, kind: { type: "control_change", channel: 0, controller: 11, value } };
    }

    /** 一条控制器行手势的公共事实（画布为 null ⇒ 用 1×1 的兜底矩形）。 */
    function laneBase(baseEvents: readonly MidiExpressionEvent[]): MidiLaneGestureBase {
        return {
            pointerId: 1,
            captureTarget: null,
            startX: 0,
            startY: 0,
            downMods: {
                altKeyDown: false,
                multiSelectToggleRaw: false,
                rangeSelectRaw: false,
                multiSelectToggleActive: false,
                rangeSelectActive: false,
                shouldPrimeSelection: false,
            },
            anchorPoint: { sec: 0, pitch: 0 },
            originSelection: new Set(),
            startLatch: { grid: testGrid(0.25), enabled: false, noSnap: false },
            base: [],
            laneHeight: 96,
            dragging: false,
            lastPoint: { sec: 0, pitch: 0 },
            lastX: 0,
            lastY: 0,
            laneId: "lane-2",
            source: CC11,
            channel: 0,
            baseEvents,
        } as unknown as MidiLaneGestureBase;
    }

    interface Harness {
        readonly ctx: MidiLaneGestureContext;
        readonly draft: () => readonly MidiExpressionEvent[] | null;
        readonly ops: Array<{ ops: unknown; after?: unknown }>;
        readonly seeks: number[];
        readonly upgrades: unknown[];
    }

    function harness(baseEvents: readonly MidiExpressionEvent[] = []): Harness {
        let draft: readonly MidiExpressionEvent[] | null = null;
        const ops: Array<{ ops: unknown; after?: unknown }> = [];
        const seeks: number[] = [];
        const upgrades: unknown[] = [];
        const ctx = {
            draftRef: { current: null },
            readExpressionDraft: () => draft,
            writeExpressionDraft: (
                _laneId: string,
                next: readonly MidiExpressionEvent[] | null,
            ) => {
                draft = next;
            },
            repaint: () => undefined,
            requestFrame: () => undefined,
            readViewport: () => ({
                pxPerSec: 100,
                scrollLeftPx: 0,
                scrollTopPx: 0,
                documentWidthPx: 1000,
                contentWidthPx: 1000,
                paddedContentWidthPx: 1400,
                rowHeightPx: 12,
                viewportWidthPx: 400,
                viewportHeightPx: 96,
            }),
            readout: { showPointer: () => undefined },
            readoutPosition: (sec: number) => String(sec),
            t: (key: string) => key,
            tVars: (key: string) => key,
            kbFineAdjust: firstBinding(DEFAULT_KEYBINDINGS["modifier.noteFineAdjust"]),
            kbNoSnap: firstBinding(DEFAULT_KEYBINDINGS["modifier.noteNoSnap"]),
            kbValueOnly: firstBinding(DEFAULT_KEYBINDINGS["modifier.noteValueOnly"]),
            grid: testGrid(0.25),
            snapEnabled: true,
            maxTimeSec: 86_400,
            barSec: 2,
            viewportRef: { current: { releaseContentExtension: () => undefined } },
            seekToSource: (sec: number) => seeks.push(sec),
            upgradeGesture: (next: unknown) => upgrades.push(next),
            beginCommit: () => null,
            flushCommit: async () => true,
            commitOps: async (
                next: unknown,
                _keep: unknown,
                options?: { afterExpression?: unknown },
            ) => {
                ops.push({ ops: next, after: options?.afterExpression });
                return true;
            },
        } as unknown as MidiLaneGestureContext;
        void baseEvents;
        return { ctx, draft: () => draft, ops, seeks, upgrades };
    }

    function pointer(clientX: number, clientY: number): globalThis.PointerEvent {
        return { clientX, clientY, ctrlKey: false, shiftKey: false, altKey: false } as never;
    }

    it("空白按下不写草稿（单击不会造点）", () => {
        const { ctx, draft } = harness([]);
        const gesture = makeLaneGesture(laneBase([]), "expression-empty", {
            laneId: "lane-2",
            source: CC11,
            channel: 0,
            baseEvents: [],
            anchorTimeSec: 1,
            anchorValue: 64,
        });
        MIDI_LANE_GESTURE_TABLE["expression-empty"].onMove(
            gesture,
            ctx,
            gesture.lastPoint,
            pointer(0, 48),
        );
        expect(draft()).toBeNull();
    });

    it("空白单击松手：定位播放头，不提交任何东西", () => {
        const { ctx, ops, seeks } = harness([]);
        const gesture = makeLaneGesture(laneBase([]), "expression-empty", {
            laneId: "lane-2",
            source: CC11,
            channel: 0,
            baseEvents: [],
            anchorTimeSec: 1.5,
            anchorValue: 64,
        });
        MIDI_LANE_GESTURE_TABLE["expression-empty"].onRelease(gesture, ctx);
        expect(seeks).toEqual([1.5]);
        expect(ops).toEqual([]);
    });

    it("空白拖动越过阈值：升级成描点，起点是按下那一刻", () => {
        const { ctx, draft, upgrades } = harness([]);
        const gesture = makeLaneGesture(laneBase([]), "expression-empty", {
            laneId: "lane-2",
            source: CC11,
            channel: 0,
            baseEvents: [],
            anchorTimeSec: 1,
            anchorValue: 10,
        });
        gesture.lastX = 20;
        gesture.lastY = 48;
        MIDI_LANE_GESTURE_TABLE["expression-empty"].onMove(
            gesture,
            ctx,
            gesture.lastPoint,
            pointer(20, 48),
        );
        expect(upgrades).toHaveLength(1);
        expect(gesture.dragging).toBe(true);
        // 两个采样：按下点 + 当前点。
        expect(draft()).not.toBeNull();
        expect(draft()!.length).toBeGreaterThanOrEqual(2);
    });

    it("描点松手：一条 set_expression，并且带上 afterExpression", () => {
        const base = [cc(0, 10)];
        const { ctx, ops } = harness(base);
        const gesture = makeLaneGesture(laneBase(base), "expression-stroke", {
            laneId: "lane-2",
            source: CC11,
            channel: 0,
            baseEvents: base,
            stroke: [
                { timeSec: 1, value: 20 },
                { timeSec: 2, value: 30 },
            ],
            lastSampleX: 100,
        });
        gesture.dragging = true;
        // 手势表假定草稿已经由 move 写好：这里手动写一份。
        ctx.writeExpressionDraft("lane-2", [...base, cc(1, 20)]);
        MIDI_LANE_GESTURE_TABLE["expression-stroke"].onRelease(gesture, ctx);
        expect(ops).toHaveLength(1);
        expect(ops[0]!.after).toBeDefined();
        // 草稿在收尾时被清掉。
        expect(ctx.readExpressionDraft("lane-2")).toBeNull();
    });

    it("按下一个点但没拖动：不提交（只保留选中）", () => {
        const base = [cc(1, 10)];
        const { ctx, ops } = harness(base);
        const gesture = makeLaneGesture(laneBase(base), "expression-point", {
            laneId: "lane-2",
            source: CC11,
            channel: 0,
            baseEvents: base,
            pointIndex: 0,
        });
        MIDI_LANE_GESTURE_TABLE["expression-point"].onRelease(gesture, ctx);
        expect(ops).toEqual([]);
    });

    it("拖动一个点：一条 set_expression", () => {
        const base = [cc(1, 10)];
        const { ctx, ops } = harness(base);
        const gesture = makeLaneGesture(laneBase(base), "expression-point", {
            laneId: "lane-2",
            source: CC11,
            channel: 0,
            baseEvents: base,
            pointIndex: 0,
        });
        gesture.dragging = true;
        ctx.writeExpressionDraft("lane-2", [cc(1, 40)]);
        MIDI_LANE_GESTURE_TABLE["expression-point"].onRelease(gesture, ctx);
        expect(ops).toHaveLength(1);
    });

    it("Alt+单击一个点：草稿已经是删除后的表 ⇒ 松手必须提交", () => {
        const base = [cc(1, 10), cc(2, 20)];
        const { ctx, ops } = harness(base);
        const gesture = makeLaneGesture(laneBase(base), "expression-erase", {
            laneId: "lane-2",
            source: CC11,
            channel: 0,
            baseEvents: base,
            erased: new Set([0]),
        });
        // 按下那一刻写的就是删除后的结果（见 onLanePointerDown）。
        ctx.writeExpressionDraft("lane-2", removePoints({ events: base, indices: [0] }));
        MIDI_LANE_GESTURE_TABLE["expression-erase"].onRelease(gesture, ctx);
        expect(ops).toHaveLength(1);
    });

    it("Alt+单击空白：草稿没变 ⇒ 不提交", () => {
        const base = [cc(1, 10)];
        const { ctx, ops } = harness(base);
        const gesture = makeLaneGesture(laneBase(base), "expression-erase", {
            laneId: "lane-2",
            source: CC11,
            channel: 0,
            baseEvents: base,
            erased: new Set(),
        });
        ctx.writeExpressionDraft("lane-2", base);
        MIDI_LANE_GESTURE_TABLE["expression-erase"].onRelease(gesture, ctx);
        expect(ops).toEqual([]);
    });

    it("取消：一个字节都不写", () => {
        const base = [cc(1, 10)];
        const { ctx, ops } = harness(base);
        const gesture = makeLaneGesture(laneBase(base), "expression-stroke", {
            laneId: "lane-2",
            source: CC11,
            channel: 0,
            baseEvents: base,
            stroke: [{ timeSec: 1, value: 20 }],
            lastSampleX: 10,
        });
        ctx.writeExpressionDraft("lane-2", [cc(1, 20)]);
        cancelMidiLaneGesture(gesture, ctx);
        expect(ops).toEqual([]);
        expect(ctx.readExpressionDraft("lane-2")).toBeNull();
    });
});

describe("capExpressionStroke", () => {
    it("短笔画原样保留", () => {
        const stroke = [
            { timeSec: 0, value: 1 },
            { timeSec: 1, value: 2 },
        ];
        capExpressionStroke(stroke, 8);
        expect(stroke).toHaveLength(2);
    });

    it("超长笔画被抽稀，但首尾保留（替换区间不能缩小）", () => {
        const stroke = Array.from({ length: 100 }, (_unused, index) => ({
            timeSec: index,
            value: index,
        }));
        capExpressionStroke(stroke, 10);
        expect(stroke).toHaveLength(10);
        expect(stroke[0]!.timeSec).toBe(0);
        expect(stroke.at(-1)!.timeSec).toBe(99);
    });

    it("上限是 4096", () => {
        expect(MAX_EXPRESSION_STROKE_SAMPLES).toBe(4096);
    });
});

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
