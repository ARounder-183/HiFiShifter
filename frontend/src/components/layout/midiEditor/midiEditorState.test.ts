/**
 * 手势状态机的单测。
 *
 * 每条用例对应一条**用户能看见的语义**，而不是实现细节：
 * 和弦拖动后不变形、越界时整组停、擦除去重、复制拖动插入的是副本。
 */
import { describe, expect, it } from "vitest";

import { testGrid } from "../../../test/midiGrid";
import { createMidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import type { TempoMap } from "../../../utils/tempoMap";

import type { MidiNote } from "../../../features/midiEditor/types";
import { latchSnap } from "./midiSnapLatch";
import {
    addErasedIndex,
    applyMidiOpsLocally,
    buildOpsForNextNotes,
    clampNotesToTimeRange,
    diffNoteUpdates,
    minNoteLengthSec,
    normalizeIndices,
    normalizeContentRect,
    notesDiffer,
    pinNotesToTimeRange,
    planDrawNote,
    planMoveNotes,
    planResizeNotes,
    planVelocity,
    primaryIndexOf,
    timeRangeChanged,
} from "./midiEditorState";
import { MIDI_TIME_MAX_SEC } from "../../../features/midiEditor/takeLength";

function note(overrides: Partial<MidiNote> = {}): MidiNote {
    return {
        startSec: 0,
        endSec: 0.5,
        note: 60,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
        ...overrides,
    };
}

/** 一个 C 大三和弦：起点各不相同，用来验证"吸附只作用在主音符"。 */
const CHORD: readonly MidiNote[] = [
    note({ startSec: 0.03, endSec: 0.53, note: 60 }),
    note({ startSec: 0.06, endSec: 0.56, note: 64 }),
    note({ startSec: 0.09, endSec: 0.59, note: 67 }),
];

/*
 * 方向约束（约束循环器写的 `axisConstraint`）。
 *
 * 顺序是承重的：**先清零再吸附**。反过来会让"仅竖直"的拖动被水平格点拉走一格 ——
 * 那是用户按了约束键之后最容易察觉的"没生效"。
 */
describe("拖动方向约束", () => {
    const grid = createMidiMusicalGrid({
        tempoMap: null as unknown as TempoMap,
        bpm: 120,
        beatsPerBar: 4,
        grid: "1/16",
        swingPercent: 0,
    });
    const args = {
        base: [note({ startSec: 1, endSec: 2, note: 60 })],
        indices: [0],
        primaryIndex: 0,
        dxPx: 40,
        dyPx: 36,
        pxPerSec: 100,
        rowHeightPx: 12,
        grid,
        snapEnabled: true,
    };

    it("仅水平：dy 被吃掉，音高不动", () => {
        const plan = planMoveNotes({ ...args, axis: "x" });
        expect(plan).not.toBeNull();
        expect(plan!.notes[0]!.startSec).toBeGreaterThan(1);
        expect(plan!.notes[0]!.note).toBe(60);
    });

    it("仅竖直：dx 被吃掉，起点不动", () => {
        const plan = planMoveNotes({ ...args, axis: "y" });
        expect(plan).not.toBeNull();
        expect(plan!.notes[0]!.startSec).toBe(1);
        expect(plan!.notes[0]!.note).not.toBe(60);
    });

    it("自由：两轴都动", () => {
        const plan = planMoveNotes({ ...args, axis: "free" });
        expect(plan!.notes[0]!.startSec).toBeGreaterThan(1);
        expect(plan!.notes[0]!.note).not.toBe(60);
    });
});

describe("选区下标工具", () => {
    /*
     * 【身份键去哪了】`noteId` / `noteKey` / `indicesToSelection` / `selectionToIndices`
     * 已经整体搬进 `midiNoteIdentity`（handle = 值键 + 同值序号），那五条不变量在
     * `midiNoteIdentity.test.ts` 里逐条钉住。本文件只剩"纯下标"的那部分。
     */
    it("normalizeIndices 去重、排序、过滤越界", () => {
        expect(normalizeIndices([2, 0, 2, -1, 9], 3)).toEqual([0, 2]);
        expect(normalizeIndices([1.5], 3)).toEqual([]);
    });

    it("主音符是选区里最早开始的那一枚", () => {
        expect(primaryIndexOf(CHORD, [0, 1, 2])).toBe(0);
        expect(primaryIndexOf(CHORD, [2, 1])).toBe(1);
        expect(primaryIndexOf(CHORD, [])).toBe(-1);
    });

    it("normalizeContentRect 把两个角归一成时间 × 音高的矩形", () => {
        expect(normalizeContentRect({ sec: 2, pitch: 72 }, { sec: 1, pitch: 60 })).toEqual({
            startSec: 1,
            endSec: 2,
            lowPitch: 60,
            highPitch: 72,
        });
    });
});

describe("移动", () => {
    /*
     * 音阶吸附：只吸**主音符**，整组沿用同一个位移。
     *
     * 【为什么这条必须存在】旧实现只让绘制参与音阶吸附：用户打开"音阶吸附"之后
     * 拖音符，仍然会拖到半音上 —— 功能看起来坏了。而逐枚吸附会让和弦变形，
     * 所以正确做法是"吸主音符、整组平移"。
     */
    it("音阶吸附：整组落到音级上，和弦音程不变", () => {
        // C4(60) / E4(64) / G4(67)；音阶只含白键（C 大调）。
        const whiteKeys = new Set([60, 62, 64, 65, 67, 69, 71, 72]);
        const snapPitch = (pitch: number) => {
            for (let offset = 0; offset <= 6; offset += 1) {
                if (whiteKeys.has(pitch + offset)) return pitch + offset;
                if (whiteKeys.has(pitch - offset)) return pitch - offset;
            }
            return pitch;
        };
        // 上移 1 个半音：60→61 不是音级 ⇒ 吸到 62（D）。
        const plan = planMoveNotes({
            base: CHORD,
            indices: [0, 1, 2],
            primaryIndex: 0,
            dxPx: 0,
            dyPx: -12, // 一行 = 1 个半音
            pxPerSec: 1000,
            rowHeightPx: 12,
            grid: testGrid(0.1),
            snapEnabled: false,
            snapPitch,
        });
        expect(plan).not.toBeNull();
        // 主音符落到 62，整组 +2 半音：62 / 66 / 69（音程仍是 4 / 3）。
        expect(plan!.notes.map((note) => note.note)).toEqual([62, 66, 69]);
        expect(plan!.notes[1]!.note - plan!.notes[0]!.note).toBe(4);
        expect(plan!.notes[2]!.note - plan!.notes[1]!.note).toBe(3);
    });

    it("音阶吸附关闭时逐位一致于旧行为", () => {
        const args = {
            base: CHORD,
            indices: [0, 1, 2],
            primaryIndex: 0,
            dxPx: 0,
            dyPx: -12,
            pxPerSec: 1000,
            rowHeightPx: 12,
            grid: testGrid(0.1),
            snapEnabled: false,
        } as const;
        const plain = planMoveNotes(args);
        const identity = planMoveNotes({ ...args, snapPitch: (pitch: number) => pitch });
        expect(identity!.notes).toEqual(plain!.notes);
    });

    it("吸附作用在主音符上：和弦整体平移，内部相对位置不变", () => {
        // 主音符 0.03s，向右拖 0.05s → 0.08s，网格 1/4（0.25s @ 120bpm 不适用）
        // 这里用 0.1s 网格：0.03 + 0.05 = 0.08 → 吸附到 0.1
        const plan = planMoveNotes({
            base: CHORD,
            indices: [0, 1, 2],
            primaryIndex: 0,
            dxPx: 50,
            dyPx: 0,
            pxPerSec: 1000,
            rowHeightPx: 12,
            grid: testGrid(0.1),
            snapEnabled: true,
        });
        expect(plan).not.toBeNull();
        const delta = plan!.deltaSec;
        expect(delta).toBeCloseTo(0.07, 9); // 0.1 - 0.03
        const gaps = [
            plan!.notes[1]!.startSec - plan!.notes[0]!.startSec,
            plan!.notes[2]!.startSec - plan!.notes[1]!.startSec,
        ];
        expect(gaps[0]).toBeCloseTo(0.03, 9);
        expect(gaps[1]).toBeCloseTo(0.03, 9);
    });

    it("关掉吸附时按像素精确平移", () => {
        const plan = planMoveNotes({
            base: CHORD,
            indices: [0],
            primaryIndex: 0,
            dxPx: 33,
            dyPx: 0,
            pxPerSec: 100,
            rowHeightPx: 12,
            grid: testGrid(0.1),
            snapEnabled: false,
        });
        expect(plan!.deltaSec).toBeCloseTo(0.33, 9);
    });

    it("纵向按行高取整，音高写成整数", () => {
        const plan = planMoveNotes({
            base: [note({ note: 60.37 })],
            indices: [0],
            primaryIndex: 0,
            dxPx: 0,
            dyPx: -24,
            pxPerSec: 100,
            rowHeightPx: 12,
            grid: testGrid(0.1),
            snapEnabled: false,
        });
        expect(plan!.deltaPitch).toBe(2);
        expect(plan!.notes[0]!.note).toBe(62);
        expect(Number.isInteger(plan!.notes[0]!.note)).toBe(true);
    });

    it("越界时整组停：不逐个夹紧（和弦不变形）", () => {
        const low = [note({ startSec: 0.1, note: 1 }), note({ startSec: 0.2, note: 5 })];
        const plan = planMoveNotes({
            base: low,
            indices: [0, 1],
            primaryIndex: 0,
            dxPx: 0,
            dyPx: 120, // 向下 10 行
            pxPerSec: 100,
            rowHeightPx: 12,
            grid: testGrid(0.1),
            snapEnabled: false,
        });
        // 最低音 1 只能降到 0，因此整组只降 1
        expect(plan!.deltaPitch).toBe(-1);
        expect(plan!.notes[0]!.note).toBe(0);
        expect(plan!.notes[1]!.note).toBe(4);
    });

    it("左边界同理：整组停在 0", () => {
        const plan = planMoveNotes({
            base: [note({ startSec: 0.1 }), note({ startSec: 0.5 })],
            indices: [0, 1],
            primaryIndex: 0,
            dxPx: -1000,
            dyPx: 0,
            pxPerSec: 100,
            rowHeightPx: 12,
            grid: testGrid(0.1),
            snapEnabled: false,
        });
        expect(plan!.notes[0]!.startSec).toBeCloseTo(0, 9);
        expect(plan!.notes[1]!.startSec).toBeCloseTo(0.4, 9);
    });

    it("没有可移动的音符时返回 null", () => {
        expect(
            planMoveNotes({
                base: CHORD,
                indices: [],
                primaryIndex: -1,
                dxPx: 10,
                dyPx: 0,
                pxPerSec: 100,
                rowHeightPx: 12,
                grid: testGrid(0.1),
                snapEnabled: true,
            }),
        ).toBeNull();
    });
});

describe("拉伸", () => {
    it("右缘拉伸不越过最小长度", () => {
        const plan = planResizeNotes({
            base: [note({ startSec: 1, endSec: 2 })],
            indices: [0],
            primaryIndex: 0,
            edge: "right",
            dxPx: -10000,
            pxPerSec: 100,
            grid: testGrid(0.5),
            snapEnabled: false,
        });
        expect(plan!.notes[0]!.endSec).toBeGreaterThan(plan!.notes[0]!.startSec);
        expect(plan!.notes[0]!.endSec - plan!.notes[0]!.startSec).toBeCloseTo(
            minNoteLengthSec(0.5),
            9,
        );
    });

    it("左缘拉伸不会越过右缘，也不会到负时间", () => {
        const plan = planResizeNotes({
            base: [note({ startSec: 1, endSec: 1.2 })],
            indices: [0],
            primaryIndex: 0,
            edge: "left",
            dxPx: -10000,
            pxPerSec: 100,
            grid: testGrid(0.1),
            snapEnabled: false,
        });
        expect(plan!.notes[0]!.startSec).toBeGreaterThanOrEqual(0);
        expect(plan!.notes[0]!.startSec).toBeLessThan(plan!.notes[0]!.endSec);
    });

    it("左缘吸附到网格", () => {
        const plan = planResizeNotes({
            base: [note({ startSec: 0.31, endSec: 2 })],
            indices: [0],
            primaryIndex: 0,
            edge: "left",
            dxPx: 2,
            pxPerSec: 100,
            grid: testGrid(0.25),
            snapEnabled: true,
        });
        // 0.31 + 0.02 = 0.33 → 最近格点是 0.25（1.32 舍入到 1）
        expect(plan!.notes[0]!.startSec).toBeCloseTo(0.25, 9);
    });
});

describe("绘制", () => {
    const latch = (snapEnabled: boolean, stepSec = 0.25) =>
        latchSnap({ grid: testGrid(stepSec), snapEnabled, noSnapModifier: false });

    it("长度默认一个网格步长，音高取整并夹紧", () => {
        const created = planDrawNote({
            anchorSec: 0.3,
            anchorLatch: latch(true),
            pitch: 60.6,
            grid: testGrid(0.25),
            velocity: 100,
            channel: 3,
        });
        expect(created.startSec).toBeCloseTo(0.25, 9);
        expect(created.endSec - created.startSec).toBeCloseTo(0.25, 9);
        expect(created.note).toBe(61);
        expect(created.channel).toBe(3);
    });

    it("默认长度独立于网格：给了 lengthSec 就按它画（D6）", () => {
        const created = planDrawNote({
            anchorSec: 0,
            anchorLatch: latch(true),
            pitch: 60,
            grid: testGrid(0.25),
            lengthSec: 0.5,
            velocity: 100,
            channel: 0,
        });
        expect(created.endSec - created.startSec).toBeCloseTo(0.5, 9);
        // 比最小长度还短时退回最小长度 —— 不能画出一枚零长度音符。
        const tiny = planDrawNote({
            anchorSec: 0,
            anchorLatch: latch(true),
            pitch: 60,
            grid: testGrid(0.25),
            lengthSec: 0.001,
            velocity: 100,
            channel: 0,
        });
        expect(tiny.endSec - tiny.startSec).toBeCloseTo(minNoteLengthSec(0.25), 9);
    });

    it("默认长度按**落点所在段**换算：Tempo Map 之后 1/4 是 1s（F-04）", () => {
        /*
         * 默认长度是**音乐时值**（1/4），不是秒。旧实现在 0 秒换算一次，于是
         * 4 秒处从 120 BPM 变 60 BPM 之后，画出来的 1/4 音符仍是 0.5s。
         */
        const map: TempoMap = {
            points: [
                { id: "a", positionSec: 0, bpm: 120, timeSignature: null, scale: null },
                { id: "b", positionSec: 4, bpm: 60, timeSignature: null, scale: null },
            ],
        };
        const lengthGrid = createMidiMusicalGrid({
            bpm: 120,
            beatsPerBar: 4,
            grid: "1/4",
            tempoMap: map,
            swingPercent: 0,
        });
        const draw = (anchorSec: number) =>
            planDrawNote({
                anchorSec,
                anchorLatch: latch(true, 0.5),
                pitch: 60,
                grid: testGrid(0.5),
                lengthGrid,
                velocity: 100,
                channel: 0,
            });
        const early = draw(0);
        expect(early.endSec - early.startSec).toBeCloseTo(0.5, 6);
        const late = draw(5);
        expect(late.startSec).toBeCloseTo(5, 6);
        expect(late.endSec - late.startSec).toBeCloseTo(1, 6);
    });

    it("默认长度不被网格吃掉：grid=1/4、length=1/16 就是 1/16（U9）", () => {
        const created = planDrawNote({
            anchorSec: 0,
            anchorLatch: latch(true, 0.5),
            pitch: 60,
            grid: testGrid(0.5),
            lengthSec: 0.125,
            velocity: 100,
            channel: 0,
        });
        expect(created.endSec - created.startSec).toBeCloseTo(0.125, 9);
    });

    it("起点用冻结的 latch、终点用实时 latch（U8）", () => {
        const anchorLatch = latch(true);
        const created = planDrawNote({
            anchorSec: 0.3,
            anchorLatch,
            endSec: 0.62,
            // 拖到一半按下"临时关闭吸附"：起点仍在 0.25，终点保持 0.62。
            endLatch: { ...anchorLatch, noSnap: true },
            pitch: 60,
            grid: testGrid(0.25),
            velocity: 100,
            channel: 0,
        });
        expect(created.startSec).toBeCloseTo(0.25, 9);
        expect(created.endSec).toBeCloseTo(0.62, 9);
    });

    it("不吸附时保留精确位置", () => {
        const created = planDrawNote({
            anchorSec: 0.313,
            anchorLatch: latch(false),
            pitch: 60,
            grid: testGrid(0.25),
            velocity: 100,
            channel: 0,
        });
        expect(created.startSec).toBeCloseTo(0.313, 9);
    });

    it("音高与力度/通道都被夹到合法范围", () => {
        const created = planDrawNote({
            anchorSec: 0,
            anchorLatch: latch(false),
            pitch: 200,
            grid: testGrid(0.25),
            velocity: 999,
            channel: 99,
        });
        expect(created.note).toBe(127);
        expect(created.velocity).toBe(127);
        expect(created.channel).toBe(15);
    });
});

describe("擦除", () => {
    it("同一个下标只记一次", () => {
        const erased = new Set<number>();
        expect(addErasedIndex(erased, 3)).toBe(true);
        expect(addErasedIndex(erased, 3)).toBe(false);
        expect(erased.size).toBe(1);
    });

    it("非法下标不入集合", () => {
        const erased = new Set<number>();
        expect(addErasedIndex(erased, -1)).toBe(false);
        expect(addErasedIndex(erased, 1.5)).toBe(false);
        expect(erased.size).toBe(0);
    });
});

/*
 * ★ 力度：**一个增量，逐枚夹取**（I105）。
 *
 * 三条断言对应三个用户能看见的差别：批量编辑保住差值、夹取不卡死别人、
 * 绝对命令仍然是绝对。
 */
describe("力度", () => {
    it("增量模式保持整组的力度差（100/80/60 −15 → 85/65/45）", () => {
        const notes = [note({ velocity: 100 }), note({ velocity: 80 }), note({ velocity: 60 })];
        const next = planVelocity({
            base: notes,
            indices: [0, 1, 2],
            edit: { kind: "delta", delta: -15 },
        });
        expect(next.map((entry) => entry.velocity)).toEqual([85, 65, 45]);
    });

    it("增量模式逐枚夹到 [0,127]：满值的那一枚停住，其余继续走", () => {
        const notes = [note({ velocity: 127 }), note({ velocity: 100 })];
        const next = planVelocity({
            base: notes,
            indices: [0, 1],
            edit: { kind: "delta", delta: 20 },
        });
        // 不是"整组一起停"（那会让 100 也停在 127 之前），而是各自夹取。
        expect(next.map((entry) => entry.velocity)).toEqual([127, 120]);
    });

    it("增量模式向下夹到 0，且拖回来时回到原值（无棘轮）", () => {
        const notes = [note({ velocity: 10 })];
        const down = planVelocity({
            base: notes,
            indices: [0],
            edit: { kind: "delta", delta: -50 },
        });
        expect(down[0]!.velocity).toBe(0);
        // 增量永远从**按下点**量起，所以"拖回来"是 delta=0，而不是"从 0 再加 50"。
        const back = planVelocity({
            base: notes,
            indices: [0],
            edit: { kind: "delta", delta: 0 },
        });
        expect(back[0]!.velocity).toBe(10);
    });

    it("绝对模式整组设为同值", () => {
        const notes = [note({ velocity: 100 }), note({ velocity: 80 })];
        const next = planVelocity({
            base: notes,
            indices: [0, 1],
            edit: { kind: "absolute", value: 40 },
        });
        expect(next.map((entry) => entry.velocity)).toEqual([40, 40]);
    });

    it("绝对模式夹到 0..127 并取整", () => {
        const notes = [note({ velocity: 10 }), note({ velocity: 10 })];
        expect(
            planVelocity({ base: notes, indices: [0], edit: { kind: "absolute", value: -50 } })[0]!
                .velocity,
        ).toBe(0);
        expect(
            planVelocity({ base: notes, indices: [1], edit: { kind: "absolute", value: 400 } })[1]!
                .velocity,
        ).toBe(127);
    });

    it("没动过的那一枚返回同一个对象引用（提交补丁据此最小化）", () => {
        const notes = [note({ velocity: 100 }), note({ velocity: 80 })];
        const next = planVelocity({
            base: notes,
            indices: [0],
            edit: { kind: "delta", delta: 0 },
        });
        expect(next[0]).toBe(notes[0]);
        expect(next[1]).toBe(notes[1]);
    });
});

describe("提交补丁最小化", () => {
    it("长度不变时只发改动过的那几枚", () => {
        const base = [note({ startSec: 0 }), note({ startSec: 1 }), note({ startSec: 2 })];
        const next = [base[0]!, { ...base[1]!, note: 72 }, base[2]!];
        const ops = buildOpsForNextNotes(base, next);
        expect(ops).toHaveLength(1);
        expect(ops[0]!.type).toBe("update_notes");
        const updates = (ops[0] as { updates: Array<{ index: number }> }).updates;
        expect(updates.map((entry) => entry.index)).toEqual([1]);
    });

    it("没有任何改动时不发补丁", () => {
        const base = [note({ startSec: 0 })];
        expect(buildOpsForNextNotes(base, [base[0]!])).toEqual([]);
    });

    it("set_expression 是本地认识的补丁，且不改变音符表", () => {
        const base = [note({ startSec: 0 })];
        const next = applyMidiOpsLocally(base, [{ type: "set_expression", expression: [] }]);
        expect(next).toEqual(base);
    });

    it("长度变化时退回 replace_notes", () => {
        const base = [note({ startSec: 0 }), note({ startSec: 1 })];
        const ops = buildOpsForNextNotes(base, [base[0]!]);
        expect(ops).toHaveLength(1);
        expect(ops[0]!.type).toBe("replace_notes");
    });

    it("diffNoteUpdates 忽略亚纳秒级浮点差", () => {
        const base = [note({ startSec: 1 })];
        const next = [{ ...base[0]!, startSec: 1 + 1e-12 }];
        expect(diffNoteUpdates(base, next)).toEqual([]);
        expect(notesDiffer(base[0], next[0])).toBe(false);
    });

    it("长度不一致时 notesDiffer 判为不同", () => {
        expect(notesDiffer(undefined, note())).toBe(true);
    });
});

describe("框选矩形归一化", () => {
    it("内容坐标的框选矩形从右下往左上也是正区间", () => {
        expect(normalizeContentRect({ sec: 4, pitch: 72 }, { sec: 1, pitch: 60 })).toEqual({
            startSec: 1,
            endSec: 4,
            lowPitch: 60,
            highPitch: 72,
        });
    });
});

/*
 * ★ 时间范围的夹取（I21 / I99）。
 *
 * 边界只有 [0, MIDI_TIME_MAX_SEC]。这里的三条对应三个用户能看见的差别：
 * 负时间不存在、24 小时之外存不下、**内容长度不是墙**（它只是一个结果）。
 */
describe("时间范围夹取", () => {
    it("pinNotesToTimeRange：负数 → 0，越过上限 → 夹回，中间值不动", () => {
        const notes = [
            note({ startSec: -2, endSec: -1.5 }),
            note({ startSec: MIDI_TIME_MAX_SEC + 10, endSec: MIDI_TIME_MAX_SEC + 20 }),
            note({ startSec: 3, endSec: 3.5 }),
        ];
        const pinned = pinNotesToTimeRange(notes, [0, 1, 2], 0.01);
        expect(pinned[0]!.startSec).toBe(0);
        expect(pinned[1]!.endSec).toBe(MIDI_TIME_MAX_SEC);
        // 中间那枚原样返回（同一个对象引用：没有改动就不该新建）。
        expect(pinned[2]).toBe(notes[2]);
    });

    it("pinNotesToTimeRange：没动过时返回**同一个数组**（调用方据此决定要不要提示）", () => {
        const notes = [note({ startSec: 1, endSec: 1.5 })];
        expect(pinNotesToTimeRange(notes, [0], 0.01)).toBe(notes);
    });

    it("pinNotesToTimeRange：只钉本次写入触及的那几枚", () => {
        const outside = note({ startSec: -1, endSec: -0.5 });
        const notes = [outside, note({ startSec: 1, endSec: 1.5 })];
        const pinned = pinNotesToTimeRange(notes, [1], 0.01);
        // 未触及的那一枚原样保留（导入素材不被悄悄改写）。
        expect(pinned[0]).toBe(outside);
    });

    it("clampNotesToTimeRange：起点在 0 之前的被丢弃，其余保留", () => {
        const clamped = clampNotesToTimeRange(
            [
                note({ startSec: -1, endSec: -0.5 }),
                note({ startSec: 2, endSec: 2.5 }),
                note({ startSec: MIDI_TIME_MAX_SEC + 1, endSec: MIDI_TIME_MAX_SEC + 2 }),
            ],
            0.01,
        );
        expect(clamped).toHaveLength(1);
        expect(clamped[0]!.startSec).toBe(2);
    });

    it("clampNotesToTimeRange：**内容长度之外的落点照样进表**", () => {
        // take 的内容长度是 1 秒，而 8 秒处的音符必须留下来（长度是结果，不是墙）。
        const clamped = clampNotesToTimeRange([note({ startSec: 8, endSec: 8.5 })], 0.01);
        expect(clamped).toHaveLength(1);
        expect(clamped[0]!.startSec).toBe(8);
    });

    it("timeRangeChanged：只有真的改了位置才算", () => {
        const before = [note({ startSec: 1, endSec: 1.5 })];
        expect(timeRangeChanged(before, [note({ startSec: 1, endSec: 1.5 })])).toBe(false);
        expect(timeRangeChanged(before, [note({ startSec: 1.2, endSec: 1.5 })])).toBe(true);
        expect(timeRangeChanged(before, [])).toBe(true);
    });
});
