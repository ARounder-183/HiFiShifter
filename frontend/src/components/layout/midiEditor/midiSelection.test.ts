import { describe, expect, it } from "vitest";

import type { Keybinding } from "../../../features/keybindings/types";
import type { MidiNote } from "../../../features/midiEditor/types";
import { noteKey } from "./midiEditorState";
import {
    anchorFromNote,
    anchorFromPoint,
    applyClickSelection,
    applyRangeSelection,
    remapSelection,
    resolveMidiSelectionModifiers,
    shouldCollapseSelectionOnDrag,
} from "./midiSelection";

const CTRL: Keybinding = { key: "control", modifierOnly: true, ctrl: true };
const SHIFT: Keybinding = { key: "shift", modifierOnly: true, shift: true };

function note(startSec: number, pitch: number, endSec = startSec + 0.5): MidiNote {
    return {
        startSec,
        endSec,
        note: pitch,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
    };
}

/** C4 / E4 / G4 三枚，第二与第三枚在时间上重叠。 */
const CHORD = [note(0, 60), note(0, 64), note(0, 67), note(2, 72)];

function mods(overrides: Partial<ReturnType<typeof resolveMidiSelectionModifiers>> = {}) {
    return {
        altKeyDown: false,
        multiSelectToggleRaw: false,
        rangeSelectRaw: false,
        multiSelectToggleActive: false,
        rangeSelectActive: false,
        shouldPrimeSelection: true,
        ...overrides,
    };
}

describe("resolveMidiSelectionModifiers — 与 Clip 同一套语义", () => {
    const plain = { ctrlKey: false, shiftKey: false, altKey: false };

    it("Ctrl = 多选切换，Shift = 范围选择", () => {
        expect(
            resolveMidiSelectionModifiers({
                event: { ...plain, ctrlKey: true },
                multiSelectKb: CTRL,
                rangeSelectKb: SHIFT,
            }).multiSelectToggleActive,
        ).toBe(true);
        expect(
            resolveMidiSelectionModifiers({
                event: { ...plain, shiftKey: true },
                multiSelectKb: CTRL,
                rangeSelectKb: SHIFT,
            }).rangeSelectActive,
        ).toBe(true);
    });

    it("两者互斥：Ctrl+Shift 同时按 = 普通单选", () => {
        const state = resolveMidiSelectionModifiers({
            event: { ...plain, ctrlKey: true, shiftKey: true },
            multiSelectKb: CTRL,
            rangeSelectKb: SHIFT,
        });
        expect(state.multiSelectToggleActive).toBe(false);
        expect(state.rangeSelectActive).toBe(false);
        expect(state.shouldPrimeSelection).toBe(true);
    });

    it("物理 Alt 旁路两个选择修饰键（用于擦除）", () => {
        const state = resolveMidiSelectionModifiers({
            event: { ...plain, ctrlKey: true, altKey: true },
            multiSelectKb: CTRL,
            rangeSelectKb: SHIFT,
        });
        expect(state.altKeyDown).toBe(true);
        expect(state.multiSelectToggleActive).toBe(false);
        expect(state.shouldPrimeSelection).toBe(true);
    });
});

describe("applyClickSelection", () => {
    it("普通点击单选；已在多选里则保留整组（准备整组拖动）", () => {
        const single = applyClickSelection({
            notes: CHORD,
            selection: new Set(),
            index: 1,
            mods: mods(),
        });
        expect([...single.selection]).toEqual([noteKey(CHORD, 1)]);
        expect(single.intentional).toBe(false);

        const group = new Set([noteKey(CHORD, 1), noteKey(CHORD, 2)]);
        const kept = applyClickSelection({
            notes: CHORD,
            selection: group,
            index: 1,
            mods: mods(),
        });
        expect(kept.selection.size).toBe(2);
    });

    it("Ctrl 点击切换（加入 / 移出）", () => {
        const first = applyClickSelection({
            notes: CHORD,
            selection: new Set(),
            index: 1,
            mods: mods({ multiSelectToggleActive: true }),
        });
        expect(first.selection.has(noteKey(CHORD, 1))).toBe(true);
        const second = applyClickSelection({
            notes: CHORD,
            selection: first.selection,
            index: 1,
            mods: mods({ multiSelectToggleActive: true }),
        });
        expect(second.selection.size).toBe(0);
    });
});

describe("applyRangeSelection — 时间 × 音高矩形", () => {
    it("从锚点扩到目标，覆盖区间内的音符并替换选区", () => {
        const result = applyRangeSelection({
            notes: CHORD,
            anchor: anchorFromPoint(0, 60),
            targetSec: 1,
            targetPitch: 68,
        });
        expect(result.indices).toEqual([0, 1, 2]);
    });

    it("反向拖动（右下 → 左上）得到同一个矩形", () => {
        const forward = applyRangeSelection({
            notes: CHORD,
            anchor: anchorFromNote(CHORD, 0, 0, 60),
            targetSec: 2.5,
            targetPitch: 72,
        });
        const backward = applyRangeSelection({
            notes: CHORD,
            anchor: anchorFromPoint(2.5, 72),
            targetSec: 0,
            targetPitch: 60,
        });
        expect(backward.indices).toEqual(forward.indices);
    });

    it("框选结果**替换**选区，而不是追加", () => {
        const result = applyRangeSelection({
            notes: CHORD,
            anchor: anchorFromPoint(1.9, 71),
            targetSec: 2.6,
            targetPitch: 73,
        });
        expect(result.indices).toEqual([3]);
        expect(result.selection.size).toBe(1);
    });
});

describe("shouldCollapseSelectionOnDrag", () => {
    it("动作填充的多选：抓住一个拖动只移动它", () => {
        expect(
            shouldCollapseSelectionOnDrag({
                selectionSize: 3,
                intentional: false,
                anchorInSelection: true,
                copyModifier: false,
            }),
        ).toBe(true);
    });

    it("用户显式选择（Ctrl / 框选）的多选：整组移动", () => {
        expect(
            shouldCollapseSelectionOnDrag({
                selectionSize: 3,
                intentional: true,
                anchorInSelection: true,
                copyModifier: false,
            }),
        ).toBe(false);
    });

    it("按住复制修饰键一律保留整组；单选不收敛", () => {
        expect(
            shouldCollapseSelectionOnDrag({
                selectionSize: 3,
                intentional: false,
                anchorInSelection: true,
                copyModifier: true,
            }),
        ).toBe(false);
        expect(
            shouldCollapseSelectionOnDrag({
                selectionSize: 1,
                intentional: false,
                anchorInSelection: true,
                copyModifier: false,
            }),
        ).toBe(false);
    });

    it("抓住的音符不在选区里：收敛为只拖它", () => {
        expect(
            shouldCollapseSelectionOnDrag({
                selectionSize: 3,
                intentional: true,
                anchorInSelection: false,
                copyModifier: false,
            }),
        ).toBe(true);
    });
});

describe("remapSelection — 撤销 / 重读之后按值 + 序号收敛", () => {
    it("被删掉的音符自然掉出选区", () => {
        const selection = new Set([noteKey(CHORD, 1), noteKey(CHORD, 3)]);
        const afterRemoval = CHORD.filter((_n, i) => i !== 3);
        expect(remapSelection(afterRemoval, selection)).toEqual(
            new Set([noteKey(afterRemoval, 1)]),
        );
    });

    it("完全重复的音符各自有独立键", () => {
        const dup = [note(0, 60), note(0, 60)];
        expect(noteKey(dup, 0)).not.toBe(noteKey(dup, 1));
        const kept = remapSelection(dup, new Set([noteKey(dup, 1)]));
        expect(kept.size).toBe(1);
        expect(kept.has(noteKey(dup, 1))).toBe(true);
    });
});
