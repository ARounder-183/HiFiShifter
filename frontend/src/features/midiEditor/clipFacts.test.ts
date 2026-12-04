/**
 * 片段事实层：键、代次、迟滞、最小跨度、LRU。
 *
 * 【为什么这一组必须有】报告 3 的整条因果链都发生在这个模块的**前身**里：音域被
 * 存进一个以 clip 对象为键的 WeakMap，而每次快照都会重建 clip 对象，于是"上一份
 * 音域"永远是 null、迟滞从未生效、一条单音符 take 的音域从 ~82 个半音塌成 2 个。
 * 用户看到的是"时间轴预览从细线变成厚块"。
 *
 * 因此这里逐条钉住：键是 id、代次命中即复用、代次变了迟滞仍在、最小跨度 12、
 * LRU 容量 512。
 */
import { beforeEach, describe, expect, it } from "vitest";

import {
    formatMidiClipFactsLabel,
    MIDI_CLIP_FACTS_CAPACITY,
    MIN_PITCH_SPAN_SEMITONES,
    midiClipFactsSize,
    midiClipGeneration,
    normalizePitchRange,
    pruneMidiClipFacts,
    readMidiClipFacts,
    resetMidiClipFactsForTests,
    stablePitchRangeFor,
} from "./clipFacts";

function note(pitch: number, index = 0) {
    return {
        startSec: index,
        endSec: index + 0.5,
        note: pitch,
        velocity: 100,
        channel: 0,
        muted: false,
    };
}

beforeEach(() => {
    resetMidiClipFactsForTests();
});

describe("readMidiClipFacts", () => {
    it("代次不变 ⇒ 原样返回同一份事实（连迟滞状态一起）", () => {
        const notes = [note(60), note(72, 1)];
        const first = readMidiClipFacts({ clipId: "a", generation: "g1", notes });
        const second = readMidiClipFacts({ clipId: "a", generation: "g1", notes });
        expect(second).toBe(first);
        expect(midiClipFactsSize()).toBe(1);
    });

    it("同一 clip 换一百次对象，事实只有一份（键是 id，不是对象）", () => {
        const first = readMidiClipFacts({ clipId: "a", generation: "g1", notes: [note(60)] });
        for (let index = 0; index < 100; index += 1) {
            // 每轮都是一份**新数组**：这正是每次快照的样子。
            const next = readMidiClipFacts({
                clipId: "a",
                generation: "g1",
                notes: [note(60), note(60, 1)],
            });
            expect(next).toBe(first);
        }
    });

    it("代次变了 ⇒ 重算，但迟滞仍然生效（音域没变就沿用旧的）", () => {
        const base = [note(60), note(72, 1)];
        const first = readMidiClipFacts({ clipId: "a", generation: "g1", notes: base });
        // 在音域**内部**插一枚音符：两端没变 ⇒ 迟滞必须保留旧范围。
        const edited = [note(60), note(66, 1), note(72, 2)];
        const second = readMidiClipFacts({ clipId: "a", generation: "g2", notes: edited });
        expect(second).not.toBe(first);
        expect(second.pitchRange).toEqual(first.pitchRange);
        expect(second.noteCount).toBe(3);
        expect(second.generation).toBe("g2");
    });

    it("音域真的变宽时才替换（迟滞的另一个方向）", () => {
        const first = readMidiClipFacts({
            clipId: "a",
            generation: "g1",
            notes: [note(60), note(72, 1)],
        });
        const second = readMidiClipFacts({
            clipId: "a",
            generation: "g2",
            notes: [note(48), note(84, 1)],
        });
        expect(second.pitchRange.min).toBeLessThan(first.pitchRange.min);
        expect(second.pitchRange.max).toBeGreaterThan(first.pitchRange.max);
    });

    it("contentDurSec：已知值不会被一次未知调用抹掉", () => {
        readMidiClipFacts({ clipId: "a", generation: "g1", notes: [note(60)], contentDurSec: 4.5 });
        const again = readMidiClipFacts({ clipId: "a", generation: "g2", notes: [note(60)] });
        expect(again.contentDurSec).toBe(4.5);
        const known = readMidiClipFacts({
            clipId: "a",
            generation: "g3",
            notes: [note(60)],
            contentDurSec: 6,
        });
        expect(known.contentDurSec).toBe(6);
    });

    it("LRU：超过容量时丢最久未读的一条", () => {
        for (let index = 0; index < MIDI_CLIP_FACTS_CAPACITY; index += 1) {
            readMidiClipFacts({ clipId: `c${index}`, generation: "g", notes: [note(60)] });
        }
        expect(midiClipFactsSize()).toBe(MIDI_CLIP_FACTS_CAPACITY);
        // 读一次最老的那条 ⇒ 它变成最近使用。
        const touched = readMidiClipFacts({ clipId: "c0", generation: "g", notes: [note(60)] });
        readMidiClipFacts({ clipId: "overflow", generation: "g", notes: [note(60)] });
        expect(midiClipFactsSize()).toBe(MIDI_CLIP_FACTS_CAPACITY);
        // c1 是现在最老的一条，它应该已经被淘汰。
        const c1 = readMidiClipFacts({ clipId: "c1", generation: "g", notes: [note(60)] });
        expect(c1).not.toBe(touched);
        expect(readMidiClipFacts({ clipId: "c0", generation: "g", notes: [note(60)] })).toBe(
            touched,
        );
    });

    it("回收：不在集合里的条目被删掉", () => {
        readMidiClipFacts({ clipId: "a", generation: "g", notes: [note(60)] });
        readMidiClipFacts({ clipId: "b", generation: "g", notes: [note(60)] });
        pruneMidiClipFacts(new Set(["a"]));
        expect(midiClipFactsSize()).toBe(1);
    });
});

describe("normalizePitchRange", () => {
    it("最小跨度 12，且以原中心为中心", () => {
        const range = normalizePitchRange({ min: 59, max: 61 });
        expect(range.max - range.min).toBe(MIN_PITCH_SPAN_SEMITONES);
        expect((range.min + range.max) / 2).toBe(60);
    });

    it("已经够宽的音域原样返回（不放大真实音域）", () => {
        expect(normalizePitchRange({ min: 36, max: 84 })).toEqual({ min: 36, max: 84 });
    });

    it("整数对齐：小数边界被推到半音线上", () => {
        expect(normalizePitchRange({ min: 59.4, max: 84.6 })).toEqual({ min: 59, max: 85 });
    });

    it("不会越出 MIDI 值域", () => {
        expect(normalizePitchRange({ min: 0, max: 1 })).toEqual({ min: 0, max: 12 });
        expect(normalizePitchRange({ min: 126, max: 127 })).toEqual({ min: 115, max: 127 });
    });
});

describe("stablePitchRangeFor", () => {
    it("没有上一份时给出原始范围（整数对齐 + 上下各留一格）", () => {
        expect(stablePitchRangeFor([note(60.4), note(64.6, 1)], null)).toEqual({
            min: 59,
            max: 66,
        });
    });

    it("窄 2 个半音以上才收缩，宽 2 个半音以上才扩张", () => {
        const previous = { min: 40, max: 100 };
        // 只缩了一格：不动。
        expect(stablePitchRangeFor([note(60), note(99, 1)], previous)).toBe(previous);
        // 缩了不止两格：替换。
        expect(stablePitchRangeFor([note(60), note(70, 1)], previous)).toEqual({
            min: 59,
            max: 71,
        });
    });

    it("没有音符时沿用上一份（空 take 不会把标尺清零）", () => {
        const previous = { min: 40, max: 100 };
        expect(stablePitchRangeFor([], previous)).toBe(previous);
    });
});

describe("midiClipGeneration", () => {
    it("内容哈希优先", () => {
        expect(midiClipGeneration({ midiTakeContentHash: "abc" }, [note(60)])).toContain("abc");
    });

    it("没有哈希时退回音符签名（含数量与静音掩码）", () => {
        const a = midiClipGeneration({}, [note(60)]);
        const b = midiClipGeneration({}, [note(60), note(64, 1)]);
        expect(a).not.toBe(b);
        const muted = midiClipGeneration({}, [{ ...note(60), muted: true }]);
        expect(muted).not.toBe(a);
    });
});

/*
 * ── F-5：头部读数（音域 · 音符数） ─────────────────────────────────────────
 *
 * 规格是三档宽度：< 120px 整段隐藏（让位给名字）、120–200px 只报音域、
 * >= 200px 再带上音符数。它报的是**内容**音域，不是绘制音域 —— 后者带留白与
 * 最小跨度，用它回答「这条片段里有哪些音」会凭空多报两个半音、并在单音符 take
 * 上报出一个八度。
 */
describe("formatMidiClipFactsLabel", () => {
    const name = (pitch: number) =>
        ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"][pitch % 12] +
        (Math.floor(pitch / 12) - 1);
    const formatCount = (count: number) => String(count);

    function factsWith(notes: Array<{ note: number }>) {
        return readMidiClipFacts({
            clipId: `label-${notes.length}-${notes[0]?.note ?? "none"}`,
            generation: "g",
            notes: notes.map((n, index) => ({
                startSec: index,
                endSec: index + 0.5,
                note: n.note,
                velocity: 100,
                channel: 0,
                muted: false,
            })),
        });
    }

    it("宽度不足 120px ⇒ 整段隐藏", () => {
        expect(
            formatMidiClipFactsLabel({
                facts: factsWith([{ note: 48 }, { note: 72 }]),
                widthPx: 119,
                noteName: name,
                formatCount,
            }),
        ).toBeNull();
    });

    it("120–200px ⇒ 只有音域", () => {
        expect(
            formatMidiClipFactsLabel({
                facts: factsWith([{ note: 48 }, { note: 72 }]),
                widthPx: 120,
                noteName: name,
                formatCount,
            }),
        ).toBe("C3–C5");
    });

    it(">= 200px ⇒ 音域 + 音符数", () => {
        expect(
            formatMidiClipFactsLabel({
                facts: factsWith([{ note: 48 }, { note: 72 }, { note: 60 }]),
                widthPx: 200,
                noteName: name,
                formatCount,
            }),
        ).toBe("C3–C5 · 3");
    });

    it("空片段显示破折号，不是 0", () => {
        expect(
            formatMidiClipFactsLabel({
                facts: factsWith([]),
                widthPx: 400,
                noteName: name,
                formatCount,
            }),
        ).toBe("—");
    });

    it("只有一个音 ⇒ 只报音名（不画成 C4–C4）", () => {
        expect(
            formatMidiClipFactsLabel({
                facts: factsWith([{ note: 60 }]),
                widthPx: 400,
                noteName: name,
                formatCount,
            }),
        ).toBe("C4 · 1");
    });

    it("报的是内容音域，不含绘制留白（单音符不会报成一个八度）", () => {
        const facts = factsWith([{ note: 60 }]);
        // 绘制音域被撑到 12 个半音（那是标尺的事）……
        expect(facts.pitchRange.max - facts.pitchRange.min).toBeGreaterThanOrEqual(12);
        // ……而读数只报 C4。
        expect(facts.contentRange).toEqual({ min: 60, max: 60 });
    });
});
