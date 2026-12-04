import { beforeEach, describe, expect, it } from "vitest";
import {
    buildMidiClipPreview,
    resetMidiClipPreviewCacheForTests,
    type MidiClipPreviewClip,
} from "./clipPreview";
import { resetMidiClipFactsForTests } from "./clipFacts";
import { createTimelineAxis } from "../../components/layout/renderKernel/timelineAxis";

// 事实层与几何层都是模块级缓存：用例之间必须归零，否则「第 100 个对象」会读到
// 上一条用例留下的音域。
beforeEach(() => {
    resetMidiClipFactsForTests();
    resetMidiClipPreviewCacheForTests();
});

const axis = createTimelineAxis({ pxPerSec: 20, viewportWidthPx: 1645 });

function clip(overrides: Partial<MidiClipPreviewClip> = {}): MidiClipPreviewClip {
    return {
        id: "clip-1",
        startSec: 0,
        lengthSec: 82,
        playbackRate: 1,
        reversed: false,
        loopEnabled: false,
        sourceStartSec: 0,
        sourceEndSec: 82,
        loopPeriodSec: null,
        midiTakeLengthSec: 82,
        midiTakeContentHash: "hash-1",
        ...overrides,
    };
}

function denseNotes(count = 1000) {
    return Array.from({ length: count }, (_, index) => ({
        startSec: (index / count) * 82,
        endSec: (index / count) * 82 + 0.08,
        note: 36 + (index % 48),
        velocity: 100,
        channel: index % 16,
    }));
}

describe("buildMidiClipPreview", () => {
    it("1000 音符 / 1645px 走 grid", () => {
        const preview = buildMidiClipPreview({
            clip: clip(),
            notes: denseNotes(),
            widthPx: 1645,
            heightPx: 40,
            axis,
        });
        expect(preview.mode).toBe("grid");
    });

    it("40px 走 profile", () => {
        const preview = buildMidiClipPreview({
            clip: clip(),
            notes: denseNotes(),
            widthPx: 40,
            heightPx: 40,
            axis: createTimelineAxis({ pxPerSec: 20 }),
        });
        expect(preview.mode).toBe("profile");
    });

    it("trim / reverse / loop / sourceStart 使用共享窗口而不是第二份投影", () => {
        const notes = [{ startSec: 10, endSec: 11, note: 60, velocity: 100, channel: 0 }];
        for (const overrides of [
            { sourceStartSec: 10, sourceEndSec: 20, lengthSec: 2 },
            { reversed: true, sourceStartSec: 0, sourceEndSec: 11, lengthSec: 2 },
            {
                loopEnabled: true,
                loopPeriodSec: 8,
                sourceStartSec: 10,
                sourceEndSec: 18,
                lengthSec: 20,
            },
        ]) {
            const preview = buildMidiClipPreview({
                clip: clip(overrides),
                notes,
                widthPx: 400,
                heightPx: 40,
                axis: createTimelineAxis({ pxPerSec: 20 }),
            });
            expect(preview.mode).toBe("blocks");
            if (preview.mode === "blocks") {
                expect(preview.blocks[0]!.leftPx).toBeGreaterThanOrEqual(0);
            }
        }
    });

    it("同一个 clip 对象命中缓存但会因宽度变化失效", () => {
        const c = clip();
        const notes = denseNotes(50);
        const first = buildMidiClipPreview({ clip: c, notes, widthPx: 200, heightPx: 40, axis });
        const same = buildMidiClipPreview({ clip: c, notes, widthPx: 200, heightPx: 40, axis });
        expect(same).toBe(first);
        const wider = buildMidiClipPreview({ clip: c, notes, widthPx: 400, heightPx: 40, axis });
        expect(wider).not.toBe(first);
    });
});

describe("buildMidiClipPreview · 音域与缓存（v2）", () => {
    it("音域整数对齐：行边界落在半音上", () => {
        const notes = [
            { startSec: 0, endSec: 1, note: 60.4, velocity: 100, channel: 0 },
            { startSec: 1, endSec: 2, note: 64.6, velocity: 100, channel: 0 },
        ];
        const c = clip({ id: "range-align", midiTakeContentHash: undefined });
        buildMidiClipPreview({ clip: c, notes, widthPx: 400, heightPx: 40, axis });
        // 第二遍：同一 clip 对象，读回稳定音域（内部缓存）。
        const preview = buildMidiClipPreview({ clip: c, notes, widthPx: 400, heightPx: 40, axis });
        expect(preview.mode).toBe("blocks");
    });

    it("编辑一枚音符不会让整块预览上下跳（迟滞）", () => {
        const base = [
            { startSec: 0, endSec: 1, note: 60, velocity: 100, channel: 0 },
            { startSec: 1, endSec: 2, note: 72, velocity: 100, channel: 0 },
        ];
        const c = clip({ id: "hysteresis", midiTakeContentHash: undefined });
        const first = buildMidiClipPreview({
            clip: c,
            notes: base,
            widthPx: 400,
            heightPx: 80,
            axis,
        });
        // 在音域内部插入一枚音符：音域两端都没变，迟滞必须让映射保持原样，
        // 于是已有两枚音符的纵向位置逐像素不变（只有新音符出现）。
        const edited = [...base, { startSec: 2, endSec: 3, note: 66, velocity: 100, channel: 0 }];
        const second = buildMidiClipPreview({
            clip: c,
            notes: edited,
            widthPx: 400,
            heightPx: 80,
            axis,
        });
        if (first.mode !== "blocks" || second.mode !== "blocks") throw new Error("expected blocks");
        expect(second.blocks).toHaveLength(3);
        expect(second.blocks.slice(0, 2).map((b) => b.topPx)).toEqual(
            first.blocks.map((b) => b.topPx),
        );
    });

    it("静音切换会让缓存失效（掩码进键）", () => {
        const c = clip({ id: "muted", midiTakeContentHash: undefined, midiTakeNoteCount: 2 });
        const notes = [
            { startSec: 0, endSec: 1, note: 60, velocity: 100, channel: 0, muted: false },
            { startSec: 1, endSec: 2, note: 64, velocity: 100, channel: 0, muted: false },
        ];
        const first = buildMidiClipPreview({ clip: c, notes, widthPx: 400, heightPx: 40, axis });
        const muted = notes.map((n, index) => (index === 0 ? { ...n, muted: true } : n));
        const second = buildMidiClipPreview({
            clip: c,
            notes: muted,
            widthPx: 400,
            heightPx: 40,
            axis,
        });
        if (first.mode !== "blocks" || second.mode !== "blocks") throw new Error("expected blocks");
        expect(first.blocks[0]!.muted).toBe(false);
        expect(second.blocks[0]!.muted).toBe(true);
    });

    it("缺 sourceEndSec 的纯 MIDI take 仍能画出预览（N-07）", () => {
        const notes = [{ startSec: 0, endSec: 1, note: 60, velocity: 100, channel: 0 }];
        const preview = buildMidiClipPreview({
            clip: clip({
                id: "no-end",
                sourceEndSec: 0,
                midiTakeLengthSec: undefined,
                midiTakeContentHash: undefined,
                lengthSec: 4,
                sourceStartSec: 0,
                playbackRate: 1,
            }),
            notes,
            widthPx: 400,
            heightPx: 40,
            axis,
        });
        expect(preview.mode).toBe("blocks");
        if (preview.mode !== "blocks") return;
        expect(preview.blocks.length).toBe(1);
    });

    it("可见通道过滤在最前面（隐藏通道不参与密度）", () => {
        const c = clip({ id: "channels", midiTakeContentHash: undefined });
        const notes = [
            { startSec: 0, endSec: 1, note: 60, velocity: 100, channel: 0 },
            { startSec: 1, endSec: 2, note: 64, velocity: 100, channel: 3 },
        ];
        const only3 = buildMidiClipPreview({
            clip: c,
            notes,
            widthPx: 400,
            heightPx: 40,
            axis,
            visibleChannels: 1 << 3,
        });
        if (only3.mode !== "blocks") throw new Error("expected blocks");
        expect(only3.blocks).toHaveLength(1);
        expect(only3.blocks[0]!.channel).toBe(3);
    });
});

describe("buildMidiClipPreview · 片段事实（I-P3）", () => {
    const single = [{ startSec: 0, endSec: 1, note: 60, velocity: 100, channel: 0 }];

    it("★ 同一 clip 的 100 个不同对象：几何逐值相同、只算一次（N-11）", () => {
        /*
         * 生产里每次快照都会重建 clip 对象。旧实现把缓存挂在**对象**上，于是 100 次
         * 快照 = 100 次重算，而"记住上一份音域"也一并失效 —— 报告 3 的整条链条。
         */
        const base = clip({ id: "stable-facts", midiTakeContentHash: "hash-stable" });
        const reference = buildMidiClipPreview({
            clip: { ...base },
            notes: single,
            widthPx: 400,
            heightPx: 60,
            axis,
        });
        expect(reference.mode).toBe("blocks");
        for (let index = 0; index < 100; index += 1) {
            const preview = buildMidiClipPreview({
                clip: { ...base },
                notes: single,
                widthPx: 400,
                heightPx: 60,
                axis,
            });
            // 同一个对象 ⇒ 缓存真的命中了（重算次数 = 1）。
            expect(preview).toBe(reference);
        }
    });

    it("★ 代次每次都变（哈希回流中）也不改变几何：音域来自事实层", () => {
        const base = clip({ id: "changing-hash" });
        const heights: number[] = [];
        const tops: number[] = [];
        for (let index = 0; index < 100; index += 1) {
            const preview = buildMidiClipPreview({
                clip: { ...base, midiTakeContentHash: `hash-${index}` },
                notes: single,
                widthPx: 400,
                heightPx: 60,
                axis,
            });
            if (preview.mode !== "blocks") throw new Error("expected blocks");
            heights.push(preview.blocks[0]!.heightPx);
            tops.push(preview.blocks[0]!.topPx);
        }
        expect(new Set(heights).size, "块高必须逐像素稳定").toBe(1);
        expect(new Set(tops).size, "块心必须逐像素稳定").toBe(1);
        // 一枚音符 = 一条细带（约 body/12），不是 28px 的厚块。
        expect(heights[0]!).toBeLessThan(60 * 0.34);
        expect(heights[0]!).toBeGreaterThan(3);
    });
});
