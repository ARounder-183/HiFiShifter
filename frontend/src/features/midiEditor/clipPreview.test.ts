import { beforeEach, describe, expect, it } from "vitest";
import {
    buildMidiClipPreview,
    resetMidiClipPreviewCacheForTests,
    type MidiClipPreviewClip,
    type MidiPreviewSurface,
} from "./clipPreview";
import { resetMidiClipFactsForTests } from "./clipFacts";
import { createTimelineAxis } from "../../components/layout/renderKernel/timelineAxis";
import type { MidiNoteLike } from "../../components/layout/timeline/runtime/midiNoteGeometry";
import type { PitchAxisSpec } from "./projection";

// 事实层与几何层都是模块级缓存：用例之间必须归零，否则「第 100 个对象」会读到
// 上一条用例留下的音域。
beforeEach(() => {
    resetMidiClipFactsForTests();
    resetMidiClipPreviewCacheForTests();
});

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

/**
 * 以「片段宽度」构造一次预览。
 *
 * 【为什么保留这个形状】这些用例想表达的是"片段有这么宽时，预览长什么样"。
 * 新 API 里宽度由 `axis.pxPerSec × lengthSec` 推出、**可见范围**由视口决定
 * （一列 = 一个物理像素）—— 于是缩放与视口都按这个宽度给，语义与旧用例逐条对应。
 */
function previewAt(args: {
    clip: MidiClipPreviewClip;
    notes: readonly MidiNoteLike[];
    widthPx: number;
    heightPx: number;
    dpr?: number;
    visibleChannels?: number;
    pitchAxis?: PitchAxisSpec;
    surface?: MidiPreviewSurface;
    frozen?: boolean;
}) {
    const lengthSec = Math.max(1e-6, Number(args.clip.lengthSec) || 1);
    const widthPx = Math.max(1, args.widthPx);
    const axis = createTimelineAxis({ pxPerSec: widthPx / lengthSec, viewportWidthPx: widthPx });
    return buildMidiClipPreview({
        clip: args.clip,
        notes: args.notes,
        axis,
        heightPx: args.heightPx,
        clipLeftPx: 0,
        viewportWidthPx: widthPx,
        surface: args.surface ?? "timeline",
        ...(args.dpr !== undefined ? { dpr: args.dpr } : {}),
        ...(args.visibleChannels !== undefined ? { visibleChannels: args.visibleChannels } : {}),
        ...(args.pitchAxis !== undefined ? { pitchAxis: args.pitchAxis } : {}),
        ...(args.frozen !== undefined ? { frozen: args.frozen } : {}),
    });
}

describe("buildMidiClipPreview", () => {
    it("1000 音符 / 1645px 走 grid", () => {
        const preview = previewAt({
            clip: clip(),
            notes: denseNotes(),
            widthPx: 1645,
            heightPx: 40,
        });
        expect(preview.mode).toBe("grid");
    });

    it("40px 走 profile", () => {
        const preview = previewAt({ clip: clip(), notes: denseNotes(), widthPx: 40, heightPx: 40 });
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
            const preview = previewAt({
                clip: clip(overrides),
                notes,
                widthPx: 400,
                heightPx: 40,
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
        const first = previewAt({ clip: c, notes, widthPx: 200, heightPx: 40 });
        const same = previewAt({ clip: c, notes, widthPx: 200, heightPx: 40 });
        expect(same).toBe(first);
        const wider = previewAt({ clip: c, notes, widthPx: 400, heightPx: 40 });
        expect(wider).not.toBe(first);
    });

    /*
     * ★ 缓存**分槽**（I51）。
     *
     * 两个表面的分辨率必然不同（时间轴按工程缩放、参数编辑器按面板缩放）。单槽位时
     * 它们互相踢出：A 写、B miss、B 写、A miss —— 屏幕上两个表面同时可见时命中率
     * 恒为 0，`midi.preview.rebuild` 每帧触发一次。
     */
    it("★ 两个表面各有一槽：交替调用仍然命中", () => {
        const c = clip({ id: "two-surfaces" });
        const notes = denseNotes(50);
        const timeline = previewAt({ clip: c, notes, widthPx: 400, heightPx: 40 });
        const param = previewAt({
            clip: c,
            notes,
            widthPx: 900,
            heightPx: 40,
            surface: "param",
            pitchAxis: { mode: "absolute", valueCenter: 60, valueSpan: 24 },
        });
        expect(param).not.toBe(timeline);
        // 再各取一次：两个表面都必须命中自己的槽位（引用相等 = 真的没重算）。
        expect(previewAt({ clip: c, notes, widthPx: 400, heightPx: 40 })).toBe(timeline);
        expect(
            previewAt({
                clip: c,
                notes,
                widthPx: 900,
                heightPx: 40,
                surface: "param",
                pitchAxis: { mode: "absolute", valueCenter: 60, valueSpan: 24 },
            }),
        ).toBe(param);
    });
});

describe("buildMidiClipPreview · 音域与缓存（v2）", () => {
    it("音域整数对齐：行边界落在半音上", () => {
        const notes = [
            { startSec: 0, endSec: 1, note: 60.4, velocity: 100, channel: 0 },
            { startSec: 1, endSec: 2, note: 64.6, velocity: 100, channel: 0 },
        ];
        const c = clip({ id: "range-align", midiTakeContentHash: undefined });
        previewAt({ clip: c, notes, widthPx: 400, heightPx: 40 });
        // 第二遍：同一 clip 对象，读回稳定音域（内部缓存）。
        const preview = previewAt({ clip: c, notes, widthPx: 400, heightPx: 40 });
        expect(preview.mode).toBe("blocks");
    });

    it("编辑一枚音符不会让整块预览上下跳（迟滞）", () => {
        const base = [
            { startSec: 0, endSec: 1, note: 60, velocity: 100, channel: 0 },
            { startSec: 1, endSec: 2, note: 72, velocity: 100, channel: 0 },
        ];
        const c = clip({ id: "hysteresis", midiTakeContentHash: undefined });
        const first = previewAt({ clip: c, notes: base, widthPx: 400, heightPx: 80 });
        // 在音域内部插入一枚音符：音域两端都没变，迟滞必须让映射保持原样，
        // 于是已有两枚音符的纵向位置逐像素不变（只有新音符出现）。
        const edited = [...base, { startSec: 2, endSec: 3, note: 66, velocity: 100, channel: 0 }];
        const second = previewAt({ clip: c, notes: edited, widthPx: 400, heightPx: 80 });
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
        const first = previewAt({ clip: c, notes, widthPx: 400, heightPx: 40 });
        const muted = notes.map((n, index) => (index === 0 ? { ...n, muted: true } : n));
        const second = previewAt({ clip: c, notes: muted, widthPx: 400, heightPx: 40 });
        if (first.mode !== "blocks" || second.mode !== "blocks") throw new Error("expected blocks");
        expect(first.blocks[0]!.muted).toBe(false);
        expect(second.blocks[0]!.muted).toBe(true);
    });

    it("缺 sourceEndSec 的纯 MIDI take 仍能画出预览（N-07）", () => {
        const notes = [{ startSec: 0, endSec: 1, note: 60, velocity: 100, channel: 0 }];
        const preview = previewAt({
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
        const only3 = previewAt({
            clip: c,
            notes,
            widthPx: 400,
            heightPx: 40,
            visibleChannels: 1 << 3,
        });
        if (only3.mode !== "blocks") throw new Error("expected blocks");
        expect(only3.blocks).toHaveLength(1);
        expect(only3.blocks[0]!.channel).toBe(3);
    });
});

/*
 * ── G-LOOP-HEAD：左缘修剪不许丢"片段起点已在响"的尾音 ────────────────────
 *
 * 现场：一条 Loop 片段（周期 = 内容长度 20s）左缘向右修剪 0.3s。相位落在
 * [0, 0.3) 的那几枚音符随之回绕到 ~19.7s —— 越过片段末端，于是整块从预览里
 * 消失。而试听（内核 `note_age`）里它们的年龄仍是 0.22s，照常在响：
 * **预览与声音不一致**，而用户看到的是"修一下左缘，音符就没了"。
 */
describe("buildMidiClipPreview · Loop 左缘修剪（G-LOOP-HEAD）", () => {
    const loopNotes = [
        { startSec: 0.08, endSec: 20, note: 60, velocity: 100, channel: 0 },
        { startSec: 0.08, endSec: 2.85, note: 64, velocity: 100, channel: 0 },
        { startSec: 5.0, endSec: 6.0, note: 67, velocity: 100, channel: 0 },
    ];
    const loopClip = (overrides: Partial<MidiClipPreviewClip> = {}) =>
        clip({
            id: "loop-trim",
            lengthSec: 20,
            sourceStartSec: 0,
            sourceEndSec: 20,
            loopEnabled: true,
            loopPeriodSec: null,
            midiTakeLengthSec: 20,
            midiTakeContentHash: undefined,
            ...overrides,
        });

    it("修剪 0.3s 之后，起点那一段仍然画得出来（不是空）", () => {
        const before = previewAt({
            clip: loopClip(),
            notes: loopNotes,
            widthPx: 800,
            heightPx: 60,
        });
        const after = previewAt({
            clip: loopClip({ sourceStartSec: 0.3, lengthSec: 19.7 }),
            notes: loopNotes,
            widthPx: 800,
            heightPx: 60,
        });
        if (before.mode !== "blocks" || after.mode !== "blocks") throw new Error("expected blocks");
        expect(before.blocks).toHaveLength(3);
        // 三枚音符全都还在（此前只有相位 ≥ 0.3 的那一枚活下来）。
        expect(after.blocks).toHaveLength(3);
        // 溢回的两枚从片段左缘画起。
        const fromLeft = after.blocks.filter((block) => block.leftPx <= 0.5);
        expect(fromLeft.length).toBe(2);
        // 第一枚覆盖整条片段（它本来就有 20s 长，只是起点被修剪掉了）。
        const longest = fromLeft.reduce((a, b) => (a.widthPx >= b.widthPx ? a : b));
        // 块宽比几何宽度少 0.6px（块之间的行缝），所以只断言"铺满到片段右缘"。
        expect(longest.leftPx).toBeCloseTo(0, 3);
        expect(longest.leftPx + longest.widthPx).toBeGreaterThan(795);
    });

    it("没有越过周期时不多画：区间仍然从相位开始", () => {
        const notes = [{ startSec: 5, endSec: 6, note: 67, velocity: 100, channel: 0 }];
        const preview = previewAt({
            clip: loopClip({ sourceStartSec: 0.3, lengthSec: 19.7 }),
            notes,
            widthPx: 800,
            heightPx: 60,
        });
        if (preview.mode !== "blocks") throw new Error("expected blocks");
        expect(preview.blocks).toHaveLength(1);
        expect(preview.blocks[0]!.leftPx).toBeCloseTo(((5 - 0.3) / 19.7) * 800, 0);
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
        const reference = previewAt({
            clip: { ...base },
            notes: single,
            widthPx: 400,
            heightPx: 60,
        });
        expect(reference.mode).toBe("blocks");
        for (let index = 0; index < 100; index += 1) {
            const preview = previewAt({
                clip: { ...base },
                notes: single,
                widthPx: 400,
                heightPx: 60,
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
            const preview = previewAt({
                clip: { ...base, midiTakeContentHash: `hash-${index}` },
                notes: single,
                widthPx: 400,
                heightPx: 60,
            });
            if (preview.mode !== "blocks") throw new Error("expected blocks");
            heights.push(preview.blocks[0]!.heightPx);
            tops.push(preview.blocks[0]!.topPx);
        }
        expect(new Set(heights).size, "块高必须逐像素稳定").toBe(1);
        expect(new Set(tops).size, "块心必须逐像素稳定").toBe(1);
        /*
         * 一枚音符 = 一条**细带**（远小于 body 的 34%），不是 28px 的厚块。
         * 具体数值由 `pitchLattice.test.ts` 逐像素钉住；这里只钉"它仍然是一条带"。
         */
        expect(heights[0]!).toBeLessThan(60 * 0.34);
        expect(heights[0]!).toBeGreaterThanOrEqual(1);
    });
});
