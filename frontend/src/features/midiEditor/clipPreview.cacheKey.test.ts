/**
 * 预览缓存键的**完整性**：表驱动，逐字段变异。
 *
 * 【要钉死什么】`buildMidiNoteOccurrences` 的每一个入参都必须进键。漏一项的症状
 * 不是崩溃，而是「拖了却不重画」—— 用户以为没生效，松手后画面又突然跳过去。
 * 这条测试的做法是：对每个字段各做一次「只改这一个」的变异，断言键必须改变。
 * 以后新增一个影响像素的字段却忘了进键 = 测试红。
 */
import { describe, expect, it } from "vitest";

import {
    midiClipPreviewCacheKey,
    resolveMidiClipWindow,
    type MidiClipPreviewClip,
    type MidiClipPreviewKeyInput,
    type MidiClipWindow,
} from "./clipPreview";
import type { MidiNoteLike } from "../../components/layout/timeline/runtime/midiNoteGeometry";
import { createTimelineAxis } from "../../components/layout/renderKernel/timelineAxis";
import type { PreviewWindow } from "./projection";

const notes: MidiNoteLike[] = [
    { startSec: 0, endSec: 0.5, note: 60, velocity: 100, channel: 0, muted: false },
    { startSec: 0.5, endSec: 1, note: 64, velocity: 100, channel: 1, muted: false },
];

const clip: MidiClipPreviewClip = {
    id: "clip-1",
    startSec: 0,
    lengthSec: 4,
    playbackRate: 1,
    reversed: false,
    loopEnabled: false,
    sourceStartSec: 0,
    sourceEndSec: 4,
    loopPeriodSec: null,
    sourcePath: undefined,
    durationSec: undefined,
    durationFrames: undefined,
    sourceSampleRate: undefined,
    midiTakeLengthSec: 4,
    midiTakeContentHash: "hash-1",
    midiTakeNoteCount: 2,
};

const axis = createTimelineAxis({ pxPerSec: 40, dpr: 2 });

/** 一个合法的横向量化格（dpr 2 ⇒ 一列 = 半个 CSS 像素）。 */
const previewWindow: PreviewWindow = {
    leftPx: 0,
    widthPx: 300,
    columns: 600,
    columnCssPx: 0.5,
    degraded: false,
};

function input(overrides: Partial<MidiClipPreviewKeyInput> = {}): MidiClipPreviewKeyInput {
    const nextClip = (overrides.clip ?? clip) as MidiClipPreviewClip;
    const nextNotes = overrides.notes ?? notes;
    return {
        clip: nextClip,
        notes: nextNotes,
        previewWindow,
        heightPx: 40,
        axis,
        pitchAxis: { mode: "normalized", pitchRange: { min: 48, max: 72 } },
        surface: "timeline",
        frozen: false,
        dpr: 2,
        visibleChannels: 0xffff,
        budget: { framePeriodMs: 5, maxOccurrenceIterations: 200_000, maxCellVisits: 2_000_000 },
        ...overrides,
        window: overrides.window ?? resolveMidiClipWindow(nextClip, nextNotes),
    };
}

describe("midiClipPreviewCacheKey", () => {
    it("同一输入两次相等（键必须稳定）", () => {
        expect(midiClipPreviewCacheKey(input())).toBe(midiClipPreviewCacheKey(input()));
    });

    it("源窗口的每一项都在键里（R3 的回归门禁）", () => {
        const window = resolveMidiClipWindow(clip, notes);
        const base = midiClipPreviewCacheKey(input({ window }));
        const mutations: Array<[string, MidiClipWindow]> = [
            ["sourceStartSec", { ...window, sourceStartSec: window.sourceStartSec + 0.5 }],
            ["sourceEndSec", { ...window, sourceEndSec: window.sourceEndSec + 1 }],
            ["lengthSec", { ...window, lengthSec: window.lengthSec + 1 }],
            ["rate", { ...window, rate: 2 }],
        ];
        for (const [field, mutated] of mutations) {
            expect(
                midiClipPreviewCacheKey(input({ window: mutated })),
                `字段 ${field} 必须进缓存键`,
            ).not.toBe(base);
        }
        // 这两个字段既进窗口也直接进键：它们改变的是**语义**（镜像 / 回绕），
        // 窗口数值可能恰好不变，因此必须单独出现在键里。
        expect(midiClipPreviewCacheKey(input({ clip: { ...clip, reversed: true } }))).not.toBe(
            base,
        );
        expect(midiClipPreviewCacheKey(input({ clip: { ...clip, loopEnabled: true } }))).not.toBe(
            base,
        );
    });

    it("Loop 回绕描述的四个分量各自进键", () => {
        const loopClip: MidiClipPreviewClip = { ...clip, loopEnabled: true, loopPeriodSec: 2 };
        const loopWindow = resolveMidiClipWindow(loopClip, notes);
        expect(loopWindow.loopCycle).not.toBeNull();
        const base = midiClipPreviewCacheKey(input({ clip: loopClip, window: loopWindow }));
        const cycle = loopWindow.loopCycle!;
        const mutations: MidiClipWindow[] = [
            { ...loopWindow, loopCycle: { ...cycle, cycleSec: cycle.cycleSec + 1 } },
            { ...loopWindow, loopCycle: { ...cycle, fwdAnchorSec: cycle.fwdAnchorSec + 1 } },
            { ...loopWindow, loopCycle: { ...cycle, revAnchorEndSec: cycle.revAnchorEndSec + 1 } },
            { ...loopWindow, loopCycle: { ...cycle, cycleFromMedia: !cycle.cycleFromMedia } },
        ];
        for (const window of mutations) {
            expect(midiClipPreviewCacheKey(input({ clip: loopClip, window }))).not.toBe(base);
        }
    });

    it("投影与分辨率字段各自进键", () => {
        const base = midiClipPreviewCacheKey(input());
        const mutations: Array<Partial<MidiClipPreviewKeyInput>> = [
            // 窗口左缘（列格的相位）、列数、列宽：任何一个变了都是另一份量化。
            { previewWindow: { ...previewWindow, leftPx: 0.5 } },
            { previewWindow: { ...previewWindow, columns: 601 } },
            { previewWindow: { ...previewWindow, columnCssPx: 0.25 } },
            { heightPx: 41 },
            { axis: createTimelineAxis({ pxPerSec: 41, dpr: 2 }) },
            { pitchAxis: { mode: "normalized", pitchRange: { min: 47, max: 72 } } },
            { pitchAxis: { mode: "normalized", pitchRange: { min: 48, max: 73 } } },
            // 绝对轴与归一化轴是两种投影：模式本身必须进键。
            { pitchAxis: { mode: "absolute", valueCenter: 60, valueSpan: 24 } },
            { dpr: 1 },
            { visibleChannels: 0b1 },
            // 表面分槽：两个表面的分辨率必然不同（I51）。
            { surface: "param" },
            // 手势冻结会改变 LOD 与音域 ⇒ 改变几何（I46 / I47）。
            { frozen: true },
        ];
        for (const patch of mutations) {
            expect(midiClipPreviewCacheKey(input(patch)), JSON.stringify(patch)).not.toBe(base);
        }
    });

    it("★ 预算（分辨率）也在键里（D-17 的回归门禁）", () => {
        const base = midiClipPreviewCacheKey(input());
        const mutations: Array<Partial<MidiClipPreviewKeyInput["budget"]>> = [
            // 帧周期变了 ⇒ 曲线的采样密度变了 ⇒ 几何必须重算。
            { framePeriodMs: 10 },
            { maxOccurrenceIterations: 1_000 },
            { maxCellVisits: 1_000 },
        ];
        for (const patch of mutations) {
            expect(
                midiClipPreviewCacheKey(input({ budget: { ...input().budget, ...patch } })),
                JSON.stringify(patch),
            ).not.toBe(base);
        }
    });

    it("内容与静音位各自进键", () => {
        const base = midiClipPreviewCacheKey(input());
        // 内容哈希变化。
        expect(
            midiClipPreviewCacheKey(input({ clip: { ...clip, midiTakeContentHash: "hash-2" } })),
        ).not.toBe(base);
        // 本地静音位变化（后端哈希还没回流时，掩码是唯一立刻可得的信号）。
        const mutedNotes = notes.map((note, index) =>
            index === 0 ? { ...note, muted: true } : note,
        );
        expect(midiClipPreviewCacheKey(input({ notes: mutedNotes }))).not.toBe(base);
    });
});
