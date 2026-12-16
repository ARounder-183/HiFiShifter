/**
 * ★ 投影审计（M-0 的四个量：P1 / P2 / P3 / P4）。
 *
 * # 为什么是"审计"而不是普通单测
 *
 * 用户报告的是**像素**上的偏移，而偏移在这个项目里有六个互不相干的来源
 * （窗口分叉 / 一帧滞后 / 行上缘语义 / 列分辨率 / LOD 翻转 / 画布缩放）。前三个
 * 已修，后三个是本轮修的 —— 但"修好了"必须有一个**数字**，否则下一轮又会靠
 * "看起来对了"收工。
 *
 * 这里用真实入口（`buildMidiClipPreview`）在一个固定夹具上量四个数：
 *
 * | # | 量 | 判据 |
 * |---|---|---|
 * | P1 | 参数编辑器：块上缘 vs 行格栅的上缘 | 同一集合（双向包含）⇒ 不是一个半音的偏移 |
 * | P2 | 参数编辑器：块左缘 vs 音符真实左缘 | 集合成员 ⇒ 没有单向分桶偏置 |
 * | P3 | 时间轴：同一预览里块高的**物理像素**取值个数 | 1 |
 * | P4 | 卷帘：画布上出现的 take 份数 | 1（圈数只属于时间轴） |
 *
 * 夹具取自现场日志：257.711 s 的 Loop 片段、`startSec = 80.789`、
 * `sourceStartSec = -54.855`、`loopPeriodSec = 115.211`、1 069 枚音符、48 个半音。
 */
import { beforeEach, describe, expect, it } from "vitest";

import {
    buildMidiClipPreview,
    resetMidiClipPreviewCacheForTests,
    type MidiClipPreviewClip,
} from "./clipPreview";
import { resetMidiClipFactsForTests } from "./clipFacts";
import { resolveTakeExtent } from "./takeExtent";
import {
    resolveClipConsumptionFromClip,
    seekTargetForSource,
    sourceToProject,
} from "../timeline/clipConsumption";
import { floorMod } from "../../utils/floorMod";
import { resolvePitchLattice } from "./projection";
import { createTimelineAxis } from "../../components/layout/renderKernel/timelineAxis";

beforeEach(() => {
    resetMidiClipFactsForTests();
    resetMidiClipPreviewCacheForTests();
});

/** 现场夹具：一条 5 圈的 Loop 片段，1 069 枚音符铺满 48 个半音。 */
const NOTE_COUNT = 1069;
const PITCH_MIN = 48;
const PITCH_MAX = 96;
const SOURCE_START_SEC = -54.855;
const LOOP_PERIOD_SEC = 115.211;

const NOTES = Array.from({ length: NOTE_COUNT }, (_, index) => {
    const span = LOOP_PERIOD_SEC;
    return {
        startSec: SOURCE_START_SEC + (index / NOTE_COUNT) * span,
        endSec: SOURCE_START_SEC + (index / NOTE_COUNT) * span + 0.12,
        note: PITCH_MIN + (index % (PITCH_MAX - PITCH_MIN)),
        velocity: 100,
        channel: index % 4,
        muted: false,
    };
});

const CLIP: MidiClipPreviewClip = {
    id: "audit-clip",
    startSec: 80.789,
    lengthSec: 576.055,
    playbackRate: 1,
    reversed: false,
    loopEnabled: true,
    sourceStartSec: SOURCE_START_SEC,
    sourceEndSec: SOURCE_START_SEC + LOOP_PERIOD_SEC,
    loopPeriodSec: LOOP_PERIOD_SEC,
    midiTakeLengthSec: LOOP_PERIOD_SEC,
    midiTakeContentHash: "audit-hash",
    midiTakeNoteCount: NOTE_COUNT,
};

const DPR = 2;
const HEIGHT_PX = 400;
const VALUE_CENTER = (PITCH_MIN + PITCH_MAX) / 2;
const VALUE_SPAN = PITCH_MAX - PITCH_MIN;

/**
 * P1 / P2 用的片段：**不 Loop**、面板缩放 150 px/s。
 *
 * 【为什么与 P3 / P4 的夹具不同】P1 / P2 量的是**逐枚块**的几何，而块只在
 * blocks 档出现。Loop 片段在时间轴与参数编辑器里都要画**播放结果**（5 圈 ⇒
 * 密度 ×5），于是它会落到 grid 档 —— 那时没有"块"可量。
 */
const PLAIN_CLIP: MidiClipPreviewClip = {
    ...CLIP,
    id: "audit-plain",
    loopEnabled: false,
    loopPeriodSec: null,
    lengthSec: LOOP_PERIOD_SEC,
    sourceEndSec: SOURCE_START_SEC + LOOP_PERIOD_SEC,
};
const PARAM_PX_PER_SEC = 150;

function paramPreview() {
    const axis = createTimelineAxis({
        pxPerSec: PARAM_PX_PER_SEC,
        viewportWidthPx: 2600,
        dpr: DPR,
    });
    return buildMidiClipPreview({
        clip: PLAIN_CLIP,
        notes: NOTES,
        axis,
        heightPx: HEIGHT_PX,
        clipLeftPx: 0,
        viewportWidthPx: 2600,
        pitchAxis: { mode: "absolute", valueCenter: VALUE_CENTER, valueSpan: VALUE_SPAN },
        surface: "param",
        dpr: DPR,
    });
}

function timelinePreview() {
    const axis = createTimelineAxis({ pxPerSec: 4.9, viewportWidthPx: 1261, dpr: DPR });
    return buildMidiClipPreview({
        clip: CLIP,
        notes: NOTES,
        axis,
        heightPx: 100,
        clipLeftPx: 0,
        viewportWidthPx: 1261,
        surface: "timeline",
        dpr: DPR,
    });
}

describe("P1 · 参数编辑器的竖直对齐", () => {
    it("块上缘集合 === 行格栅上缘集合（不是一个半音的偏移）", () => {
        const preview = paramPreview();
        expect(preview.mode).toBe("blocks");
        if (preview.mode !== "blocks") return;
        const lattice = resolvePitchLattice({
            axis: { mode: "absolute", valueCenter: VALUE_CENTER, valueSpan: VALUE_SPAN },
            heightPx: HEIGHT_PX,
            dpr: DPR,
        });
        /*
         * 期望集合 = 夹具里**实际出现过的音高**各自的行上缘。
         * 若实现整行偏高一个半音，块上缘会落在 `topPx(p + 1)` 上 —— 边界音高
         * （48 / 96）因此缺席，集合的势也会变，这条断言当场变红。
         */
        const pitches = new Set(NOTES.map((note) => note.note));
        const expected = new Set(
            [...pitches].map((pitch) => Math.round(lattice.topPx(pitch) * DPR)),
        );
        const actual = new Set(preview.blocks.map((block) => Math.round(block.topPx * DPR)));
        expect(actual.size).toBe(expected.size);
        for (const physical of expected) expect(actual.has(physical)).toBe(true);
        // 两个极端音高必须都在（这是"一个半音"偏移最先破坏的两格）。
        expect(actual.has(Math.round(lattice.topPx(PITCH_MIN) * DPR))).toBe(true);
        expect(actual.has(Math.round(lattice.topPx(PITCH_MAX - 1) * DPR))).toBe(true);
    });

    it("块高在物理像素上是整数（行格栅的取整没有被半像素破坏）", () => {
        const preview = paramPreview();
        if (preview.mode !== "blocks") throw new Error("expected blocks");
        for (const block of preview.blocks) {
            const physical = block.heightPx * DPR;
            expect(Math.abs(physical - Math.round(physical))).toBeLessThan(1e-6);
            expect(physical).toBeGreaterThanOrEqual(1);
        }
    });
});

describe("P2 · 参数编辑器的水平对齐", () => {
    it("块左缘是**音符真实左缘**之一（没有单向分桶偏置）", () => {
        const preview = paramPreview();
        if (preview.mode !== "blocks") throw new Error("expected blocks");
        const clipWindow = resolveClipConsumptionFromClip(PLAIN_CLIP);
        const startPx = new Set(
            NOTES.map(
                (note) =>
                    Math.round((note.startSec - clipWindow.passStartSec) * PARAM_PX_PER_SEC * 1e6) /
                    1e6,
            ),
        );
        for (const block of preview.blocks) {
            const value = Math.round(block.leftPx * 1e6) / 1e6;
            expect(startPx.has(value), `block.leftPx=${block.leftPx} 不是任何音符的起点`).toBe(
                true,
            );
        }
    });

    it("grid 模式下每条 run 的左缘都落在设备列上（≤ 1 物理像素的量化）", () => {
        const preview = timelinePreview();
        expect(preview.mode).toBe("grid");
        if (preview.mode !== "grid") return;
        for (const run of preview.runs) {
            const physical = run.leftPx * DPR;
            expect(Math.abs(physical - Math.round(physical))).toBeLessThan(1e-6);
        }
    });
});

describe("P3 · 时间轴预览的行高一致", () => {
    it("同一预览里块高的物理像素取值只有**一个**", () => {
        const preview = timelinePreview();
        expect(preview.mode).toBe("grid");
        if (preview.mode !== "grid") return;
        const heights = new Set(preview.runs.map((run) => Math.round(run.heightPx * DPR)));
        expect(heights.size).toBe(1);
        // 而且它必须是一条**带**（远小于 body 高度），不是一整块。
        expect([...heights][0]!).toBeLessThan(100 * 0.34);
    });
});

describe("P4 · 卷帘只编辑 take，不承载循环", () => {
    it("画布 = take 本身：圈数不进任何一端，窗口连入参都没有", () => {
        /*
         * 上一轮这里还得证明「取用窗口 = 一个周期」。现在窗口连函数签名都进不去：
         * 画布只认 take（音符首尾 + take 长度），所以「5 圈的片段」与「1 圈的片段」
         * 画出**同一块**画布，也不可能因为 Slip 而整块平移 —— 它没有那个入参。
         */
        const extent = resolveTakeExtent({ notes: NOTES, takeLengthSec: LOOP_PERIOD_SEC });
        // 左端 = 最早音符（取用窗口的前导静音不再并进来）；右端 = take 的长度。
        expect(extent.startSec).toBeCloseTo(SOURCE_START_SEC, 6);
        expect(extent.endSec).toBeCloseTo(LOOP_PERIOD_SEC, 6);
        expect(extent.lengthSec).toBeCloseTo(LOOP_PERIOD_SEC - SOURCE_START_SEC, 6);
    });

    it("★ 点击 take 的位置：保留当前圈；窗口之外没有位置（I300）", () => {
        const consumption = resolveClipConsumptionFromClip(CLIP);
        // 周期 = 宿主 SECTION（= 内容长度），不是"放置长度 ÷ 圈数"。
        expect(consumption.cycleSec).toBeCloseTo(LOOP_PERIOD_SEC, 6);
        // take 的 0 秒在第 1 圈里的偏移 = 0 − (−54.855)。
        expect(seekTargetForSource(consumption, 0, 0)).toBeCloseTo(
            CLIP.startSec - SOURCE_START_SEC,
            6,
        );
        /*
         * 播放头在第 2 圈（lap 1）时，同一个 take 位置留在第 2 圈 ——
         * 旧实现恒第 1 圈，于是"播放头在第 2 圈点一下"会让光标跳回去。
         */
        const inSecondLap = CLIP.startSec + LOOP_PERIOD_SEC * 1.5;
        expect(seekTargetForSource(consumption, 0, inSecondLap)).toBeCloseTo(
            CLIP.startSec + LOOP_PERIOD_SEC - SOURCE_START_SEC,
            6,
        );
        /*
         * 远远超出 take 的位置：**没有位置**。
         *
         * 旧实现按周期取模，于是"点 take 之外 9999 秒"会折回窗口内的某一秒 ——
         * 光标出现在一个用户没有点、也没有声音的位置。取模是**算术**（鬼影与
         * 循环绘制要用），不是"可达性"。
         */
        expect(seekTargetForSource(consumption, 9999, 0)).toBeNull();
        // 总层的取模仍然存在，只是不再冒充"位置"。
        expect(sourceToProject(consumption, 9999, 0).projectSec).toBeCloseTo(
            CLIP.startSec + floorMod(9999 - SOURCE_START_SEC, LOOP_PERIOD_SEC),
            6,
        );
    });
});
