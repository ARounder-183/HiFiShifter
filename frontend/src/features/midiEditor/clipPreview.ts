/**
 * Clip + 源域音符 → **clip 局部** MIDI 预览的唯一入口。
 *
 * 时间轴与参数编辑器此前各解析一次 source/loop 窗口：参数编辑器直接读
 * `clip.sourceEndSec` / `clip.loopPeriodSec`，于是 trim / reverse / loop /
 * sourceStart 非零时与时间轴不是同一段内容。现在窗口只在这里解析一次，
 * 两个表面都消费 `MidiClipPreview`。
 *
 * 本模块同时是**预览缓存**的唯一所有者：缓存键必须覆盖一切影响像素的输入
 * （内容、静音掩码、音域、行高、设备像素比、缩放）。漏一项的症状不是崩溃，
 * 而是"改了却没重画" —— 比崩溃更难查。
 *
 * # 本轮的四条变化
 *
 * 1. **窗口化**：横向分辨率由**视口**决定（一列 = 一个物理像素），不再由
 *    "整条片段的 CSS 宽度"决定（I44）；
 * 2. **音高轴参数化**：纵向几何由 `projection/pitchLattice` 给出，本模块不再认识
 *    `rowHeightPx` 这种"是不是绝对模式"的布尔标记（I41）；
 * 3. **缓存分槽**：键含 `surface`。此前时间轴与参数编辑器共用一个槽位，两者同时
 *    可见时每帧各写一次、各 miss 一次 —— `midi.preview.rebuild` 因此总在挂起记录
 *    的最前面（I51）；
 * 4. **手势冻结**：`frozen` 期间 LOD 与音域不变（I46 / I47）。
 */
import type { ClipInfo } from "../session/sessionTypes";
import type { MidiNoteLike } from "../../components/layout/timeline/runtime/midiNoteGeometry";
import { buildMidiNoteOccurrences } from "../../components/layout/timeline/runtime/midiNoteGeometry";
import type { TimelineAxis } from "../../components/layout/renderKernel/timelineAxis";
import { durationToWidthPx } from "../../components/layout/renderKernel/timelineAxis";
import { resolveClipContentDurationSec, resolveSourceEndSec } from "../../utils/loopRender";
import { resolveLoopCycleDescriptor } from "./pitchCurve";
import {
    freezeMidiClipPitchRange,
    midiClipGeneration,
    midiMutedMask,
    pruneMidiClipFacts,
    readMidiClipFacts,
    releaseMidiClipPitchRange,
    stablePitchRangeFor,
} from "./clipFacts";
import { planMidiNotePreview, type MidiNotePreview } from "./midiNotePreview";
import { planPreviewBudget, reportPreviewBudgetDegradation } from "./midiPreviewBudget";
import { markUiAction } from "../../services/uiStallWatchdog";
import { emitEditTelemetry } from "../session/editTelemetry";
import { withStage } from "../../services/mainThreadBeacon";
import { bakedNotesFromKernel, derivePitchRow, type BakedNoteLike } from "./pitchRow";
import { pitchValueToY } from "./previewProjection";
import type { MidiPitchSourceOptions } from "./pitchSource";
import {
    resolvePitchLattice,
    resolvePreviewWindow,
    type PitchAxisSpec,
    type PitchLattice,
    type PreviewWindow,
} from "./projection";
import { pitchLatticeSignature } from "./projection/surfaceFrame";

/** 预览只读的 clip 窗口字段（`ClipInfo` 与时间轴稀疏模型都满足）。 */
export type MidiClipPreviewClip = Pick<
    ClipInfo,
    | "id"
    | "startSec"
    | "lengthSec"
    | "playbackRate"
    | "reversed"
    | "loopEnabled"
    | "sourceStartSec"
    | "sourceEndSec"
    | "loopPeriodSec"
    | "sourcePath"
    | "durationSec"
    | "durationFrames"
    | "sourceSampleRate"
    | "midiTakeLengthSec"
    | "midiTakeContentHash"
    | "midiTakeNoteCount"
>;

/**
 * 哪个表面在问。
 *
 * 【为什么要进缓存键】两个表面的**分辨率**必然不同（时间轴的片段宽度由工程缩放
 * 决定，参数编辑器由面板缩放决定），共用一个槽位就是"互相踢出"：A 写、B miss、
 * B 写、A miss —— 每帧各重建一次，而屏幕上两个表面同时可见时命中率恒为 0。
 */
export type MidiPreviewSurface = "timeline" | "param";

export interface MidiClipPreviewRequest {
    readonly clip: MidiClipPreviewClip;
    readonly notes: readonly MidiNoteLike[];
    readonly axis: TimelineAxis;
    /** 片段 body 高度（CSS px，不含头部）。 */
    readonly heightPx: number;
    /** 片段左缘在**视口**坐标里的位置（CSS px）。 */
    readonly clipLeftPx: number;
    /** 视口宽度（CSS px）。 */
    readonly viewportWidthPx: number;
    /**
     * 音高轴参数。
     *
     * - 缺省 = 片段自身音域（时间轴 / 时间轴预览的归一化轴）；
     * - 参数编辑器传 `{ mode: "absolute", valueCenter, valueSpan }`。
     *
     * 【为什么不再是 `pitchRange` + `rowHeightPx` 两个可选字段】后者是"用不用绝对
     * 模式"的布尔标记（`rowHeightPx !== undefined`），而它同时被当成行高传进来 ——
     * 一个字段两种含义，正是 E-01 的形态。可辨识联合把这件事写进类型。
     */
    readonly pitchAxis?: PitchAxisSpec;
    /**
     * 已解析的音高格栅（参数编辑器传入主画布这一帧的对象）。
     *
     * 给了就不再 `resolvePitchLattice` —— 两个 canvas 消费同一个对象，而不是
     * 各构造一次再"约定相等"。
     */
    readonly pitchLattice?: PitchLattice;
    /** 哪个表面在问（缓存分槽）。 */
    readonly surface: MidiPreviewSurface;
    /** 设备像素比（行缝粗细）。缺省 1。 */
    readonly dpr?: number;
    /** 可见通道掩码（bit i = 通道 i）；缺省全部。 */
    readonly visibleChannels?: number;
    /** 手势进行中：LOD 与音域冻结（窗口仍然逐帧更新）。 */
    readonly frozen?: boolean;
}

/** 扫描上限：超过后由 `buildMidiNoteOccurrences` 按桶聚合（不丢音域）。 */
export const MAX_SCAN_OCCURRENCES = 50_000;

interface CacheEntry {
    readonly key: string;
    readonly preview: MidiNotePreview;
    /** 上一次的形态（LOD 迟滞的 `previous`，I46）。 */
    readonly lod: MidiNotePreview["mode"];
    /** 这条条目属于哪条片段（`prune` 用；键里带 surface，不能直接当 id）。 */
    readonly clipId: string;
}

/**
 * 预览几何缓存（**按表面分槽**）。
 *
 * 【键为什么是 clip id 而不是 clip 对象】每次快照都会重建 clip 对象，以对象为键
 * 的缓存**从来不会命中** —— 而它看起来「只是慢一点」，所以没人发现。改成 id 之后，
 * 拖拽时只有被拖的那几条会重算（其余片段的几何没变，键也没变）。
 *
 * 【为什么要加 surface】两个表面的分辨率必然不同（见 `MidiPreviewSurface`）。
 * 单槽位时它们互相踢出，命中率恒为 0。
 *
 * 音域（迟滞用的「上一份」）不在这里：它属于**片段事实**，见 `clipFacts.ts`。
 */
const previewCache = new Map<string, CacheEntry>();

function previewCacheKeyOf(clipId: string, surface: MidiPreviewSurface): string {
    return clipId + "|" + surface;
}

/**
 * 时间轴预览的纵向音域：**整数对齐 + 迟滞 + 最小跨度**。
 *
 * 【为什么它搬去了 `clipFacts.ts`】这条规则的输入必须**显式**。它此前读一个以
 * clip 对象为键的 `WeakMap`，而每次快照都会重建 clip 对象 —— 于是「上一份音域」
 * 永远是 `null`，迟滞从未生效。搬到事实层之后，键是 clip id，代次是内容哈希。
 *
 * 这里保留同名导出只为兼容既有单测；新代码请直接用 `readMidiClipFacts`。
 */
export const stablePitchRange = stablePitchRangeFor;

/**
 * 预览缓存键的**全部输入**。
 *
 * 【为什么它是一个类型而不是一串临时变量】旧实现的键是就地拼的一个字符串数组，
 * 注释写着「必须覆盖一切影响像素的输入」而代码没有任何强制。结果就是源窗口
 * （`sourceStartSec` / `sourceEndSec` / `reversed` / `loopEnabled` /
 * `playbackRate` / `loopCycle`）**一个都不在键里** —— 而 `buildMidiNoteOccurrences`
 * 的每一个输出都依赖它们。
 *
 * 症状是两层：Slip 拖动时画面完全不动（用户以为没生效），松手或缩放之后突然跳。
 * 而为了"看起来在动"，实现里又会忍不住加逐帧失效 —— 那正是 Slip 卡死的放大器。
 *
 * 现在键由这个类型**结构性地**吃下全部入参：新增一个影响像素的字段时，
 * 要么加进这个接口（然后表驱动门禁会强制它进键），要么它根本传不进来。
 */
export interface MidiClipPreviewKeyInput {
    readonly clip: MidiClipPreviewClip;
    readonly notes: readonly MidiNoteLike[];
    /** `resolveMidiClipWindow` 的输出：源窗口的唯一真相。 */
    readonly window: MidiClipWindow;
    /** 横向量化格（`projection/previewWindow`）。 */
    readonly previewWindow: PreviewWindow;
    readonly heightPx: number;
    readonly axis: TimelineAxis;
    readonly pitchAxis: PitchAxisSpec;
    readonly pitchLattice?: PitchLattice;
    readonly surface: MidiPreviewSurface;
    readonly frozen: boolean;
    readonly dpr: number;
    readonly visibleChannels: number;
    /**
     * 本次预览的预算（D-17）。
     *
     * 【为什么预算也进键】预算决定**分辨率**（帧周期 / 单元格访问上限），而分辨率
     * 决定几何。它今天是「其余入参的纯函数」，所以不进键也能算对 —— 但那是一条
     * 依赖「planner 永远只看这些入参」的隐性契约。把它显式写进键里，planner 哪天
     * 多读一个字段，缓存也不会把旧分辨率的几何发出去。
     */
    readonly budget: PreviewBudgetKey;
}

/** 进键的那部分预算：只放**影响几何**的三个数。 */
export interface PreviewBudgetKey {
    readonly framePeriodMs: number;
    readonly maxOccurrenceIterations: number;
    readonly maxCellVisits: number;
}

/**
 * 预览缓存键（**唯一**允许的构造点）。
 *
 * 键必须覆盖 `buildMidiNoteOccurrences` 的**全部**入参 + `planMidiNotePreview`
 * 的全部入参。漏一项的症状不是崩溃，而是「改了却没重画」——比崩溃更难查。
 */
export function midiClipPreviewCacheKey(input: MidiClipPreviewKeyInput): string {
    const { clip, notes, window, axis, previewWindow, pitchAxis } = input;
    const loopCycle = window.loopCycle;
    return [
        clip.id,
        // ── 表面（分槽）────────────────────────────────────────
        input.surface,
        midiClipGeneration(clip, notes),
        mutedMaskFor(clip.id, notes),
        // ── 源窗口：这一组曾经整组缺失（R3）──────────────────────
        window.sourceStartSec,
        window.sourceEndSec,
        window.lengthSec,
        window.rate,
        clip.reversed ? 1 : 0,
        clip.loopEnabled ? 1 : 0,
        loopCycle
            ? `${loopCycle.cycleSec}|${loopCycle.fwdAnchorSec}|${loopCycle.revAnchorEndSec}|${loopCycle.cycleFromMedia ? 1 : 0}`
            : "null",
        // ── 横向量化格：窗口左缘与列宽决定每一列的落点 ────────────
        Math.round(previewWindow.leftPx * 1000),
        previewWindow.columns,
        Math.round(previewWindow.columnCssPx * 1000),
        // ── 纵向投影 ─────────────────────────────────────────────
        Math.round(Math.max(1, input.heightPx) * 100),
        Math.round(axis.pxPerSec * 100),
        pitchAxis.mode === "absolute"
            ? `abs|${pitchAxis.valueCenter}|${pitchAxis.valueSpan}`
            : `norm|${pitchAxis.pitchRange.min}|${pitchAxis.pitchRange.max}`,
        input.pitchLattice ? pitchLatticeSignature(input.pitchLattice) : "lattice-auto",
        // 手势冻结会改变 LOD 与音域 ⇒ 改变几何。
        input.frozen ? 1 : 0,
        input.dpr,
        input.visibleChannels,
        // ── 预算（分辨率）────────────────────────────────────────
        input.budget.framePeriodMs,
        input.budget.maxOccurrenceIterations,
        input.budget.maxCellVisits,
    ].join("|");
}

/**
 * 静音掩码的**按音符引用**记忆。
 *
 * 【为什么要记】掩码长度是 `音符数 / 32` 个十六进制字符（1 万音符 = 2 KB 字符串），
 * 而它进的是**每帧、每条片段**的缓存键。音符数组在每次快照时换新，所以按 id
 * 记住"上一次那份数组的掩码"就足够 —— 命中时零分配。
 */
const mutedMaskMemo = new Map<string, { notes: readonly MidiNoteLike[]; mask: string }>();

function mutedMaskFor(clipId: string, notes: readonly MidiNoteLike[]): string {
    const cached = mutedMaskMemo.get(clipId);
    if (cached !== undefined && cached.notes === notes) return cached.mask;
    const mask = midiMutedMask(notes);
    mutedMaskMemo.set(clipId, { notes, mask });
    return mask;
}

/**
 * 解析 clip 的唯一播放窗口，并产出预览几何。
 *
 * 缓存按 **表面** + clip id + 内容代次 + 静音掩码 + **源窗口** + **横向量化格** +
 * 纵向投影键。几何输出仍是 clip 局部坐标，因此**滚动只改变"算哪一段"**，不改变
 * 坐标原点；而窗口左缘落在设备像素边界上，所以滚动也不改变量化相位。
 */
export function buildMidiClipPreview(
    ...args: Parameters<typeof buildMidiClipPreviewInner>
): ReturnType<typeof buildMidiClipPreviewInner> {
    // 阶段归因：缓存未命中时这里会把可见窗口的 MIDI 几何重建一次（Slip 的每一帧）。
    return withStage("midi.preview.rebuild", () => buildMidiClipPreviewInner(...args));
}

function buildMidiClipPreviewInner(request: MidiClipPreviewRequest): MidiNotePreview {
    const { clip, notes, heightPx, axis, surface } = request;
    const window = resolveMidiClipWindow(clip, notes);
    const { sourceStartSec, lengthSec, rate, sourceEndSec: srcEnd, loopCycle } = window;

    /*
     * 纵向音域来自**片段事实**（按 clip id + 代次缓存），不是"上次用的那个对象"。
     * 参数编辑器会显式给 `pitchAxis`（当前钢琴轴）—— 那时纵向标尺由它决定，
     * 但事实层仍然要记下片段自己的音域：那是"这条片段是什么"的一部分，
     * 头部读数与"适配音域"都要读它。
     */
    const generation = midiClipGeneration(clip, notes);
    const facts = readMidiClipFacts({
        clipId: clip.id,
        generation,
        notes,
        contentDurSec: window.contentDurSec,
    });

    /*
     * 手势冻结（I47）。
     *
     * 【为什么在**这里**做，而不是让每个手势自己登记】`frozen` 已经是这个函数的
     * 入参：进入手势时冻结、离开时释放，两步都在同一条路径上，不可能只做一半。
     * 若由手势层各自登记，任何一条忘记释放的路径都会让音域永久停住。
     */
    if (request.frozen === true) freezeMidiClipPitchRange(clip.id);
    else releaseMidiClipPitchRange(clip.id);

    const pitchAxis: PitchAxisSpec = request.pitchAxis ?? {
        mode: "normalized",
        pitchRange: facts.pitchRange,
    };
    const cacheId = previewCacheKeyOf(clip.id, surface);
    const cached = previewCache.get(cacheId);

    const dpr =
        Number.isFinite(request.dpr) && (request.dpr as number) > 0
            ? (request.dpr as number)
            : Number.isFinite(axis.dpr) && axis.dpr > 0
              ? axis.dpr
              : 1;

    /*
     * 横向量化格：**一列 = 一个物理像素**，窗口 = 片段 ∩ (视口 ± 预构建边距)。
     *
     * 【为什么片段宽度也在这里算】它是 `durationToWidthPx(axis, clip.lengthSec)` ——
     * 与时间轴模型、参数编辑器同一个投影函数。让调用方各传一个宽度，就又能出现
     * "时间轴用 item.width、参数编辑器用另一条式子"的分叉。
     */
    const clipWidthPx = durationToWidthPx(axis, lengthSec);
    const previewWindow = resolvePreviewWindow({
        clipLeftPx: request.clipLeftPx,
        clipWidthPx,
        viewportWidthPx: request.viewportWidthPx,
        dpr,
    });

    /*
     * 预览预算：**这一条片段**允许算多少。
     *
     * 【为什么在查缓存之前算】预算决定分辨率，而分辨率决定几何 —— 它必须进缓存键
     * （D-17）。预算本身只是一次比较加至多 20 次翻倍，比一次几何重建便宜五个
     * 数量级；把它挪到缓存命中之前，代价可以忽略，而"键覆盖全部影响像素的输入"
     * 这条不变量才真正成立。
     */
    const budget = planPreviewBudget({
        clipLengthSec: lengthSec,
        contentDurSec: window.contentDurSec,
        playbackRate: rate,
        noteCount: notes.length,
        widthPx: previewWindow.widthPx,
        columns: previewWindow.columns,
        heightPx,
        loopEnabled: Boolean(clip.loopEnabled),
    });

    const cacheKey = midiClipPreviewCacheKey({
        clip,
        notes,
        window,
        previewWindow,
        heightPx,
        axis,
        pitchAxis,
        pitchLattice: request.pitchLattice,
        surface,
        frozen: request.frozen === true,
        dpr,
        visibleChannels: request.visibleChannels ?? 0xffff,
        budget: {
            framePeriodMs: budget.framePeriodMs,
            maxOccurrenceIterations: budget.maxOccurrenceIterations,
            maxCellVisits: budget.maxCellVisits,
        },
    });
    if (cached && cached.key === cacheKey) return cached.preview;
    // 命中缓存是常态；未命中说明这一条片段的几何真的要重算（Slip 的每一帧）。
    markUiAction("midi.preview.rebuild");
    reportPreviewBudgetDegradation(clip.id, budget);
    if (previewWindow.degraded) {
        emitEditTelemetry("debug", "midi.preview.columns", {
            clipId: clip.id,
            surface,
            columns: previewWindow.columns,
            columnCssPx: previewWindow.columnCssPx,
        });
    }

    const occurrences = buildMidiNoteOccurrences({
        notes,
        // 与窗口解析读**同一对**数字（rate 的夹取只做一次）。
        clipLengthSec: lengthSec,
        playbackRate: rate,
        reversed: clip.reversed,
        loopEnabled: clip.loopEnabled,
        sourceStartSec,
        sourceEndSec: srcEnd,
        loopCycle,
        maxOccurrences: MAX_SCAN_OCCURRENCES,
        // 【迭代预算】降采样发生在**转完之后**，所以光有 maxOccurrences 挡不住
        // 「0.1 s Loop 源 × 115 s 片段 × 1 万音符」这类输入。
        maxIterations: budget.maxOccurrenceIterations,
        visibleChannels: request.visibleChannels,
    });
    const lattice = request.pitchLattice ?? resolvePitchLattice({ axis: pitchAxis, heightPx, dpr });
    const preview = planMidiNotePreview({
        occurrences,
        window: previewWindow,
        lattice,
        pxPerSec: axis.pxPerSec,
        previousLod: cached?.lod ?? null,
        frozen: request.frozen === true,
        maxCellVisits: budget.maxCellVisits,
    });
    previewCache.set(cacheId, {
        key: cacheKey,
        preview,
        lod: preview.mode,
        clipId: clip.id,
    });
    return preview;
}

/** 时间轴预览的纵向音域（导出给单测；`buildMidiClipPreview` 用同一实现）。 */
export { stablePitchRange as clipPitchRangeWithHysteresis };

/**
 * 回收已删除片段的缓存。
 *
 * 【为什么两个缓存一起收】它们都由 `applyTimelineState` 的"片段集合变了"这一个
 * 事件驱动。拆成两次调用，第二个调用点迟早会被忘掉 —— 而症状只是内存慢慢涨，
 * 没有任何报错。
 */
export function pruneMidiClipCaches(liveClipIds: ReadonlySet<string>): void {
    pruneMidiClipFacts(liveClipIds);
    // 键是 `clipId|surface`，所以按条目自带的 clipId 判存活（不能直接拿键去比）。
    for (const [cacheKey, entry] of [...previewCache.entries()]) {
        const owner = entry.clipId.split("::take::")[0] ?? entry.clipId;
        if (!liveClipIds.has(entry.clipId) && !liveClipIds.has(owner)) {
            previewCache.delete(cacheKey);
        }
    }
    for (const clipId of [...mutedMaskMemo.keys()]) {
        const owner = clipId.split("::take::")[0] ?? clipId;
        if (!liveClipIds.has(clipId) && !liveClipIds.has(owner)) mutedMaskMemo.delete(clipId);
    }
}

/** 仅测试用：清空预览几何缓存。 */
export function resetMidiClipPreviewCacheForTests(): void {
    previewCache.clear();
    mutedMaskMemo.clear();
}

/** 一条片段解析出来的播放窗口（预览与参数编辑器的来源参考线共用）。 */
export interface MidiClipWindow {
    /** 内容时长（音频由帧/采样率推导，纯 MIDI 由音符范围推导）。 */
    readonly contentDurSec: ReturnType<typeof resolveClipContentDurationSec>;
    /** Loop 的周期：宿主给了 `loopPeriodSec` 就用它，否则退回内容时长。 */
    readonly loopContentDur: ReturnType<typeof resolveClipContentDurationSec>;
    readonly sourceStartSec: number;
    readonly lengthSec: number;
    /** |playbackRate|，恒 > 0。 */
    readonly rate: number;
    readonly sourceEndSec: number;
    readonly loopCycle: ReturnType<typeof resolveLoopCycleDescriptor>;
}

/**
 * 解析 clip 的唯一播放窗口。
 *
 * 【为什么必须导出】参数编辑器要画"来源片段派生出什么音高"，而派生行是**源域**
 * 的时间；要把它摆到 clip 局部坐标上，必须知道窗口（sourceStart / rate / loop /
 * reverse）。这段解析此前只存在于 `buildMidiClipPreview` 内部，第二个消费者出现的
 * 那一刻若各自抄一份，trim / 拉伸 / Loop 三种情况下参考线就会与音符块错位 —— 而
 * 错位在截图里看起来"就是那样"，没人会怀疑。
 *
 * @param clip 片段（只读窗口字段）
 * @param notes 源域音符（用于兜底内容时长）
 */
export function resolveMidiClipWindow(
    clip: MidiClipPreviewClip,
    notes: readonly MidiNoteLike[],
): MidiClipWindow {
    const contentDurSec = resolveClipContentDurationSec({
        sourcePath: clip.sourcePath,
        midiTakeNoteData: notes,
        midiTakeLengthSec: clip.midiTakeLengthSec,
        durationFrames: clip.durationFrames,
        sourceSampleRate: clip.sourceSampleRate,
        durationSec: clip.durationSec,
    });
    const hostLoopPeriod = Number(clip.loopPeriodSec);
    const loopContentDur =
        Number.isFinite(hostLoopPeriod) && hostLoopPeriod > 1e-9 ? hostLoopPeriod : contentDurSec;
    const sourceStartSec = Number(clip.sourceStartSec) || 0;
    const rate = Math.abs(Number(clip.playbackRate) || 1) || 1;
    const lengthSec = Math.max(0, Number(clip.lengthSec) || 0);
    /*
     * 源末端的三级兜底（N-07）。
     *
     * 旧实现只退回 `loopContentDur`，而纯 MIDI 片段在 lite 载荷里既没有
     * `sourceEndSec`、也可能没有 `midiTakeLengthSec`（音符数组是稀疏的）⇒ 退回
     * 音频字段 `durationSec`（纯 MIDI 通常为 0）⇒ `srcEnd = 0` ⇒ 窗口跨度为 0
     * ⇒ **整块预览消失**（不是画错，是根本没有）。
     *
     * 最后一级用"这条片段自己消费的窗口末端"，它对任何片段都恒为正：
     * 正放 `ss + L×rate`，与后端 `clip_playback_window_sec` 同一公式。
     */
    const rawSourceEnd = Number(clip.sourceEndSec);
    const midiLength = Number(clip.midiTakeLengthSec);
    const sourceEndFallback =
        Number.isFinite(rawSourceEnd) && rawSourceEnd > 1e-9
            ? rawSourceEnd
            : loopContentDur != null && Number.isFinite(loopContentDur) && loopContentDur > 1e-9
              ? loopContentDur
              : Number.isFinite(midiLength) && midiLength > 1e-9
                ? midiLength
                : sourceStartSec + Math.max(1e-6, lengthSec) * rate;
    const sourceEndSec = resolveSourceEndSec({
        loopEnabled: Boolean(clip.loopEnabled),
        reversed: Boolean(clip.reversed),
        sourceStartSec,
        playbackRate: rate,
        lengthSec,
        sourceEndSec: sourceEndFallback,
    });
    const loopCycle = resolveLoopCycleDescriptor({
        loopEnabled: Boolean(clip.loopEnabled),
        contentDurationSec: loopContentDur,
        sourceStartSec,
        sourceEndSec,
    });
    return {
        contentDurSec,
        loopContentDur,
        sourceStartSec,
        lengthSec,
        rate,
        sourceEndSec,
        loopCycle,
    };
}

/** 参考线的一段（clip 局部坐标，CSS px）。 */
export interface MidiSourceLineSegment {
    readonly leftPx: number;
    readonly widthPx: number;
    /** 该音高行的**中心** y（与音符块的块心同一个投影）。 */
    readonly centerPx: number;
    readonly channel: number;
}

/**
 * 来源片段 → 参数编辑器的**派生参考线**（M-15）。
 *
 * # 为什么这条线必须存在
 *
 * 一条"音高来源"片段在时间轴上画的是**派生行**（每段取最高/最低音），而不是音符
 * 块。用户在参数编辑器里编辑它时，看到的却是普通音频波形 —— 于是"我改了一个音符，
 * 为什么曲线在别处变"没有答案。参考线把"派生行"直接摆到同一张图上：它就是
 * `derivePitchRow` 的输出，与时间轴、卷帘、导出读的是同一条规则。
 *
 * # 为什么按段上色
 *
 * 派生行的每一段都来自**某一枚**音符（扫描线选中的那枚），因此它有自己的通道。
 * 用通道身份色画，用户能一眼看出"这段是弦乐、那段是铜管"；若统一成一种颜色，
 * 多通道来源就退化成一条无信息的折线。
 *
 * @param request 片段、源域音符、来源规则、横向比例、纵向投影与高度
 * @returns 按时间升序的线段（空行返回空数组）
 */
export function buildMidiSourceLine(
    ...args: Parameters<typeof buildMidiSourceLineInner>
): ReturnType<typeof buildMidiSourceLineInner> {
    /*
     * 阶段归因：这条参考线在钢琴卷帘里逐帧重算，而它的平铺迭代一度**没有预算**
     * （D-01 的现场）。把它单独标出来，是为了下一次复现能一眼区分
     * 「卡在参考线」与「卡在音符块」。
     */
    return withStage("midi.sourceLine", () => buildMidiSourceLineInner(...args));
}

function buildMidiSourceLineInner(request: {
    readonly clip: MidiClipPreviewClip;
    readonly notes: readonly BakedNoteLike[];
    readonly options: MidiPitchSourceOptions;
    readonly pxPerSec: number;
    /** 参数编辑器当前音高轴的中心（与 `pitchValueToY` 同一个入参）。 */
    readonly valueCenter: number;
    /** 参数编辑器当前音高轴的跨度（半音）。 */
    readonly valueSpan: number;
    readonly heightPx: number;
    readonly visibleChannels?: number;
}): readonly MidiSourceLineSegment[] {
    const { clip, notes, options } = request;
    const row = derivePitchRow(bakedNotesFromKernel(notes), options);
    if (row.length === 0) return [];
    const window = resolveMidiClipWindow(clip, notes);
    const pxPerSec =
        Number.isFinite(request.pxPerSec) && request.pxPerSec > 0 ? request.pxPerSec : 1;
    /*
     * 【D-01 的现场】这个调用点此前**不传** `maxIterations`，而那个参数的缺省值
     * 是 `Infinity` —— 于是钢琴卷帘的派生参考线是全仓唯一一处仍然无界平铺的
     * 几何计算，而它恰好开在崩溃现场的那个表面上。
     *
     * 现在预算在**这里**算：参考线的音符数是 `derivePitchRow` 的输出长度，只有
     * 本函数知道，调用方传不进来。用同一个 `planPreviewBudget` 保证阈值不出现
     * 第二份（I-02）。
     */
    const budget = planPreviewBudget({
        clipLengthSec: window.lengthSec,
        contentDurSec: window.contentDurSec,
        playbackRate: window.rate,
        noteCount: row.length,
        widthPx: Math.max(1, window.lengthSec * pxPerSec),
        heightPx: request.heightPx,
        loopEnabled: Boolean(clip.loopEnabled),
    });
    reportPreviewBudgetDegradation(clip.id, budget);
    const occurrences = buildMidiNoteOccurrences({
        notes: row,
        clipLengthSec: window.lengthSec,
        playbackRate: window.rate,
        reversed: Boolean(clip.reversed),
        loopEnabled: Boolean(clip.loopEnabled),
        sourceStartSec: window.sourceStartSec,
        sourceEndSec: window.sourceEndSec,
        loopCycle: window.loopCycle,
        maxOccurrences: MAX_SCAN_OCCURRENCES,
        maxIterations: budget.maxOccurrenceIterations,
        visibleChannels: request.visibleChannels,
    });
    const out: MidiSourceLineSegment[] = [];
    for (const occurrence of occurrences) {
        const leftPx = occurrence.startSec * pxPerSec;
        const widthPx = Math.max(1, (occurrence.endSec - occurrence.startSec) * pxPerSec);
        out.push({
            leftPx,
            widthPx,
            centerPx: pitchValueToY(
                occurrence.note + 0.5,
                request.valueCenter,
                request.valueSpan,
                request.heightPx,
            ),
            channel: occurrence.channel,
        });
    }
    return out;
}
