/**
 * Clip 体画布的稀疏渲染模型。
 *
 * 【主要内容】把窗口内可见的 clip 元数据转换为画布绘制所需的像素几何
 * （`TimelineCanvasClipModel[]`），并判定哪些 clip 需要额外的 DOM 覆盖层。
 * 同时产出**可选**的 per-clip 细节（静音区段 / lane 分界线 / MIDI 音高折线与
 * 回绕标记）——它们的像素投影必须与 clip 几何同源，故一并在此完成。
 *
 * 【作用】clip **本体**由 canvas 绘制（数量多、重绘频繁），只有选中/悬停/
 * 重命名/重叠的 clip 才额外渲染 DOM 覆盖层以获得交互手柄。本文件负责这条
 * 分工的判定与几何产出。
 *
 * 【与其他模块的关系】（已按"渲染内核唯一路径"改造更新）
 * - 上游：`timeline/kernel/host/timelineKernelHost` 在构建帧时调用
 *   `buildSparseClipRenderModel()`，把 `drawClips` 交给
 *   `kernel/scene/clipInstances` 转成 GL 实例。
 *   旧消费者 `TimelineCanvasViewport`（绘制）与 `TrackLane`（决定 DOM 覆盖层）
 *   **已随旧渲染路径删除**；`overlayClipIdsByTrackId` 因此**无生产消费者**，仅基准脚本
 *   仍在读取（内核模式下不再有 DOM 覆盖层这一层分工）。
 *   同一改造删除了 `components/waveform/MidiPitchTrackCanvas.tsx`——MIDI 音高
 *   折线一度因此丢失，其纯数学现落在 `features/midiEditor/pitchCurve.ts`（三个
 *   表面共用），由本文件投影、由 `runtime/timelineCanvasRenderer` 落笔。
 * - 横向：所有时间↔像素换算一律走 `timelineAxis.ts`，本文件不得自行
 *   执行 `sec * pxPerSec`，否则会与波形、网格产生错位。
 */

import { clipItemGain } from "../clipGain";
import { CLIP_BODY_PADDING_Y, CLIP_HEADER_HEIGHT } from "../constants.js";
import { clipDisplayName, type ClipInfo } from "../../../../features/session/sessionTypes";
import { resolveTakeLaneLayouts, resolveTakeLaneProjections } from "../takeLanes";
import { resolveTakeLanePitchAxis } from "../../../../features/midiEditor/takeLanePitchAxis.js";
import { resolveLoopMarkerSpecs } from "../../../../utils/loopMarkers.js";
import type { MidiClipBoundary } from "../../midiEditor/midiItemTarget.js";
import {
    resolveClipContentDurationSec,
    resolveSourceEndSec,
} from "../../../../utils/loopRender.js";
import {
    getCachedMidiCurve,
    resolveClipLoopMarkerOffsetsSec,
    resolveLoopCycleDescriptor,
    strokeColorForClip,
} from "../../../../features/midiEditor/pitchCurve.js";
import type { MidiNotePreview } from "../../../../features/midiEditor/midiNotePreview.js";
import { buildMidiClipPreview } from "../../../../features/midiEditor/clipPreview.js";
import { resolvePitchLattice } from "../../../../features/midiEditor/projection/index.js";
import type { PitchAxisSpec } from "../../../../features/midiEditor/projection/index.js";
import { planPreviewBudget } from "../../../../features/midiEditor/midiPreviewBudget.js";
import {
    formatMidiClipFactsLabel,
    midiClipGeneration,
    readMidiClipFacts,
} from "../../../../features/midiEditor/clipFacts.js";
import {
    resolveMidiPreviewIdentity,
    type MidiPreviewIdentity,
    type MidiPreviewIdentityKind,
} from "../../../../features/midiEditor/previewIdentity.js";
import { noteName as midiNoteName } from "../../../../features/midiEditor/types.js";
import { bakedNotesFromKernel, derivePitchRow } from "../../../../features/midiEditor/pitchRow.js";
import {
    durationToWidthPx,
    secToContentPx,
    secToSpanPx,
    secToViewportPx,
    viewportStartSec,
    type TimelineAxis,
} from "../../renderKernel/timelineAxis.js";
import { needsAudioPlaceholder } from "../../../../features/ara/hostAudio.js";
import { resolveClipContentKind, type ClipContentKind } from "../../../../utils/clipContentKind.js";
import { compareClipLayerOrder } from "../trackOverlap";
import { withStage } from "../../../../services/mainThreadBeacon";

type SparseRenderClip = {
    id: string;
    origin?: "host_audio" | "host_midi" | "local_audio" | "local_midi";
    trackId: string;
    name: string;
    startSec: number;
    lengthSec: number;
    /** Take 级增益（旧字段；画布样式改用 item 层，见下方 `clip_gain`）。 */
    gain: number;
    /**
     * Item 级增益（旋钮拧的那层）。宿主把 `ClipInfo` 直接当本类型用
     * （见 `timelineKernelHost` 里的 `as never`），所以线上一定有值。
     */
    clip_gain?: number;
    playbackRate: number;
    /** Clip 级播放倍率（有效速率 = clip 倍率 × take 速率）。 */
    clipPlaybackRate?: number;
    muted: boolean;
    /**
     * Take 集合（音频与 MIDI 平级）。
     *
     * 除了 lane 布局，MIDI Take 的 lane 还需要自己的窗口 / 速率 / 音符数据来
     * 生成预览；字段与 `ClipTakeInfo` 结构兼容，测试夹具可以只给最小子集。
     */
    takes?: Array<{
        id: string;
        name: string;
        sourcePath?: string;
        sourcePathRelative?: string;
        durationSec?: number;
        durationFrames?: number;
        sourceSampleRate?: number;
        sourceStartSec?: number;
        sourceEndSec?: number;
        playbackRate?: number;
        reversed?: boolean;
        loopEnabled?: boolean;
        channelMode?: number;
        sourceChannels?: number;
        midiNoteData?: Array<{ startSec: number; endSec: number; note: number }>;
        midiFillGaps?: boolean;
        midiTakeNoteData?: Array<{
            startSec: number;
            endSec: number;
            note: number;
            velocity?: number;
            channel?: number;
            muted?: boolean;
        }>;
        midiTakeNoteCount?: number;
        midiTakeLengthSec?: number;
        midiContentKind?: "midi_take" | "pitch_reference";
        midiPitchSource?: unknown;
        midiTakeContentHash?: string;
    }>;
    activeTakeId?: string;
    midiNoteCount?: number;
    groupId?: string;
    fadeInSec: number;
    hostFades?: import("../../../../types/api").HostFadeMetadata;
    fadeOutSec: number;
    fadeInShape: number;
    fadeOutShape: number;
    fadeInDir: number;
    fadeOutDir: number;
    /** 自动交叉淡化长度（可选；缺省 0），用于“有效 fade”显示。 */
    autoFadeInSec?: number;
    autoFadeOutSec?: number;
    /** 吸附偏移（秒，相对 Clip 起点；缺省 0）—— 左下角 ◣ 标记。 */
    snapOffsetSec?: number;
    // ── 音高折线所需的源/内容字段 ──────────────────────────────────
    // 以下字段在**生产路径**上由 `ClipInfo` 提供（恒存在），声明为可选只是
    // 为了兼容既有测试 / 基准夹具里的最小 clip 字面量；模型内部一律兜底
    // （见 `buildMidiPitchCurvePx`）。true 生产数据下不会走兜底分支。
    /** clip 调色板色名（`ClipInfo["color"]`）：决定折线描边色。 */
    color?: string;
    /** 源窗口起点（秒）；缺省 0。 */
    sourceStartSec?: number;
    /** 源窗口终点（秒，可为负 / 超界）；缺失时按音符范围估计。 */
    sourceEndSec?: number;
    /** 是否倒放。 */
    reversed?: boolean;
    /** Loop（循环源）：延伸超出源媒体区间时按周期回绕。 */
    loopEnabled?: boolean;
    /** 宿主给出的 Loop 回绕周期（秒）；优先于媒体/内容时长。 */
    loopPeriodSec?: number | null;
    sourcePath?: string;
    durationSec?: number;
    durationFrames?: number;
    sourceSampleRate?: number;
    /** MIDI 音符数据（音高参考块的权威来源）。 */
    midiNoteData?: Array<{ startSec: number; endSec: number; note: number }>;
    /** 新 MIDI Take：复调音符（与音高参考的压平数据分开）。 */
    midiTakeNoteData?: Array<{
        startSec: number;
        endSec: number;
        note: number;
        velocity?: number;
        channel?: number;
        muted?: boolean;
    }>;
    midiTakeNoteCount?: number;
    midiTakeLengthSec?: number;
    /** MIDI 内容哈希（预览缓存代次与 lane 取数用）。 */
    midiTakeContentHash?: string;
    midiContentKind?: "midi_take" | "pitch_reference";
    /** 是否用前一个有效音高填满音符空隙（后端 `fill_gaps_in_pitch_edit`）。 */
    midiFillGaps?: boolean;
    /**
     * 音高来源的**派生规则**（载荷形状，`null` = 不是来源）。
     *
     * 时间轴据此把 body 画成派生线而不是音符块（I28）。类型是 `unknown` 因为
     * 载荷里它既可能是规则对象、也可能是旧布尔；归一化只发生在
     * `resolveMidiPreviewIdentity` 一处。
     */
    midiPitchSource?: unknown;
    /** 监听开（`preview.enabled`）：MIDI 身份 chip 的小圆点。 */
    midiPreviewEnabled?: boolean;
};
/**
 * 一条 MIDI Take lane 的预览产物（相对 clip 左缘 / body 顶部）。
 *
 * 音频 lane 由波形面自己画；这里只承载 MIDI 内容。`notePreview` 与
 * `pitchCurvePx` 互斥（身份判据 `resolveMidiPreviewIdentity` 决定），
 * 与整块 body 的字段同一套几何，只是纵向原点换成 lane 顶部。
 */
export interface MidiTakePreviewLane {
    /** 这条 lane 属于哪条 Take（与波形面 / 点击命中同一个 id）。 */
    readonly takeId: string;
    /** lane 顶部（相对 clip body 顶部，CSS px）。 */
    readonly topPx: number;
    /** lane 高度（CSS px）。**与所有其它 lane 相等**（等高，见 takeLaneProjection）。 */
    readonly heightPx: number;
    /** 非活跃 Take：绘制端按与音频 lane 同一档压暗。 */
    readonly inactive: boolean;
    readonly notePreview?: MidiNotePreview;
    readonly pitchCurvePx?: Array<{ x: number; y: number }>;
    readonly pitchStroke?: string;
    /**
     * 这条 lane 自己的回绕 / 媒体边界标记的 x 偏移（相对 clip 左缘，CSS px）。
     *
     * 【为什么逐 lane】循环周期是**这条 Take** 的属性：两条 MIDI Take 可以一条
     * Loop 1 秒、一条不 Loop。body 级的一份标记只能表达"某一条"，而它横跨
     * 全部 lane 时连垂直位置都是错的。
     */
    readonly loopMarkersPx?: number[];
}

export type TimelineCanvasClipModel = {
    id: string;
    origin?: "host_audio" | "host_midi" | "local_audio" | "local_midi";
    trackId: string;
    name: string;
    leftPx: number;
    topPx: number;
    widthPx: number;
    heightPx: number;
    headerHeightPx: number;
    fadeInPx: number;
    hostFades?: import("../../../../types/api").HostFadeMetadata;
    fadeOutPx: number;
    fadeInShape: number;
    fadeOutShape: number;
    fadeInDir: number;
    fadeOutDir: number;
    selected: boolean;
    /**
     * 是否绘制**悬停提示描边**（1px 深色环）。
     *
     * 旧实现给「悬停且**不属于任何编组**」的 clip 挂
     * `boxShadow: 0 0 0 1px rgba(0,0,0,0.35)`。编组中的 clip 不画：编组本身已有
     * 深金外圈描边，两者叠在一起会互相干扰（旧实现同源）。
     *
     * 可选：缺省视为 false（既有测试夹具不必逐一补齐该字段）。
     */
    hovered?: boolean;
    muted: boolean;
    gain: number;
    playbackRate: number;
    groupId?: string;
    isMidiClip: boolean;
    /** 内容类型：决定 header 控件与 body 细节的语义。 */
    contentKind: ClipContentKind;
    /**
     * 该 clip 是**无源占位**：没有可画的音频源。
     *
     * 插件里这通常意味着宿主尚未分配 ARA region；独立 App 里则意味着媒体源缺失。
     * 两者画同一个斜纹占位，但悬停文案由 `hostMediaState` 按形态分开。
     * 判据与后端 `retain_display_waveforms` 同源（`source_path` 缺失且无 MIDI 内容）。
     */
    audioPlaceholder?: boolean;
    trackColor?: string;
    isRenaming: boolean;
    /** 吸附偏移（已换算为像素，相对 Clip 左缘）—— 左下角 ◣ 标记。 */
    snapOffsetPx: number;
    /**
     * 前导重叠区宽度（像素，相对 Clip 左缘）：被同轨前一个 clip 压住的部分。
     *
     * 该区在画布上按半透绘制，让下 clip 的色块与波形透出——否则两层不透明
     * 色块会叠加成脏色。
     *
     * 历史说明：这个字段此前**一直没写进本接口**，只在 `drawClips` 的推断
     * 返回类型里泄漏出去（构造处未标注类型，故 TS 未报错）。消费端
     * `drawTimelineCanvas` 却能读到它——类型与实际不符，补上声明。
     */
    leadingOverlapPx?: number;
    /** 存在同轨重叠：绘制批次和 header 重绘必须遵循片段图层顺序。 */
    hasOverlap?: boolean;
    /**
     * 本 clip 的 header 被**任何前序同轨 clip** 遮住的宽度（clip 内相对坐标）。
     *
     * 与 `leadingOverlapPx` 不同：后者只描述与紧邻前序的等权混合；header 必须按
     * 所有前序块的并集裁剪，否则更早的长 clip 压过来时名称 / 徽标仍会重影。
     */
    coveredUntilPx?: number;
    /**
     * header 尾部被后序同轨 Clip 覆盖的宽度（clip 内相对坐标）。
     *
     * 后序 Clip 仍显示自己的 header；前序 Clip 的名称与 dB / 倍率标签必须在
     * 这个边界之前收边并左移。
     */
    trailingHeaderOverlapPx?: number;
    /**
     * 静音检测预览区段（像素，相对 clip 左缘）。
     *
     * 与旧实现 `ClipItem` 的红色覆盖层同源：后端给出的是**工程秒**区间，这里按
     * `axis` 投影为像素并**钳制到 clip 本体**（后端区域越过末端时不得把红色画到
     * 相邻 clip 上）。空数组与缺省等价（不绘制）。
     */
    silenceSpansPx?: Array<{ leftPx: number; widthPx: number }>;
    /**
     * 多 Take lane 分界线的 y 偏移（相对 **body 顶部**，CSS px）。
     *
     * 首条 lane 的顶边就是 header 边界，因此不含 0（`slice(1)`）。布局与波形面 /
     * 点击命中同源（`takeLanes.resolveTakeLaneLayouts`）——两处各算一份会让
     * 分界线与波形 lane 错位。空数组与缺省等价（不绘制）。
     */
    takeLaneSeparatorOffsetsPx?: number[];
    /**
     * MIDI / 音高参考块 body 内的音高折线点（相对该 clip 自身）。
     *
     * 只有 `midiNoteCount != null` 的 clip 有音高内容（音频 clip 画波形、MIDI
     * clip 画折线）；无音符数据时缺省（不绘制）。
     *
     * 坐标约定与 `silenceSpansPx` 同源：`x` 相对 **clip 左缘**、`y` 为
     * **body 局部**坐标（`0..bodyHeightPx`，原点在 body 顶部）。音高值域
     * （min/max note → y）已在模型侧消化，绘制端不需要知道 MIDI 值域。
     */
    midiPitchCurvePx?: Array<{ x: number; y: number }>;
    /**
     * 音高折线的描边色（由 clip 调色板色名映射，见 `strokeColorForClip`）。
     *
     * 只对 MIDI / 音高参考块有意义（仅 `midiNoteCount != null` 时产出）；
     * 与 `midiPitchCurvePx` 同生共死。
     */
    midiPitchStroke?: string;
    /**
     * Loop 回绕 / 媒体边界 "▽" 标记的 x 偏移（相对 clip 左缘，CSS px）。
     *
     * 与 `midiPitchCurvePx` 同源（`resolveClipLoopMarkerOffsetsSec`），缺省 =
     * 无标记不绘制。**同样是模型侧投影**：绘制端拿不到 `pxPerSec`。
     */
    midiLoopMarkerOffsetsPx?: number[];
    /**
     * 预览身份（I28）：`audio` / `midiNotes` / `midiPitchSource` /
     * `midiPitchReference`。
     *
     * 绘制端据此决定 header 的身份徽标；body 的形态已由下面的字段各自表达
     * （有 `midiNotePreviewPx` 就画音符，有 `midiPitchCurvePx` 就画线）。
     *
     * 可选：缺省 = 不挂徽标。既有测试夹具与基准脚本不必逐一补齐。
     */
    previewIdentityKind?: MidiPreviewIdentityKind;
    /**
     * 监听开（`preview.enabled`）：MIDI 身份 chip 右上角的小圆点。
     *
     * 【为什么进稀疏模型】chip 是控件，而"监听中"是它唯一的附加状态。绘制端
     * 与命中端都必须看到同一个布尔值，否则圆点与点击后的效果会互相矛盾。
     */
    midiPreviewEnabled?: boolean;
    /**
     * MIDI Take 的音符预览（相对 clip 左缘 / body 顶部）。
     *
     * `blocks` = 逐枚音符块；`density` = 每像素一列的密度带。两者的**几何都来自**
     * `planMidiNotePreview`（与参数编辑器同一份），绘制端只负责落笔。
     */
    midiNotePreviewPx?: MidiNotePreview;
    /**
     * 展开全部 Take 时每条 MIDI Take 的 lane 预览。
     *
     * 【为什么不在 `midiNotePreviewPx` 里塞 lane 数组】整块 body 预览与 lane
     * 预览是两种布局：开关关闭 / 单 Take 时后者为空，前者照旧铺满 body；两者
     * 同时存在会让绘制端不得不判断"哪一份才是这次要画的"。
     */
    midiTakePreviewLanes?: MidiTakePreviewLane[];
    /**
     * MIDI 片段头部的事实读数：**音域 · 音符数**（F-5）。
     *
     * 【为什么在模型侧格式化】宽度决定"报不报"与"报几段"（§8.3），而宽度是
     * 模型侧才知道的投影结果。绘制端拿到的是**已经决定好的字符串** —— 它不该
     * 再判断一次"这个宽度该显示什么"。
     */
    midiFactsLabel?: string;
};

/**
 * 静音检测预览区段 → clip 内的相对像素区间。
 *
 * 流程：逐个区间取与 clip 本体的交集（**防御性钳制**：后端区域越过 clip 末端时
 * 不得把红色画到相邻 clip 上，与旧实现 `ClipItem` 的钳制同源）→ 投影为相对像素。
 *
 * 特殊说明：只保留长度 > 0 的区间；全部无效时返回 undefined（而非空数组），
 * 让绘制端用一次 `!== undefined` 判断跳过。
 *
 * @param args.axis 统一坐标投影。
 * @param args.clipStartSec clip 起点（工程秒）。
 * @param args.clipLengthSec clip 长度（秒）。
 * @param args.segments 该 clip 的静音区间（工程秒）。
 * @returns 相对 clip 左缘的像素区间；无有效区间时为 undefined。
 */
function buildSilenceSpansPx(args: {
    axis: TimelineAxis;
    clipStartSec: number;
    clipLengthSec: number;
    segments?: ReadonlyArray<readonly [number, number]>;
}): Array<{ leftPx: number; widthPx: number }> | undefined {
    const segments = args.segments;
    if (segments === undefined || segments.length === 0) return undefined;
    const clipStartSec = Number(args.clipStartSec) || 0;
    const clipEndSec = clipStartSec + Math.max(0, Number(args.clipLengthSec) || 0);
    const spans: Array<{ leftPx: number; widthPx: number }> = [];
    for (const segment of segments) {
        const startSec = Math.max(Number(segment[0]) || 0, clipStartSec);
        const endSec = Math.min(Number(segment[1]) || 0, clipEndSec);
        if (!(endSec > startSec)) continue;
        spans.push({
            leftPx: secToSpanPx(args.axis, startSec - clipStartSec),
            widthPx: Math.max(1, secToSpanPx(args.axis, endSec - startSec)),
        });
    }
    return spans.length > 0 ? spans : undefined;
}

/**
 * 多 Take lane 分界线偏移（相对 body 顶部，CSS px）。
 *
 * 流程：直接复用 `takeLanes.resolveTakeLaneLayouts`（与波形面 / 点击命中共用同一
 * 套数学）→ 去掉首条（其顶边即 header 边界）→ 取各 lane 的 `top`。
 *
 * 特殊说明：模型侧的 clip 是 `ClipInfo` 的结构子集，字段语义一致；布局只用到
 * takes / activeTakeId，因此这里的窄化是安全的（多出的字段被忽略）。
 *
 * @param args.clip 稀疏 clip（实际来自 `ClipInfo`）。
 * @param args.showAllTakes 是否平铺全部 Take。
 * @param args.bodyHeightPx clip body 的像素高度（决定能否容纳 lane）。
 * @returns 分界线偏移；单 Take / 空间不足时为 undefined。
 */
function buildTakeLaneSeparatorOffsets(args: {
    clip: SparseRenderClip;
    showAllTakes: boolean;
    bodyHeightPx: number;
}): number[] | undefined {
    const layouts = resolveTakeLaneLayouts(
        args.clip as unknown as ClipInfo,
        args.showAllTakes,
        args.bodyHeightPx,
    );
    if (layouts === null || layouts.length <= 1) return undefined;
    return layouts.slice(1).map((lane) => lane.top);
}

/** body 高度的安全值（预算只需要一个"有界"的量，不参与任何几何）。 */
function displayH0(heightPx: number): number {
    return Number.isFinite(heightPx) && heightPx > 0 ? heightPx : 1;
}

/**
 * MIDI / 音高参考块的音高折线点（相对 clip 左缘 / body 顶部，CSS px）。
 *
 * 流程：
 * 1. 取音符数据：优先 `clip.midiNoteData`（权威来源，拖拽/拉伸时即时反映），
 *    缺失时回退 Redux 推来的 `args.pitchCurve`（后端 `clip_pitch_data` 事件路径）；
 * 2. 用 `features/midiEditor/pitchCurve.ts` 的 `getCachedMidiCurve` 生成逐帧曲线（消费窗口、
 *    playbackRate、reversed、Loop 回绕的数学全部在那边，**不在此重写**）；
 * 3. 逐帧投影：`x = secToSpanPx(axis, 帧时间 − clip 起点)`，`y` 由 MIDI 值线性
 *    映射到 body 高度内（高音在上，上下各留 10% padding）；
 * 4. 按帧步长抽稀（沿用搬迁前的 `minFrameStep`：保证相邻点至少隔 0.5px）。
 *
 * 特殊说明：
 * - `framePeriodMs` 必须与曲线生成时用的一致，否则 x 会整体缩放错位——音符
 *   路径恒为 `FRAME_PERIOD_MS`，回退路径取后端载荷自带的周期。
 * - **空隙用 `y = NaN` 编码**：多段折线共用一条数组，绘制端遇 NaN 起新子路径。
 *   若不编码，音符之间的静音会被连成一条不存在的斜线。
 * - y 的映射与搬迁前 `MidiPitchTrackCanvas` **逐行一致**
 *   （`displayH - padding - normalized * (displayH - 2 * padding)`），
 *   否则折线相对波形/后端曲线的纵向位置会整体偏移。
 * - 只产出落在 clip 自身时间跨度内的点（越界部分绘制端也会被裁剪掉）。
 * - 无数据 / 曲线不足两点时返回 `undefined`（而不是空数组），与
 *   `buildSilenceSpansPx` 同一约定，让绘制端一次 `!== undefined` 判断跳过。
 *
 * @param args.axis 统一坐标投影（唯一时间→像素来源）。
 * @param args.clip 稀疏 clip（实际来自 `ClipInfo`）。
 * @param args.bodyHeightPx clip body 的像素高度（y 映射值域）。
 * @param args.pitchCurve Redux 回退曲线（缺省 = 无回退数据）。
 * @param args.pitchRange 音高值域（缺省 `0..127`，与搬迁前同缺省）。
 * @returns 折线点（NaN 的 y 表示断点）；无内容时为 undefined。
 */
function buildMidiPitchCurvePx(args: {
    axis: TimelineAxis;
    clip: SparseRenderClip;
    bodyHeightPx: number;
    /** 共享音高轴（同一 Clip 的多条 MIDI lane 必须用同一根）。 */
    pitchAxis?: PitchAxisSpec | null;
}): Array<{ x: number; y: number }> | undefined {
    const clip = args.clip;
    /*
     * 身份决定 body 画什么（I28）：`midiPitchReference`（旧镜像）与
     * `midiPitchSource`（当来源的 take）都画**一条线**；`midiNotes` 画音符块；
     * `audio` 画波形。这里只处理前两种。
     */
    const identity = resolveMidiPreviewIdentity(clip);
    if (identity.kind !== "midiPitchReference" && identity.kind !== "midiPitchSource") {
        return undefined;
    }
    const clipLengthSec = Number(clip.lengthSec) || 0;
    if (!(clipLengthSec > 0)) return undefined;

    const playbackRate = Number(clip.playbackRate) || 1;
    // 每 clip 只算一次内容时长 D（曲线与回绕标记共用）。
    const resolvedContentDurSec = resolveClipContentDurationSec({
        sourcePath: clip.sourcePath,
        midiNoteData: clip.midiNoteData ?? null,
        midiTakeNoteData: clip.midiTakeNoteData ?? null,
        midiTakeLengthSec: clip.midiTakeLengthSec ?? null,
        durationFrames: clip.durationFrames,
        sourceSampleRate: clip.sourceSampleRate,
        durationSec: clip.durationSec,
    });
    const hostLoopPeriod = Number(clip.loopPeriodSec);
    const contentDurSec =
        Number.isFinite(hostLoopPeriod) && hostLoopPeriod > 1e-9
            ? hostLoopPeriod
            : resolvedContentDurSec;

    let notes: ReadonlyArray<{ startSec: number; endSec: number; note: number }>;
    let fillGaps: boolean;
    if (identity.kind === "midiPitchSource") {
        /*
         * 派生行：与音频**同一条规则**（`derivePitchRow` 与内核 `flatten_with` 由
         * 共享夹具钉住），与卷帘、参数编辑器**同一串点**。
         *
         * 时间轴手里的 `midiTakeNoteData` 是内核的 `baked_notes()`（弯音已烘焙），
         * 因此直接包成 `BakedNotes` —— 再烘一次就是烘两遍。
         */
        const source = clip.midiTakeNoteData ?? clip.midiNoteData ?? [];
        if (source.length === 0) return undefined;
        notes = derivePitchRow(bakedNotesFromKernel(source), identity.options);
        fillGaps = identity.options.fillGaps;
    } else {
        notes = clip.midiNoteData ?? [];
        fillGaps = clip.midiFillGaps ?? false;
    }
    if (notes.length === 0) return undefined;

    // 曲线消费窗口：非 Loop 正放 = 起点+长度×速率（派生），倒放 =
    // [se−len·r, se]（锚定 se，sourceStart 不参与）；与音频渲染的窗口模型
    // 一致 —— 否则延伸过的倒放 Clip 曲线整体错位（该有声处显示为空）。
    // se 仅在**缺失/非法**时回退音符范围估计 —— 合法的 0/负值
    // （倒放静音段锚点）不得被改写，否则派生链整体错位。
    const seRaw = Number.isFinite(clip.sourceEndSec)
        ? Number(clip.sourceEndSec)
        : notes.reduce((max, note) => Math.max(max, note.endSec), 0);
    const sourceStartSec = Number(clip.sourceStartSec) || 0;
    const srcEnd = resolveSourceEndSec({
        loopEnabled: Boolean(clip.loopEnabled),
        reversed: Boolean(clip.reversed),
        sourceStartSec,
        playbackRate: Math.abs(playbackRate) || 1,
        lengthSec: clipLengthSec,
        sourceEndSec: seRaw,
    });
    const curveWinStart =
        !clip.loopEnabled && clip.reversed
            ? srcEnd - Math.max(0, clipLengthSec) * (Math.abs(playbackRate) || 1)
            : sourceStartSec;
    const loopCycle = resolveLoopCycleDescriptor({
        loopEnabled: Boolean(clip.loopEnabled),
        contentDurationSec: contentDurSec,
        sourceStartSec,
        sourceEndSec: srcEnd,
    });
    /*
     * 曲线预算：**帧周期**是唯一允许被放大的量。
     *
     * 600 s 以上的片段在 5 ms 下是 12 万个槽位，而 Slip 期间这条曲线**每帧**
     * 都会因为窗口变化而重建。放大帧周期仍然覆盖整条片段（只是采样更粗），
     * 而且它同时是 x 投影的分母 —— 下面必须用**同一个** `framePeriodMs`，
     * 否则曲线会横向整体缩放错位。
     *
     * 这里不传宽度：栅格预算与曲线无关，传 0 让"单元格"这一档永不触发，
     * 避免把一条本该只降帧率的片段误判成"要降列数"。
     */
    const curveBudget = planPreviewBudget({
        clipLengthSec,
        contentDurSec,
        playbackRate: Math.abs(playbackRate) || 1,
        noteCount: notes.length,
        widthPx: 0,
        heightPx: displayH0(args.bodyHeightPx),
        loopEnabled: Boolean(clip.loopEnabled),
    });
    const midiCurve = getCachedMidiCurve(
        notes,
        clipLengthSec,
        curveWinStart,
        srcEnd,
        playbackRate,
        Boolean(clip.reversed),
        fillGaps,
        loopCycle,
        { framePeriodMs: curveBudget.framePeriodMs },
    );
    const curveStartSec = Number(clip.startSec) || 0;
    const framePeriodMs = curveBudget.framePeriodMs;
    if (midiCurve.length < 2) return undefined;

    /*
     * MIDI 值 → y：**与音符块同一个格栅、同一个入参**（`resolvePitchLattice`）。
     *
     * 【为什么不再是 0..127 的绝对映射】旧实现用绝对 0..127 + 上下 10% padding，
     * 而音符块用**片段音域**归一化。同一条片段在「是音高来源」与「不是」之间
     * 切换时，内容会上下跳一次；而且折线的位置与钢琴键、参数编辑器的参考线都
     * 对不上。现在两者都走同一个归一化格栅，折线的点因此与音符块的块心重合。
     *
     * 【为什么用 `centerRawPx` 而不是 `centerPx`】曲线是**连续值**（后端按帧采样
     * 给出小数音高）。用取整过的行心画它，曲线会变成一级级台阶 —— 那是把
     * "像素对齐"错用在了本该连续的几何上。
     *
     * 副作用（有意的）：一条「只有 C4」的来源片段，折线会落在 body 中央而不是
     * 顶端。这是正确的 —— 顶端意味着「C4 在这条片段的最高处」，而片段里只有 C4。
     */
    const displayH = args.bodyHeightPx;
    if (!(displayH > 0)) return undefined;
    const facts = readMidiClipFacts({
        clipId: clip.id,
        generation: midiClipGeneration(clip, clip.midiTakeNoteData ?? clip.midiNoteData ?? []),
        notes: clip.midiTakeNoteData ?? clip.midiNoteData ?? [],
        contentDurSec: resolvedContentDurSec,
    });
    const lattice = resolvePitchLattice({
        axis: args.pitchAxis ?? { mode: "normalized", pitchRange: facts.pitchRange },
        heightPx: displayH,
        dpr: args.axis.dpr,
    });
    const yForMidi = (midiValue: number): number =>
        Math.max(0, Math.min(displayH, lattice.centerRawPx(midiValue)));

    // 帧步长抽稀（沿用搬迁前的 minFrameStep）：保证相邻点至少隔 0.5px，
    // 否则全览缩放下每个 clip 会产出上万点。
    const frameToPx = (framePeriodMs / 1000) * args.axis.pxPerSec;
    const minFrameStep = Math.max(1, Math.floor(0.5 / Math.max(0.01, frameToPx)));
    const clipStartSec = Number(clip.startSec) || 0;
    const points: Array<{ x: number; y: number }> = [];
    /*
     * 循环上界取**预算给出的帧数**，不是数组长度。
     *
     * 【为什么不能拿数组长度当上界】数组长度是**结果**，把它当上界等于"用结果约束
     * 过程"：预算一旦失守（上游给了错误的帧周期），数组先变得巨大，这个循环就跟着
     * 巨大，而它跑在主线程上。取 `min(数组长度, 预算帧数 + 1)` 之后，无论数组被
     * 谁写坏，这里的迭代次数都不会超过 `MIDI_PREVIEW_MAX_CURVE_FRAMES`。
     */
    const lastFrame = Math.max(0, Math.min(midiCurve.length, curveBudget.maxCurveFrames + 1) - 1);
    for (let fi = 0; fi <= lastFrame; fi += minFrameStep) {
        const frameTimeSec = curveStartSec + (fi * framePeriodMs) / 1000;
        const localSec = frameTimeSec - clipStartSec;
        // 曲线可能比 clip 长（后端曲线覆盖整个内容）：越界部分绘制端也会
        // 裁掉，这里先剔除以免白算。
        if (localSec < 0 || localSec > clipLengthSec) continue;
        const midiValue = midiCurve[fi];
        /*
         * 【判据是 `Number.isFinite`，不是 `> 0`】"无音高"的哨兵是 `NaN`。
         * 用 `> 0` 判空会让音高 0（C-1）整段消失 —— 那是一个合法音高。
         */
        if (!Number.isFinite(midiValue)) {
            // 空隙：写入 NaN 断点让绘制端抬起画笔（不连成不存在的斜线）。
            // 连续空隙只写一个断点（否则长静音段会白占大量数组槽位）。
            const prev = points[points.length - 1];
            if (prev !== undefined && !Number.isNaN(prev.y)) {
                points.push({ x: secToSpanPx(args.axis, localSec), y: Number.NaN });
            }
            continue;
        }
        points.push({ x: secToSpanPx(args.axis, localSec), y: yForMidi(midiValue) });
    }
    // 收尾：抽稀可能刚好跳过最后一帧，补上以免折线提前结束。仅当上一笔仍在
    // 落笔状态（非断点）时才补——断点后的孤立点画不出任何线段。
    const tailLocalSec = curveStartSec + (lastFrame * framePeriodMs) / 1000 - clipStartSec;
    if (
        tailLocalSec >= 0 &&
        tailLocalSec <= clipLengthSec &&
        Number.isFinite(midiCurve[lastFrame])
    ) {
        const tailX = secToSpanPx(args.axis, tailLocalSec);
        const prev = points[points.length - 1];
        if (prev !== undefined && !Number.isNaN(prev.y) && prev.x < tailX) {
            points.push({ x: tailX, y: yForMidi(midiCurve[lastFrame]) });
        }
    }
    return points.length >= 2 ? points : undefined;
}

/**
 * 把一个 Take 投影成"只描述该 Take 的 clip"。
 *
 * 【为什么需要】预览几何的入参是 clip 形状（窗口 / 速率 / 方向 / 音符）；多 Take
 * 展开后每条 MIDI lane 各有自己的源窗口与内容。直接复制 clip 再覆盖 Take 字段，
 * 就能复用**同一套** `buildMidiPitchCurvePx` / `buildMidiNotePreviewPx`，
 * 而不是在 lane 分支里重写一遍窗口 / Loop / 倒放数学。
 *
 * active Take 使用 Clip 上的乐观投影（Slip / trim 的实时值写在 flat 字段上）；
 * inactive Take 使用自己的窗口 —— 两者都与波形 lane 的取数口径一致。
 */
function takePreviewClip(
    clip: SparseRenderClip,
    take: NonNullable<SparseRenderClip["takes"]>[number],
    boundary: MidiClipBoundary,
): SparseRenderClip {
    const activeId = clip.activeTakeId ?? clip.takes?.[0]?.id;
    const active = take.id === activeId;
    /*
     * 窗口 / 速率 / 方向 / Loop **全部来自 `boundary`**（`projectClipForTake`）：
     * 与波形 lane、点击命中、编辑器目标同一个投影。曾经这里对 active Take 直接
     * 抄 `clip.playbackRate`、对 inactive Take 抄 `take.playbackRate` ——
     * 后者漏掉了 `clipPlaybackRate`，于是 Clip 一拉伸，MIDI lane 与音频 lane
     * 的横向比例就分家（F1）。
     *
     * active Take 的**音符数组**仍然取扁平字段：lite 载荷下它是唯一被补水的那份。
     */
    return {
        ...clip,
        ...take,
        // 预览缓存按 clip id 分槽；lane 必须用独立键，否则多条 Take 会互相踢出。
        id: `${clip.id}::take::${take.id}`,
        startSec: clip.startSec,
        lengthSec: clip.lengthSec,
        name: take.name,
        playbackRate: boundary.playbackRate ?? 1,
        reversed: boundary.reversed ?? false,
        loopEnabled: boundary.loopEnabled ?? false,
        sourceStartSec: boundary.sourceStartSec ?? 0,
        sourceEndSec: boundary.sourceEndSec ?? 0,
        ...(boundary.midiTakeLengthSec != null
            ? { midiTakeLengthSec: boundary.midiTakeLengthSec }
            : {}),
        ...(active
            ? {
                  sourcePath: clip.sourcePath,
                  durationSec: clip.durationSec,
                  durationFrames: clip.durationFrames,
                  sourceSampleRate: clip.sourceSampleRate,
                  ...(clip.midiNoteData !== undefined ? { midiNoteData: clip.midiNoteData } : {}),
                  ...(clip.midiFillGaps !== undefined ? { midiFillGaps: clip.midiFillGaps } : {}),
                  ...(clip.midiTakeNoteData !== undefined
                      ? { midiTakeNoteData: clip.midiTakeNoteData }
                      : {}),
                  ...(clip.midiTakeNoteCount !== undefined
                      ? { midiTakeNoteCount: clip.midiTakeNoteCount }
                      : {}),
                  ...(clip.midiContentKind !== undefined
                      ? { midiContentKind: clip.midiContentKind }
                      : {}),
                  ...(clip.midiTakeContentHash !== undefined
                      ? { midiTakeContentHash: clip.midiTakeContentHash }
                      : {}),
              }
            : {}),
        midiNoteCount: take.midiNoteData?.length,
    };
}

/**
 * 展开全部 Take 时，为每条 **MIDI Take** 生成 lane 内的预览。
 *
 * 音频 lane 的波形由 `TimelineWaveformSurface` 自己展开；本函数只看 MIDI 身份，
 * 但使用**同一份** lane 布局，因此混合 Take 的 Clip 里两种内容逐 lane 对齐。
 * 无音符 / 非 MIDI 的 lane 不产出条目（分隔线与点击命中的 lane 仍然存在）。
 */
function buildMidiTakePreviewLanes(args: {
    axis: TimelineAxis;
    clip: SparseRenderClip;
    bodyHeightPx: number;
    /** 共享音高轴（同一 Clip 的所有 MIDI lane 同一根）。 */
    pitchAxis: PitchAxisSpec | null;
}): MidiTakePreviewLane[] | undefined {
    const clip = args.clip;
    /*
     * **lane 几何与内容分类只有一份**（`takeLaneProjection`）：波形面、本细节层
     * 与点击命中共用同一份 top / height / 消费窗口。这里不再自己
     * `resolveTakeLaneLayouts` + 自己拼窗口 —— 那正是"MIDI lane 漏乘
     * clipPlaybackRate"的成因。
     */
    const lanes = resolveTakeLaneProjections({
        clip: clip as unknown as ClipInfo,
        showAllTakes: true,
        bodyHeightPx: args.bodyHeightPx,
    });
    if (lanes === null) return undefined;
    const takes = clip.takes ?? [];
    const out: MidiTakePreviewLane[] = [];
    for (const lane of lanes) {
        if (lane.contentKind === "audio") continue;
        const take = takes.find((entry) => entry.id === lane.takeId);
        if (!take) continue;
        const view = takePreviewClip(clip, take, lane.boundary);
        const identity = resolveMidiPreviewIdentity(view);
        const loopMarkersPx = buildLaneLoopMarkerOffsetsPx({
            axis: args.axis,
            clip,
            boundary: lane.boundary,
            notes: lane.notes,
        });
        if (identity.kind === "midiNotes") {
            const preview = buildMidiNotePreviewPx({
                axis: args.axis,
                clip: view,
                bodyHeightPx: lane.heightPx,
                pitchAxis: args.pitchAxis,
            });
            // 有标记也要产出 lane：空 MIDI Take 的循环节同样要看得见。
            if (preview === undefined && loopMarkersPx === undefined) continue;
            out.push({
                takeId: lane.takeId,
                topPx: lane.topPx,
                heightPx: lane.heightPx,
                inactive: lane.inactive,
                ...(preview !== undefined ? { notePreview: preview } : {}),
                ...(loopMarkersPx !== undefined ? { loopMarkersPx } : {}),
            });
            continue;
        }
        if (identity.kind === "midiPitchSource" || identity.kind === "midiPitchReference") {
            const curve = buildMidiPitchCurvePx({
                axis: args.axis,
                clip: view,
                bodyHeightPx: lane.heightPx,
                pitchAxis: args.pitchAxis,
            });
            if (curve === undefined && loopMarkersPx === undefined) continue;
            out.push({
                takeId: lane.takeId,
                topPx: lane.topPx,
                heightPx: lane.heightPx,
                inactive: lane.inactive,
                ...(curve !== undefined ? { pitchCurvePx: curve } : {}),
                pitchStroke: resolveMidiPitchStrokeColor(view),
                ...(loopMarkersPx !== undefined ? { loopMarkersPx } : {}),
            });
        }
    }
    return out.length > 0 ? out : undefined;
}

/**
 * 一条 **MIDI lane** 自己的回绕 / 媒体边界标记（相对 clip 左缘的像素）。
 *
 * 与波形面共用 `resolveLoopMarkerSpecs`：音频 lane 与 MIDI lane 的三角位置
 * 因此是同一个函数算出来的，而不是两份"恰好相等"的实现。
 */
function buildLaneLoopMarkerOffsetsPx(args: {
    axis: TimelineAxis;
    clip: SparseRenderClip;
    boundary: MidiClipBoundary;
    notes: readonly unknown[];
}): number[] | undefined {
    const clip = args.clip;
    const lengthSec = Number(clip.lengthSec) || 0;
    if (!(lengthSec > 1e-9)) return undefined;
    const clipStartSec = Number(clip.startSec) || 0;
    // 只从视口左缘之前一点开始产出标记（长循环 clip 否则会逐周期空转）。
    const marginSec = 512 / Math.max(1e-9, args.axis.pxPerSec);
    const fromLocalSec = Math.max(0, viewportStartSec(args.axis) - marginSec - clipStartSec);
    const midiNotes = args.notes as ReadonlyArray<{ endSec: number }>;
    const specs = resolveLoopMarkerSpecs({
        loopEnabled: Boolean(args.boundary.loopEnabled),
        reversed: Boolean(args.boundary.reversed),
        lengthSec,
        playbackRate: Number(args.boundary.playbackRate) || 1,
        sourceStartSec: Number(args.boundary.sourceStartSec) || 0,
        sourceEndSec: Number(args.boundary.sourceEndSec) || 0,
        // MIDI lane 没有音频源：周期 D 走"内容长度 / 音符末端"这条取值链。
        sourcePath: null,
        midiTakeNoteData: midiNotes,
        midiTakeLengthSec: args.boundary.midiTakeLengthSec ?? null,
        loopPeriodSec: args.boundary.loopPeriodSec ?? null,
        durationFrames: clip.durationFrames,
        sourceSampleRate: clip.sourceSampleRate,
        durationSec: clip.durationSec,
        fromLocalSec,
    });
    return specs.length > 0
        ? specs.map((spec) => secToSpanPx(args.axis, spec.localSec))
        : undefined;
}

/**
 * MIDI Take 的音符预览（块或密度带）—— 与参数编辑器**同一份几何**（I33）。
 *
 * 流程：
 * 1. 身份必须是 `midiNotes`（音高来源画派生线，不画音符块 —— 见 I28）；
 * 2. 用 `buildMidiNoteOccurrences` 把源域音符铺到 clip 局部时间（窗口 / 倒放 /
 *    速率 / Loop 重复的**唯一**投影）；
 * 3. 交给 `planMidiNotePreview` 决定"逐枚块"还是"每像素密度带"。
 *
 * 【为什么 `maxOccurrences` 是显式的】它此前缺省 50000：一个 40px 宽的片段也会
 * 老老实实铺出五万个块，再逐枚画。预算按**宽度**给（每像素 4 枚，下限 2000）：
 * 到这个量级早已超过密度阈值（每像素 0.5 枚），因此预算只影响"多快降级"，
 * 不影响降级**判定**。
 *
 * @returns 预览（`blocks` / `density`）；无内容时为 undefined（不绘制）。
 */
function buildMidiNotePreviewPx(args: {
    axis: TimelineAxis;
    clip: SparseRenderClip;
    bodyHeightPx: number;
    /**
     * 共享音高轴（同一 Clip 的多条 MIDI lane 必须用同一根）。
     *
     * 缺省 = 这条 clip 自己的音域。展开全部 Take 时**必须**传：否则两条音域不同
     * 的 lane 各用一把尺子，同一个音高落在不同 y。
     */
    pitchAxis?: PitchAxisSpec | null;
}): MidiNotePreview | undefined {
    const clip = args.clip;
    if (resolveMidiPreviewIdentity(clip).kind !== "midiNotes") return undefined;
    const notes = clip.midiTakeNoteData;
    if (!notes || notes.length === 0) return undefined;
    if ((Number(clip.lengthSec) || 0) <= 1e-9) return undefined;
    /*
     * 【为什么传视口位置而不是片段宽度】预览的横向分辨率由**视口**决定
     * （一列 = 一个物理像素，见 `projection/previewWindow`）。传片段宽度会让
     * "一列多宽"随片段长度变化 —— 长片段在缩小后整块内容往左偏，而放大时又是准的。
     */
    const preview = buildMidiClipPreview({
        clip: clip as unknown as import("../../../../features/midiEditor/clipPreview.js").MidiClipPreviewClip,
        notes,
        axis: args.axis,
        heightPx: Math.max(1, args.bodyHeightPx),
        clipLeftPx: secToViewportPx(args.axis, Number(clip.startSec) || 0),
        viewportWidthPx: args.axis.viewportWidthPx,
        surface: "timeline",
        ...(args.pitchAxis != null ? { pitchAxis: args.pitchAxis } : {}),
    });
    if (preview.mode === "blocks" && preview.blocks.length === 0) return undefined;
    return preview;
}

/**
 * 头部事实读数（F-5）：把「这条片段里有哪些音、有多少」变成一行字。
 *
 * 【为什么它比预览更值得做】预览回答「这里有哪些音符」，但它需要用户把片段拉宽、
 * 或者打开编辑器才读得清。头部读数让「这条 take 是什么」在**任何缩放**下都能回答，
 * 而且数据来自片段事实层（零额外计算：同一份 facts 已被预览算过）。
 *
 * 【为什么空片段是破折号】「0 个音符」与「还没读出来」在界面上必须可区分；这里只能
 * 表达前者，所以用破折号表示「没有内容」，把「未知」留给真正未知的地方。
 */
function buildMidiFactsLabel(args: {
    clip: SparseRenderClip;
    identity: MidiPreviewIdentity;
    widthPx: number;
}): string | undefined {
    // 音频片段没有「音域」这回事（波形不是音符）。
    if (args.identity.kind === "audio") return undefined;
    const notes = args.clip.midiTakeNoteData ?? args.clip.midiNoteData ?? [];
    const facts = readMidiClipFacts({
        clipId: args.clip.id,
        generation: midiClipGeneration(args.clip, notes),
        notes,
    });
    const label = formatMidiClipFactsLabel({
        facts,
        widthPx: args.widthPx,
        noteName: midiNoteName,
    });
    return label ?? undefined;
}

function buildMidiLoopMarkerOffsetsPx(args: {
    axis: TimelineAxis;
    clip: SparseRenderClip;
}): number[] | undefined {
    const clip = args.clip;
    if (resolveClipContentKind(clip) === "audio") return undefined;
    const clipStartSec = Number(clip.startSec) || 0;
    // 只从视口左缘之前一点开始产出标记：`resolveClipLoopMarkerOffsetsSec` 会用
    // 它直接跳到可视范围内的第一个回绕点。不跳会从 clip 入口逐周期空转，长循环
    // clip 一旦超过标记上限，**深处的标记就会整体消失**（搬迁前修过的缺陷）。
    // margin 取内核的水平预构建边距量级（512px），保证窗口左侧的标记也在。
    const marginSec = 512 / Math.max(1e-9, args.axis.pxPerSec);
    const fromLocalSec = Math.max(0, viewportStartSec(args.axis) - marginSec - clipStartSec);
    const sourceStartSec = Number(clip.sourceStartSec) || 0;
    const storedSourceEnd = Number(clip.sourceEndSec) || 0;
    const contentDurSec = resolveClipContentDurationSec({
        sourcePath: clip.sourcePath,
        midiNoteData: clip.midiNoteData ?? null,
        midiTakeNoteData: clip.midiTakeNoteData ?? null,
        midiTakeLengthSec: clip.midiTakeLengthSec ?? null,
        durationFrames: clip.durationFrames,
        sourceSampleRate: clip.sourceSampleRate,
        durationSec: clip.durationSec,
    });
    const hostLoopPeriod = Number(clip.loopPeriodSec);
    const fallbackEnd =
        Number.isFinite(hostLoopPeriod) && hostLoopPeriod > 1e-9 ? hostLoopPeriod : contentDurSec;
    const sourceEndSec =
        storedSourceEnd > 1e-9 ? storedSourceEnd : (fallbackEnd ?? storedSourceEnd);
    const offsets = resolveClipLoopMarkerOffsetsSec({
        loopEnabled: Boolean(clip.loopEnabled),
        reversed: Boolean(clip.reversed),
        lengthSec: Number(clip.lengthSec) || 0,
        playbackRate: Number(clip.playbackRate) || 1,
        sourceStartSec,
        sourceEndSec,
        sourcePath: clip.sourcePath,
        midiNoteData: clip.midiNoteData ?? null,
        midiTakeNoteData: clip.midiTakeNoteData ?? null,
        midiTakeLengthSec: clip.midiTakeLengthSec ?? null,
        loopPeriodSec: clip.loopPeriodSec ?? null,
        durationFrames: clip.durationFrames,
        sourceSampleRate: clip.sourceSampleRate,
        durationSec: clip.durationSec,
        fromLocalSec,
    });
    if (offsets.length === 0) return undefined;
    return offsets.map((sec) => secToSpanPx(args.axis, sec));
}

/**
 * 音高折线的描边色：复用搬迁来的 `strokeColorForClip`（按 clip 调色板色名取色）。
 *
 * 特殊说明：clip 未带调色板色名时**不做** trackColor 映射——`trackColor` 是
 * 轨道十六进制色，不是调色板色名，硬塞进去只会命中未知分支。此时交给
 * `strokeColorForClip` 的缺省回退色。
 */
function resolveMidiPitchStrokeColor(clip: SparseRenderClip): string {
    /*
     * 音高来源是一个**身份**，不是一种素材色：同一条来源放在任何轨道色上都该
     * 长得一样，而且要与卷帘里的派生线、header 的 `SRC` 徽标同色 —— 否则
     * "这三个东西是一回事"只能靠记忆。`cyan` 是片段调色板里已有的那一枚，
     * 直接复用它的描边值，不引入第二份青。
     */
    if (resolveMidiPreviewIdentity(clip).kind === "midiPitchSource") {
        return strokeColorForClip({ color: "cyan" });
    }
    return strokeColorForClip({ color: clip.color ?? "" });
}

/** 一个 clip 的**细节层**产物（折线 / 音符预览 / 回绕标记 / 头部读数）。 */
interface ClipDetailBundle {
    readonly midiPitchCurvePx?: Array<{ x: number; y: number }>;
    readonly midiPitchStroke?: string;
    readonly midiNotePreviewPx?: MidiNotePreview;
    readonly midiTakePreviewLanes?: MidiTakePreviewLane[];
    readonly midiLoopMarkerOffsetsPx?: number[];
    readonly midiFactsLabel?: string;
}

/**
 * 细节层的**复用表**：同一个 clip 对象 + 同一份几何 ⇒ 原样返回上一次的产物。
 *
 * 【为什么按对象引用而不是按值】Redux Toolkit 用 Immer：只有**真的被改过**的
 * clip 才会拿到新对象，其余条目在整棵树上保持引用不变。于是「这次手势改了哪几条」
 * 这个问题的答案就是「哪几个对象换了」—— 不需要任何额外的编辑集合，也不会因为
 * 某个 reducer 忘了上报而漏掉。
 *
 * 【为什么必须有它】Slip 期间每一帧都会重跑整份模型；没有复用表时，**每一条可见
 * 的** MIDI clip 都要重算折线与音符几何，哪怕它一动没动。多选 Slip 20 条时，
 * 单帧的重建次数就是「可见条数」而不是 20。
 *
 * 【为什么键里要带几何】折线与预览是 clip 局部坐标，但依赖 `pxPerSec`（横向）、
 * `rowHeight`（纵向）与画布宽高。缩放一变，所有条目的几何都要重算。
 */
const clipDetailMemo = new Map<
    string,
    { clipRef: object; key: string; details: ClipDetailBundle }
>();

/** 仅测试用：清空复用表。 */
export function clearClipDetailMemo(): void {
    clipDetailMemo.clear();
}

/** 仅测试用：当前复用表条目数（验证「集合变了要回收」）。 */
export function clipDetailMemoSize(): number {
    return clipDetailMemo.size;
}

/**
 * 取一条 clip 的细节层产物（命中复用表时零计算）。
 *
 * @param args.editedClipIds 本次手势**确实被编辑**的 clip；集合内的条目强制重算。
 *        生产路径通常不需要它 —— 引用比较已经足够；它存在是为了让「手势语义」
 *        可以被显式表达（并让门禁能验证强制失效这条路径）。
 */
/**
 * 细节层的几何键：只要这几个量不变，clip 局部坐标里的产物就一模一样。
 *
 * 【为什么不把 clip 的字段拼进来】对象引用已经表达了「这条 clip 变没变」；
 * 再拼字段只会把键的构造变成第二个需要维护的真相。
 */
function detailKeyFor(
    axis: TimelineAxis,
    rowHeight: number,
    showAllTakes: boolean,
    clip: SparseRenderClip,
): string {
    const widthPx = durationToWidthPx(axis, clip.lengthSec);
    const bodyHeightPx = Math.max(1, rowHeight - CLIP_BODY_PADDING_Y - CLIP_HEADER_HEIGHT);
    return [
        Math.round(axis.pxPerSec * 1000),
        axis.dpr,
        /*
         * 【滚动必须进键】细节层里有两样产物依赖视口位置：
         * - MIDI 音符预览的**窗口**（只算可见的那一段）；
         * - 回绕标记的起点（`buildMidiLoopMarkerOffsetsPx` 按视口左缘跳过整周期）。
         * 漏掉它时，横向滚动之后预览会停在上一个窗口里 —— 新滚进视口的音符**根本不
         * 存在**（不是画错，是没有）；回绕标记则整体消失（标记上限按旧起点算完了）。
         */
        Math.round(axis.scrollLeftPx),
        /*
         * 【视口宽度必须进键】MIDI 预览的横向分辨率由**视口**决定（一列 = 一个
         * 物理像素，见 `projection/previewWindow`）。漏掉它时，把面板拖宽之后
         * 预览仍按旧列数铺，音符块的位置与宽度都停在上一个尺寸上。
         */
        Math.round(axis.viewportWidthPx * 100),
        Math.round(rowHeight * 100),
        showAllTakes ? 1 : 0,
        Math.round(widthPx * 100),
        Math.round(bodyHeightPx * 100),
    ].join("|");
}

function resolveClipDetails(args: {
    clip: SparseRenderClip;
    identity: MidiPreviewIdentity;
    axis: TimelineAxis;
    widthPx: number;
    bodyHeightPx: number;
    showAllTakes: boolean;
    detailKey: string;
    editedClipIds?: ReadonlySet<string>;
}): ClipDetailBundle {
    const clip = args.clip;
    const forced = args.editedClipIds?.has(clip.id) === true;
    const cached = clipDetailMemo.get(clip.id);
    if (
        !forced &&
        cached !== undefined &&
        cached.clipRef === clip &&
        cached.key === args.detailKey
    ) {
        return cached.details;
    }
    const identity = args.identity;
    /*
     * **共享音高轴**：同一 Clip 的所有 MIDI lane 用同一根。
     *
     * 【为什么未展开时也用它】Clip 里有 ≥2 条 MIDI Take 时，展开与未展开会换轴
     * —— 那条 active Take 的音符会整体上下跳一次。展开前后用同一根轴，"显示
     * 所有 Take"就只是**多看见几条**，而不是"整个片段跳了一下"。
     */
    const lanePitchAxis = resolveTakeLanePitchAxis({
        clip: clip as unknown as ClipInfo,
    });
    /*
     * 展开全部 Take 时，body 的 MIDI 内容按 lane 画；否则仍画整块 body。
     * 两条路径互斥：同一份音符既铺满 body 又铺一条 lane，会叠出重影。
     */
    const midiTakePreviewLanes = args.showAllTakes
        ? buildMidiTakePreviewLanes({
              axis: args.axis,
              clip,
              bodyHeightPx: args.bodyHeightPx,
              pitchAxis: lanePitchAxis,
          })
        : undefined;
    const expanded = midiTakePreviewLanes !== undefined;
    const details: ClipDetailBundle = {
        midiFactsLabel: buildMidiFactsLabel({
            clip,
            identity,
            widthPx: args.widthPx,
        }),
        midiPitchCurvePx: expanded
            ? undefined
            : buildMidiPitchCurvePx({
                  axis: args.axis,
                  clip,
                  bodyHeightPx: args.bodyHeightPx,
                  pitchAxis: lanePitchAxis,
              }),
        // 描边色只在真有折线时才产出（与「缺省即不画」的约定一致，
        // 不为音频 clip 白写一个字段）。
        midiPitchStroke:
            !expanded &&
            (identity.kind === "midiPitchReference" || identity.kind === "midiPitchSource")
                ? resolveMidiPitchStrokeColor(clip)
                : undefined,
        midiNotePreviewPx: expanded
            ? undefined
            : buildMidiNotePreviewPx({
                  axis: args.axis,
                  clip,
                  bodyHeightPx: args.bodyHeightPx,
                  pitchAxis: lanePitchAxis,
              }),
        midiTakePreviewLanes,
        /*
         * **展开时不画 body 级标记**：每条 lane 已经有自己的 `loopMarkersPx`。
         * body 级标记横跨全部 lane —— 三角会出现在错误的垂直位置，并与 lane 级
         * 标记叠成两排。
         */
        midiLoopMarkerOffsetsPx: expanded
            ? undefined
            : buildMidiLoopMarkerOffsetsPx({
                  axis: args.axis,
                  clip,
              }),
    };
    clipDetailMemo.set(clip.id, { clipRef: clip, key: args.detailKey, details });
    return details;
}
/**
 * 构建 clip 体画布的稀疏渲染模型。
 *
 * 流程：
 * 1. 判定需要 DOM 覆盖层的 clip（重命名中 / 悬停 / 选中 / 同组 / 同轨重叠）；
 * 2. 把每个可见 clip 的秒级字段经 `TimelineAxis` 投影为像素几何。
 *
 * 特殊说明：
 * - 输出的是**内容绝对坐标**（原点为工程 0 秒），竖直滚动由画布统一
 *   `translate` 平移，因此这里不减 scrollTopPx。
 * - 宽度与淡入淡出必须分别用 `durationToWidthPx` / `secToSpanPx`：
 *   前者带最小宽度下限（保证可命中），后者可为 0（0 淡入不应出现角标）。
 *
 * @param args.axis 统一坐标投影（唯一的时间↔像素来源）。
 * @param args.visibleTracks 窗口内可见轨道，决定绘制顺序与轨道配色。
 * @param args.startTrackIndex 窗口首行的绝对轨道索引，用于算竖直内容坐标。
 * @param args.visibleTrackClipsById 各轨道的可见 clip。
 * @param args.rowHeight 轨道行高（CSS 像素）。
 * @param args.selectedClipId / multiSelectedClipIds / renamingClipId /
 *        hoveredClipId / disabledGroupIds 影响选中态与可见性判定。
 * @returns `drawClips` 供内核构建 GL 实例；`overlayClipIdsByTrackId` 是旧 DOM 覆盖层
 *          分工的遗留产物（内核模式下无生产消费者，见文件头说明）。
 */
export function buildSparseClipRenderModel(
    ...args: Parameters<typeof buildSparseClipRenderModelInner>
): ReturnType<typeof buildSparseClipRenderModelInner> {
    /*
     * 阶段归因：这是「一帧里最重的一次同步工作」（逐 clip 投影 + 细节层复用表
     * + MIDI 音高折线）。主线程卡住时，看门狗读到的阶段名就是它。
     */
    return withStage("timeline.buildModel", () => buildSparseClipRenderModelInner(...args));
}

function buildSparseClipRenderModelInner(args: {
    visibleTracks: Array<{ id: string; color?: string }>;
    /** 窗口首行的绝对轨道索引：clip body 画布使用内容绝对坐标绘制，
     * 竖直滚动时由 scrollTopPx 统一平移（与 DOM 内容层同帧提交）。 */
    startTrackIndex: number;
    visibleTrackClipsById: Record<string, SparseRenderClip[]>;
    axis: TimelineAxis;
    rowHeight: number;
    selectedClipId: string | null;
    multiSelectedClipIds: string[];
    renamingClipId: string | null;
    hoveredClipId?: string | null;
    disabledGroupIds?: string[];
    /**
     * 每个 clip 在"前导重叠区"（被同轨前一个 clip 压住的部分）的秒数。
     * 渲染端据此在上 clip 重叠区画半透色块，让下 clip 的色块与波形都能看见——
     * 否则两层不透明色块会"叠加"成脏色。
     */
    leadingOverlapSecByClipId?: Record<string, number>;
    /**
     * 静音检测预览区段：clip id → 工程秒的 `[起, 止]` 区间数组。
     *
     * 来源是 `session.silencePreviewSegments`（静音检测对话框的实时预览），
     * 由细节层画成半透明红色。
     */
    silenceSegmentsByClipId?: Record<string, ReadonlyArray<readonly [number, number]>>;
    /**
     * 是否平铺显示全部 Take（`session.showAllTakes`）。
     *
     * 关闭时每个 clip 只画活跃 Take 的波形（波形面自行消费同一设置），lane 分界线
     * 也随之消失。缺省 false（与「不传即不画」的保守默认一致）。
     */
    showAllTakes?: boolean;
    /**
     * 本次手势**确实被编辑**的 clip 集合（可选）。
     *
     * 提供时：集合内的条目强制重算（哪怕对象引用没变），集合外的照常走复用表。
     * 不提供时：完全靠对象引用判定 —— 对 Immer 的不可变更新来说这已经是充分的，
     * 而且不需要任何一处 reducer 额外上报。
     */
    editedClipIds?: ReadonlySet<string>;
}): {
    drawClips: TimelineCanvasClipModel[];
    overlayClipIdsByTrackId: Record<string, string[]>;
    /**
     * 本次模型里「激活的编组」集合（由选中集合 + `disabledGroupIds` 推出）。
     *
     * 供绘制端画编组外圈描边、GL 侧算样式——调用方不应自行重算，否则两处判据会分叉。
     */
    activeGroupIds: Set<string>;
} {
    const overlayClipIds = new Set<string>();
    if (args.renamingClipId) {
        overlayClipIds.add(args.renamingClipId);
    }
    if (args.hoveredClipId) {
        overlayClipIds.add(args.hoveredClipId);
    }
    if (args.multiSelectedClipIds.length > 0) {
        for (const clipId of args.multiSelectedClipIds) {
            overlayClipIds.add(clipId);
        }
    } else if (args.selectedClipId) {
        overlayClipIds.add(args.selectedClipId);
    }

    // Expand overlay to include all clips that share a group with any overlay clip,
    // unless the group is disabled.
    //
    // 集合提到外层：调用方（渲染内核）还需要它来画「编组激活的深金外圈描边」
    // （`drawTimelineCanvas` 的 `activeGroupIds`）与 GL 侧样式。在这里重算一份
    // 会让描边与 overlay 展开的判据分叉。
    const activeGroupIds = new Set<string>();
    {
        for (const trackClips of Object.values(args.visibleTrackClipsById)) {
            for (const clip of trackClips) {
                if (
                    clip.groupId != null &&
                    overlayClipIds.has(clip.id) &&
                    !args.disabledGroupIds?.includes(clip.groupId)
                ) {
                    activeGroupIds.add(clip.groupId);
                }
            }
        }
        if (activeGroupIds.size > 0) {
            for (const trackClips of Object.values(args.visibleTrackClipsById)) {
                for (const clip of trackClips) {
                    if (clip.groupId != null && activeGroupIds.has(clip.groupId)) {
                        overlayClipIds.add(clip.id);
                    }
                }
            }
        }
    }

    const multiSelectedSet =
        args.multiSelectedClipIds.length > 0 ? new Set(args.multiSelectedClipIds) : null;

    /**
     * 每个 Clip 的“前导遮挡右边界”（秒）。
     *
     * 与下方“重叠区可编辑性”共用同一套排序口径。header 必须按**所有前序块的
     * 并集**裁剪；`leadingOverlapSecByClipId` 只描述与紧邻前序的等权混合，不能
     * 用来回答“名称 / 徽标是否被更早的长 Clip 压住”。
     */
    const coveredUntilSecByClipId = new Map<string, number>();
    const trailingHeaderOverlapSecByClipId = new Map<string, number>();
    for (const trackClips of Object.values(args.visibleTrackClipsById)) {
        if (trackClips.length < 2) continue;
        const sorted = trackClips.slice().sort((a, b) => {
            const byStart = a.startSec - b.startSec;
            if (Math.abs(byStart) > 1e-9) return byStart;
            return String(a.id) < String(b.id) ? -1 : String(a.id) > String(b.id) ? 1 : 0;
        });
        let previousEnd = Number.NEGATIVE_INFINITY;
        for (const clip of sorted) {
            const end = clip.startSec + clip.lengthSec;
            if (previousEnd > clip.startSec + 1e-9) {
                coveredUntilSecByClipId.set(clip.id, Math.min(end, previousEnd));
            }
            previousEnd = Math.max(previousEnd, end);
        }
        let nextStartSec = Number.POSITIVE_INFINITY;
        for (let index = sorted.length - 1; index >= 0; index -= 1) {
            const clip = sorted[index];
            if (clip === undefined) continue;
            if (nextStartSec < clip.startSec + clip.lengthSec - 1e-9) {
                trailingHeaderOverlapSecByClipId.set(clip.id, nextStartSec);
            }
            nextStartSec = Math.min(nextStartSec, clip.startSec);
        }
    }

    // 重叠区可编辑性：把“同轨道存在重叠”的两个 clip 都加入 DOM overlay。
    // 否则重叠时只有“后绘制/选中的那个”有 DOM 边缘/淡入淡出手柄，较早 clip 的
    // 边缘（延长截短/拉伸/淡入淡出）完全不可达。配合 ClipItem 去掉会建立独立层叠
    // 上下文的 transform，交叉处两个 clip 的手柄都位于其它 clip body 之上、可被编辑。
    const overlappingClipIds = new Set<string>();
    for (const trackClips of Object.values(args.visibleTrackClipsById)) {
        if (trackClips.length < 2) continue;
        // 排序后线性扫描（原实现是 O(n²) 全对比较）。
        //
        // 判据不变：仍把每一对**存在重叠**的两个 clip 都加入 overlay。
        // 按 startSec 升序后，对固定的 a 而言，一旦某个 b 的起点越过了 a 的
        // 末端，它后面所有 clip 的起点只会更靠右，必然也不与 a 重叠 ——
        // 因此可以直接 `break`，把内层从「与 a 之后的全部 clip 比较」收敛为
        // 「与 a 真正相交的那一段」。
        //
        // 复杂度：排序 O(n log n) + 扫描 O(n + 重叠对数)。单轨 400 clip 时
        // 原实现固定 8 万次比较；首尾相接的常见排布下重叠对数为 0，扫描退化为
        // O(n)。必须复制后再排序——入参数组是上游 memo 的缓存值，就地排序会
        // 破坏缓存引用并让下游 memo 每帧失效。
        const sorted = trackClips.slice().sort((a, b) => a.startSec - b.startSec);
        for (let i = 0; i < sorted.length; i += 1) {
            const a = sorted[i];
            const aStart = a.startSec;
            const aEnd = aStart + a.lengthSec;
            for (let j = i + 1; j < sorted.length; j += 1) {
                const b = sorted[j];
                const bStart = b.startSec;
                // 升序 ⇒ 越过后不可能再重叠，提前跳出内层。
                if (bStart >= aEnd - 1e-9) break;
                const bEnd = bStart + b.lengthSec;
                if (Math.min(aEnd, bEnd) > bStart + 1e-9) {
                    overlayClipIds.add(a.id);
                    overlayClipIds.add(b.id);
                    overlappingClipIds.add(a.id);
                    overlappingClipIds.add(b.id);
                }
            }
        }
    }

    /*
     * 【T-S2-5：占位永远画在底层】
     *
     * 画布按数组顺序绘制，后画的盖住先画的。而"等待宿主提供音频"的占位是**缺少
     * 信息**的表达 —— 它永远不该挡住已经有内容的东西。这一条与后端是否修好无关，
     * 是呈现层的独立不变量：哪怕将来又出现一次"同一个 item 两条 clip"，用户看到的
     * 也仍然是那条有波形的。
     *
     * 有内容的片段按长度排序，短片段在前景；占位仍优先放在最底层。
     */
    const paintOrder = <T extends SparseRenderClip>(clips: T[]): T[] => {
        const ordered = clips.slice().sort(compareClipLayerOrder);
        const placeholders = ordered.filter((clip) => needsAudioPlaceholder(clip));
        if (placeholders.length === 0 || placeholders.length === ordered.length) return ordered;
        return [...placeholders, ...ordered.filter((clip) => !needsAudioPlaceholder(clip))];
    };

    const drawClips = args.visibleTracks.flatMap((track, visibleIndex) =>
        paintOrder(args.visibleTrackClipsById[track.id] ?? []).map((clip) => {
            /*
             * 身份只解析一次：它是"这条片段是什么"的唯一判据（I28），对象字面量
             * 里三个字段（预览形态、身份 kind、描边色）都从它派生。
             */
            const identity = resolveMidiPreviewIdentity(clip);
            return {
                id: clip.id,
                origin: clip.origin,
                trackId: clip.trackId,
                name: clipDisplayName(clip),
                leftPx: secToContentPx(args.axis, clip.startSec),
                topPx: (args.startTrackIndex + visibleIndex) * args.rowHeight,
                widthPx: durationToWidthPx(args.axis, clip.lengthSec),
                heightPx: Math.max(1, args.rowHeight - CLIP_BODY_PADDING_Y),
                headerHeightPx: CLIP_HEADER_HEIGHT,
                fadeInPx: secToSpanPx(
                    args.axis,
                    (clip.autoFadeInSec ?? 0) > 0 ? clip.autoFadeInSec! : clip.fadeInSec,
                ),
                fadeOutPx: secToSpanPx(
                    args.axis,
                    (clip.autoFadeOutSec ?? 0) > 0 ? clip.autoFadeOutSec! : clip.fadeOutSec,
                ),
                fadeInShape: Number.isFinite(clip.fadeInShape) ? clip.fadeInShape : 0,
                hostFades: clip.hostFades,
                fadeOutShape: Number.isFinite(clip.fadeOutShape) ? clip.fadeOutShape : 0,
                fadeInDir: clip.fadeInDir ?? 0,
                fadeOutDir: clip.fadeOutDir ?? 0,
                selected:
                    multiSelectedSet != null
                        ? multiSelectedSet.has(clip.id)
                        : args.selectedClipId === clip.id,
                hovered: args.hoveredClipId === clip.id && clip.groupId == null,
                muted: clip.muted,
                // 渲染块与命中块同口径：item 层增益（见 clipGain.ts）。
                gain: clipItemGain(clip),
                playbackRate: clip.playbackRate,
                groupId: clip.groupId,
                isMidiClip: resolveClipContentKind(clip) !== "audio",
                contentKind: resolveClipContentKind(clip),
                audioPlaceholder: needsAudioPlaceholder(clip),
                trackColor: track.color,
                isRenaming: clip.id === args.renamingClipId,
                snapOffsetPx: secToSpanPx(args.axis, Number(clip.snapOffsetSec) || 0),
                hasOverlap: overlappingClipIds.has(clip.id),
                leadingOverlapPx: secToSpanPx(
                    args.axis,
                    args.leadingOverlapSecByClipId?.[clip.id] ?? 0,
                ),
                coveredUntilPx: (() => {
                    const coveredUntilSec = coveredUntilSecByClipId.get(clip.id);
                    if (coveredUntilSec === undefined) return 0;
                    const clipLeftPx = secToContentPx(args.axis, clip.startSec);
                    return Math.max(
                        0,
                        Math.min(
                            durationToWidthPx(args.axis, clip.lengthSec),
                            secToContentPx(args.axis, coveredUntilSec) - clipLeftPx,
                        ),
                    );
                })(),
                trailingHeaderOverlapPx: (() => {
                    const coveredFromSec = trailingHeaderOverlapSecByClipId.get(clip.id);
                    if (coveredFromSec === undefined) return 0;
                    const clipEndPx = secToContentPx(args.axis, clip.startSec + clip.lengthSec);
                    return Math.max(
                        0,
                        Math.min(
                            durationToWidthPx(args.axis, clip.lengthSec),
                            clipEndPx - secToContentPx(args.axis, coveredFromSec),
                        ),
                    );
                })(),
                silenceSpansPx: buildSilenceSpansPx({
                    axis: args.axis,
                    clipStartSec: clip.startSec,
                    clipLengthSec: clip.lengthSec,
                    segments: args.silenceSegmentsByClipId?.[clip.id],
                }),
                takeLaneSeparatorOffsetsPx: buildTakeLaneSeparatorOffsets({
                    clip,
                    showAllTakes: args.showAllTakes === true,
                    bodyHeightPx: Math.max(
                        1,
                        args.rowHeight - CLIP_BODY_PADDING_Y - CLIP_HEADER_HEIGHT,
                    ),
                }),
                previewIdentityKind: identity.kind,
                midiPreviewEnabled: clip.midiPreviewEnabled === true,
                ...resolveClipDetails({
                    clip,
                    identity,
                    axis: args.axis,
                    widthPx: durationToWidthPx(args.axis, clip.lengthSec),
                    bodyHeightPx: Math.max(
                        1,
                        args.rowHeight - CLIP_BODY_PADDING_Y - CLIP_HEADER_HEIGHT,
                    ),
                    showAllTakes: args.showAllTakes === true,
                    detailKey: detailKeyFor(
                        args.axis,
                        args.rowHeight,
                        args.showAllTakes === true,
                        clip,
                    ),
                    editedClipIds: args.editedClipIds,
                }),
            };
        }),
    );

    /*
     * 复用表按「本次模型里出现过的 clip」剪枝：删掉的片段、滚出窗口的片段都不会
     * 留下死条目。它同时也回答了「集合变了要回收」这条纪律 —— 与 `clipFacts`
     * 的 LRU 是同一类问题，只是这里的生命周期更短。
     */
    {
        const liveClipIds = new Set(drawClips.map((clip) => clip.id));
        for (const clipId of [...clipDetailMemo.keys()]) {
            if (!liveClipIds.has(clipId)) clipDetailMemo.delete(clipId);
        }
    }

    const overlayClipIdsByTrackId = Object.fromEntries(
        args.visibleTracks.map((track) => [
            track.id,
            (args.visibleTrackClipsById[track.id] ?? [])
                .filter((clip) => overlayClipIds.has(clip.id))
                .map((clip) => clip.id),
        ]),
    ) as Record<string, string[]>;

    return {
        drawClips,
        overlayClipIdsByTrackId,
        activeGroupIds,
    };
}
