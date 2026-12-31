/**
 * 参数编辑器的绘制类型工具：自由手绘 / 直线 / 颤音。
 *
 * 【直线工具是什么】它就是"颤音工具 + 直线预设"（`STRAIGHT_VIBRATO_PRESET_ID`），
 * 两者共用同一条拖拽与调参代码路径 —— 差别只在起手预设固定与否。
 */
export type DrawToolMode = "draw" | "line" | "vibrato";

import type { MidiPitchReferenceInfo, MidiPitchSourceState } from "../midiEditor/pitchSource";

/** 选择工具族的子模式：参数线范围选择 / 参数块选择。 */
export type SelectToolMode = "range" | "block";

/**
 * 参数编辑器的**工具族成员**。
 *
 * 工具只有两族：选择（`select`）与绘制（`draw` / `line` / `vibrato`）。
 * `block` 不是第三族，而是选择族的对象级子模式，由 `selectToolMode` 表达；
 * 是否处于块选择由 `toolMode === "select" && selectToolMode === "block"` 派生。
 */
export type ToolMode = "select" | DrawToolMode;

/**
 * 工具 / 子模式的**运行时常量**（与类型同源）。
 *
 * 【为什么要有它】持久化设置是外部输入，读取时必须按白名单校验。把名单写死成
 * 第二份字面量，加一种工具时就会漏改一处；从类型推导出常量则改不动。
 */
export const DRAW_TOOL_MODES = ["draw", "line", "vibrato"] as const;
export const SELECT_TOOL_MODES = ["range", "block"] as const;
export const TOOL_MODES = ["select", ...DRAW_TOOL_MODES] as const;
export type PitchSnapUnit = "semitone" | "scale" | "midi_note";
export type ScaleHighlightMode = "always" | "off";
export type DragDirection = "free" | "x-only" | "y-only";
export type DrawDragDirection = "free" | "x-only";

/**
 * 拖动方向的**作用域**：三个工具各存一份方向（`select` / `draw` / `vibrato`）。
 *
 * 【为什么不是 `ToolMode`】直线与颤音共用同一份方向（`lineVibratoDragDirection`）：
 * 它们是同一条"起点 → 终点"手势，拆成两份只会让"在直线下调过、切到颤音又不算"
 * 成为新的困惑。因此这里没有 `line`。
 */
export const DRAG_DIRECTION_TOOLS = ["select", "draw", "vibrato"] as const;
export type DragDirectionTool = (typeof DRAG_DIRECTION_TOOLS)[number];
export type FadeCurveType = "linear" | "sine" | "exponential" | "logarithmic" | "scurve";

/**
 * 分割过渡的“淡化曲线”设置（新版 REAPER 形状/曲率模型）。
 *
 * - `"keep"`：分割后**保留原 Clip 的淡化曲线类型，不再修改**（默认值）；
 * - 其余取值与 `timeline/reaperFade.ts` 的 `FADE_PRESETS` 一一对应，
 *   写入边界淡变时同时应用该预设的默认曲率（淡入/淡出各自方向）。
 */
export type SplitTransitionCurveType =
    | "keep"
    | "linear"
    | "convexSlight"
    | "lateSlight"
    | "convexSharp"
    | "lateSharp"
    | "sSlight"
    | "sSharp";

/**
 * 兼容迁移：旧命名曲线（v3/早期 v4，淡化模型重构前）→ 新版预设 id。
 * 未知值一律回退为 "keep"（保留原曲线，不再强行改写）。
 * - linear → linear；exponential → lateSlight；logarithmic → convexSlight；
 * - sine / scurve → sSlight（与后端 legacy_curve_to_fade_spec 同语义）。
 */
export function normalizeSplitTransitionCurve(value: string): SplitTransitionCurveType {
    switch (value) {
        case "linear":
        case "convexSlight":
        case "lateSlight":
        case "convexSharp":
        case "lateSharp":
        case "sSlight":
        case "sSharp":
            return value;
        case "exponential":
            return "lateSlight";
        case "logarithmic":
            return "convexSlight";
        case "sine":
        case "scurve":
            return "sSlight";
        default:
            return "keep";
    }
}
export type TimeUnit = "barBeats" | "barDivisions" | "seconds" | "clock";
export type TimeUnitChoice = TimeUnit | "none";
// EditParam 是一个字符串，可以是 "pitch" 或声码器额外参数 ID（如 "breath_gain"、"hifigan_tension"）
// 具体可用值由后端 `get_processor_params` 动态返回
export type EditParam = string;
export type GridSize =
    | "1/1"
    | "1/2"
    | "1/4"
    | "1/8"
    | "1/16"
    | "1/32"
    | "1/64"
    | "1/1d"
    | "1/2d"
    | "1/4d"
    | "1/8d"
    | "1/16d"
    | "1/32d"
    | "1/64d"
    | "1/1t"
    | "1/2t"
    | "1/4t"
    | "1/8t"
    | "1/16t"
    | "1/32t"
    | "1/64t";

/**
 * 时间轴吸附/网格设置（对标 REAPER Snap/Grid Settings）。
 *
 * 该对象同时持久化到后端 UI 设置，并通过 Redux `session.timelineSnap` 全局共享。
 */
export interface TimelineSnapSettings {
    // ── Grid ──
    /** 显示背景网格线。 */
    gridVisible: boolean;
    /** 网格线最小像素间距。 */
    gridMinSpacingPx: number;
    /** 开启 Swing（摇摆）网格。 */
    swingEnabled: boolean;
    /** Swing 强度（0-100）。 */
    swingPercent: number;
    /** 调整 Swing 时自动按新 Swing 网格重新对齐现有 Clip。 */
    adjustClipsOnSwingChange: boolean;

    // ── Snap master ──
    /** 吸附总开关（工具栏按钮同步该值）。 */
    enabled: boolean;
    /** 鼠标距吸附目标的像素距离阈值。 */
    snapDistancePx: number;
    /** 吸附位置相对网格保留原偏移。 */
    snapRelativeToGrid: boolean;
    /**
     * 拖拽时显示吸附竖线高亮（同时标记吸附对象与被吸附对象的吸附处）。
     * 纯视觉开关，不影响吸附行为本身；默认开启。
     */
    snapHighlightEnabled: boolean;

    // ── Snap targets / objects matrix ──
    /** Clip 吸附到 选择/标记/光标。 */
    snapClipsToSelectionMarkersCursor: boolean;
    /** Clip 吸附到网格。 */
    snapClipsToGrid: boolean;
    /** 选区吸附到 选择/标记/光标。 */
    snapSelectionToSelectionMarkersCursor: boolean;
    /** 选区吸附到网格。 */
    snapSelectionToGrid: boolean;
    /** 光标吸附到 选择/标记/光标。 */
    snapCursorToSelectionMarkersCursor: boolean;
    /** 光标吸附到网格。 */
    snapCursorToGrid: boolean;

    // ── Grid snap behavior ──
    /** 吸附设置跟随网格显示状态。 */
    snapFollowsGridVisibility: boolean;
    /** 任意距离吸附网格（激进模式）。 */
    snapToGridAnyDistance: boolean;
    /** 使用独立于显示网格的吸附间距。 */
    useIndependentSnapSpacing: boolean;
    /** 独立吸附间距。 */
    snapSpacing: GridSize;
    /** 独立吸附间距的最小像素值。 */
    snapSpacingMinPx: number;

    // ── Clip & special interactions ──
    /** 其他 Clip 的起点/终点参与吸附。 */
    snapClipEdges: boolean;
    /** Clip 内容起始点（snap offset）参与吸附。 */
    snapClipSnapOffset: boolean;
    /** 允许吸附到其他轨道的媒体项。 */
    snapAcrossTracks: boolean;
    /** 允许跨多少条轨道吸附（0 = 仅本轨）。 */
    snapTrackDistance: number;
    /** 剃刀/分割边缘吸附。 */
    snapRazorEdits: boolean;

    // ── Advanced ──
    /** 吸附到工程采样率（sample accurate）。 */
    snapToProjectSampleRate: boolean;
    /** Clip 边缘吸附到源素材首尾（循环节吸附）。 */
    snapClipsToSourceMedia: boolean;
    /** 强制选区为网格倍数。 */
    forceSelectionsToMultiples: boolean;
    /** 强制选区倍数网格。 */
    selectionMultiple: GridSize;
    /** 双击 MIDI Clip 主体是否打开 MIDI 编辑器。 */
    doubleClickMidiClipOpensEditor: boolean;
    /** 参数编辑器是否绘制只读 MIDI 音符层。 */
    showMidiNotesInParamEditor: boolean;
    /** MIDI 音高吸附范围。 */
    midiPitchSnapScope: "clip" | "root" | "reference";
}

export interface TrackInfo {
    id: string;
    /** 轨道来源：宿主轨或插件自有轨。 */
    trackOrigin?: "host" | "local";
    name: string;
    parentId?: string | null;
    depth?: number;
    childTrackIds?: string[];
    muted: boolean;
    solo: boolean;
    volume: number;

    composeEnabled: boolean;
    pitchAnalysisAlgo: string;
    /** 轨道主题色，hex 字符串，如 "#4f8ef7" */
    color?: string;
}

export interface TrackMeterInfo {
    peakLinear: number;
    maxPeakLinear: number;
    clipped: boolean;
}

export interface SilenceDetectSettings {
    method: "rms" | "peak" | "note_blocks";
    thresholdDb: number;
    adaptive: boolean;
    minSilenceMs: number;
    minSoundMs: number;
    paddingMs: number;
    cutFadeMs: number;
    action: "close" | "keep" | "split";
    deleteSilentClips: boolean;
    syncAllTakes: boolean;
}

/** 静音检测参数的默认值（双击参数行重置的基准；与后端 config 的
 * SilenceDetectSettings::default 保持一致）。 */
export const SILENCE_DETECT_DEFAULTS: SilenceDetectSettings = {
    method: "rms",
    thresholdDb: -50,
    adaptive: false,
    minSilenceMs: 120,
    minSoundMs: 0,
    paddingMs: 10,
    cutFadeMs: 5,
    action: "close",
    deleteSilentClips: true,
    syncAllTakes: false,
};

export interface ClipTakeInfo {
    id: string;
    name: string;
    gain: number;
    sourcePath?: string;
    sourcePathRelative?: string;
    durationSec?: number;
    durationFrames?: number;
    sourceSampleRate?: number;
    sourceStartSec: number;
    sourceEndSec: number;
    playbackRate: number;
    reversed: boolean;
    loopEnabled: boolean;
    /** 声道模式：0..=4 对齐 REAPER CHANMODE（0 正常 / 1 交换 / 2 混合 / 3 仅左 / 4 仅右）。 */
    channelMode: number;
    /** 源文件声道数（未知时缺省，由波形峰值头兜底）。 */
    sourceChannels?: number;
    midiNoteData?: MidiNoteEvent[];
    midiFillGaps?: boolean;
    midiTakeNoteData?: MidiNoteEvent[];
    midiTakeNoteCount?: number;
    midiTakeLengthSec?: number;
    midiContentKind?: "midi_take" | "pitch_reference";
    /** 音高来源的**派生规则**（与内容种类正交）。`null` = 不是来源。 */
    midiPitchSource?: MidiPitchSourceState | null;
    /** 「取自 MIDI 片段」的出处；`null` = 音高线来自本 take 自己的音符。 */
    midiPitchReference?: MidiPitchReferenceInfo | null;
    midiPreviewEnabled?: boolean;
    midiPreviewGainDb?: number;
    /** MIDI 内容哈希（lite 载荷也携带；编辑器判断缓存是否失效用）。 */
    midiTakeContentHash?: string;
    /** MIDI 内容的源文件路径（仅文件导入的片段有值；供「按轨道拆分」重读）。 */
    midiSourcePath?: string;
    /** 源域音节区间；显示时再按裁切 / 速率 / 倒放 / Loop 投影。 */
    syllableSpansSec?: Array<{
        startSec: number;
        endSec: number;
        note?: number | null;
        eventId?: string;
    }>;
    /** 与音节区间平行的代表 MIDI 音符。 */
    syllableNotes?: Array<number | null>;
    /** 全源事件身份；不随 Clip 裁切变化。 */
    syllableEventIds?: string[];
    /** 分析实际覆盖的源窗口。 */
    syllableAnalysisWindowSec?: [number, number];
    /** GAME 全源分段基线；音节分析为空时作为基块来源。 */
    gameBlockBaseline?: {
        revision?: number;
        algorithm?: string;
        algorithmVersion?: number;
        sourceSpansSec?: Array<{
            startSec: number;
            endSec: number;
            note?: number | null;
            eventId?: string;
        }>;
        analyzedWindowSec?: [number, number];
    };
    /**
     * 宿主的非线性拉伸标记（REAPER stretch markers）。非空 ⇒ 该 take 的源时间映射
     * 不是直线，插件不渲染它（见 `clipHasNonlinearStretch`）。
     */
    stretchMarkers?: unknown[];
    /** Take 级包络（VOLENV/PANENV/MUTEENV）。插件不渲染 take 包络。 */
    envelopes?: unknown;
}

export interface ClipInfo {
    id: string;
    /** 片段来源：宿主音频/MIDI 或插件自有音频/MIDI。 */
    origin?: "host_audio" | "host_midi" | "local_audio" | "local_midi";
    trackId: string;
    name: string;
    startSec: number;
    lengthSec: number;
    color: "blue" | "violet" | "emerald" | "amber" | "cyan";
    /** 全部 take 元数据；active take 的媒体字段同时平铺在 ClipInfo 上。 */
    takes?: ClipTakeInfo[];
    activeTakeId?: string;
    sourcePath?: string;
    sourcePathRelative?: string;
    durationSec?: number;
    durationFrames?: number; // 精确frame总数
    sourceSampleRate?: number; // 源文件采样率
    /** Take 级增益（active take 投影；take 属性面板编辑它）。 */
    gain: number;
    /** Item 级增益（时间轴旋钮编辑它；REAPER 的 `D_VOL`）。缺省按 1.0。 */
    clip_gain?: number;
    muted: boolean;
    /** When set, this clip belongs to a group of clips sharing the same UUID. */
    groupId?: string;
    sourceStartSec: number;
    sourceEndSec: number;
    playbackRate: number;
    /** Clip 级播放倍率；playbackRate = clipPlaybackRate × activeTake.playbackRate。 */
    clipPlaybackRate?: number;
    reversed: boolean;
    /** 声道模式（active take 投影）：0..=4 对齐 REAPER CHANMODE。 */
    channelMode: number;
    /** 源文件声道数（active take 投影；未知时缺省）。 */
    sourceChannels?: number;
    /** Loop（循环源）：延伸超出源媒体区间时按周期回绕产生循环内容。 */
    loopEnabled: boolean;
    /** 宿主给出的 Loop 周期（秒）；缺省按媒体时长推断。 */
    loopPeriodSec?: number | null;
    /**
     * 宿主媒体状态（仅插件模式；见 `features/ara/hostAudio.hostMediaState`）。
     * 缺省 = 独立 App 或旧后端，按 `sourcePath` 推断。
     */
    hostMedia?: string;
    /**
     * `hostMedia === "unavailable"` 时的原因码（见 `hostAudio.hostMediaReason`）。
     * 缺省 = 后端未给或原因未知，调用方退回通用文案。
     */
    hostMediaReason?: string;
    /**
     * 吸附偏移（秒）：相对 Clip 起点的偏移，默认 0。与倒放无关 ——
     * 倒放时它依然表示"距 Clip 起点偏移 X"的位置（对标 REAPER/VEGAS
     * 的 item snap offset）。作为其他拖拽的吸附目标参与匹配；
     * Clip 被拉伸时按长度比例同步缩放。
     */
    snapOffsetSec: number;
    fadeInSec: number;
    /** 插件只读宿主轴，不作为本地可编辑/可烘焙fade。 */
    hostFades?: import("../../types/api").HostFadeMetadata;
    fadeOutSec: number;
    /** 淡入形状：REAPER 浮点形状 id（整数 0..6 七预设；小数变体透传）。 */
    fadeInShape: number;
    /** 淡出形状（语义同 fadeInShape）。 */
    fadeOutShape: number;
    /** 淡入曲率（REAPER D_FADEINDIR），范围 [-1, 1]。 */
    fadeInDir: number;
    /** 淡出曲率（REAPER D_FADEOUTDIR），范围 [-1, 1]。 */
    fadeOutDir: number;
    /**
     * 淡入 S 轴（REAPER ≥7.81 `D_FADEINDIR2_NEW`），范围 [-1, 1]；缺省 = 0。
     *
     * 只对 continuous 宿主有意义：它的曲线由 `(curvature, S)` 两轴共同决定，
     * 一维投影解不出正确的点（见 `solveNearestCurveAxes`）。legacy 宿主与独立 App
     * 恒为 0（没有这根轴）。与 `autoFadeInSec` 同属"可选、缺省即中性值"。
     */
    fadeInS?: number;
    /** 淡出 S 轴（语义同 fadeInS）。 */
    fadeOutS?: number;
    /** 自动交叉淡化长度（秒），与手动 fade（fadeInSec/fadeOutSec）分离存储。 */
    autoFadeInSec?: number;
    autoFadeOutSec?: number;
    formantMorph?: ClipFormantMorph;
    midiNoteCount?: number;
    midiNoteData?: MidiNoteEvent[];
    midiFillGaps?: boolean;
    midiTakeNoteData?: MidiNoteEvent[];
    midiTakeNoteCount?: number;
    midiTakeLengthSec?: number;
    midiContentKind?: "midi_take" | "pitch_reference";
    /** 音高来源的**派生规则**（与内容种类正交）。`null` = 不是来源。 */
    midiPitchSource?: MidiPitchSourceState | null;
    /** 「取自 MIDI 片段」的出处；`null` = 音高线来自本 take 自己的音符。 */
    midiPitchReference?: MidiPitchReferenceInfo | null;
    midiPreviewEnabled?: boolean;
    midiPreviewGainDb?: number;
    /** MIDI 内容哈希（lite 载荷也携带；编辑器判断缓存是否失效用）。 */
    midiTakeContentHash?: string;
    /** MIDI 内容的源文件路径（仅文件导入的片段有值；供「按轨道拆分」重读）。 */
    midiSourcePath?: string;
    /** 当前 Take 的源域音节区间（主投影字段的镜像）。 */
    syllableSpansSec?: Array<{
        startSec: number;
        endSec: number;
        note?: number | null;
        eventId?: string;
    }>;
    syllableNotes?: Array<number | null>;
    syllableEventIds?: string[];
    syllableAnalysisWindowSec?: [number, number];
    /** 当前 Take 的 GAME 全源分段基线（主投影字段的镜像）。 */
    gameBlockBaseline?: {
        revision?: number;
        algorithm?: string;
        algorithmVersion?: number;
        sourceSpansSec?: Array<{
            startSec: number;
            endSec: number;
            note?: number | null;
            eventId?: string;
        }>;
        analyzedWindowSec?: [number, number];
    };
}

export interface ClipFormantMorph {
    enabled: boolean;
    targetF1Hz: number;
    targetF2Hz: number;
    strength: number;
}

/**
 * Clip 源共振峰分析状态（供共振峰工具窗口的"源点 → 目标点"可视化）。
 * 数据来自 analyze_clip_formants 命令，与 clipFormantStatus 平行存储。
 */
export interface ClipFormantAnalysisState {
    status: "loading" | "ready" | "failed";
    /** 统计源 F1（检出帧中位数，Hz；无检出为 0） */
    sourceF1Hz: number;
    /** 统计源 F2（Hz；无检出为 0） */
    sourceF2Hz: number;
    /** 稀疏轨迹 [t_norm, f1_hz, f2_hz] */
    track: Array<[number, number, number]>;
    /** 检出候选的分析帧占比 [0,1] */
    voicedRatio: number;
    /** 诊断消息："source_too_short" / "no_voiced_frames" */
    message: string | null;
}

export type WaveformPreview = number[] | { l: number[]; r: number[] };

/**
 * Clip 头部展示名：
 * - 多 Take 时显示 active take 名称与序号（VEGAS 风格：`name (n / count)`）；
 * - 单 Take 时只显示名称，不暴露 Take 计数。
 */
export function clipDisplayName(clip: {
    name: string;
    takes?: Array<{ id: string; name: string }>;
    activeTakeId?: string;
}): string {
    const takes = clip.takes ?? [];
    if (takes.length <= 1) return clip.name;
    const index = Math.max(
        0,
        takes.findIndex((take) => take.id === clip.activeTakeId),
    );
    const take = takes[index];
    const takeName = take?.name || clip.name;
    return `${takeName} (${index + 1} / ${takes.length})`;
}

/** 当前可编辑的名称（改名输入框的预填值）。
 *
 * 路由规则与 commitTrackLaneRename 一致：多 Take（>1）时编辑 active take
 * 名；单 Take / 无 takes 时展示名与提交目标都是容器 name —— 预填必须跟随
 * 提交目标，否则"多 take 删到剩 1 个"后预填残留 take 名、提交却写容器名，
 * 用户会看到"名字没变"。 */
export function activeClipTakeName(clip: {
    name: string;
    takes?: Array<{ id: string; name: string }>;
    activeTakeId?: string;
}): string {
    const takes = clip.takes ?? [];
    if (takes.length <= 1) return clip.name;
    const activeTake = takes.find((take) => take.id === clip.activeTakeId) ?? takes[0];
    return activeTake?.name || clip.name;
}

/**
 * Clip 浮标的**名称行**：只给名字，**永不**给路径。
 *
 * 【为什么不能用 `clip.sourcePath` 当名称】ARA 插件里它是物化后的私有 PCM 绝对路径
 * （`…\pcm\<namespace>\sources\source-<hash>.wav`），独立 App 里是完整源路径 ——
 * 两者都是实现细节。此前浮标写的是 `clip.sourcePath ?? displayName`，于是悬停一个
 * 片段看到的是一长串路径，用户报障"名称太过冗长"。
 *
 * 【是取法错了，不是数据错了】`clip.name` 本来就是短的：插件里是宿主 take 名，
 * 独立 App 里是导入时从文件名取的主名。
 *
 * 【兜底也绝不回落到完整路径】名字为空时用源文件的 basename（仍是一个短标识）；
 * 再没有就返回空串 —— 浮标因此不显示，而不是显示一串噪声。
 */
export function clipTooltipTitle(clip: {
    name: string;
    takes?: Array<{ id: string; name: string }>;
    activeTakeId?: string;
    sourcePath?: string | null;
}): string {
    const display = clipDisplayName(clip).trim();
    if (display !== "") return display;
    const path = typeof clip.sourcePath === "string" ? clip.sourcePath.trim() : "";
    if (path === "") return "";
    return path.split(/[\\/]/).pop() ?? "";
}

/** active take（缺 `activeTakeId` 时退回第一个；无 take 时 `undefined`）。 */
function activeTake<T extends { id: string }>(clip: {
    takes?: T[];
    activeTakeId?: string;
}): T | undefined {
    const takes = clip.takes ?? [];
    return takes.find((take) => take.id === clip.activeTakeId) ?? takes[0];
}

/**
 * 该 clip 的 active take 是否带**非线性拉伸标记**（REAPER stretch markers）。
 *
 * 【为什么前端要判它】插件读到 marker 却从不物化（`SourceTimeMap::piecewise` 已就绪，
 * 但只有 `linear` 被构造过），因此源时间映射不是直线时插件**渲染不出正确内容**，
 * 分割/拖边也一律被后端拒绝。后端会给一条明确错误，但"点了才报错"不如"事先说清楚"。
 * 这里只做**只读展示**判据：UI 据此提示"非线性拉伸暂不支持"。
 */
export function clipHasNonlinearStretch(clip: {
    takes?: Array<{ id: string; stretchMarkers?: unknown[] }>;
    activeTakeId?: string;
}): boolean {
    const take = activeTake(clip);
    return Array.isArray(take?.stretchMarkers) && take.stretchMarkers.length > 0;
}

/** 该 clip 的 active take 是否带 take 级包络（VOLENV/PANENV/MUTEENV）。 */
export function clipHasTakeEnvelope(clip: {
    takes?: Array<{ id: string; envelopes?: unknown }>;
    activeTakeId?: string;
}): boolean {
    return activeTake(clip)?.envelopes != null;
}

export interface MidiNoteEvent {
    startSec: number;
    endSec: number;
    note: number;
    velocity: number;
    channel: number;
    muted?: boolean;
    releaseVelocity?: number;
}

export interface LinkedParamCurves {
    framePeriodMs: number;
    pitchEdit: number[];
    tensionEdit: number[];
    extraCurves: Record<string, number[]>;
}

export type ClipTemplate = Partial<Omit<ClipInfo, "id" | "color" | "groupId">> & {
    trackId: string;
    name: string;
    startSec: number;
    lengthSec: number;
    sourceClipId?: string;
    waveformPreview?: WaveformPreview;
    linkedParams?: LinkedParamCurves;
};
