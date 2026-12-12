// 时间线载荷 → 补丁的**规约层**：`applyTimelineState` 的唯一入口形状。
//
// 【为什么需要它】`applyTimelineState` 曾经直接铺载荷字段：
// `applyTimelineTracksOnly(state, timeline)` 里一句
// `timeline.tracks.map(...)` 就假定「每一次载荷都是全量时间线」。
// 而后端（以及插件宿主）至少有四种形状：全量 / 瘦身 / 派生 / 宿主差量。
// 形状一不对，整个 reduce 抛异常 —— 抛在 Immer 的 `produce` 内部，
// 连「手势深度减一」那一步也一起作废，于是会话永久停在深度 1、所有快照被无限推迟，
// 时间轴再也不更新。用户看到的是「整个程序死掉了」。
//
// 【本模块的契约】
//   1. **缺字段 = 不动**。没有 `tracks` 就保留现有轨道，而不是 `undefined.map`。
//   2. **形状不对 = 整份丢弃**。绝不半铺 —— 半铺（轨道换了、片段没换）比不铺更难查。
//   3. **`force` 的语义收窄为「跳过手势闸门」**，不再兼任「跳过一切校验」。
//
// 这三条让「字段缺失」从**异常**变成**合法状态**，这是崩溃唯一的根治点：
// 只加 try/catch 能让这一次不崩，下一次换一个字段缺失就会以另一种形式复发。
import type { ProjectMeta, TimelineClip, TimelineState, TimelineTrack } from "../../../types/api";
import { readPayloadRevision } from "../gestureSession";

/**
 * 一份时间线载荷被规约之后的形状：**只描述「哪些字段变了」**。
 *
 * 所有字段都是可选的；`undefined` 表示「这次载荷没有提到它，保持原值」。
 */
export interface TimelinePatch {
    readonly tracks?: TimelineTrack[];
    readonly clips?: TimelineClip[];
    /**
     * 本次 `clips` 的**作用域**：只描述这些 id，其余片段保持原值。
     *
     * 缺省 = 全量（整份替换，与旧行为逐位相同）。有值时调用方必须**按 id 合并**
     * 而不是整份替换 —— 否则一次「改两条片段」的回包会把工程里其余片段全删掉。
     */
    readonly scopeClipIds?: string[];
    readonly selectedTrackId?: string | null;
    readonly selectedClipId?: string | null;
    readonly bpm?: number;
    readonly playheadSec?: number;
    readonly projectSec?: number;
    readonly project?: ProjectMeta;
    /** 只在**确实带回**字符串时存在（撤销/重做跨过记事本编辑时才带）。 */
    readonly notesMarkdown?: string;
    /** 原样透传给 `fromBackendTempoMap`；缺省 = 不动 Tempo Map。 */
    readonly tempoMap?: unknown;
    readonly disabledGroupIds?: string[];
    /** 载荷版本号；`null` = 旧后端 / 合成载荷。 */
    readonly revision: number | null;
    /**
     * 参数模型版本；`null` = 旧后端没有这个字段。
     *
     * 与 revision 分开：revision 每个回包都推进，paramsRevision 只在参数/几何
     * 真的变化时推进。前端只按后者决定是否重取参数窗口。
     */
    readonly paramsRevision: number | null;
}

function isRecord(value: unknown): value is Record<string, unknown> {
    return typeof value === "object" && value !== null && !Array.isArray(value);
}

function has(payload: Record<string, unknown>, key: string): boolean {
    return Object.prototype.hasOwnProperty.call(payload, key);
}

/**
 * 把任意后端载荷规约成补丁。
 *
 * @returns 无法识别时返回 `null`（调用方必须整份丢弃并记 warn）。
 */
export function readTimelinePatch(payload: unknown): TimelinePatch | null {
    if (!isRecord(payload)) return null;

    const patch: {
        -readonly [K in keyof TimelinePatch]: TimelinePatch[K];
    } = { revision: readPayloadRevision(payload), paramsRevision: null };

    // 两个**集合**字段是整份铺或整份丢的：它们的形状错了就没有「部分可用」的解读。
    if (has(payload, "tracks")) {
        if (!Array.isArray(payload.tracks)) return null;
        patch.tracks = payload.tracks as TimelineTrack[];
    }
    if (has(payload, "clips")) {
        if (!Array.isArray(payload.clips)) return null;
        patch.clips = payload.clips as TimelineClip[];
    }
    if (has(payload, "scope_clip_ids")) {
        /*
         * 形状不对**不整份丢弃**：作用域是一个「缩小范围」的提示，坏掉时退回
         * 全量语义是安全的（最坏情况是多刷几条片段），而丢掉整份载荷会让这次
         * 编辑在界面上消失。
         */
        if (Array.isArray(payload.scope_clip_ids)) {
            patch.scopeClipIds = payload.scope_clip_ids.filter(
                (id): id is string => typeof id === "string",
            );
        }
    }

    // 标量字段：类型不对只当作「没提到」，不让一个坏字段毁掉整份载荷
    // （它们没有「半铺」风险 —— 最多是这一项停在旧值）。
    const trackId = payload.selected_track_id;
    if (typeof trackId === "string" || trackId === null) patch.selectedTrackId = trackId;
    const clipId = payload.selected_clip_id;
    if (typeof clipId === "string" || clipId === null) patch.selectedClipId = clipId;

    const bpm = payload.bpm;
    if (typeof bpm === "number" && Number.isFinite(bpm)) patch.bpm = bpm;
    const playhead = payload.playhead_sec;
    if (typeof playhead === "number" && Number.isFinite(playhead)) patch.playheadSec = playhead;
    const projectSec = payload.project_sec;
    if (typeof projectSec === "number" && Number.isFinite(projectSec)) {
        patch.projectSec = projectSec;
    }

    if (isRecord(payload.project)) patch.project = payload.project as unknown as ProjectMeta;
    if (typeof payload.notes_markdown === "string") {
        patch.notesMarkdown = payload.notes_markdown;
    }
    if (has(payload, "tempo_map")) patch.tempoMap = payload.tempo_map;
    if (Array.isArray(payload.disabled_group_ids)) {
        patch.disabledGroupIds = payload.disabled_group_ids.filter(
            (id): id is string => typeof id === "string",
        );
    }

    const paramsRevision = payload.params_revision;
    patch.paramsRevision =
        typeof paramsRevision === "number" && Number.isFinite(paramsRevision)
            ? paramsRevision
            : null;

    return patch;
}

/**
 * 补丁是否描述了**任何**时间线内容（供「空载荷」诊断用）。
 *
 * 一份只有 `revision` 的载荷是合法的（例如只确认版本号），
 * 但它不该让调用方以为时间线变了。
 */
export function isTimelinePatchEmpty(patch: TimelinePatch): boolean {
    return (
        patch.tracks === undefined &&
        patch.clips === undefined &&
        patch.scopeClipIds === undefined &&
        patch.selectedTrackId === undefined &&
        patch.selectedClipId === undefined &&
        patch.bpm === undefined &&
        patch.playheadSec === undefined &&
        patch.projectSec === undefined &&
        patch.project === undefined &&
        patch.notesMarkdown === undefined &&
        patch.tempoMap === undefined &&
        patch.disabledGroupIds === undefined
    );
}

/** 便捷读法：把一份载荷规约成补丁，或就地报告它为什么不可用。 */
export function describeRejectedPayload(payload: unknown): string {
    if (payload == null) return "payload is null";
    if (typeof payload !== "object") return `payload is ${typeof payload}`;
    if (Array.isArray(payload)) return "payload is an array";
    const record = payload as Record<string, unknown>;
    if (has(record, "tracks") && !Array.isArray(record.tracks)) return "tracks is not an array";
    if (has(record, "clips") && !Array.isArray(record.clips)) return "clips is not an array";
    return "unknown shape";
}

/** 类型别名：`TimelineState` 仍可作为「全量载荷」的静态形状使用。 */
export type FullTimelinePayload = TimelineState;
