/**
 * 参数块合成（Rust `param_blocks::compose` 的预览端口）。
 *
 * 【职责】base 衬底、用户覆盖、优先级、重叠消解、过渡、视图校验。
 * 【约束】不持久化任何结果；同一输入必须得到同一输出。
 *
 * 【base 是衬底，不是“命中即整段删除”】基块永远参与合成，用户块只覆盖它实际
 * 投影到的帧区间。从基块派生的用户块额外携带 `baseCover`，用来表达“我替代了
 * 哪一段基块”：即使可见几何被缩短，被替代的部分也保持空白，而不是重新露出基块。
 */

import {
    analysisWindowStatus,
    audibleSourceWindow,
    baseSourceSpansForClip,
    projectTakeSpan,
    projectTakeSpanPart,
    projectionForClip,
    splitLoopTakeSpanParts,
    sourceAtProjectedFrame,
    sourceNoteEventId,
    toFrame,
    type ClipProjection,
    type ParamBlockSourceClip,
} from "./paramBlockProjection";
import { flattenGroupChildren, groupCommonValue, groupLeafMembers } from "./paramBlockTypes";
import { narrowBaseCoverToMembers } from "./paramBlockBaseCover";
import { paramBlockStructureToken } from "./paramBlockStructureToken";
import { compareClipRenderOrder } from "../timeline/trackOverlap";
import type {
    BaseCover,
    ParamBlockEditSet,
    ParamBlockView,
    ProjectedBlockKind,
    ProjectedMember,
    ProjectedParamBlock,
    RootSpan,
    TakeSpan,
    UserParamBlock,
} from "./paramBlockTypes";

const EPS = 1e-9;
/** Source-domain intersections use the Rust parity tolerance. */
const SOURCE_EPS = 1e-12;
const ANCHOR_TOLERANCE_SEC = 0.005;
const ANCHOR_OVERLAP_RATIO = 0.5;

interface Candidate {
    readonly id: string;
    readonly userBlockId?: string;
    readonly start: number;
    readonly end: number;
    readonly kind: ProjectedBlockKind;
    readonly members: ProjectedMember[];
    readonly value?: number | null;
    readonly transitionWidthSec?: number;
    readonly rate: number;
    readonly sourceNote?: number | null;
    readonly cutStart?: boolean;
    readonly cutEnd?: boolean;
    readonly sourceKey?: string;
    readonly sourceEventId?: string;
    readonly priority: number;
    readonly seq: number;
    readonly zOrder: number;
    readonly baseCover?: BaseCover;
}

/**
 * 稳定 id 比较器：**唯一的** id 排序口径。
 *
 * 【为什么不是 `a.id.localeCompare(b.id)`】排序比较器在 4000 个候选块上被调用
 * 约 5 万次，而 `String.prototype.localeCompare` 每次都走一遍默认排序规则
 * （实测 4.7 ms / 次排序，占单次合成的 13 %）。`Intl.Collator` 实例复用后是
 * 2.9 ms，**排序结果逐项相同** —— 换成一个"更快的排序"（序号比较）会在大小写
 * 混排的 id 上改变顺序，而那个顺序决定重叠块谁被裁剪，属于不可见的语义漂移。
 */
const idCollator = new Intl.Collator();

function compareId(a: string, b: string): number {
    return idCollator.compare(a, b);
}

function hash(text: string): string {
    let left = 0x811c9dc5;
    let right = 0x9e3779b9;
    for (let index = 0; index < text.length; index += 1) {
        left = Math.imul(left ^ text.charCodeAt(index), 0x01000193);
        right = Math.imul(right ^ text.charCodeAt(index), 0x85ebca6b);
    }
    return `${(left >>> 0).toString(16)}${(right >>> 0).toString(16)}`;
}

function candidateSourceKey(candidate: Candidate): string | undefined {
    if (candidate.sourceKey !== undefined) return candidate.sourceKey;
    const first = candidate.members[0];
    return first === undefined ? undefined : `${first.clipId}|${first.takeId}|${first.cycle}`;
}

function memberOf(
    span: TakeSpan,
    interval: {
        startFrame: number;
        endFrameExclusive: number;
        cycle: number;
        cutStart: boolean;
        cutEnd: boolean;
    },
    projection: ClipProjection,
    framePeriodMs: number,
): ProjectedMember {
    const frameSourceStartSec =
        sourceAtProjectedFrame(projection, interval.startFrame, interval.cycle, framePeriodMs) ??
        span.sourceStartSec;
    const frameSourceEndSec =
        sourceAtProjectedFrame(
            projection,
            interval.endFrameExclusive,
            interval.cycle,
            framePeriodMs,
        ) ?? span.sourceEndSec;
    return {
        clipId: span.clipId,
        takeId: span.takeId,
        cycle: span.cycle,
        sourceStartSec: span.sourceStartSec,
        sourceEndSec: span.sourceEndSec,
        ...(span.syllableId === undefined ? {} : { syllableId: span.syllableId }),
        label: span.label,
        startFrame: interval.startFrame,
        endFrameExclusive: interval.endFrameExclusive,
        frameSourceStartSec,
        frameSourceEndSec,
        visibleSourceStartSec: Math.min(frameSourceStartSec, frameSourceEndSec),
        visibleSourceEndSec: Math.max(frameSourceStartSec, frameSourceEndSec),
        cutStart: interval.cutStart,
        cutEnd: interval.cutEnd,
    };
}

function baseCandidates(
    clips: readonly ParamBlockSourceClip[],
    framePeriodMs: number,
): Candidate[] {
    const out: Candidate[] = [];
    clips.forEach((clip, zOrder) => {
        const analysis = baseSourceSpansForClip(clip);
        if (analysis === null) return;
        const projection = projectionForClip(clip);
        const sorted = analysis.spans
            .filter(
                (span) =>
                    span.endSec > span.startSec &&
                    Number.isFinite(span.startSec) &&
                    Number.isFinite(span.endSec),
            )
            .slice()
            .sort((a, b) => a.startSec - b.startSec || a.endSec - b.endSec);
        const normalized: Array<{ startSec: number; endSec: number; note?: number | null }> = [];
        for (const span of sorted) {
            const last = normalized[normalized.length - 1];
            const next = { ...span };
            // Keep the earlier (left-cut) span and trim only the overlap from
            // the later one. Dropping the narrower span hides the Clip edge.
            if (last !== undefined && next.startSec < last.endSec - EPS) {
                next.startSec = last.endSec;
            }
            if (next.endSec > next.startSec + EPS) normalized.push(next);
        }
        normalized.forEach((span, index) => {
            const eventId = sourceNoteEventId(span);
            const identity = `span:${projection.takeId}:${eventId}`;
            const baseSpan: TakeSpan = {
                clipId: clip.id,
                takeId: projection.takeId,
                cycle: 0,
                sourceStartSec: span.startSec,
                sourceEndSec: span.endSec,
                syllableId: identity,
                label: analysis.label,
            };
            const parts = splitLoopTakeSpanParts(projection, baseSpan);
            parts.forEach((part, partIndex) => {
                const cycleSpan: TakeSpan = {
                    ...part.span,
                    syllableId: parts.length > 1 ? `${identity}:part${partIndex}` : identity,
                };
                for (const interval of projectTakeSpanPart(
                    projection,
                    { ...part, span: cycleSpan },
                    framePeriodMs,
                    cycleSpan.cycle,
                )) {
                    if (interval.cycle < cycleSpan.cycle) continue;
                    const intervalSpan: TakeSpan = { ...cycleSpan, cycle: interval.cycle };
                    out.push({
                        id: `base:${hash(`${clip.id}|${projection.takeId}|${interval.cycle}|${Math.round(intervalSpan.sourceStartSec * 1000)}|${Math.round(intervalSpan.sourceEndSec * 1000)}|${intervalSpan.label}`)}`,
                        start: interval.startFrame,
                        end: interval.endFrameExclusive,
                        kind: "base",
                        members: [memberOf(intervalSpan, interval, projection, framePeriodMs)],
                        value: null,
                        rate: projection.rate,
                        sourceNote: span.note ?? clip.syllableNotes?.[index] ?? null,
                        cutStart: interval.cutStart,
                        cutEnd: interval.cutEnd,
                        sourceKey: `${clip.id}|${projection.takeId}|${interval.cycle}`,
                        sourceEventId: eventId,
                        priority: 1,
                        seq: 0,
                        zOrder,
                        baseCover: { spans: [intervalSpan], full: true },
                    });
                }
            });
        });
    });
    return out;
}

function projectTakeMembers(
    clips: readonly ParamBlockSourceClip[],
    id: string,
    members: readonly TakeSpan[],
    kind: ProjectedBlockKind,
    value: number | null | undefined,
    transitionWidthSec: number | undefined,
    manual: boolean,
    createdSeq: number,
    baseCover: BaseCover | undefined,
    framePeriodMs: number,
): { candidates: Candidate[]; orphan: number } {
    let orphan = 0;
    const projected: Array<{ start: number; end: number; member: ProjectedMember; rate: number }> =
        [];
    for (const member of members) {
        const clip = clips.find((item) => item.id === member.clipId);
        if (clip === undefined) {
            orphan += 1;
            continue;
        }
        const projection = projectionForClip(clip);
        const parts = splitLoopTakeSpanParts(projection, member);
        let matched = false;
        for (const part of parts) {
            for (const interval of projectTakeSpanPart(projection, part, framePeriodMs)) {
                /*
                 * 用户成员是**周期特定**的：cycle=N 的成员只画第 N 个周期。
                 * 基块不同：一个 syllable span 在每个循环周期都出现，所以
                 * baseCandidates 用 `interval.cycle < cycleSpan.cycle` 收集
                 * 后续周期；用户块必须精确匹配，否则一个 cycle=0 的成员会
                 * 覆盖整段 Loop，后面的基块被错误吞掉。
                 */
                if (interval.cycle !== part.span.cycle) continue;
                matched = true;
                projected.push({
                    start: interval.startFrame,
                    end: interval.endFrameExclusive,
                    member: memberOf(part.span, interval, projection, framePeriodMs),
                    rate: projection.rate,
                });
            }
        }
        if (!matched) orphan += 1;
    }
    if (projected.length === 0) return { candidates: [], orphan };
    projected.sort((a, b) => a.start - b.start || a.end - b.end);
    const runs: Array<{ start: number; end: number; members: ProjectedMember[]; rate: number }> =
        [];
    for (const item of projected) {
        const last = runs[runs.length - 1];
        if (last !== undefined && item.start <= last.end) {
            last.end = Math.max(last.end, item.end);
            last.members.push(item.member);
        } else {
            runs.push({
                start: item.start,
                end: item.end,
                members: [item.member],
                rate: item.rate,
            });
        }
    }
    return {
        candidates: runs.map((run, index) => {
            /*
             * 每个 run 只继承与自身成员相交的那部分 baseCover。否则一个
             * 多 run / Loop 块会把整份父 cover 复制到每个 run，编辑一个 run
             * 就抑制整段基块。
             */
            const runCover = narrowBaseCoverToMembers(
                baseCover,
                run.members.map((member) => ({
                    clipId: member.clipId,
                    takeId: member.takeId,
                    cycle: member.cycle,
                    sourceStartSec: member.visibleSourceStartSec,
                    sourceEndSec: member.visibleSourceEndSec,
                })),
            );
            return {
                id: runs.length === 1 ? id : `${id}:${index}`,
                userBlockId: id,
                start: run.start,
                end: run.end,
                kind,
                members: run.members,
                value,
                transitionWidthSec,
                rate: run.rate,
                sourceKey:
                    run.members.length === 1
                        ? run.members[0].clipId +
                          "|" +
                          run.members[0].takeId +
                          "|" +
                          run.members[0].cycle
                        : undefined,
                sourceNote: null,
                priority: manual ? 4 : 3,
                seq: createdSeq,
                zOrder: 0,
                ...(runCover === undefined ? {} : { baseCover: runCover }),
            };
        }),
        orphan,
    };
}

function projectGroupBlock(
    clips: readonly ParamBlockSourceClip[],
    block: UserParamBlock,
    children: readonly UserParamBlock[],
    framePeriodMs: number,
): { candidates: Candidate[]; orphan: number } {
    const leaves = flattenGroupChildren(block);
    const manual = block.manual === true || leaves.some((child) => child.manual === true);
    const value = block.value ?? groupCommonValue(block);
    const transitionWidthSec =
        block.transitionOutSec ?? children[children.length - 1]?.transitionOutSec;
    const hasRoot = leaves.some((child) => child.geometry.kind === "root");
    if (hasRoot) {
        const spans = leaves
            .map((child) => (child.geometry.kind === "root" ? child.geometry.span : null))
            .filter((span): span is RootSpan => span !== null);
        if (spans.length === 0) return { candidates: [], orphan: 0 };
        /*
         * 根块组必须按每个 child 生成独立 run，不能用一个 min..max 包围盒：
         * 子块之间的空隙属于基块 / 空白，不能被组偷偷填满。
         */
        const runs = spans
            .map((span) => ({
                start: toFrame(span.startSec, framePeriodMs),
                end: toFrame(span.endSec, framePeriodMs),
            }))
            .filter((run) => run.end > run.start)
            .sort((a, b) => a.start - b.start || a.end - b.end);
        if (runs.length === 0) return { candidates: [], orphan: 0 };
        return {
            candidates: runs.map((run, index) => ({
                id: runs.length === 1 ? block.id : block.id + ":" + index,
                userBlockId: block.id,
                start: run.start,
                end: run.end,
                kind: "grouped" as const,
                members: [],
                value,
                transitionWidthSec,
                rate: 1,
                priority: manual ? 4 : 3,
                seq: block.createdSeq,
                zOrder: 0,
            })),
            orphan: 0,
        };
    }
    return projectTakeMembers(
        clips,
        block.id,
        groupLeafMembers(block),
        "grouped",
        value,
        transitionWidthSec,
        manual,
        block.createdSeq,
        undefined,
        framePeriodMs,
    );
}

function projectUserBlock(
    clips: readonly ParamBlockSourceClip[],
    block: UserParamBlock,
    framePeriodMs: number,
): { candidates: Candidate[]; orphan: number } {
    if (block.geometry.kind === "group") {
        return projectGroupBlock(clips, block, block.geometry.children, framePeriodMs);
    }
    if (block.geometry.kind === "root") {
        const start = toFrame(block.geometry.span.startSec, framePeriodMs);
        const end = toFrame(block.geometry.span.endSec, framePeriodMs);
        if (end <= start) return { candidates: [], orphan: 0 };
        return {
            candidates: [
                {
                    id: block.id,
                    userBlockId: block.id,
                    start,
                    end,
                    kind: block.manual ? "manual" : "user",
                    members: [],
                    value: block.value,
                    transitionWidthSec: block.transitionOutSec,
                    rate: 1,
                    priority: block.manual ? 4 : 3,
                    seq: block.createdSeq,
                    zOrder: 0,
                    ...(block.baseCover === undefined ? {} : { baseCover: block.baseCover }),
                },
            ],
            orphan: 0,
        };
    }
    return projectTakeMembers(
        clips,
        block.id,
        block.geometry.members,
        block.manual ? "manual" : "user",
        block.value,
        block.transitionOutSec,
        block.manual === true,
        block.createdSeq,
        block.baseCover,
        framePeriodMs,
    );
}

function anchorMatches(base: TakeSpan, member: TakeSpan): boolean {
    if (
        base.syllableId !== undefined &&
        member.syllableId !== undefined &&
        base.syllableId === member.syllableId
    ) {
        return true;
    }
    if (
        Math.abs(base.sourceStartSec - member.sourceStartSec) <= ANCHOR_TOLERANCE_SEC &&
        Math.abs(base.sourceEndSec - member.sourceEndSec) <= ANCHOR_TOLERANCE_SEC
    ) {
        return true;
    }
    const overlap =
        Math.min(base.sourceEndSec, member.sourceEndSec) -
        Math.max(base.sourceStartSec, member.sourceStartSec);
    const width = Math.min(
        base.sourceEndSec - base.sourceStartSec,
        member.sourceEndSec - member.sourceStartSec,
    );
    return overlap > 0 && width > EPS && overlap / width >= ANCHOR_OVERLAP_RATIO;
}

function baseSpanOf(candidate: Candidate): TakeSpan | null {
    const span = candidate.baseCover?.spans[0];
    return span ?? null;
}

/** 递归收集组内全部叶子的 baseCover；组本身不携带 baseCover。 */
function collectBaseCovers(block: UserParamBlock): BaseCover[] {
    const covers: BaseCover[] = [];
    if (block.baseCover !== undefined) covers.push(block.baseCover);
    if (block.geometry.kind === "group") {
        for (const child of block.geometry.children) {
            covers.push(...collectBaseCovers(child));
        }
    }
    return covers;
}

/**
 * 收集所有会“拥有”这个基块的覆盖区间。
 *
 * 普通手工块没有 baseCover，不在这里出现；它只通过后面的占用区间覆盖基块，
 * 因此会留下两侧剩余段。
 */
function coverIntervalsForBase(
    base: Candidate,
    clips: readonly ParamBlockSourceClip[],
    edits: ParamBlockEditSet,
    framePeriodMs: number,
): Array<[number, number]> {
    const baseSpan = baseSpanOf(base);
    if (baseSpan === null) return [];
    const intervals: Array<[number, number]> = [];
    for (const block of edits.blocks) {
        const covers = collectBaseCovers(block);
        if (covers.length === 0) {
            // 旧版墓碑：deleted + 无 baseCover，按自身成员投影区间抑制基块。
            if (block.deleted && block.geometry.kind === "take") {
                for (const span of block.geometry.members) {
                    if (
                        span.clipId !== baseSpan.clipId ||
                        span.takeId !== baseSpan.takeId ||
                        span.cycle !== baseSpan.cycle
                    ) {
                        continue;
                    }
                    const clip = clips.find((item) => item.id === span.clipId);
                    if (clip === undefined) continue;
                    const projection = projectionForClip(clip);
                    for (const interval of projectTakeSpan(projection, span, framePeriodMs)) {
                        if (interval.cycle !== span.cycle) continue;
                        const start = Math.max(base.start, interval.startFrame);
                        const end = Math.min(base.end, interval.endFrameExclusive);
                        if (end > start) intervals.push([start, end]);
                    }
                }
            }
            continue;
        }
        for (const cover of covers) {
            for (const span of cover.spans) {
                if (
                    span.clipId !== baseSpan.clipId ||
                    span.takeId !== baseSpan.takeId ||
                    span.cycle !== baseSpan.cycle
                ) {
                    continue;
                }
                if (
                    cover.full &&
                    anchorMatches(baseSpan, span) &&
                    span.sourceStartSec <= baseSpan.sourceStartSec + 1e-7 &&
                    span.sourceEndSec >= baseSpan.sourceEndSec - 1e-7
                ) {
                    return [[base.start, base.end]];
                }
                const clip = clips.find((item) => item.id === span.clipId);
                if (clip === undefined) continue;
                const projection = projectionForClip(clip);
                for (const interval of projectTakeSpan(projection, span, framePeriodMs)) {
                    if (interval.cycle !== span.cycle) continue;
                    const start = Math.max(base.start, interval.startFrame);
                    const end = Math.min(base.end, interval.endFrameExclusive);
                    if (end > start) intervals.push([start, end]);
                }
            }
        }
    }
    return intervals;
}

/**
 * 「已占用区间」集合：**有序、互不重叠、已合并**。
 *
 * 【为什么必须维持这三条不变量 —— 这是一个真实的卡死点】
 * `composeParamBlockView` 的主循环是「按优先级依次摆放候选块，每个块减掉已经
 * 占用的区间」。原先 `occupied` 是一个**无序、可重叠、只增不减**的数组，`subtract`
 * 每次都从头扫一遍，于是复杂度是 O(候选块²)，并且每次内层循环都分配数组。
 *
 * 一条 115 s、4000 枚音符的 MIDI Take 会生成约 4000 个 auto 块 ⇒ 约 800 万次内层
 * 迭代 + 上百万次分配。实测（Chromium CPU profile）：单帧主线程 **1.25 s**，其中
 * `subtract` 自耗时占 23 %、GC 另占 4 %。而 Slip 是**每帧**走一遍 —— 这就是
 * 「按住 Alt 拖 MIDI Take 会把窗口拖到无响应」的直接原因。
 *
 * 维持不变量之后，`subtract` 用二分找到第一个可能相交的区间，再顺序走完与之相交
 * 的那几个（实际通常 0~2 个）：O(log n + 相交数)。
 */
type Coverage = Array<[number, number]>;

/** 二分：第一个「终点 > start」的区间下标（前面的都不可能相交）。 */
function firstOverlapping(coverage: readonly [number, number][], start: number): number {
    let lo = 0;
    let hi = coverage.length;
    while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (coverage[mid]![1] <= start) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

/** 把一个区间并入有序集合（合并所有相交 / 相邻的邻居）。 */
function insertCoverage(coverage: Coverage, start: number, end: number): void {
    if (!(end > start)) return;
    const from = firstOverlapping(coverage, start);
    let mergedStart = start;
    let mergedEnd = end;
    let to = from;
    for (let index = from; index < coverage.length; index += 1) {
        const [a, b] = coverage[index]!;
        if (a > mergedEnd) break;
        if (a < mergedStart) mergedStart = a;
        if (b > mergedEnd) mergedEnd = b;
        to = index + 1;
    }
    if (to > from) coverage.splice(from, to - from, [mergedStart, mergedEnd]);
    else coverage.splice(from, 0, [mergedStart, mergedEnd]);
}

/**
 * 从 `[start, end)` 里减掉 `occupied`（必须满足上面的三条不变量）。
 *
 * 语义与旧实现逐条一致：返回仍被覆盖的那些子区间，升序。
 */
function subtract(
    start: number,
    end: number,
    occupied: readonly [number, number][],
): Array<[number, number]> {
    const pieces: Array<[number, number]> = [[start, end]];
    for (let index = firstOverlapping(occupied, start); index < occupied.length; index += 1) {
        const [a, b] = occupied[index]!;
        if (a >= end) break;
        const next: Array<[number, number]> = [];
        for (const [s, e] of pieces) {
            if (b <= s || a >= e) {
                next.push([s, e]);
                continue;
            }
            if (s < a) next.push([s, a]);
            if (e > b) next.push([b, e]);
        }
        pieces.length = 0;
        pieces.push(...next);
        if (pieces.length === 0) break;
    }
    return pieces;
}

/** 把任意区间列表规约成上面的不变量形态（排序 + 一次线性合并）。 */
function toCoverage(intervals: readonly [number, number][]): Coverage {
    const sorted = intervals
        .filter(([start, end]) => end > start)
        .map(([start, end]) => [start, end] as [number, number])
        .sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const coverage: Coverage = [];
    for (const [start, end] of sorted) {
        const last = coverage[coverage.length - 1];
        if (last !== undefined && start <= last[1]) {
            if (end > last[1]) last[1] = end;
            continue;
        }
        coverage.push([start, end]);
    }
    return coverage;
}

function basePieceCandidate(
    base: Candidate,
    start: number,
    end: number,
    clips: readonly ParamBlockSourceClip[],
    framePeriodMs: number,
): Candidate | null {
    const member = base.members[0];
    const baseSpan = baseSpanOf(base);
    if (member === undefined || baseSpan === null) return null;
    const clip = clips.find((item) => item.id === member.clipId);
    if (clip === undefined) return null;
    const projection = projectionForClip(clip);
    const a = sourceAtProjectedFrame(projection, start, member.cycle, framePeriodMs);
    const b = sourceAtProjectedFrame(projection, end, member.cycle, framePeriodMs);
    if (a === null || b === null) return null;
    const lo = Math.min(a, b);
    const hi = Math.max(a, b);
    // A positive frame interval is visible truth. Frame rounding can collapse
    // source coordinates; one frame of source width is the smallest editable
    // local interval, never a reason to drop the block.
    const [pieceStart, pieceEnd] =
        hi > lo + SOURCE_EPS ? [lo, hi] : [lo, lo + (framePeriodMs / 1000) * projection.rate];
    const pieceSpan: TakeSpan = {
        clipId: member.clipId,
        takeId: member.takeId,
        cycle: member.cycle,
        sourceStartSec: pieceStart,
        sourceEndSec: pieceEnd,
        label: member.label ?? baseSpan.label,
    };
    return {
        ...base,
        id: `${base.id}:${start}:${end}`,
        start,
        end,
        members: [
            memberOf(
                pieceSpan,
                {
                    startFrame: start,
                    endFrameExclusive: end,
                    cycle: pieceSpan.cycle,
                    cutStart: (base.cutStart ?? false) || (member.cutStart ?? false),
                    cutEnd: (base.cutEnd ?? false) || (member.cutEnd ?? false),
                },
                projection,
                framePeriodMs,
            ),
        ],
        baseCover: { spans: [pieceSpan], full: false },
    };
}

function trimMember(
    member: ProjectedMember,
    start: number,
    end: number,
    clips: readonly ParamBlockSourceClip[],
    framePeriodMs: number,
): ProjectedMember {
    const clip = clips.find((item) => item.id === member.clipId);
    if (clip === undefined) {
        return { ...member, startFrame: start, endFrameExclusive: end };
    }
    const projection = projectionForClip(clip);
    const a = sourceAtProjectedFrame(projection, start, member.cycle, framePeriodMs);
    const b = sourceAtProjectedFrame(projection, end, member.cycle, framePeriodMs);
    const frameSourceStartSec = a ?? member.frameSourceStartSec;
    const frameSourceEndSec = b ?? member.frameSourceEndSec;
    return {
        ...member,
        startFrame: start,
        endFrameExclusive: end,
        cutStart: member.startFrame === start ? (member.cutStart ?? false) : true,
        cutEnd: member.endFrameExclusive === end ? (member.cutEnd ?? false) : true,
        frameSourceStartSec,
        frameSourceEndSec,
        visibleSourceStartSec: Math.min(frameSourceStartSec, frameSourceEndSec),
        visibleSourceEndSec: Math.max(frameSourceStartSec, frameSourceEndSec),
    };
}

/**
 * 源域列表的序列化记忆：**按数组引用**缓存。
 *
 * 【为什么必须有】`clipLayoutKey` 是"这一帧的几何有没有变"的唯一判据，因此每次
 * 合成都要跑一遍。而它把整张音符表拼成一个字符串：一条 115 s / 4000 枚音符的
 * MIDI Take 是约 120 KB 的文本、4000 次 `toFixed` 与 4000 次字符串拼接 ——
 * **每次合成两次**（clip 与 take 各一份），Slip 期间每帧再乘上渲染次数。
 *
 * 上游把音符数组**按引用复用**（内容哈希不变时 `midiTakeNoteData` 就是上一份
 * 数组，见 `helpersTimeline`），所以按引用记忆在 Slip 期间命中率接近 100 %；
 * 而引用变了必然要重算 —— 这正是"内容代次"的语义，不是一条捷径。
 */
const spanListKeyMemo = new WeakMap<readonly unknown[], string>();
const noteListKeyMemo = new WeakMap<readonly unknown[], string>();

function spanListKey(
    spans:
        | readonly {
              readonly startSec: number;
              readonly endSec: number;
              readonly note?: number | null;
              readonly eventId?: string;
          }[]
        | undefined,
): string {
    if (spans === undefined) return "";
    const cached = spanListKeyMemo.get(spans);
    if (cached !== undefined) return cached;
    const key = spans
        .map(
            (span) =>
                span.startSec.toFixed(6) +
                "-" +
                span.endSec.toFixed(6) +
                ":" +
                (span.note ?? "-") +
                ":" +
                (span.eventId ?? ""),
        )
        .join(";");
    spanListKeyMemo.set(spans, key);
    return key;
}

function noteListKey(
    notes:
        | readonly {
              readonly startSec: number;
              readonly endSec: number;
              readonly note: number;
          }[]
        | undefined,
): string {
    if (notes === undefined) return "";
    const cached = noteListKeyMemo.get(notes);
    if (cached !== undefined) return cached;
    const key = notes
        .map((note) => note.startSec.toFixed(6) + "-" + note.endSec.toFixed(6) + ":" + note.note)
        .join(";");
    noteListKeyMemo.set(notes, key);
    return key;
}

function takeLayoutKey(take: NonNullable<ParamBlockSourceClip["takes"]>[number]): string {
    return [
        take.id,
        take.sourceStartSec,
        take.sourceEndSec,
        take.playbackRate,
        take.reversed,
        take.loopEnabled,
        take.durationSec,
        take.durationFrames,
        take.sourceSampleRate,
        spanListKey(take.syllableSpansSec),
        (take.syllableNotes ?? []).map((note) => (note === null ? "-" : note)).join(","),
        (take.syllableEventIds ?? []).join(","),
        take.syllableAnalysisWindowSec?.join("-") ?? "",
        spanListKey(take.gameBlockBaseline?.sourceSpansSec),
        take.gameBlockBaseline?.analyzedWindowSec?.join("-") ?? "",
        noteListKey(take.midiNoteData),
    ].join(":");
}

/**
 * The hash must cover every input that can change projection or block
 * boundaries. In particular, clip-level analysis fallbacks and clip duration
 * are used by projectionForClip even when the take array is present.
 */
function clipLayoutKey(clip: ParamBlockSourceClip): string {
    return [
        clip.id,
        clip.activeTakeId ?? "",
        clip.startSec,
        clip.lengthSec,
        clip.sourceStartSec,
        clip.sourceEndSec,
        clip.playbackRate,
        clip.clipPlaybackRate,
        clip.reversed,
        clip.loopEnabled,
        clip.loopPeriodSec,
        clip.contentDurationSec,
        spanListKey(clip.syllableSpansSec),
        (clip.syllableNotes ?? []).map((note) => (note === null ? "-" : note)).join(","),
        (clip.syllableEventIds ?? []).join(","),
        clip.syllableAnalysisWindowSec?.join("-") ?? "",
        spanListKey(clip.gameBlockBaseline?.sourceSpansSec),
        clip.gameBlockBaseline?.analyzedWindowSec?.join("-") ?? "",
        noteListKey(clip.midiNoteData),
        (clip.takes ?? []).map(takeLayoutKey).join(","),
    ].join(":");
}

/**
 * 已合成视图的**输入键 → 视图**记忆。
 *
 * 【为什么可以记忆】`composeParamBlockView` 是纯函数，而它的全部输入都被
 * `layoutKey`（clip 几何 + 帧周期 + 根轨道）、`edits.revision` 与
 * `paramBlockStructureToken` 覆盖 —— 这三者合起来就是 `ParamBlockEpoch` 判定
 * "几何有没有变"所用的同一组量。键相同 ⇒ 输出逐值相同，因此复用一份视图是
 * 恒等变换，不是缓存策略。
 *
 * 【为什么需要】同一个 dispatch 会让面板渲染多次（React 严格模式在开发期还会
 * 把 `useMemo` 工厂跑两遍），而每次渲染都重新合成 4000 个块是纯粹的重复劳动：
 * 实测一次合成 34 ms，一帧里发生 4 次。
 *
 * 【容量为什么是 2】视图不是小对象：4000 个块各带一枚成员，一份视图约 8 万个小
 * 对象。容量 8 会在一个长会话里多留七份**谁都不会再读**的几何（约 10 MB 量级）。
 * 而这个记忆要解决的场景只有一个 —— 同一份输入在同一次渲染里被求值两次 ——
 * 一份就够；留两份是为了不让"渲染路径 ↔ 编辑路径"的交替把命中率打成零。
 * 命中失败只会多算一次，不会算错。
 */
const COMPOSE_MEMO_CAPACITY = 2;
const composeMemo = new Map<string, ParamBlockView>();

/** 仅测试用：清空合成记忆（用例之间必须归零）。 */
export function resetComposeParamBlockViewMemoForTests(): void {
    composeMemo.clear();
}

export function composeParamBlockView(
    rootTrackId: string,
    clips: readonly ParamBlockSourceClip[],
    edits: ParamBlockEditSet,
    framePeriodMs: number,
): ParamBlockView {
    const fp = Math.max(0.1, framePeriodMs);
    // 参数块层级必须与时间轴视觉顺序一致：后开始的 Clip 在上层。只允许
    // 复用 compareClipRenderOrder，禁止在这里另写一份 start/id 排序。
    const orderedClips = [...clips].sort(compareClipRenderOrder);
    const layoutKey = `layout:${hash(`${rootTrackId}|${fp}|${orderedClips.map(clipLayoutKey).join("|")}`)}`;
    const memoKey = `${layoutKey}|${edits.revision}|${paramBlockStructureToken(edits)}`;
    const memoized = composeMemo.get(memoKey);
    if (memoized !== undefined) return memoized;
    const candidates: Candidate[] = [];
    /*
     * 【没有用户块时基块原样进入】这是**最常见**的输入（一条 MIDI Take、没有手工
     * 覆盖），而旧写法对每个基块都要跑一遍「遍历全部用户块 → 收集覆盖 → 排序合并
     * → 求差」：4000 个基块就是 4000 次空数组分配加 4000 次求差。结果恒等于
     * 「基块自己」，所以这条快路径逐值等价，只是不再分配。
     */
    const hasUserBlocks = edits.blocks.length > 0;
    for (const base of baseCandidates(orderedClips, fp)) {
        if (!hasUserBlocks) {
            candidates.push(base);
            continue;
        }
        const covers = coverIntervalsForBase(base, orderedClips, edits, fp);
        if (covers.length === 0) {
            candidates.push(base);
            continue;
        }
        for (const [start, end] of subtract(base.start, base.end, toCoverage(covers))) {
            if (end <= start) continue;
            if (start === base.start && end === base.end) {
                candidates.push(base);
                continue;
            }
            const piece = basePieceCandidate(base, start, end, orderedClips, fp);
            if (piece !== null) candidates.push(piece);
        }
    }
    let orphanCount = 0;
    for (const block of edits.blocks) {
        if (block.deleted) continue;
        const projected = projectUserBlock(orderedClips, block, fp);
        orphanCount += projected.orphan;
        candidates.push(...projected.candidates);
    }
    candidates.sort(
        (a, b) =>
            b.priority - a.priority ||
            b.seq - a.seq ||
            b.zOrder - a.zOrder ||
            compareId(a.id, b.id),
    );
    /*
     * `occupied` 必须维持「有序、互不重叠、已合并」三条不变量 ——
     * 否则这里就是 O(候选块²)（见 `Coverage` 的说明）。
     */
    const occupied: Coverage = [];
    const accepted: Candidate[] = [];
    for (const candidate of candidates) {
        const pieces = subtract(candidate.start, candidate.end, occupied);
        insertCoverage(occupied, candidate.start, candidate.end);
        /*
         * 【未被裁剪的候选块**原样**进入】绝大多数块不与任何更高优先级的块重叠，
         * 于是 `pieces` 恒为 `[[start, end]]`。旧写法在这种情况下仍然要造一份
         * `{ ...candidate }`、把成员数组 `map` + `filter` 一遍 —— 4000 个块就是
         * 12000 次分配，全部是恒等变换。这些分配是 Slip 期间 GC 的主要来源。
         *
         * 快路径的三条判据缺一不可：区间未变、只有一个片段、且**每个成员都非退化**
         * （`filter` 会丢掉 `endFrameExclusive <= startFrame` 的成员 —— 只有成员
         * 本来就退化时才会发生，那时必须走通用路径才能保住旧行为）。
         */
        if (
            pieces.length === 1 &&
            pieces[0]![0] === candidate.start &&
            pieces[0]![1] === candidate.end &&
            candidate.members.every((member) => member.endFrameExclusive > member.startFrame)
        ) {
            accepted.push(candidate);
            continue;
        }
        pieces.forEach(([start, end], index) => {
            if (end <= start) return;
            const trimmed = start !== candidate.start || end !== candidate.end || pieces.length > 1;
            if (candidate.kind === "base" && trimmed) {
                const piece = basePieceCandidate(candidate, start, end, orderedClips, fp);
                if (piece !== null) {
                    accepted.push({ ...piece, id: `${piece.id}:${index}` });
                }
                return;
            }
            accepted.push({
                ...candidate,
                id: trimmed ? `${candidate.id}:${start}:${end}:${index}` : candidate.id,
                start,
                end,
                members: candidate.members
                    .map((member) =>
                        trimMember(
                            member,
                            Math.max(member.startFrame, start),
                            Math.min(member.endFrameExclusive, end),
                            clips,
                            fp,
                        ),
                    )
                    .filter((member) => member.endFrameExclusive > member.startFrame),
            });
        });
    }
    accepted.sort((a, b) => a.start - b.start || a.end - b.end || compareId(a.id, b.id));
    const blocks: ProjectedParamBlock[] = accepted.map((candidate, index) => {
        let transitionFrames: number | undefined;
        const next = accepted[index + 1];
        if (
            next !== undefined &&
            candidate.end === next.start &&
            candidate.sourceKey !== undefined &&
            candidate.sourceKey === next.sourceKey &&
            candidate.transitionWidthSec !== undefined
        ) {
            const width = Math.round(
                (candidate.transitionWidthSec * 1000) / fp / Math.max(1e-9, candidate.rate),
            );
            const maxWidth = Math.min(
                candidate.end - candidate.start,
                Math.floor((next.end - next.start) / 2),
            );
            if (width > 0 && maxWidth > 0) transitionFrames = Math.min(width, maxWidth);
        }
        return {
            id: candidate.id,
            ...(candidate.userBlockId === undefined ? {} : { userBlockId: candidate.userBlockId }),
            startFrame: candidate.start,
            endFrameExclusive: candidate.end,
            ...(transitionFrames === undefined ? {} : { transitionFrames }),
            kind: candidate.kind,
            members: candidate.members,
            ...(candidate.value === undefined ? {} : { value: candidate.value }),
            ...(candidate.sourceNote === undefined ? {} : { sourceNote: candidate.sourceNote }),
            ...(candidateSourceKey(candidate) === undefined
                ? {}
                : { sourceKey: candidateSourceKey(candidate) }),
            ...(candidate.sourceEventId === undefined
                ? {}
                : { sourceEventId: candidate.sourceEventId }),
            cutStart: candidate.cutStart === true || (candidate.members[0]?.cutStart ?? false),
            cutEnd:
                candidate.cutEnd === true ||
                (candidate.members[candidate.members.length - 1]?.cutEnd ?? false),
            ...(candidate.baseCover === undefined ? {} : { baseCover: candidate.baseCover }),
        };
    });
    const view: ParamBlockView = {
        schemaVersion: 1,
        rootTrackId,
        editRevision: edits.revision,
        layoutKey,
        framePeriodMs: fp,
        blocks,
        orphanCount,
        analysisPending: orderedClips.some((clip) => {
            const take =
                clip.takes?.find((item) => item.id === clip.activeTakeId) ?? clip.takes?.[0];
            const spans =
                take?.syllableSpansSec ??
                clip.syllableSpansSec ??
                take?.gameBlockBaseline?.sourceSpansSec ??
                clip.gameBlockBaseline?.sourceSpansSec ??
                take?.midiNoteData ??
                clip.midiNoteData;
            const hasSource = clip.sourceStartSec !== undefined || clip.sourceEndSec !== undefined;
            if (take?.midiNoteData?.length || clip.midiNoteData?.length) return false;
            if (!hasSource) return false;
            return (
                analysisWindowStatus(
                    audibleSourceWindow(projectionForClip(clip)),
                    take?.syllableAnalysisWindowSec ?? clip.syllableAnalysisWindowSec,
                    spans,
                ) !== "current"
            );
        }),
    };
    if (composeMemo.size >= COMPOSE_MEMO_CAPACITY) composeMemo.clear();
    composeMemo.set(memoKey, view);
    return view;
}
