/**
 * 控制器点的**时间索引**：让"命中一个点"与"某一刻的值"不再线性扫描整张事件表。
 *
 * # 为什么需要索引
 *
 * 事件表按 `timeSec` 升序（前端 `normalizeExpression` 与内核 `normalize()` 是同
 * 一条规则），但**过滤条件不是单调的**：同一条 CC 号可以在 16 个通道上各有一条曲线。
 * 旧实现因此每次都把整张表过一遍（`matchingPoints`），再线性找最近点。一条
 * 5000 点的 CC 曲线在 120Hz 的悬停路径上就是每秒 60 万次比较。
 *
 * 索引把"过滤"与"排序"搬到**事件表引用变化**那一刻：之后所有查询都是二分窗口。
 *
 * # 缓存键
 *
 * - 外层是事件表**数组引用**（快照 / 草稿各是一份，引用变了就是新表）；
 * - 内层是 `源 + 通道`（同一条行只查自己那一条曲线）。
 *
 * 引用相等是结构性的判据：手势期间的草稿每帧都是新数组，所以每帧重建一次 ——
 * 那正是必须重建的时刻，不多也不少。
 */
import type { MidiExpressionEvent } from "../../../features/midiEditor/types";
import {
    expressionSourceKey,
    matchingPoints,
    type MidiExpressionPoint,
    type MidiExpressionSource,
} from "./midiExpressionEdit";

/** 一条曲线的时间索引（`points` 恒按时间升序）。 */
export interface MidiExpressionIndex {
    readonly points: readonly MidiExpressionPoint[];
}

/** 单条曲线最多缓存多少个事件表引用（超过就整体清空，避免无限增长）。 */
const INDEX_BUCKET_LIMIT = 64;

const INDEX_CACHE = new WeakMap<
    readonly MidiExpressionEvent[],
    Map<string, MidiExpressionIndex>
>();

/** 缓存的键：源 + 通道（同一条行只查自己那一条曲线）。 */
function laneKey(source: MidiExpressionSource, channel: number | null): string {
    return expressionSourceKey(source) + "|" + (channel == null ? "*" : String(channel));
}

/**
 * 取（或建立）这条曲线的时间索引。
 *
 * @param events 事件表（**引用**就是缓存键）。
 * @param source 曲线（弯音 / 某一个 CC 号）。
 * @param channel 通道过滤；`null` = 所有通道。
 */
export function expressionIndexFor(
    events: readonly MidiExpressionEvent[],
    source: MidiExpressionSource,
    channel: number | null,
): MidiExpressionIndex {
    const key = laneKey(source, channel);
    let bucket = INDEX_CACHE.get(events);
    if (!bucket) {
        bucket = new Map<string, MidiExpressionIndex>();
        INDEX_CACHE.set(events, bucket);
    }
    const cached = bucket.get(key);
    if (cached) return cached;
    /*
     * 排序必须在**建索引**时做：查询是二分，前提是有序。
     * 同时间按原下标稳定 —— 与 `normalizeExpression` 的"最后一个赢"口径一致。
     */
    const points = matchingPoints(events, source, channel).sort(
        (a, b) => a.timeSec - b.timeSec || a.index - b.index,
    );
    if (bucket.size >= INDEX_BUCKET_LIMIT) bucket.clear();
    const index: MidiExpressionIndex = { points };
    bucket.set(key, index);
    return index;
}

/**
 * 时间窗口 `[fromSec, toSec]` 内的点（含端点）。
 *
 * 二分两次：窗口的起点与终点。复杂度 O(log n + k)，k 是窗口内的点数 ——
 * 与整张表的大小无关。
 */
export function expressionWindowPoints(
    index: MidiExpressionIndex,
    fromSec: number,
    toSec: number,
): MidiExpressionPoint[] {
    const points = index.points;
    if (points.length === 0) return [];
    const from = Number.isFinite(fromSec) ? fromSec : 0;
    const to = Number.isFinite(toSec) ? toSec : from;
    if (to < from) return [];
    // 第一个 `timeSec >= from` 的位置。
    let low = 0;
    let high = points.length;
    while (low < high) {
        const mid = (low + high) >> 1;
        if ((points[mid]?.timeSec ?? 0) < from) low = mid + 1;
        else high = mid;
    }
    const out: MidiExpressionPoint[] = [];
    for (let cursor = low; cursor < points.length; cursor += 1) {
        const point = points[cursor]!;
        if (point.timeSec > to) break;
        out.push(point);
    }
    return out;
}

/** 最后一个 `timeSec < sec` 的点（阶梯曲线的"当前值"来源）。 */
export function expressionLeadPoint(
    index: MidiExpressionIndex,
    sec: number,
): MidiExpressionPoint | null {
    const points = index.points;
    if (points.length === 0) return null;
    let low = 0;
    let high = points.length;
    while (low < high) {
        const mid = (low + high) >> 1;
        if ((points[mid]?.timeSec ?? 0) < sec) low = mid + 1;
        else high = mid;
    }
    return low > 0 ? (points[low - 1] ?? null) : null;
}
