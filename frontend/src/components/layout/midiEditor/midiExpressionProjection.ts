/**
 * 控制器点的**可见区间投影**（绘制专用）。
 *
 * # 为什么不能整表投影
 *
 * 旧绘制对全部匹配点做 `map + sort`：一条 5000 点的 CC 曲线，每一帧（滚动 / 悬停 /
 * 拖动的每一 move）都要排序整张表。屏幕上真正看得见的通常只有几十个。
 *
 * 现在只投影窗口内的点，并把结果按"事件表引用 + 视口"缓存起来：一帧里绘制只算
 * 一次，滚动不动时连一次都不再算。
 *
 * # 为什么要多带一个"引导点"
 *
 * CC 是**阶梯**：视口左缘那条水平线的值来自"左缘之前最后一个点"。只投影可见点会
 * 让整条曲线在左缘处凭空从第一个可见点开始 —— 值会跳。因此窗口左侧额外带**一个**
 * 点（它可能在视口外很远），绘制时从它接进来。
 *
 * 弯音是折线，多带一个点的效果是"线从画面外接进来"，同样正确。
 */
import type { MidiExpressionEvent } from "../../../features/midiEditor/types";
import { secToX, xToSec, type MidiViewport } from "./midiViewport";
import {
    expressionLeadPoint,
    expressionIndexFor,
    expressionWindowPoints,
} from "./midiExpressionIndex";
import { expressionSourceKey, type MidiExpressionSource } from "./midiExpressionEdit";
import { midiLaneValueToY } from "./midiLaneModel";

/** 一个已投影到视口坐标的控制器点。 */
export interface ExpressionPointProjection {
    /** 原事件表下标（选中 / 命中 / 移动都按它定位）。 */
    readonly index: number;
    /** 视口坐标（CSS px）。 */
    readonly x: number;
    readonly y: number;
    readonly timeSec: number;
    readonly value: number;
}

/** 一条曲线的可见投影。 */
export interface ExpressionProjection {
    /**
     * 按时间升序的点。
     *
     * 第一项可能是**视口左缘之外**的引导点（见头注）；其余都在窗口内。
     */
    readonly points: readonly ExpressionPointProjection[];
    /** `points` 里第一个**落在视口内**的位置（没有则为 `points.length`）。 */
    readonly firstVisible: number;
}

/** 视口左右各留的余量（CSS px）：线要接出边界，不能凭空断开。 */
const PROJECTION_MARGIN_PX = 8;

/** 单条曲线最多缓存多少个视口键（超过就整体清空）。 */
const PROJECTION_BUCKET_LIMIT = 64;

interface ProjectionEntry {
    readonly viewKey: string;
    readonly projection: ExpressionProjection;
}

const PROJECTION_CACHE = new WeakMap<
    readonly MidiExpressionEvent[],
    Map<string, ProjectionEntry>
>();

function viewKeyOf(view: MidiViewport, heightPx: number, dpr: number): string {
    return (
        view.scrollLeftPx +
        "|" +
        view.pxPerSec +
        "|" +
        view.viewportWidthPx +
        "|" +
        heightPx +
        "|" +
        dpr
    );
}

/**
 * 这条曲线此刻可见的点。
 *
 * @param args.events 事件表（**引用**就是缓存键）。
 * @param args.source 曲线。
 * @param args.channel 通道过滤（`null` = 所有通道）。
 * @param args.view 视口（宽度必须是**画布**宽度）。
 * @param args.heightPx 绘图区高度。
 * @param args.dpr 设备像素比（值→y 的几何与它无关，但缓存要按它分桶：换屏后
 *   点宽 / 线宽会变）。
 */
export function laneExpressionProjection(args: {
    readonly events: readonly MidiExpressionEvent[];
    readonly source: MidiExpressionSource;
    readonly channel: number | null;
    readonly view: MidiViewport;
    readonly heightPx: number;
    readonly dpr: number;
}): ExpressionProjection {
    const { channel, dpr, events, heightPx, source, view } = args;
    const lane = expressionSourceKey(source) + "|" + (channel == null ? "*" : String(channel));
    const viewKey = viewKeyOf(view, heightPx, dpr);
    let bucket = PROJECTION_CACHE.get(events);
    if (!bucket) {
        bucket = new Map<string, ProjectionEntry>();
        PROJECTION_CACHE.set(events, bucket);
    }
    const cached = bucket.get(lane);
    if (cached && cached.viewKey === viewKey) return cached.projection;

    const index = expressionIndexFor(events, source, channel);
    const width = Math.max(1, view.viewportWidthPx);
    const fromSec = xToSec(view, -PROJECTION_MARGIN_PX);
    const toSec = xToSec(view, width + PROJECTION_MARGIN_PX);

    const projected: ExpressionPointProjection[] = [];
    const lead = expressionLeadPoint(index, fromSec);
    if (lead) {
        projected.push({
            index: lead.index,
            x: secToX(view, lead.timeSec),
            y: midiLaneValueToY(source, lead.value, heightPx),
            timeSec: lead.timeSec,
            value: lead.value,
        });
    }
    const firstVisible = projected.length;
    for (const point of expressionWindowPoints(index, fromSec, toSec)) {
        if (lead && point.index === lead.index) continue;
        projected.push({
            index: point.index,
            x: secToX(view, point.timeSec),
            y: midiLaneValueToY(source, point.value, heightPx),
            timeSec: point.timeSec,
            value: point.value,
        });
    }

    const projection: ExpressionProjection = { points: projected, firstVisible };
    if (bucket.size >= PROJECTION_BUCKET_LIMIT) bucket.clear();
    bucket.set(lane, { viewKey, projection });
    return projection;
}
