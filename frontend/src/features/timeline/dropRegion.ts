/**
 * 一次文件拖放落在**哪个接收者**上，以及落在**哪个位置**（I26）。
 *
 * # 它解决什么
 *
 * 同一次拖放此前有四个互不相干的判据：Tauri 原生通道按 `bounds` 算 x、应用内拖拽按
 * `isOverTimeline` 算、HTML5 通道按 `e.currentTarget` 算、参数编辑器自己又写了一份
 * `isPointOverParamEditor`。四份判据的差别不在"算法"，而在**谁是接收者**：
 *
 * - 参数编辑器的 Tauri 监听与时间轴的 Tauri 监听**同时**收到事件，各自按自己的矩形
 *   判断 —— 两个都判成"是我的"，于是一个 .mid 被导入两次；
 * - 轨道头**没有任何接收者**：它不在时间轴视口矩形里，于是拖到轨道头什么都不发生。
 *
 * 现在判据只有一个：给定三个矩形与一个点，回答"这是谁的"。三个通道都问它，
 * 所以"落在哪"与"谁来接"不可能给出两个答案。
 *
 * # 为什么优先级是 paramEditor > timelineView > timelineHeader
 *
 * 越专一者越优先。参数编辑器是**更小**的表面（它叠在时间轴上方的那一块），
 * 重叠时它一定是有意为之；轨道头是时间轴的**边缘列**，只在视口之外才算它。
 *
 * # 为什么轨道头的落点是播放头
 *
 * 轨道头**没有时间轴**：它的 x 不可解释（硬要用视口左缘，结果就依赖滚动位置）。
 * 而 DAW 的惯例（REAPER 的 TCP 拖放）就是"落到 edit cursor"。于是同一个拖放动作在
 * 同一个播放头位置永远得到同一个起点 —— 这是可预期的，也是可测试的。
 */

/** 谁接住这次拖放。 */
export type DropRegionOwner = "timelineView" | "timelineHeader" | "paramEditor";

/** 一个矩形（client 坐标）。与 `DOMRect` 结构兼容，但只需要四个数。 */
export interface DropRect {
    readonly left: number;
    readonly right: number;
    readonly top: number;
    readonly bottom: number;
}

export interface DropRegionInput {
    /** 指针位置（client 坐标）。 */
    readonly point: { readonly x: number; readonly y: number };
    /** 时间轴视口矩形；没挂载时为 null。 */
    readonly timelineView: DropRect | null;
    /** 轨道头列矩形；没挂载时为 null。 */
    readonly timelineHeader: DropRect | null;
    /** 参数编辑器矩形；没挂载时为 null。 */
    readonly paramEditor: DropRect | null;
}

/** 点是否落在矩形内（含边界：像素是离散的，半开区间会漏掉最后一列）。 */
export function dropRectContains(rect: DropRect | null, x: number, y: number): boolean {
    if (!rect) return false;
    if (!Number.isFinite(x) || !Number.isFinite(y)) return false;
    return x >= rect.left && x <= rect.right && y >= rect.top && y <= rect.bottom;
}

/** 点落在哪个接收者上；都不在时返回 null（不是我的）。 */
export function resolveDropRegion(input: DropRegionInput): DropRegionOwner | null {
    const { point, paramEditor, timelineView, timelineHeader } = input;
    if (dropRectContains(paramEditor, point.x, point.y)) return "paramEditor";
    if (dropRectContains(timelineView, point.x, point.y)) return "timelineView";
    if (dropRectContains(timelineHeader, point.x, point.y)) return "timelineHeader";
    return null;
}

/** 落点：哪个轨道、从哪一秒开始。 */
export interface DropTarget {
    readonly trackId: string | null;
    readonly startSec: number;
}

/**
 * 把"落在哪个区域"翻译成"落在哪一秒"。
 *
 * 【为什么轨道头读播放头】见模块头最后一段。
 *
 * 【为什么参数编辑器返回 null】它不是这两个通道的活：参数编辑器有自己的导入链路
 * （`useMidiImport`），它问同一个判据只是为了确认"这是我的"。一条命令两个执行者
 * 正是 I26 要消灭的东西。
 */
export function resolveDropTarget(args: {
    readonly region: DropRegionOwner | null;
    readonly clientX: number;
    readonly clientY: number;
    readonly viewRect: DropRect;
    readonly scrollLeftPx: number;
    readonly pxPerSec: number;
    readonly playheadSec: number;
    /** clientY → 轨道 id（轨道下方返回 null = 新建轨道）。 */
    readonly trackIdAt: (clientY: number) => string | null;
    /** 吸附（与时间轴拖动同一条网格）。 */
    readonly snap: (sec: number, trackId: string | null) => number;
}): DropTarget | null {
    if (args.region !== "timelineView" && args.region !== "timelineHeader") return null;
    const trackId = args.trackIdAt(args.clientY);
    if (args.region === "timelineHeader") {
        return { trackId, startSec: args.snap(Math.max(0, args.playheadSec), trackId) };
    }
    /*
     * 视口内：x → 秒。缩放为 0 / 非有限值时退回 0 秒 —— 那是"还没有布局"的形态，
     * 落一个"永远 0 秒"比落一个 NaN 好（NaN 会一路渗到后端）。
     */
    const pxPerSec = Number.isFinite(args.pxPerSec) && args.pxPerSec > 0 ? args.pxPerSec : 0;
    const offsetPx = args.clientX - args.viewRect.left + args.scrollLeftPx;
    const rawSec = pxPerSec > 0 ? Math.max(0, offsetPx) / pxPerSec : 0;
    return { trackId, startSec: args.snap(rawSec, trackId) };
}
