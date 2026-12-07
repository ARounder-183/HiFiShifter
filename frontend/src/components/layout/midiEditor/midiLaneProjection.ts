/**
 * 力度柱的**投影缓存**：一帧算一次，命中与绘制共用。
 *
 * # 为什么需要它
 *
 * `velocityBarRects` 要遍历**全部**音符并按物理像素列分组。此前悬停、按下、涂抹、
 * 双击、右键、以及画布自身**每一次指针移动**都完整调用它一次 —— 5000 枚音符的 take
 * 上，一次悬停就是 5000 次迭代 + 一张 Map，而指针每秒移动 120 次。
 *
 * 柱几何在一次"视口变化"之内是**常量**：只有音符表换了、滚了、缩了、行高变了，柱子
 * 才会动。于是它属于"帧"而不是"事件"。
 *
 * # 键为什么是这几样
 *
 * | 键的一部分 | 什么时候变 |
 * |---|---|
 * | `notes` 引用 | draft / pending / confirmed 换层、快照到达、编辑落地 |
 * | `scrollLeftPx` / `pxPerSec` | 横向滚动与缩放 |
 * | `widthPx` | 面板宽度（可见区间因此变） |
 * | `dpr` | 拖动窗口到另一块屏幕 |
 *
 * 【为什么用 WeakMap 以音符表为键】音符表是**不可变数组**：任何一次编辑都换一个新
 * 数组（见 `useMidiEditorContent` 的三层）。以它为 WeakMap 的键，失效是**结构性的**
 * —— 不需要任何人记得"改完要清缓存"，也不会因为漏清而画出一帧旧柱。两个面板同时
 * 打开时各持一份，互不覆盖。
 */

import type { MidiViewport } from "./midiViewport";
import {
    velocityBarRects,
    type VelocityBarRect,
    type VelocityNoteLike,
} from "./midiVelocityLayout";

/** 视口外侧的余量：柱宽 3px + 扇开 3px，再留一点给命中容差。 */
const PROJECTION_MARGIN_PX = 8;

interface ProjectionEntry {
    readonly scrollLeftPx: number;
    readonly pxPerSec: number;
    readonly widthPx: number;
    readonly dpr: number;
    readonly rects: readonly VelocityBarRect[];
}

const projections = new WeakMap<readonly VelocityNoteLike[], ProjectionEntry>();

function normalizeDpr(dpr: number | undefined): number {
    return Number.isFinite(dpr) && (dpr as number) > 0 ? (dpr as number) : 1;
}

/**
 * 当前视口下**可见**的力度柱（带缓存）。
 *
 * 返回的数组在下一次"同一份音符表 + 同一视口"调用时是**同一个对象** —— 调用方
 * 因此可以把它直接传给 `velocityBarAtPoint` 的 `rects`，命中与绘制看到的是同一份。
 */
export function laneVelocityBars(args: {
    readonly notes: readonly VelocityNoteLike[];
    readonly view: MidiViewport;
    readonly dpr?: number;
}): readonly VelocityBarRect[] {
    const dpr = normalizeDpr(args.dpr);
    const widthPx = Math.max(1, Math.round(args.view.viewportWidthPx));
    const previous = projections.get(args.notes);
    if (
        previous &&
        previous.scrollLeftPx === args.view.scrollLeftPx &&
        previous.pxPerSec === args.view.pxPerSec &&
        previous.widthPx === widthPx &&
        previous.dpr === dpr
    ) {
        return previous.rects;
    }
    const rects = velocityBarRects(args.notes, args.view, dpr, {
        fromXPx: -PROJECTION_MARGIN_PX,
        toXPx: widthPx + PROJECTION_MARGIN_PX,
    });
    projections.set(args.notes, {
        scrollLeftPx: args.view.scrollLeftPx,
        pxPerSec: args.view.pxPerSec,
        widthPx,
        dpr,
        rects,
    });
    return rects;
}
