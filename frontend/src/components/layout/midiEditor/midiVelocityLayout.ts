/**
 * 力度行的**柱几何**：画与命中共用的唯一一份。
 *
 * 【为什么必须共用】此前柱子画在 `secToX(note.startSec)`，命中也自己算同一个 x。
 * 两处都"对"（它们算的是同一个值），但那意味着**和弦的每一枚音符都落在同一个像素列
 * 上**：三音和弦画出来是一根柱，命中也只能落到最后一枚。用户看到的是"和弦改不了力度"。
 *
 * 【为什么扇开 1px】柱子宽 3px，扇开 3px 会让一个八音和弦撑开 24px —— 那样它会盖住
 * 下一个十六分音符。1px 错开时整组只比单柱宽 2–3px，既能被指针区分（命中按矩形距离），
 * 又不会误伤相邻音符。超过四枚时四道 1px 的缝已经在视觉上糊成一片，于是并成一根
 * 聚合柱：**命中它 = 命中整组**，与"拖动改整组力度"的语义一致。
 *
 * 【为什么排序用 (channel, index)】同一和弦里不同通道的音符是最需要分开调的
 * （一轨双通道的鼓），而 index 保证同通道内顺序稳定（不会因为数组顺序抖动而换柱）。
 */

import { secToX, type MidiNoteLike, type MidiViewport } from "./midiViewport";

/** 单根柱的宽度（CSS px）。 */
export const VELOCITY_BAR_WIDTH_PX = 3;
/** 一组内最多扇开几根柱（再多人眼已经分不开）。 */
export const VELOCITY_BAR_MAX_FAN = 4;
/** 聚合柱的宽度：比单柱宽 1px，提示"这一根代表多枚"。 */
export const VELOCITY_BAR_AGGREGATE_WIDTH_PX = 4;

/** 力度柱需要的最小音符形状（多一个可选通道，用于组内排序）。 */
export interface VelocityNoteLike extends MidiNoteLike {
    readonly channel?: number;
    /**
     * 力度（0–127）。
     *
     * 【为什么是可选】几何（`velocityBarRects` / `hitVelocityBar`）只关心起点像素列，
     * 不读力度；把它变成必填会让只画柱位置的调用方（测试夹具、命中测试）被迫编一个
     * 值。双击预填值读它，缺省按 0 处理。
     */
    readonly velocity?: number;
}

/** 一根柱子的几何。 */
export interface VelocityBarRect {
    /** 主音符下标（聚合柱取组内第一枚）。 */
    readonly index: number;
    /** 该柱代表的**全部**音符下标（单柱柱 = `[index]`）。 */
    readonly indices: readonly number[];
    /** 左缘（视口坐标，CSS px）。 */
    readonly x: number;
    readonly width: number;
    /** 扇开序号 0..3；聚合柱为 -1。 */
    readonly lane: number;
}

/**
 * 计算当前视口下所有力度柱的矩形。
 *
 * @param notes 音符表（读取顺序即下标顺序）
 * @param view 当前视口（只用到 `pxPerSec` / `scrollLeftPx`）
 */
export function velocityBarRects(
    notes: readonly VelocityNoteLike[],
    view: MidiViewport,
    dpr = 1,
): VelocityBarRect[] {
    const ratio = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
    const laneStepPhysical = Math.max(1, Math.round(ratio));
    /** 组键 = **物理像素列**；滚动时不会因为半格相位拆组。 */
    const groups = new Map<number, number[]>();
    for (let index = 0; index < notes.length; index += 1) {
        const note = notes[index]!;
        if (!Number.isFinite(note.startSec)) continue;
        const column = Math.round(secToX(view, note.startSec) * ratio);
        const list = groups.get(column);
        if (list) list.push(index);
        else groups.set(column, [index]);
    }

    const out: VelocityBarRect[] = [];
    for (const [column, list] of groups) {
        const sorted =
            list.length === 1
                ? list
                : [...list].sort((left, right) => {
                      const channelLeft = notes[left]!.channel ?? 0;
                      const channelRight = notes[right]!.channel ?? 0;
                      return channelLeft - channelRight || left - right;
                  });
        if (sorted.length <= VELOCITY_BAR_MAX_FAN) {
            for (let lane = 0; lane < sorted.length; lane += 1) {
                out.push({
                    index: sorted[lane]!,
                    indices: [sorted[lane]!],
                    x: (column + lane * laneStepPhysical) / ratio,
                    width: VELOCITY_BAR_WIDTH_PX,
                    lane,
                });
            }
            continue;
        }
        out.push({
            index: sorted[0]!,
            indices: sorted,
            // 聚合柱画在最右：它代表"这一列还有更多"，放在扇开区的末端才不会挡住前四根。
            x: (column + (VELOCITY_BAR_MAX_FAN - 1) * laneStepPhysical) / ratio,
            width: VELOCITY_BAR_AGGREGATE_WIDTH_PX,
            lane: -1,
        });
    }
    return out;
}

/** 一次力度柱命中。 */
export interface VelocityBarHit {
    /** 主音符下标（聚合柱取组内第一枚）。 */
    readonly index: number;
    /** 该柱代表的**全部**音符下标。 */
    readonly indices: readonly number[];
}

/**
 * 命中一根力度柱。
 *
 * 【为什么纵向不参与】lane 的纵轴是力度值（0–127），点哪一行都应该改同一枚音符 ——
 * 用户按住的是"这根柱子"，不是"这个力度值"。
 *
 * 【为什么"包含优先、其次最近"】矩形内部的点击距离记 0：指针落在柱身上时它就是那根柱，
 * 不该被旁边 1px 外的另一根抢走。只有落在缝里（距离都 > 0）才按距离取最近。
 * 距离相同时取后画的那一根（与卷帘的倒序命中一致）。
 */
export function hitVelocityBar(args: {
    readonly notes: readonly VelocityNoteLike[];
    readonly v: MidiViewport;
    readonly xPx: number;
    readonly tolerancePx: number;
}): VelocityBarHit | null {
    if (!Number.isFinite(args.xPx)) return null;
    const tolerance = Math.max(1, Number.isFinite(args.tolerancePx) ? args.tolerancePx : 6);
    let best: VelocityBarRect | null = null;
    let bestDistance = Infinity;
    for (const rect of velocityBarRects(args.notes, args.v)) {
        const left = rect.x;
        const right = rect.x + rect.width;
        const distance =
            args.xPx < left ? left - args.xPx : args.xPx > right ? args.xPx - right : 0;
        if (distance > tolerance) continue;
        if (distance <= bestDistance) {
            bestDistance = distance;
            best = rect;
        }
    }
    return best == null ? null : { index: best.index, indices: best.indices };
}

/** 双击力度柱的编辑计划。 */
export interface VelocityBarEditPlan {
    /** 该柱代表的全部音符下标。 */
    readonly indices: readonly number[];
    /** 预填到对话框里的力度值（1..127）。 */
    readonly value: number;
    /** true = 不要缩小选区（该柱已经整个在选区里）。 */
    readonly keepSelection: boolean;
}

/**
 * 双击一根力度柱要打开的**编辑目标**（D-15）。
 *
 * # 为什么要一个纯函数
 *
 * 双击的手势层只做三件事：命中、选、开对话框。前两件都会决定"对话框里的那个值
 * 会不会作用到用户以为的那几枚音符"，而判据（聚合柱取组内**最大**力度、柱已在
 * 选区里就别缩小选区）都是可以脱离 DOM 断言的算术。放进手势层就只能靠模拟事件
 * 去测，而模拟事件测不到"值取错了"。
 *
 * # 为什么"已在选区里"要单独说
 *
 * 对话框的作用域行写的是"作用于选中 N 枚"。若双击一根已经在选区里的柱时把选区
 * 缩成这一根，那句话就变成假话 —— 用户明明选了 8 枚，界面却说 1 枚。反过来，
 * 双击选区之外的柱意味着"我要改的是这一根"，此时缩小选区才是对的。
 *
 * @param args 音符表、视口、指针 x、命中容差、当前选区下标
 * @returns 命中失败为 null；否则给出该柱的下标、预填值与是否保留选区
 */
export function planVelocityBarEdit(args: {
    readonly notes: readonly VelocityNoteLike[];
    readonly v: MidiViewport;
    readonly xPx: number;
    readonly tolerancePx: number;
    readonly selectedIndices: readonly number[];
}): VelocityBarEditPlan | null {
    const hit = hitVelocityBar(args);
    if (!hit) return null;
    const chosen = new Set(args.selectedIndices);
    /*
     * 值取组内**最大**力度：与绘制同一条规则（聚合柱的高度就是组内最高那根）。
     * 若这里取平均或首枚，用户双击看到的预填值会和柱子的顶端对不上。
     */
    let value = 0;
    for (const index of hit.indices) {
        const note = args.notes[index];
        if (note) value = Math.max(value, Math.round(note.velocity ?? 0));
    }
    return {
        indices: hit.indices,
        value: Math.max(0, Math.min(127, value)),
        keepSelection: hit.indices.every((index) => chosen.has(index)),
    };
}
