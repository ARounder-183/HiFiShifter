import { clampNoteVelocity } from "../../../features/midiEditor/clamps";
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
import { deviceSpan } from "../../../utils/devicePixelRect";
import { velocityValueToY } from "./midiLaneGeometry";

/** 单根柱的宽度（CSS px）。 */
export const VELOCITY_BAR_WIDTH_PX = 3;
/** 一组内最多扇开几根柱（再多人眼已经分不开）。 */
export const VELOCITY_BAR_MAX_FAN = 4;
/** 聚合柱的宽度：比单柱宽 1px，提示"这一根代表多枚"。 */
export const VELOCITY_BAR_AGGREGATE_WIDTH_PX = 4;
/**
 * 同一和弦里相邻两根柱的错开量（**CSS** px）。
 *
 * 【为什么是 CSS px 而不是"一个物理像素"】上一版按 `Math.max(1, round(dpr))` 个
 * **物理**像素错开，于是同一个和弦在 dpr 1 / 1.25 / 1.5 下分别错开 1 / 0.8 / 1.33
 * CSS px —— 同一个手势在三块屏幕上三种手感。柱子是 CSS 尺寸的图形，错开量就该是
 * CSS 尺寸的量；落到设备像素由 `deviceSpan` 统一取整。
 */
export const VELOCITY_BAR_FAN_STEP_PX = 1;

/** 力度柱需要的最小音符形状（多一个可选通道，用于组内排序）。 */
export interface VelocityNoteLike extends MidiNoteLike {
    readonly channel?: number;
    /**
     * 力度（0–127）。
     *
     * 【为什么是可选】柱的**几何**（`velocityBarRects`）只关心起点像素列，不读力度；
     * 把它变成必填会让只画柱位置的调用方（测试夹具、位置测试）被迫编一个值。
     * 柱的**值**由 `velocityBarValue` 读它，缺省按 0 处理。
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
 * 计算力度柱的矩形。
 *
 * @param notes 音符表（读取顺序即下标顺序）
 * @param view 当前视口（只用到 `pxPerSec` / `scrollLeftPx`）
 * @param dpr 设备像素比（分组键是**物理**像素列）
 * @param range 可见区间（CSS px，缺省 = 全宽）
 *
 * 【为什么要 range】柱几何是"全部音符"的函数，但**只有可见的那几十列**会被画出来、
 * 被点中。5000 枚音符的 take 上，一次悬停要为空白的 4900 多列建 Map —— 而那些柱
 * 一根都看不见。给定区间之后，输出规模由"屏幕宽度"而不是"工程长度"决定。
 *
 * 【为什么区间之外的**和弦**不会被拆开】分组的键是**起点像素列**：同一个和弦的所有
 * 成员落在同一列（它们的 `startSec` 相同或只差亚像素），因此要么整组进、要么整组出。
 */
export function velocityBarRects(
    notes: readonly VelocityNoteLike[],
    view: MidiViewport,
    dpr = 1,
    range?: { readonly fromXPx: number; readonly toXPx: number },
): VelocityBarRect[] {
    const ratio = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
    const fromXPx = range && Number.isFinite(range.fromXPx) ? range.fromXPx : -Infinity;
    const toXPx = range && Number.isFinite(range.toXPx) ? range.toXPx : Infinity;
    /** 组键 = **物理像素列**；滚动时不会因为半格相位拆组。 */
    const groups = new Map<number, number[]>();
    for (let index = 0; index < notes.length; index += 1) {
        const note = notes[index]!;
        if (!Number.isFinite(note.startSec)) continue;
        const x = secToX(view, note.startSec);
        if (x < fromXPx || x > toXPx) continue;
        const column = Math.round(x * ratio);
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
                const span = deviceSpan(
                    column / ratio + lane * VELOCITY_BAR_FAN_STEP_PX,
                    VELOCITY_BAR_WIDTH_PX,
                    ratio,
                );
                out.push({
                    index: sorted[lane]!,
                    indices: [sorted[lane]!],
                    x: span.left,
                    width: span.width,
                    lane,
                });
            }
            continue;
        }
        /*
         * 聚合柱画在最右：它代表"这一列还有更多"，放在扇开区的末端才不会挡住前四根。
         */
        const aggregate = deviceSpan(
            column / ratio + (VELOCITY_BAR_MAX_FAN - 1) * VELOCITY_BAR_FAN_STEP_PX,
            VELOCITY_BAR_AGGREGATE_WIDTH_PX,
            ratio,
        );
        out.push({
            index: sorted[0]!,
            indices: sorted,
            x: aggregate.left,
            width: aggregate.width,
            lane: -1,
        });
    }
    return out;
}

/**
 * 纵向命中容差（CSS px）。
 *
 * 【为什么纵向要容差、横向不要】柱子只有 3px 宽，横向给 6px 容差才能用指针抓住它；
 * 而纵向是**值轴** —— 柱子的高度**就是**它的力度，柱子上方那块空白没有值。因此纵向
 * 只放 2px（触控板上的手指抖动、以及"贴着顶端那一下"），再高就属于"按在了空白里"。
 */
export const VELOCITY_BAR_HIT_SLOP_PX = 2;

/**
 * 柱子的**最小命中高度**（CSS px）。
 *
 * 力度 3 的柱子只有 2px 高，不给下限就等于"低力度的柱子点不中"。6px 与
 * \`MIDI_LANE_PADDING_PX\` 同一档，视觉上仍是"贴着底边的一小段"。
 */
export const VELOCITY_BAR_MIN_HIT_PX = 6;

/** 一次力度柱命中。 */
export interface VelocityBarHit {
    /** 主音符下标（聚合柱取组内第一枚）。 */
    readonly index: number;
    /** 该柱代表的**全部**音符下标。 */
    readonly indices: readonly number[];
    /**
     * 命中那根柱的几何（= 画出来的那一根）。
     *
     * 【为什么要把几何一起带出来】调用方常常紧接着要问"这根柱的值是多少"
     * （双击预填、右键菜单读数），而那要 `velocityBarValue(notes, rect)`。
     * 让它再算一遍 `velocityBarRects` 是第二份几何：多算一次是次要的，真正的
     * 代价是"命中的那一根"与"取值的那一根"要靠数组引用才连得起来。带来带去之后，
     * 它们是同一个对象。
     */
    readonly rect: VelocityBarRect;
}

/**
 * 一根柱子的力度：单柱 = 它自己；聚合柱 = 组内**最大**（与绘制同一条规则）。
 *
 * 【为什么必须抽出来】绘制、命中、双击预填三处都要算这个数。三处各写一遍，就会出现
 * "柱子画到 100、命中按 40 算"这种看不见的分叉 —— 而它恰恰是聚合柱最容易踩的坑。
 */
export function velocityBarValue(notes: readonly VelocityNoteLike[], bar: VelocityBarRect): number {
    let value = 0;
    for (const index of bar.indices) {
        const note = notes[index];
        if (note) value = Math.max(value, Math.round(note.velocity ?? 0));
    }
    return clampNoteVelocity(value);
}

/**
 * 一根柱子的纵向矩形 \`[top, bottom]\`（CSS px）。
 *
 * \`bottom\` 恒为力度 0 的 y（画布底边内侧），\`top\` 取"柱值对应的 y"与
 * "底边减去最小命中高度"里**更靠上**的那个 —— 后者保证低力度的柱子仍然抓得住。
 */
function velocityBarSpan(
    notes: readonly VelocityNoteLike[],
    bar: VelocityBarRect,
    heightPx: number,
): { readonly top: number; readonly bottom: number } {
    const bottom = velocityValueToY(0, heightPx);
    const valueTop = velocityValueToY(velocityBarValue(notes, bar), heightPx);
    return { top: Math.min(valueTop, bottom - VELOCITY_BAR_MIN_HIT_PX), bottom };
}

/**
 * **按列**命中：只看 x。只允许**涂抹**用它。
 *
 * 涂抹的语义是"我按在了空白里，横着扫过去，扫到哪根柱就刷哪根" —— 与指针高度无关，
 * 因此它必须只看 x。除此之外任何地方按列命中，都会重新长出"柱子上方的空白也能抓住
 * 柱子"那条缺陷（见 \`velocityBarAtPoint\`）。
 *
 * 【为什么"包含优先、其次最近"】矩形内部的点击距离记 0：指针落在柱身上时它就是那根柱，
 * 不该被旁边 1px 外的另一根抢走。只有落在缝里（距离都 > 0）才按距离取最近。
 * 距离相同时取后画的那一根（与卷帘的倒序命中一致）。
 */
export function velocityBarAtColumnX(args: {
    readonly notes: readonly VelocityNoteLike[];
    readonly v: MidiViewport;
    readonly xPx: number;
    readonly tolerancePx: number;
    readonly dpr?: number;
    /**
     * 预先算好的柱几何（见 `laneVelocityBars`）。
     *
     * 【为什么要传进来】悬停 / 涂抹是 120Hz 路径，而柱几何是"一帧一份"的。
     * 不传就每帧重算一次全部音符 —— 那正是这条路径上最大的浪费。
     */
    readonly rects?: readonly VelocityBarRect[];
}): VelocityBarHit | null {
    if (!Number.isFinite(args.xPx)) return null;
    const tolerance = Math.max(1, Number.isFinite(args.tolerancePx) ? args.tolerancePx : 6);
    let best: VelocityBarRect | null = null;
    let bestDistance = Infinity;
    for (const rect of args.rects ?? velocityBarRects(args.notes, args.v, args.dpr)) {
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
    return best == null ? null : { index: best.index, indices: best.indices, rect: best };
}

/**
 * **按点**命中：x 与 y **都**要落在柱子的矩形里。
 *
 * 按下 / 悬停 / 双击 / 右键一律走它。柱子的矩形见 \`velocityBarSpan\`：横向给
 * \`tolerancePx\`（3px 宽的柱子要抓得住），纵向只给 \`VELOCITY_BAR_HIT_SLOP_PX\`。
 *
 * 【为什么纵向必须有界】lane 的纵轴是力度值 —— 正因为如此，**柱子的高度就是它的
 * 值**。柱子上方那块空白没有值：指针停在那里时给出 \`ns-resize\` 光标加一个力度读数，
 * 是在告诉用户"你可以拖这根柱"，而它其实什么都没指着。
 */
export function velocityBarAtPoint(args: {
    readonly notes: readonly VelocityNoteLike[];
    readonly v: MidiViewport;
    readonly xPx: number;
    readonly yPx: number;
    readonly heightPx: number;
    readonly tolerancePx: number;
    readonly dpr?: number;
    /** 预先算好的柱几何（见 `velocityBarAtColumnX` 的同名字段）。 */
    readonly rects?: readonly VelocityBarRect[];
}): VelocityBarHit | null {
    if (!Number.isFinite(args.xPx) || !Number.isFinite(args.yPx)) return null;
    const tolerance = Math.max(1, Number.isFinite(args.tolerancePx) ? args.tolerancePx : 6);
    const heightPx = Math.max(1, Number.isFinite(args.heightPx) ? args.heightPx : 1);
    let best: VelocityBarRect | null = null;
    let bestDistance = Infinity;
    for (const rect of args.rects ?? velocityBarRects(args.notes, args.v, args.dpr)) {
        const left = rect.x;
        const right = rect.x + rect.width;
        const dx = args.xPx < left ? left - args.xPx : args.xPx > right ? args.xPx - right : 0;
        if (dx > tolerance) continue;
        const { top, bottom } = velocityBarSpan(args.notes, rect, heightPx);
        const dy = args.yPx < top ? top - args.yPx : args.yPx > bottom ? args.yPx - bottom : 0;
        if (dy > VELOCITY_BAR_HIT_SLOP_PX) continue;
        const distance = dx + dy;
        if (distance <= bestDistance) {
            bestDistance = distance;
            best = rect;
        }
    }
    return best == null ? null : { index: best.index, indices: best.indices, rect: best };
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
 * @param args 音符表、视口、指针 x / y、画布高、命中容差、当前选区下标
 * @returns 命中失败为 null；否则给出该柱的下标、预填值与是否保留选区
 */
export function planVelocityBarEdit(args: {
    readonly notes: readonly VelocityNoteLike[];
    readonly v: MidiViewport;
    readonly xPx: number;
    readonly yPx: number;
    readonly heightPx: number;
    readonly tolerancePx: number;
    readonly selectedIndices: readonly number[];
    readonly dpr?: number;
    /** 预先算好的柱几何（见 `velocityBarAtColumnX` 的同名字段）。 */
    readonly rects?: readonly VelocityBarRect[];
}): VelocityBarEditPlan | null {
    // 双击也走**按点**命中：在柱子上方 20px 的空白里双击不该弹出"固定力度"。
    const hit = velocityBarAtPoint(args);
    if (!hit) return null;
    const chosen = new Set(args.selectedIndices);
    /*
     * 值取组内**最大**力度：与绘制同一条规则（聚合柱的高度就是组内最高那根）。
     * 若这里取平均或首枚，用户双击看到的预填值会和柱子的顶端对不上。
     */
    const value = velocityBarValue(args.notes, hit.rect);
    return {
        indices: hit.indices,
        value,
        keepSelection: hit.indices.every((index) => chosen.has(index)),
    };
}
