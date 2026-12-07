/**
 * 吸附**目标集合**：网格之外，音符还能吸到哪里。
 *
 * # 为什么需要
 *
 * 吸附此前只有"网格"一个目标。于是"把音符拖到片段末端"这件事只能靠**钳制**
 * （`midiItemBounds`）—— 用户感受到的是"拖到那里就拖不动了"，而不是"到了"。
 * DAW 里这是**吸附**：到了，并且告诉你到了。
 *
 * # 四条规则
 *
 * | 项 | 值 | 理由 |
 * |---|---|---|
 * | 判定单位 | **像素**（默认 8px） | 秒阈值在不同缩放下是"有时吸不到、有时到处吸" |
 * | 优先级 | `grid > itemEnd > itemStart > playhead > note` | 同距离时按优先级；不同距离时按距离 |
 * | 默认开启 | `grid` + `item*` | 音符吸附在密集处会"到处吸"，默认关 |
 * | 与钳制的关系 | 吸附在前，钳制在后 | 钳制是物理边界，吸附是心理目标 |
 *
 * # 为什么是一个"网格装饰器"
 *
 * 落点由 `planMoveNotes` / `planResizeNotes` / `planDrawNote` 三个纯函数计算，
 * 它们只知道 `grid.snapSec(sec)`。把目标集合做成**同一个接口的装饰器**
 * （`withMidiSnapTargets`），三个 planner 一行都不用改，而"吸附到哪"仍然只有
 * 一处回答 —— 比给三个函数各加一个参数可靠得多（三个参数就有三个忘记传的机会）。
 */
import type { MidiMusicalGrid } from "./musicalGrid";
import type { MidiNote } from "./types";

/** 吸附目标的种类（顺序即同距离时的优先级）。 */
export type MidiSnapTargetKind =
    "grid" | "itemEnd" | "contentEnd" | "itemStart" | "playhead" | "note";

/** 一个候选落点。 */
export interface MidiSnapCandidate {
    readonly kind: MidiSnapTargetKind;
    readonly sec: number;
}

/** 哪几类目标参与吸附。 */
export interface MidiSnapTargets {
    readonly grid: boolean;
    readonly item: boolean;
    /**
     * **内容长度末端**（take 自己的循环周期，见 `takeLength`）。
     *
     * 【为什么与 `item` 分开】片段边界是"放置"的末端（时间轴上的矩形右缘），
     * 内容长度末端是"这条 take 的循环点"。Loop 打开时两者常常不重合：一个 4 秒的
     * 内容放在 12 秒的片段里循环 3 遍，把音符尾巴对到循环点才是用户想要的。
     *
     * 【为什么默认关】它只对"内容比片段短"的 take 有意义；默认打开会让绝大多数
     * 普通片段多出一个用户没要求的吸附点。
     */
    readonly contentEnd: boolean;
    readonly playhead: boolean;
    readonly note: boolean;
}

/** 出厂默认：网格 + 片段边界（音符吸附在密集处会"到处吸"）。 */
export const DEFAULT_MIDI_SNAP_TARGETS: MidiSnapTargets = {
    grid: true,
    item: true,
    contentEnd: false,
    playhead: false,
    note: false,
};

/** 同距离时的优先级（数字越小越优先）。 */
const PRIORITY: Record<MidiSnapTargetKind, number> = {
    grid: 0,
    itemEnd: 1,
    contentEnd: 2,
    itemStart: 3,
    playhead: 4,
    note: 5,
};

/**
 * 收集 `aroundSec` 附近 `radiusSec` 内的全部候选落点。
 *
 * 【为什么要给半径】没有半径就必须枚举整条 take 的每一枚音符起止 —— 一次拖动
 * 有 60 帧，帧帧 O(n) 会把 20000 枚音符的 take 拖成幻灯片。给了半径之后，
 * 音符候选只在"附近"这一段里找。
 */
export function collectMidiSnapCandidates(args: {
    readonly grid: MidiMusicalGrid;
    readonly itemStartSec: number;
    readonly itemEndSec: number;
    /** 内容长度末端（take 的循环点）；`null` = 不提供这个目标。 */
    readonly contentEndSec: number | null;
    readonly playheadSourceSec: number | null;
    readonly notes: readonly MidiNote[];
    readonly aroundSec: number;
    readonly radiusSec: number;
    readonly targets: MidiSnapTargets;
}): readonly MidiSnapCandidate[] {
    const out: MidiSnapCandidate[] = [];
    const around = Number.isFinite(args.aroundSec) ? args.aroundSec : 0;
    const radius = Math.max(0, Number.isFinite(args.radiusSec) ? args.radiusSec : 0);
    if (args.targets.grid) {
        out.push({ kind: "grid", sec: args.grid.snapSec(around) });
    }
    if (args.targets.item) {
        if (Number.isFinite(args.itemStartSec)) {
            out.push({ kind: "itemStart", sec: args.itemStartSec });
        }
        if (Number.isFinite(args.itemEndSec)) {
            out.push({ kind: "itemEnd", sec: args.itemEndSec });
        }
    }
    if (args.targets.contentEnd && args.contentEndSec != null) {
        if (Number.isFinite(args.contentEndSec)) {
            out.push({ kind: "contentEnd", sec: args.contentEndSec });
        }
    }
    if (args.targets.playhead && args.playheadSourceSec != null) {
        if (Number.isFinite(args.playheadSourceSec)) {
            out.push({ kind: "playhead", sec: args.playheadSourceSec });
        }
    }
    if (args.targets.note) {
        for (const note of args.notes) {
            for (const sec of [note.startSec, note.endSec]) {
                if (!Number.isFinite(sec)) continue;
                if (Math.abs(sec - around) <= radius) out.push({ kind: "note", sec });
            }
        }
    }
    return out;
}

/**
 * 最近的候选落点（同距离时按优先级）。
 *
 * @returns 命中时给出落点与种类；全部超阈值时返回 null（调用方退回原值）。
 */
export function nearestMidiSnap(
    candidates: readonly MidiSnapCandidate[],
    sec: number,
    thresholdSec: number,
): { readonly sec: number; readonly kind: MidiSnapTargetKind } | null {
    const target = Number.isFinite(sec) ? sec : 0;
    const threshold = Math.max(0, Number.isFinite(thresholdSec) ? thresholdSec : 0);
    let best: MidiSnapCandidate | null = null;
    let bestDistance = Number.POSITIVE_INFINITY;
    for (const candidate of candidates) {
        const distance = Math.abs(candidate.sec - target);
        if (distance > threshold) continue;
        if (best === null || distance < bestDistance - 1e-12) {
            best = candidate;
            bestDistance = distance;
            continue;
        }
        // 同距离：优先级；同优先级：先来的（收集顺序即声明顺序）。
        if (Math.abs(distance - bestDistance) <= 1e-12) {
            if (PRIORITY[candidate.kind] < PRIORITY[best.kind]) best = candidate;
        }
    }
    return best === null ? null : { sec: best.sec, kind: best.kind };
}

/**
 * 把目标集合**装到网格上**：返回一个 `snapSec` 会先看目标、再看网格的网格。
 *
 * 其余成员（`stepSecAt` / `snapNotes` / `gridSec` …）原样委托 —— 它仍然是一个
 * `MidiMusicalGrid`，所以三个 planner 与它们的调用方都不需要知道这里发生了什么。
 *
 * @param args.thresholdPx 吸附判定的像素阈值（缺省 8px）。
 * @param args.pxPerSec 当前横向缩放（把像素阈值换成秒）。
 */
export function withMidiSnapTargets(
    grid: MidiMusicalGrid,
    args: {
        readonly itemStartSec: number;
        readonly itemEndSec: number;
        /** 内容长度末端（take 的循环点）；`null` = 不提供这个目标。 */
        readonly contentEndSec: number | null;
        readonly playheadSourceSec: number | null;
        readonly notes: readonly MidiNote[];
        readonly targets: MidiSnapTargets;
        readonly pxPerSec: number;
        readonly thresholdPx?: number;
    },
): MidiMusicalGrid {
    const pxPerSec = Number.isFinite(args.pxPerSec) && args.pxPerSec > 1e-9 ? args.pxPerSec : 1e-9;
    const thresholdPx = args.thresholdPx ?? 8;
    const radiusSec = thresholdPx / pxPerSec;
    return {
        ...grid,
        snapSec: (sec: number): number => {
            /*
             * 网格是**兜底**，因此不设阈值：它永远有一个落点，而"有时候吸附什么都不做"
             * 读起来就是 bug。阈值只用于**新增**的目标（片段边界 / 播放头 / 音符）：
             * 它们只有在"比最近的格点更近、且足够近"时才赢。
             *
             * 这条差别正是"拖到片段末端"能成立的原因：末端通常不在格上，但它比
             * 最近的格点更近，于是赢；而离得远时（用户只是想把音符挪半格）网格照常吸。
             */
            const gridSec = args.targets.grid ? grid.snapSec(sec) : sec;
            const others = collectMidiSnapCandidates({
                grid,
                itemStartSec: args.itemStartSec,
                itemEndSec: args.itemEndSec,
                contentEndSec: args.contentEndSec,
                playheadSourceSec: args.playheadSourceSec,
                notes: args.notes,
                aroundSec: sec,
                radiusSec,
                targets: { ...args.targets, grid: false },
            });
            const hit = nearestMidiSnap(others, sec, radiusSec);
            if (hit === null) return gridSec;
            const gridDistance = args.targets.grid
                ? Math.abs(gridSec - sec)
                : Number.POSITIVE_INFINITY;
            return Math.abs(hit.sec - sec) < gridDistance - 1e-12 ? hit.sec : gridSec;
        },
    };
}
