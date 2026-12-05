/**
 * **可编辑区**：一条 MIDI 片段在编辑器里只有一个（I49）。
 *
 * # 它取代了什么
 *
 * "片段到哪儿结束"此前有三个互不相干的答案：
 *
 * | 判据 | 读的区间 | 在 Loop 片段上回答什么 |
 * |---|---|---|
 * | `itemBoundsOf(window)` | `[ss, se]`（存储窗口） | "超出**一个周期**的音符越界" |
 * | `isSourceBeyondWindow(note, window)` | `[ss, se]`（同上） | 同上（且**零生产调用**） |
 * | `consumedSourceInterval(window)` | `[ss, midiItemEndSourceSec]` | "超出**重复末端**才越界" |
 *
 * 卷帘同时用到 1 与 3：遮罩按 3 压暗、越界样式按 1 判定。于是在一个 5 圈的 Loop
 * 片段里，第 2 圈之后的音符**在时间轴上是正常播放、在卷帘里却是越界样式**。
 *
 * 现在只有一个答案：`resolveLoopRegion`。
 *
 * # 语义声明
 *
 * 编辑器只编辑 `[startSec, endSec)`。这个区间之外**没有内容** —— Loop 的其余圈是
 * **同一份内容**的重复播放，不是第二份数据。这条声明直接推出：
 *
 * - 卷帘不画重复（旧 §3c 已删除）；
 * - 遮罩只压暗区间之外；
 * - 越界判据 = `isBeyondRegion(note, region)`（**一个**）；
 * - 画布长度 = `endSec` + 一小节；
 * - `zoomToFit` / `End` 键 / 滚动上限全部读它。
 *
 * # 与时间轴的分工
 *
 * | 表面 | 画什么 | 为什么 |
 * |---|---|---|
 * | 时间轴片段 | **播放结果**（含 Loop 重复） | 它回答"这一段时间会响什么" |
 * | 卷帘 | **内容**（一份，无重复） | 它回答"我在编辑什么" |
 * | 参数编辑器 MIDI 层 | **播放结果**（与时间轴同源） | 它叠在音频波形上，必须与耳朵听到的一致 |
 *
 * 这条分工由静态门禁 `G-NO-LOOP-TILING` 钉住（卷帘目录下不得出现按周期平移重画）。
 */
import { midiItemEndSourceSec, midiLoopCycleSec, type MidiItemWindow } from "./itemWindow";

/** 浮点容差（与 `midiItemBounds` 同一口径）。 */
export const MIDI_REGION_EPS_SEC = 1e-6;

/** 一条片段在源域里的**可编辑区**。 */
export interface LoopRegion {
    /** 可编辑区起点（源域秒）。 */
    readonly startSec: number;
    /** 可编辑区终点（源域秒，闭开区间）。 */
    readonly endSec: number;
    /** 循环周期（源域秒）；未 Loop 时 = `endSec - startSec`。 */
    readonly cycleSec: number;
    /** 工程里播放几圈（>= 1；未 Loop 恒 1）。 */
    readonly repeatCount: number;
    /** 是否 Loop。 */
    readonly looped: boolean;
    /**
     * 播放区末端（源域）。
     *
     * **只给时间轴与读数用，卷帘不得读它** —— 读它就是把"播到哪儿"当成"编到哪儿"，
     * 那正是旧实现把画布展开到 768 s 的成因。
     */
    readonly playableEndSec: number;
}

/**
 * 解析可编辑区（**唯一**答案）。
 *
 * | 模式 | `[startSec, endSec]` | `cycleSec` | `repeatCount` |
 * |---|---|---|---|
 * | 正放非 Loop | `[ss, ss + L·rate]` | `L·rate` | 1 |
 * | 倒放 | `[se − L·rate, se]` | `L·rate` | 1 |
 * | Loop | `[ss, ss + cycle]` | `midiLoopCycleSec` | `round(L·rate / cycle)` |
 */
export function resolveLoopRegion(window: MidiItemWindow): LoopRegion {
    const span = Math.max(
        0,
        (Number.isFinite(window.projectLengthSec) ? window.projectLengthSec : 0) *
            (Number.isFinite(window.playbackRate) && window.playbackRate > 0
                ? window.playbackRate
                : 1),
    );
    const playableEndSec = midiItemEndSourceSec(window);
    if (window.loopEnabled) {
        const cycleSec = midiLoopCycleSec(window);
        return {
            startSec: window.sourceStartSec,
            endSec: window.sourceStartSec + cycleSec,
            cycleSec,
            repeatCount: Math.max(1, Math.round(span / Math.max(1e-9, cycleSec))),
            looped: true,
            playableEndSec,
        };
    }
    if (window.reversed) {
        return {
            startSec: window.sourceEndSec - span,
            endSec: window.sourceEndSec,
            cycleSec: span,
            repeatCount: 1,
            looped: false,
            playableEndSec,
        };
    }
    return {
        startSec: window.sourceStartSec,
        endSec: window.sourceStartSec + span,
        cycleSec: span,
        repeatCount: 1,
        looped: false,
        playableEndSec,
    };
}

/** 可编辑区的长度（秒）。 */
export function loopRegionLengthSec(region: LoopRegion): number {
    return Math.max(0, region.endSec - region.startSec);
}

/** 一枚音符在可编辑区边界上处于什么状态（只回答事实；界外音符不删除、不改写）。 */
export interface RegionBeyond {
    /** 起点在区域之前。 */
    readonly start: boolean;
    /** 终点在区域之后。 */
    readonly end: boolean;
}

/**
 * 这枚音符是否落在可编辑区之外（**唯一**越界判据，取代旧的三份）。
 *
 * 参数只要 `{ startSec, endSec }`：模型里流通的是这两个数（`consumeWindow`），
 * 再要求一个完整 `LoopRegion` 只会逼调用方自己拼一个 —— 那就是第二份构造点。
 *
 * 【为什么越界不删除】导入的 SMF / 宿主里已有的越界音符是用户的素材；静默删掉
 * 比显示错位置糟糕得多。它们被画成"越界样式"（降透明 + 稀疏斜线），仍然可编辑。
 */
export function isBeyondRegion(
    note: { readonly startSec: number; readonly endSec: number },
    region: { readonly startSec: number; readonly endSec: number },
    eps: number = MIDI_REGION_EPS_SEC,
): RegionBeyond {
    return {
        start: note.startSec < region.startSec - eps,
        end: note.endSec > region.endSec + eps,
    };
}
