/**
 * 片段**播放窗口**：这条片段在 take 里取用哪一段（**一遍**）。
 *
 * # 为什么它与「可编辑区」是两个东西
 *
 * 旧模块叫 `loopRegion`，它把两件事说成了一件事：
 *
 * 1. **放置**问题：这条片段取用 take 的哪一段；
 * 2. **内容**问题：哪些音符属于这条片段。
 *
 * 两者在非 Loop 片段上恰好同值，在 Loop 片段上则完全不同 —— Loop 的第 2、3 圈
 * 播的是**同一段** take，它们不是第二份内容。把窗口当成「可编辑区」之后，卷帘
 * 会按窗口画一圈「区外」遮罩与越界斜线，于是 take 里真实存在的音符被画成
 * 「不属于这里」—— 而它们本来就在这份 take 里，本来就可以编辑。
 *
 * 现在的分工是硬的：
 *
 * | 表面 | 回答什么 | 读什么 |
 * |---|---|---|
 * | 时间轴 | 这一段时间会响什么（含重复） | 自己的回绕装配 |
 * | MIDI 编辑器画布 | 这份 take 里有什么、我在编辑什么 | `resolveTakeExtent` |
 * | 编辑器标尺上的那条带 | 这条片段取用 take 的哪一段 | 本模块 |
 *
 * # 三种模式（与后端 `clip_playback_window_sec` 逐字段一致）
 *
 * | 模式 | 窗口 |
 * |---|---|
 * | 正放 | `[ss, ss + L·rate]` |
 * | 倒放 | `[se − L·rate, se]` |
 * | Loop | `[ss, ss + cycle]` |
 *
 * Loop 一行是本模块唯一与「循环」有关的知识，而它只回答**取用哪一段**，不回答
 * 「播几遍」。播几遍 = 片段长度 ÷ 周期，那是放置的事，不是内容的事。
 */
import { midiLoopCycleSec, type MidiItemWindow } from "./itemWindow";

/** 一条片段在源域里的取用窗口（闭开区间）。 */
export interface MidiPlayedWindow {
    /** 取用起点（源域秒，可为负 = 前导静音）。 */
    readonly startSec: number;
    /** 取用终点（源域秒，开区间）。 */
    readonly endSec: number;
    /** `endSec − startSec`，恒 ≥ 0。 */
    readonly lengthSec: number;
}

/**
 * 解析取用窗口（**唯一**答案）。
 *
 * | 模式 | 窗口 | 与存储字段的关系 |
 * |---|---|---|
 * | 正放 | `[ss, ss + L·rate]` | 终点由长度派生，不读存储的 `se` |
 * | 倒放 | `[se − L·rate, se]` | 起点由长度派生，`ss` 不参与 |
 * | Loop | `[ss, ss + cycle]` | `se` 只是周期锚点，与长度无关 |
 *
 * @param window 片段窗口（`itemWindow` 是唯一的翻译层）。
 */
export function resolvePlayedWindow(window: MidiItemWindow): MidiPlayedWindow {
    const rate =
        Number.isFinite(window.playbackRate) && window.playbackRate > 0 ? window.playbackRate : 1;
    const span = Math.max(
        0,
        (Number.isFinite(window.projectLengthSec) ? window.projectLengthSec : 0) * rate,
    );
    if (window.loopEnabled) {
        /*
         * 周期优先读宿主给的 `loopPeriodSec`，没有时退回存储窗口的跨度 ——
         * 与后端 `clip_loop_period_sec` 同一取值链（见 `itemWindow.midiLoopCycleSec`）。
         */
        const cycleSec = midiLoopCycleSec(window);
        return {
            startSec: window.sourceStartSec,
            endSec: window.sourceStartSec + cycleSec,
            lengthSec: cycleSec,
        };
    }
    if (window.reversed) {
        return {
            startSec: window.sourceEndSec - span,
            endSec: window.sourceEndSec,
            lengthSec: span,
        };
    }
    return {
        startSec: window.sourceStartSec,
        endSec: window.sourceStartSec + span,
        lengthSec: span,
    };
}

/**
 * 一枚音符是否**越过**取用窗口（只回答事实，不参与绘制）。
 *
 * 【为什么它存在】「这枚音符会被这条片段播放吗」是一个用户真的会问的问题，
 * 而悬停读数里的一句「（片段之外）」就是它唯一的出口。
 *
 * 【为什么它不画任何东西】旧实现把同一个判定拿去压暗画布、给音符打斜线、
 * 换透明度 —— 于是 take 里真实存在的一半内容被画成「不属于你」。判定本身没错，
 * 错的是**用一条放置语义去否定内容**：越过窗口的音符仍然在 take 里，仍然可以
 * 编辑，只是这一圈不播。
 *
 * @param note 源域音符。
 * @param played 取用窗口。
 * @param eps 容差（与 midiItemBounds 同一口径）。
 */
export function isOutsidePlayedWindow(
    note: { readonly startSec: number; readonly endSec: number },
    played: MidiPlayedWindow,
    eps: number = 1e-6,
): { readonly start: boolean; readonly end: boolean } {
    return {
        start: note.startSec < played.startSec - eps,
        end: note.endSec > played.endSec + eps,
    };
}
