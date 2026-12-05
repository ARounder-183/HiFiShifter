/**
 * take 秒 → 工程秒：**光标跳转**的唯一换算。
 *
 * # 为什么它不能直接用 `sourceToProjectClamped`
 *
 * 那个函数的上界是 `midiItemEndSourceSec` —— 片段的**工程末端**折算回源域
 * （Loop 上是「圈数 × 周期」）。它的语义是「这个源位置在片段的工程范围里可以落在
 * 哪儿」，而**鬼影**需要它：Loop 邻居的第 2 圈音符确实落在第 2 圈。
 *
 * 编辑器画布是 **take**，于是同一个源位置可能是 take 里另一段、根本不会被这条
 * 片段播到的内容。把它映射到第 2 圈的工程位置等于宣称「点这里会听到那里的声音」
 * —— 而那里播的其实是第 1 圈的另一段。
 *
 * 所以本模块的规则只有两条：
 *
 * 1. **先钳后映射**：take 位置先钳进「这条片段**一遍**取用到的跨度」，再换算。
 *    落点因此永远是「离你点的地方最近的那一秒」—— 窗口右侧一点点不会把播放头
 *    甩到片段末端之外。
 * 2. **Loop 恒取第 1 圈**：同一段 take 在 Loop 片段里会响 K 次，用户点的是**内容**，
 *    不是「第几次」。落回第 1 圈是唯一与「我点哪儿就听哪儿」一致的答案；跳到
 *    第 k 圈则取决于播放头此刻在第几圈 —— 同一个点击会有两种结果。
 *
 * # 为什么倒放的两端是反的
 *
 * 倒放片段从取用跨度**右端**开始播。所以「比它更靠后」的 take 位置是这条片段
 * **播之前**的内容（工程起点），「更靠前」的是**播完之后**（工程末端）。按源域
 * 两端钳、再按倒放换算，两个方向各自落在正确的那一端。
 *
 * # 这里为什么还要读窗口
 *
 * 这是编辑器里**唯一**读 `MidiItemWindow` 的地方，而且它不产出任何界面：光标要
 * 落在工程域的某一秒，就必须知道这份 take 被放在哪儿。窗口出现在这里是一次
 * 坐标换算的输入，不是一条画给用户看的边界 —— 编辑器上没有窗口。
 */
import { midiLoopCycleSec, type MidiItemWindow } from "./itemWindow";

/**
 * 这条片段**一遍**取用 take 的哪一段（源域秒）。
 *
 * 与后端 `clip_playback_window_sec` 逐字段一致，但它唯一的消费者是下面那次换算：
 *
 * | 模式 | 跨度 |
 * |---|---|
 * | 正放 | `[ss, ss + L·rate]` |
 * | 倒放 | `[se − L·rate, se]` |
 * | Loop | `[ss, ss + cycle]`（只有一遍） |
 */
function consumedOnceSpan(window: MidiItemWindow): { startSec: number; endSec: number } {
    const rate =
        Number.isFinite(window.playbackRate) && window.playbackRate > 0 ? window.playbackRate : 1;
    const lengthSec = Number.isFinite(window.projectLengthSec) ? window.projectLengthSec : 0;
    const span = Math.max(0, lengthSec * rate);
    if (window.loopEnabled) {
        const cycleSec = midiLoopCycleSec(window);
        return { startSec: window.sourceStartSec, endSec: window.sourceStartSec + cycleSec };
    }
    if (window.reversed) {
        return { startSec: window.sourceEndSec - span, endSec: window.sourceEndSec };
    }
    return { startSec: window.sourceStartSec, endSec: window.sourceStartSec + span };
}

/**
 * 求一次跳转的工程域落点。
 *
 * @param args.window 片段窗口；`null` = 草稿（take 与工程同坐标系）。
 * @param args.takeSec take 秒（非有限值按 take 原点处理）。
 * @param args.draftStartSec 草稿片段的工程域起点。
 * @returns 工程域秒，恒有值且恒在片段范围内。
 */
export function takeSecToProjectSec(args: {
    readonly window: MidiItemWindow | null;
    readonly takeSec: number;
    readonly draftStartSec?: number;
}): number {
    const takeSec = Number.isFinite(args.takeSec) ? args.takeSec : 0;
    if (args.window == null) {
        /*
         * 草稿：还没有片段，take 与工程是同一个坐标系。面板仍然应该能移动播放头，
         * 否则用户在空面板里连「听一下这里」都做不到。草稿也没有「片段之外」——
         * 它连片段都还没有，所以这里不钳制。
         */
        const origin = Number.isFinite(args.draftStartSec) ? Number(args.draftStartSec) : 0;
        return Math.max(0, origin + takeSec);
    }
    const window = args.window;
    const start = window.projectStartSec;
    const length = Math.max(0, window.projectLengthSec);
    const rate =
        Number.isFinite(window.playbackRate) && window.playbackRate > 0 ? window.playbackRate : 1;
    const consumed = consumedOnceSpan(window);
    const clamped = Math.min(consumed.endSec, Math.max(consumed.startSec, takeSec));
    const offset = window.reversed ? consumed.endSec - clamped : clamped - consumed.startSec;
    const project = start + Math.max(0, offset) / rate;
    return Math.min(start + length, Math.max(start, project));
}
