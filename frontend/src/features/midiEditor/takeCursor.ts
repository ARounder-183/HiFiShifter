/**
 * take 秒 → 工程秒：**光标跳转**的唯一换算。
 *
 * # 为什么它不能直接用 `sourceToProjectClamped`
 *
 * 那个函数的上界是 `midiItemEndSourceSec` —— Loop 片段的**重复末端**
 * （`ss + L·rate`，即「圈数 × 周期」）。它的语义是「这个源位置在片段的工程范围
 * 里可以落在哪儿」，而**鬼影**需要它：Loop 邻居的第 2 圈音符确实落在第 2 圈。
 *
 * 编辑器的画布是 **take**，于是同一个源位置可能是 take 里另一段、根本不会被这条
 * 片段播到的内容。把它映射到第 2 圈的工程位置等于宣称「点这里会听到那里的声音」
 * —— 而那里播的其实是第 1 圈的另一段。
 *
 * 所以本模块的规则只有两条：
 *
 * 1. **先钳后映射**：take 位置钳进取用窗口，再换算。落点因此永远是「离你点的
 *    地方最近的那一秒」—— 窗口右侧一点点不会把播放头甩到片段末端。
 * 2. **Loop 恒取第 1 圈**：同一段 take 在 Loop 片段里会响 K 次，用户点的是**内容**，
 *    不是「第几次」。落回第 1 圈是唯一与「我点哪儿就听哪儿」一致的答案；跳到
 *    第 k 圈则取决于播放头此刻在第几圈 —— 同一个点击会有两种结果。
 *
 * # 为什么倒放的两端是反的
 *
 * 倒放片段从取用窗口**右端**开始播。所以「比窗口更靠后」的 take 位置是这条片段
 * **播之前**的内容（工程起点），「更靠前」的是**播完之后**（工程末端）。按源域两端
 * 钳、再按倒放换算，两个方向各自落在正确的那一端。
 */
import type { MidiItemWindow } from "./itemWindow";
import { resolvePlayedWindow } from "./playedWindow";

/**
 * 求一次跳转的工程域落点。
 *
 * @param args.window 片段取用窗口；`null` = 草稿（take 与工程同坐标系）。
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
    const played = resolvePlayedWindow(window);
    const clamped = Math.min(played.endSec, Math.max(played.startSec, takeSec));
    const offset = window.reversed ? played.endSec - clamped : clamped - played.startSec;
    const project = start + Math.max(0, offset) / rate;
    return Math.min(start + length, Math.max(start, project));
}
