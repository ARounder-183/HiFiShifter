/**
 * "在卷帘的某个 x 按下去" → "播放头应该落在工程域的哪一秒"。
 *
 * # 为什么必须是一个纯函数
 *
 * 这条换算同时被两处消费：空白单击定位与标尺拖动。任何一处自己写"然后写播放头"，
 * 都会漏掉另一处的一半规则。
 *
 * # 换算本身不在这里
 *
 * 规则只有一份，在 `features/timeline/clipConsumption` 的**交互层**：窗口之内给
 * 位置，窗口之外给 `null`。本模块只是它在"卷帘 + 片段"这两种输入下的入口 ——
 * 把 `ClipInfo` 换成已经解析好的 `ClipConsumption`，让调用方不必知道周期与锚点
 * 怎么算。
 *
 * # 为什么"窗口之外"是 `null` 而不是一个折回来的位置
 *
 * 旧实现有两个"总给一个答案"的版本：线性外延（点 6 秒 ⇒ 工程 16 秒，而片段只到
 * 14 秒）与 Loop 取模（点 6 秒 ⇒ 第 2 圈的 2 秒）。两者都会把光标送到一个**用户
 * 没有点、也没有声音**的位置 —— 可能是一条音频、一段空白，甚至另一条 MIDI 片段。
 * 那里没有位置，正确的答案是"不跳"。
 *
 * # 这里**没有**吸附，而且以后也不该有（I30）
 *
 * 吸附回答的是"这一笔落在哪个音乐位置上"；导航回答的是"我想听哪里"。后者没有
 * "落点"可言 —— 用户指着一段静音的中间，那里就是他想听的位置。
 *
 * 类型里没有网格、没有吸附开关，于是"导航顺手吸一下"写不出来。这不是洁癖：
 * 旧实现的签名里带着 `grid` 与 `snapEnabled`，于是点标尺上两格之间的位置会跳到
 * 最近的格点，缩放越大偏得越多（2000px/s 时一格 250px，点中间跳 125px）—— 而
 * 同一个应用里**时间轴的同一个手势不吸**。
 */
import type { ClipInfo } from "../../../features/session/sessionTypes";
import {
    resolveClipConsumptionFromClip,
    seekTargetForSource,
    type ClipConsumption,
} from "../../../features/timeline/clipConsumption";

/**
 * 求一次 seek 的**工程域**落点。
 *
 * @returns 工程域秒；**这个源秒不在片段的播放窗口里时返回 `null`**（调用方什么都不做）。
 */
export function resolveMidiSourceSeek(args: {
    readonly sourceSec: number;
    readonly clip: ClipInfo | null;
    /**
     * 草稿片段的消费描述（没有绑定片段时用）。
     *
     * 【为什么草稿也要一份消费描述】空编辑器里卷帘的 0 秒不是工程的 0 秒 —— 它
     * 是"开始编辑时新建的那个片段"的起点；草稿也有自己的长度，于是窗口之外同样
     * 没有位置。不传它，空面板里点标尺会把播放头送到工程开头，而画出来的音符
     * 却落在别处。
     */
    readonly draftConsumption?: ClipConsumption | null;
    /**
     * 播放头此刻的**工程域**秒。
     *
     * 【为什么定位需要它】Loop 片段里同一段内容会响 N 次。播放头在第 2 圈时点
     * 第 2 圈里的某个音，光标不该跳回第 1 圈 —— 没有这个入参就只剩下"恒第 1 圈"
     * 这一种答案，而它会让"点哪儿、光标在哪儿"在每一圈里都错一次。
     *
     * 缺省 0 = 播放头不在片段里 ⇒ 落第 1 圈。
     */
    readonly playheadSec?: number;
}): number | null {
    const consumption = args.clip
        ? resolveClipConsumptionFromClip(args.clip)
        : (args.draftConsumption ?? null);
    if (!consumption) return null;
    const target = seekTargetForSource(
        consumption,
        args.sourceSec,
        Number.isFinite(args.playheadSec) ? Number(args.playheadSec) : 0,
    );
    /*
     * 工程域没有负时间 —— 这是**唯一**的夹取，而且它是物理下界，不是片段边界。
     * 把它放在这里（而不是换算层）是刻意的：换算层回答"这两个域怎么对应"，
     * 播放头回答"这个域从哪儿开始"。混在一起就会长出第二种钳制。
     */
    return target == null ? null : Math.max(0, target);
}
