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
 * 规则只有一份，在 `features/timeline/clipConsumption`：**不钳制**、Loop **保留
 * 当前圈**。本模块只是它在"卷帘 + 片段"这两种输入下的入口 —— 把 `ClipInfo` 换成
 * 已经解析好的 `ClipConsumption`，让调用方不必知道周期与锚点怎么算。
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
} from "../../../features/timeline/clipConsumption";

/**
 * 求一次 seek 的**工程域**落点。
 *
 * @returns 工程域秒。**不钳制**到片段两端 —— 点哪儿，光标就在哪儿（I202）。
 */
export function resolveMidiSourceSeek(args: {
    readonly sourceSec: number;
    readonly clip: ClipInfo | null;
    /**
     * 草稿片段的**工程域起点**（没有绑定片段时用）。
     *
     * 【为什么草稿也需要一个起点】空编辑器里卷帘的 0 秒不是工程的 0 秒 —— 它
     * 是"开始编辑时新建的那个片段"的起点。不传它，空面板里点标尺会把播放头
     * 送到工程开头，而画出来的音符却落在别处。
     */
    readonly draftStartSec?: number;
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
}): number {
    /*
     * 没有绑定片段时：源域与工程域是同一个坐标系（面板只是一块空卷帘）。
     * 标尺仍然应该能移动播放头，否则用户在空面板里连"听一下这里"都做不到。
     */
    if (args.clip == null) {
        const origin = Number.isFinite(args.draftStartSec) ? Number(args.draftStartSec) : 0;
        const takeSec = Number.isFinite(args.sourceSec) ? args.sourceSec : 0;
        return Math.max(0, origin + takeSec);
    }
    const projectSec = seekTargetForSource(
        resolveClipConsumptionFromClip(args.clip),
        args.sourceSec,
        Number.isFinite(args.playheadSec) ? Number(args.playheadSec) : 0,
    );
    /*
     * 工程域没有负时间 —— 这是**唯一的**夹取，而且它是物理下界，不是片段边界。
     * 把它放在这里（而不是换算层）是刻意的：换算层回答"这两个域怎么对应"，
     * 播放头回答"这个域从哪儿开始"。混在一起就会长出第二种钳制。
     */
    return Math.max(0, projectSec);
}
