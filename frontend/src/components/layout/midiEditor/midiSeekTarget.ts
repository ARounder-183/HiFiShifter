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
 * 规则只有一份，在 `features/midiEditor/takeCursor`：**先钳后映射**，Loop 恒取
 * 第 1 圈。本模块只是它在"卷帘 + 片段"这两种输入下的入口 —— 把 `ClipInfo` 换成
 * 已经解析好的 `MidiItemWindow`，让调用方不必知道窗口怎么算。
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
import { resolveMidiClipWindow } from "../../../features/midiEditor/itemWindow";
import { takeSecToProjectSec } from "../../../features/midiEditor/takeCursor";

/**
 * 求一次 seek 的**工程域**落点。
 *
 * @returns 工程域秒，恒有值且恒在片段范围内（草稿态见 `draftStartSec`）。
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
}): number {
    /*
     * 没有绑定片段时窗口为 null：源域与工程域是同一个坐标系（面板只是一块空卷帘）。
     * 标尺仍然应该能移动播放头，否则用户在空面板里连"听一下这里"都做不到。
     */
    return takeSecToProjectSec({
        window: args.clip == null ? null : resolveMidiClipWindow(args.clip),
        takeSec: args.sourceSec,
        draftStartSec: args.draftStartSec,
    });
}
