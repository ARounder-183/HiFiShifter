/**
 * "在卷帘的某个 x 按下去" → "播放头应该落在工程域的哪一秒"。
 *
 * # 为什么必须是一个纯函数
 *
 * 这条换算同时被两处消费：空白单击定位（§6.4）与标尺拖动（§7.3）。任何一处
 * 自己写"吸附然后写播放头"，都会漏掉另一处的一半规则：
 *
 * - 吸附发生在**源域**（编辑器网格、音符起止都是源域秒），不是工程域；
 * - 源域 → 工程域要经过 `sourceToProject`（反向 / 循环 / 播放速率 / 裁剪窗口）；
 * - 映射不出来（源位置在窗口之前）时**不猜**，返回 null。
 *
 * # 为什么免吸附是"输入"而不是"读事件"
 *
 * 修饰键由调用方按用户配置的绑定判定（`modifier.noteNoSnap`），纯函数不读
 * `Shift`。旧实现把 Shift 写死在两处，用户改绑之后就"只有一部分控件听话"。
 */
import type { ClipInfo } from "../../../features/session/sessionTypes";
import type { MidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import { sourceToProject } from "./midiTimeMapping";

/**
 * 把源域秒吸到网格上（吸附关闭 / 网格非法时原样返回）。
 *
 * 【为什么优先 grid】Swing 与 Tempo Map 下"最近的格"不是
 * round(sec / gridSec) * gridSec —— 那是直线网格的公式。grid.snapSec()
 * 向**显示网格**要候选点，两者因此永远同一份（I18）。
 */
export function snapMidiSourceSec(args: {
    readonly sourceSec: number;
    readonly grid: MidiMusicalGrid;
    readonly snapEnabled: boolean;
}): number {
    if (!Number.isFinite(args.sourceSec)) return 0;
    if (!args.snapEnabled) return args.sourceSec;
    return args.grid.snapSec(args.sourceSec);
}

/**
 * 求一次 seek 的**工程域**落点。
 *
 * @returns 工程域秒；源位置无法映射（窗口之前）或输入非法时为 null。
 */
export function resolveMidiSourceSeek(args: {
    readonly sourceSec: number;
    readonly clip: ClipInfo | null;
    readonly snapEnabled: boolean;
    /** 音乐网格（I18）。 */
    readonly grid: MidiMusicalGrid;
    /** 用户按住"免吸附"修饰键 ⇒ 不做网格吸附（但仍做源→工程映射）。 */
    readonly noSnap: boolean;
    /**
     * 草稿片段的**工程域起点**（没有绑定片段时用）。
     *
     * 【为什么草稿也需要一个起点】空编辑器里卷帘的 0 秒不是工程的 0 秒 —— 它
     * 是"开始编辑时新建的那个片段"的起点。不传它，空面板里点标尺会把播放头
     * 送到工程开头，而画出来的音符却落在别处。
     */
    readonly draftStartSec?: number;
}): number | null {
    if (!Number.isFinite(args.sourceSec)) return null;
    const source = args.noSnap
        ? args.sourceSec
        : snapMidiSourceSec({
              sourceSec: args.sourceSec,
              grid: args.grid,
              snapEnabled: args.snapEnabled,
          });
    /*
     * 没有绑定片段时源域与工程域是同一个坐标系（面板只是一块空卷帘）：
     * 标尺仍然应该能移动播放头，否则用户在空面板里连"听一下这里"都做不到。
     */
    if (!args.clip) {
        const origin = Number.isFinite(args.draftStartSec) ? (args.draftStartSec as number) : 0;
        return Math.max(0, origin + source);
    }
    const project = sourceToProject(args.clip, source);
    if (project == null || !Number.isFinite(project)) return null;
    return project;
}
