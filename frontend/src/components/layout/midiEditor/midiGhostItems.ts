/**
 * 同轨道**其它 MIDI 片段**的鬼影音符（参考层）。
 *
 * # 为什么需要它
 *
 * 已有的鬼影是"**同片段**其它 take"，它只解决 take 对比。真实工作流里最高频的参照
 * 是"**同轨道上另一条 MIDI 片段**"：写和声、写对位、把副歌的鼓复制到主歌 ——
 * 都要看着邻居。
 *
 * # 坐标：画在**源域**
 *
 * 邻居的音符是它自己的源域秒，画到本片段上必须经过两次映射：
 * 邻居源域 → 工程域（`sourceToProject`）→ 本片段源域（`projectToSource`）。
 * 两次映射都是全域线性的（Loop 取模），所以"映射不出来"只有一种情形：本片段
 * 的取用跨度为零。邻居被反向 / 循环 / 播放速率推到窗口之外的音符**仍然**有
 * 工程位置 —— 它们由下面的裁切决定画不画，而不是由映射决定存不存在。
 *
 * # 裁切
 *
 * 落在本片段之外的鬼影不画：它们是"别的片段的内容"，画出来只会让用户以为自己
 * 在本片段里看到了越界音符 —— 而越界音符是有专门样式的。
 */
import type { MidiNote } from "../../../features/midiEditor/types";
import type { ClipInfo } from "../../../features/session/sessionTypes";
import {
    projectToSource,
    resolveClipConsumptionFromClip,
    sourceToProject,
    type ClipConsumption,
    type ClipConsumptionSource,
} from "../../../features/timeline/clipConsumption";

/**
 * 一条邻居片段（只取映射需要的窗口 + 它自己的音符）。
 *
 * 【为什么是 `window` 而不是 `clip`】邻居也可能是一条**混合 Take** 的片段：它的
 * 扁平字段是 active Take（常常是音频）的窗口，而鬼影画的是 MIDI Take 的音符。
 * 用扁平窗口做映射，鬼影会整体错位到另一个时间位置。窗口必须由调用方按
 * `projectClipForTake(neighbour, midiTake)` 投影好再传进来。
 */
export interface MidiGhostItemSource {
    readonly window: ClipConsumptionSource;
    readonly notes: readonly MidiNote[];
}

/**
 * 把同轨道其它片段的音符映射到**本片段的源域**并裁掉越界部分。
 *
 * @param args.consumption 本片段的消费描述 —— 只用来裁切，不参与映射。
 */
export function ghostNotesFromItems(args: {
    readonly sources: readonly MidiGhostItemSource[];
    /** 本片段；null = 草稿态（没有坐标可映射，直接返回空）。 */
    readonly clip: ClipInfo | null;
    readonly consumption: ClipConsumption;
    /** 越界容差（秒）：1ms 以下视为界内，避免浮点把边界上的音符裁掉。 */
    readonly toleranceSec?: number;
}): MidiNote[] {
    const { clip, consumption, sources } = args;
    if (!clip) return [];
    const tolerance = args.toleranceSec ?? 1e-3;
    const out: MidiNote[] = [];
    for (const source of sources) {
        const sourceConsumption = resolveClipConsumptionFromClip(source.window);
        for (const note of source.notes) {
            const projectStart = sourceToProject(sourceConsumption, note.startSec).projectSec;
            const projectEnd = sourceToProject(sourceConsumption, note.endSec).projectSec;
            const mappedA = projectToSource(consumption, projectStart)?.sourceSec;
            const mappedB = projectToSource(consumption, projectEnd)?.sourceSec;
            if (mappedA == null || mappedB == null) continue;
            /*
             * 反向片段会让 sourceToProject 变成递减映射：note.start 映射到
             * 更晚的工程时刻，note.end 映射到更早。直接沿用顺序会得到负长度
             * 鬼影（画成最小宽度点或落到错误位置），因此先按时间排序。
             */
            const startSec = Math.min(mappedA, mappedB);
            const endSec = Math.max(mappedA, mappedB);
            if (
                endSec <= consumption.passStartSec - tolerance ||
                startSec >= consumption.passEndSec + tolerance
            ) {
                continue;
            }
            out.push({
                ...note,
                startSec: Math.max(consumption.passStartSec, startSec),
                endSec: Math.min(consumption.passEndSec, endSec),
            });
        }
    }
    return out;
}
