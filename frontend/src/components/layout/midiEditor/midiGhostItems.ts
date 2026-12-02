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
 * 映射不出来的（邻居被反向 / 循环 / 播放速率推到窗口之外）就**丢掉**，不猜。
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
    resolveMidiClipWindow,
    sourceToProject,
    type MidiItemWindow,
} from "../../../features/midiEditor/itemWindow";

/** 一条邻居片段（只取映射需要的字段 + 它自己的音符）。 */
export interface MidiGhostItemSource {
    readonly clip: ClipInfo;
    readonly notes: readonly MidiNote[];
}

/**
 * 把同轨道其它片段的音符映射到**本片段的源域**并裁掉越界部分。
 *
 * @param args.itemWindow 本片段的源域窗口 —— 只用来裁切，不参与映射。
 */
export function ghostNotesFromItems(args: {
    readonly sources: readonly MidiGhostItemSource[];
    /** 本片段；null = 草稿态（没有坐标可映射，直接返回空）。 */
    readonly clip: ClipInfo | null;
    readonly itemWindow: MidiItemWindow;
    /** 越界容差（秒）：1ms 以下视为界内，避免浮点把边界上的音符裁掉。 */
    readonly toleranceSec?: number;
}): MidiNote[] {
    const { clip, itemWindow, sources } = args;
    if (!clip) return [];
    const tolerance = args.toleranceSec ?? 1e-3;
    const out: MidiNote[] = [];
    for (const source of sources) {
        const sourceWindow = resolveMidiClipWindow(source.clip);
        for (const note of source.notes) {
            const projectStart = sourceToProject(sourceWindow, note.startSec);
            const projectEnd = sourceToProject(sourceWindow, note.endSec);
            if (projectStart == null || projectEnd == null) continue;
            const startSec = projectToSource(itemWindow, projectStart);
            const endSec = projectToSource(itemWindow, projectEnd);
            if (startSec == null || endSec == null) continue;
            if (
                endSec <= itemWindow.sourceStartSec - tolerance ||
                startSec >= itemWindow.sourceEndSec + tolerance
            ) {
                continue;
            }
            out.push({
                ...note,
                startSec: Math.max(itemWindow.sourceStartSec, startSec),
                endSec: Math.min(itemWindow.sourceEndSec, endSec),
            });
        }
    }
    return out;
}
