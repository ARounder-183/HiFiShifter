/**
 * MIDI 源选择器的条目清单（纯函数，可单测）。
 *
 * 【为什么单独一个模块】组件文件只导出组件 —— 否则 Fast Refresh 会因为
 * "同一文件既有组件又有普通导出"而失效。清单本身是纯数据，和 React 无关。
 */
import { clipHasMidiTake } from "../../../utils/takeContentKind";
import type { ClipInfo, TrackInfo } from "../../../features/session/sessionTypes";
import type { MessageKey } from "../../../i18n/messages";

/** 无绑定时的占位值：它必须出现在选项里，否则 Select 会显示空白。 */
export const NONE_VALUE = "__hfs_midi_none__";

/**
 * 源下拉的条目清单。
 *
 * 【判据是"这条 Clip 里有没有 MIDI Take"】扁平判据会把混合 Take 的 Clip 在
 * active 是音频时判成音频 —— 用户在源列表里找不到它。分组只是让同一轨道上的
 * 多段挨在一起；组内按起点排序，因为 Redux 数组顺序不等于时间顺序。
 */
export function buildMidiSourceEntries(args: {
    readonly clips: readonly ClipInfo[];
    readonly tracks: readonly TrackInfo[];
    readonly t: (key: MessageKey) => string;
    readonly clipLabel: (name: string, trackName: string) => string;
}): Array<{ value: string; label: string } | { separator: true }> {
    const midiClips = args.clips.filter((entry) => clipHasMidiTake(entry));
    const trackName = (trackId: string) =>
        args.tracks.find((entry) => entry.id === trackId)?.name ?? "";
    const grouped = new Map<string, typeof midiClips>();
    for (const entry of midiClips) {
        const key = trackName(entry.trackId) || entry.trackId;
        const list = grouped.get(key);
        if (list) list.push(entry);
        else grouped.set(key, [entry]);
    }
    if (midiClips.length === 0) {
        return [{ value: NONE_VALUE, label: args.t("midi_editor_source_empty") }];
    }
    const out: Array<{ value: string; label: string } | { separator: true }> = [];
    let first = true;
    for (const [group, list] of grouped) {
        if (!first) out.push({ separator: true });
        first = false;
        for (const entry of [...list].sort((a, b) => a.startSec - b.startSec)) {
            out.push({ value: entry.id, label: args.clipLabel(entry.name, group) });
        }
    }
    return out;
}
