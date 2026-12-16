/**
 * MIDI 编辑器里**所有**用户可见名字的唯一来源。
 *
 * # 为什么必须有这一层
 *
 * 宿主的 item 常常没有名字，于是内核把内部身份（`ara-item-{guid}` /
 * `host-item-{guid}`）写进 `clip.name` 当兜底。那段字符串是**身份**，不是
 * 名字：它既不可读，也会在面包屑、菜单和检查器标题里原样出现。用户看到的是
 * 一串 GUID，而不是"我在编辑哪一段"。
 *
 * # 判据
 *
 * 一个名字只有在"不是内部身份"时才算名字：空串、`ara-item-` / `host-item-`
 * 前缀、纯 GUID（`{...}`）都按无名处理。兜底名由调用方给出序号 —— 序号是
 * 位置事实（第几个片段 / 第几条 take / 第几条轨道），不是身份。
 */
import type { MessageKey } from "../../../i18n/messages";

type TranslateVars = (key: MessageKey, vars: Record<string, string | number>) => string;

const INTERNAL_PREFIX = /^(?:ara|host)-item-/i;
const PURE_GUID = /^\{[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\}$/i;
/** 没有花括号的 GUID 也会从宿主漏进来（REAPER 的 `{...}` 有时被剥掉）。 */
const BARE_GUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

/** 这个名字是不是内部身份（不该出现在 UI 上）？ */
export function isInternalMidiName(name: string | null | undefined): boolean {
    const value = (name ?? "").trim();
    if (!value) return true;
    return INTERNAL_PREFIX.test(value) || PURE_GUID.test(value) || BARE_GUID.test(value);
}

/** 片段显示名：有真名就用真名，否则 `MIDI {n}`（n 从 1 起）。 */
export function midiClipDisplayName(
    clip: { readonly name: string },
    index: number | null,
    tVars: TranslateVars,
): string {
    if (!isInternalMidiName(clip.name)) return clip.name.trim();
    // 没有位置可用时（不在清单里）不编序号：说"未命名"比说"第 0 条"诚实。
    if (index == null) return tVars("midi_target_clip_unnamed", {});
    return tVars("midi_default_clip_name", { n: index + 1 });
}

/** Take 显示名：有真名就用真名，否则 `Take {n}`（n 从 1 起）。 */
export function midiTakeDisplayName(
    take: { readonly name: string },
    index: number | null,
    tVars: TranslateVars,
): string {
    if (!isInternalMidiName(take.name)) return take.name.trim();
    if (index == null) return tVars("midi_target_take_unnamed", {});
    return tVars("midi_take_default_name", { n: index + 1 });
}

/** 轨道显示名：有真名就用真名，否则 `Track {n}`（n 从 1 起）。 */
export function midiTrackDisplayName(
    track: { readonly name: string } | null | undefined,
    index: number | null,
    tVars: TranslateVars,
): string {
    if (track && !isInternalMidiName(track.name)) return track.name.trim();
    if (index == null) return tVars("midi_target_clip_unnamed", {});
    return tVars("midi_track_default_name", { n: index + 1 });
}
