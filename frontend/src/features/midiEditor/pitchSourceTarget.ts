/**
 * 「这个片段里的哪条 Take 是音高参考目标」的**唯一解析器**。
 *
 * # 为什么需要它
 *
 * 片段菜单的状态曾经读 Clip 的 active-take 扁平投影（`clip.midiPitchSource`），
 * 写入却读 `resolveActiveMidiTake(clip)`（active 是音频时退回第一条 MIDI Take）。
 * 两个答案可以指向不同的 Take —— 菜单勾着 A 的规则，点下去改的却是 B。
 *
 * 这里只回答一个问题：**当前 active Take 是 MIDI 吗？它的音高参考状态是什么？**
 * active 是音频时返回 `null`（不 fallback 到隐藏的非 active MIDI Take），
 * 因为菜单上的开关必须只作用于屏幕上那一条。
 *
 * 没有 `takes` 的旧扁平载荷才退回 Clip 自己的 MIDI 投影（takeId = null，
 * 后端按 active take 处理）。
 */
import type { ClipInfo, ClipTakeInfo } from "../session/sessionTypes";
import { normalizePitchSourceState, type MidiPitchSourceOptions } from "./pitchSource";
import { resolveTakeContentKind } from "../../utils/takeContentKind";

/** 片段级音高参考入口需要的全部信息（菜单与写入共用这一份）。 */
export interface MidiClipPitchSourceTarget {
    /** 写入时传给 API 的 takeId；null = 后端 active take（旧扁平载荷）。 */
    readonly takeId: string | null;
    /** 开关只读 `normalizePitchSourceState(...).enabled`，不读 `state != null`。 */
    readonly enabled: boolean;
    readonly options: MidiPitchSourceOptions;
    /** 旧 `pitch_reference` 只有镜像、没有新的可写状态。 */
    readonly legacyOnly: boolean;
    /** 目标 Take 名（设置窗口/作用域文案用）；旧扁平载荷用 Clip 名。 */
    readonly takeName: string | null;
}

function targetFromTake(take: ClipTakeInfo): MidiClipPitchSourceTarget | null {
    const kind = resolveTakeContentKind(take);
    if (kind === "audio") return null;
    const state = normalizePitchSourceState(take.midiPitchSource);
    return {
        takeId: take.id,
        enabled: state.enabled,
        options: state.options,
        legacyOnly: kind === "pitch_reference" && take.midiPitchSource == null,
        takeName: take.name || null,
    };
}

/**
 * 解析一个 Clip 的**当前 active Take** 是否是音高参考目标。
 *
 * - 有 `takes`：只认 `activeTakeId` 指向的那一条（缺 activeTakeId 时按既有约定取第一条）；
 *   active 是音频 → `null`，不 fallback 到别的 MIDI Take。
 * - 没有 `takes`：旧扁平载荷；Clip 投影是 MIDI 才有目标（takeId = null）。
 */
export function resolveMidiClipPitchSourceTarget(
    clip: ClipInfo | null | undefined,
): MidiClipPitchSourceTarget | null {
    if (!clip) return null;
    const takes = Array.isArray(clip.takes) ? clip.takes : [];
    if (takes.length > 0) {
        const active =
            clip.activeTakeId != null
                ? takes.find((take) => take.id === clip.activeTakeId)
                : takes[0];
        if (!active) return null;
        return targetFromTake(active);
    }
    const kind = resolveTakeContentKind(clip);
    if (kind === "audio") return null;
    const state = normalizePitchSourceState(clip.midiPitchSource);
    return {
        takeId: null,
        enabled: state.enabled,
        options: state.options,
        legacyOnly: kind === "pitch_reference" && clip.midiPitchSource == null,
        takeName: clip.name || null,
    };
}

/**
 * 当前 active Take 的 MIDI 源文件路径（「按轨道拆分」只在有源路径时可用）。
 *
 * 后端 `split_midi_clip_tracks` 读的是 active take 的 `source_path`；因此菜单也
 * 必须用同一条 Take 的路径门控，否则混合 Take 会显示一个点了必失败的入口。
 */
export function resolveMidiClipSourcePath(clip: ClipInfo | null | undefined): string | null {
    if (!clip) return null;
    const takes = Array.isArray(clip.takes) ? clip.takes : [];
    if (takes.length > 0) {
        const active =
            clip.activeTakeId != null
                ? takes.find((take) => take.id === clip.activeTakeId)
                : takes[0];
        return active?.midiSourcePath ?? null;
    }
    return clip.midiSourcePath ?? null;
}

/**
 * 横幅上「取自 X」的显示名：从**绑定的 Take** 读，而非 Clip 的 active 扁平投影。
 *
 * 旧实现读 clip.midiPitchReference —— 编辑器绑在非 active Take 上时，横幅会
 * 写出另一条 Take 的出处。没有 takes 的旧扁平载荷才退回 Clip 投影。
 */
export function resolveMidiClipPitchReferenceSourceName(
    clip: ClipInfo | null | undefined,
    boundTakeId: string | null | undefined,
): string | null {
    if (!clip) return null;
    const takes = clip.takes ?? [];
    if (takes.length === 0) return clip.midiPitchReference?.sourceName ?? null;
    return takes.find((take) => take.id === boundTakeId)?.midiPitchReference?.sourceName ?? null;
}
