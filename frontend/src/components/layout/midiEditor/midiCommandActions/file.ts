/**
 * 片段级动作：SMF 复制、系统剪贴板、导出 .mid、在宿主编辑器里打开。
 *
 * 它们不改音符表，也不进撤销栈 —— 它们把这条 take 交给**外部世界**。
 */
import { coreApi } from "../../../../services/api/core";
import { paramsApi } from "../../../../services/api/params";

import { type MidiCommandContext } from "./context";

export async function copySelectionAsSmf(ctx: MidiCommandContext) {
    const { clip, selectedIndices, showNotice, t, takeId } = ctx;
    const clipId = clip?.id;
    const indices = selectedIndices();
    if (!clipId || indices.length === 0) {
        showNotice(t("midi_smf_empty"));
        return;
    }
    const result = await paramsApi.copyMidiNotes(clipId, takeId || null, indices);
    if (!result?.ok) {
        showNotice(t("midi_smf_empty"));
        return;
    }
    showNotice(t("midi_copy_smf"));
}

export async function copyMidiToClipboard(ctx: MidiCommandContext) {
    const { clip, reportFailure, showNotice, t, takeId } = ctx;
    if (!clip) return;
    const result = await paramsApi.copyMidiTake(clip.id, takeId || null);
    if (result && result.ok === false) {
        reportFailure(result.error ?? "midi_copy_failed");
        return;
    }
    showNotice(t("midi_copied"));
}

export async function exportMidi(ctx: MidiCommandContext) {
    const { clip, showError, t } = ctx;
    if (!clip) return;
    const picked = await coreApi.pickMidiOutputPath();
    if (!picked.ok || picked.canceled || !picked.path) return;
    const result = await paramsApi.exportMidiTake(clip.id, picked.path);
    if (result && result.ok === false) showError(t("midi_export_failed"));
}

/**
 * 导出**选中的音符**为 .mid（M-05）。
 *
 * 【为什么复用 export_midi_take 而不是新命令】导出器只有一份（`midi_export`），
 * 多一个命令就多一份"SMF 怎么写"的分支。这里只多传一个下标集合，tempo map /
 * 拍号 / 调号 / 通道仍由同一份编码器写出 —— 一个只含选中音符的 .mid 依然能在
 * 别的 DAW 里按原来的速度播放。
 */
export async function exportSelectionMidi(ctx: MidiCommandContext) {
    const { clip, selectedIndices, showError, showNotice, t } = ctx;
    if (!clip) return;
    const indices = selectedIndices();
    if (indices.length === 0) {
        showNotice(t("midi_smf_empty"));
        return;
    }
    const picked = await coreApi.pickMidiOutputPath();
    if (!picked.ok || picked.canceled || !picked.path) return;
    const result = await paramsApi.exportMidiTake(clip.id, picked.path, indices);
    if (result && result.ok === false) showError(t("midi_export_failed"));
}

export async function openHostEditor(ctx: MidiCommandContext) {
    const { clip, reportFailure } = ctx;
    if (!clip) return;
    const result = await paramsApi.openHostMidiEditor(clip.id);
    if (result && result.ok === false) reportFailure(result.error ?? "");
}
