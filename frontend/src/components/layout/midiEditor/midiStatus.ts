/**
 * MIDI 面板的**状态结论**（纯函数）。
 *
 * 状态只回答"现在必须知道的一件事"：错误 / 只读 / 隐藏通道 / 音高来源 / 草稿。
 * 它不再是工具条右上角的常驻文本，而是画布左下角的一行；工具条只放控件。
 */
import { MIDI_CHANNEL_COUNT, countChannels } from "../../../features/midiEditor/channels";
import { pitchSourceMaskLabel } from "../../../features/midiEditor/pitchSource";
import { pitchSourceParticipation } from "../../../features/midiEditor/pitchRow";
import type { MidiShellModel } from "./midiModelFacades";

export interface MidiStatusEntry {
    readonly tone: "neutral" | "accent" | "warning" | "danger";
    readonly text: string;
    readonly detail?: string;
}

/**
 * 状态优先级：**顺序即优先级**，只渲染第一条。
 *
 * 错误在最前：它是唯一「用户现在必须知道」的状态。只读/角色次之（它们解释
 * "为什么有些东西点不动"），空态最后。瞬态过程（busy / loading）永不上屏。
 */
export function collectMidiStatuses(shell: MidiShellModel): MidiStatusEntry[] {
    const { t, tVars } = shell;
    const out: MidiStatusEntry[] = [];
    if (shell.error)
        out.push({ tone: "danger", text: shell.error, detail: shell.errorDetail || undefined });
    else if (shell.notice) out.push({ tone: "neutral", text: shell.notice });
    if (!shell.canWrite) {
        out.push({
            tone: "warning",
            text: t("midi_readonly_host"),
            detail: t("midi_readonly_host_hint"),
        });
    }
    if (shell.takeReadonly) {
        out.push({ tone: "warning", text: t("midi_take_readonly") });
    }
    const hiddenChannels = MIDI_CHANNEL_COUNT - countChannels(shell.midiSettings.visibleChannels);
    if (hiddenChannels > 0) {
        out.push({
            tone: "neutral",
            text: tVars("midi_hidden_channels", { n: hiddenChannels }),
        });
    }
    if (shell.snapshot?.pitchSource?.enabled) {
        const source = shell.snapshot.pitchSource.options;
        const flatten = t(
            source.flatten === "lowest" ? "midi_pitch_source_lowest" : "midi_pitch_source_highest",
        );
        const sourceNotes = shell.snapshot.data?.notes ?? [];
        const participants = sourceNotes.filter(
            (note) => pitchSourceParticipation(note, source) === "in",
        ).length;
        if (participants === 0) {
            out.push({ tone: "warning", text: t("midi_pitch_source_empty") });
        } else {
            out.push({
                tone: "neutral",
                text: tVars("midi_detail_pair", {
                    a: t("midi_pitch_source"),
                    b: flatten,
                }),
                detail: pitchSourceMaskLabel(source, { t, tVars: shell.tVars }),
            });
        }
    }
    if (shell.itemTarget.kind === "draft") {
        out.push({
            tone: "neutral",
            text:
                shell.clip != null
                    ? t("midi_editor_not_midi")
                    : shell.itemTarget.writable
                      ? t("midi_draft_item")
                      : t("midi_editor_empty"),
            detail: shell.itemTarget.writable ? t("midi_draft_item_hint") : undefined,
        });
    }
    return out;
}
