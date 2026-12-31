/**
 * 时间轴「音高参考」窗口的挂载点：把 hook 的 dialog state 接到共享的
 * `MidiPitchReferenceDialog`（与 MIDI 编辑器同一套表单与校验）。
 */
import type { MidiChannelTheme } from "../../../features/midiEditor/channelIdentity";
import { MidiPitchReferenceDialog } from "../midiEditor/MidiPitchReferenceDialog";
import type { MidiText } from "../midiEditor/midiTransformScope";
import type { MidiPitchSourceOptions } from "../../../features/midiEditor/pitchSource";
import type { TimelinePitchReferenceDialog } from "./hooks/useTimelinePitchReference";

export interface TimelinePitchReferenceDialogHostProps extends MidiText {
    readonly dialog: TimelinePitchReferenceDialog | null;
    readonly busy: boolean;
    readonly theme: MidiChannelTheme;
    readonly onChange: (next: MidiPitchSourceOptions) => void;
    readonly onConfirm: (options: MidiPitchSourceOptions) => void;
    readonly onClose: () => void;
}

export function TimelinePitchReferenceDialogHost({
    dialog,
    busy,
    theme,
    onChange,
    onConfirm,
    onClose,
    t,
    tVars,
}: TimelinePitchReferenceDialogHostProps) {
    if (!dialog) return null;
    const title =
        dialog.mode === "attach"
            ? tVars("midi_pitch_reference_from_title", { name: dialog.sourceName })
            : t("midi_pitch_source_rules_title");
    return (
        <MidiPitchReferenceDialog
            title={title}
            options={dialog.options}
            notes={dialog.notes}
            theme={theme}
            scopeLabel={dialog.mode === "options" ? dialog.scopeLabel : null}
            sourceLabel={dialog.mode === "attach" ? dialog.sourceLabel : null}
            targetLabel={dialog.mode === "attach" ? dialog.targetLabel : null}
            hint={dialog.mode === "attach" ? dialog.hint : null}
            error={dialog.error}
            busy={busy}
            onChange={onChange}
            onConfirm={onConfirm}
            onClose={onClose}
            t={t}
            tVars={tVars}
        />
    );
}
