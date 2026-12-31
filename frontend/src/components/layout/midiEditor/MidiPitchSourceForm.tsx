/**
 * Pitch-source rules: participating channels (with real per-channel note counts),
 * overlap choice, gap filling and the live participation summary.
 *
 * This is the shared form behind the pitch-reference dialog. It only displays values
 * and emits changes; the caller owns the draft and the single commit (one undo step).
 */
import { useId } from "react";

import { AppField, AppForm, AppSwitchRow } from "../../../ui/Field";
import { AppSegmentedControl } from "../../../ui";
import { MidiChannelPicker } from "./MidiChannelPicker";
import {
    channelNoteCounts,
    type MidiPitchSourceOptions,
} from "../../../features/midiEditor/pitchSource";
import type { MidiChannelTheme } from "../../../features/midiEditor/channelIdentity";
import type { MidiNote } from "../../../features/midiEditor/types";
import { countParticipatingNotes } from "./midiReferenceScope";
import type { MidiText } from "./midiTransformScope";

export interface MidiPitchSourceFormProps extends MidiText {
    readonly options: MidiPitchSourceOptions;
    /** 当前音符；`null` = 仍在读取。摘要按草稿 + 当前音符实时计算。 */
    readonly notes: readonly MidiNote[] | null;
    readonly theme: MidiChannelTheme;
    readonly onChange: (next: MidiPitchSourceOptions) => void;
}

export function MidiPitchSourceForm({
    options,
    notes,
    theme,
    onChange,
    t,
    tVars,
}: MidiPitchSourceFormProps) {
    const summaryId = useId();
    const counts = channelNoteCounts(notes ?? []);
    const kept = notes == null ? 0 : countParticipatingNotes(options, notes);
    const summary =
        notes == null
            ? t("midi_loading")
            : kept === 0
              ? t("midi_pitch_source_empty")
              : tVars("midi_reference_participation", { kept, total: notes.length });

    return (
        <AppForm labelWidth="sm" booleanRow="aligned">
            <AppField label={t("midi_pitch_source_channels")}>
                <MidiChannelPicker
                    value={options.channels}
                    onChange={(channels) => onChange({ ...options, channels })}
                    theme={theme}
                    ariaLabel={t("midi_pitch_source_channels")}
                    describedBy={summaryId}
                    noteCounts={counts}
                    t={t}
                    tVars={tVars}
                />
            </AppField>
            <AppField label={t("midi_pitch_source_overlap_label")}>
                <AppSegmentedControl
                    value={options.flatten}
                    ariaLabel={t("midi_pitch_source_flatten")}
                    options={[
                        { value: "highest", label: t("midi_pitch_source_highest") },
                        { value: "lowest", label: t("midi_pitch_source_lowest") },
                    ]}
                    onChange={(value) =>
                        onChange({ ...options, flatten: value === "lowest" ? "lowest" : "highest" })
                    }
                />
            </AppField>
            <AppSwitchRow
                label={t("midi_pitch_source_fill_gaps")}
                checked={options.fillGaps === true}
                onCheckedChange={(checked) => onChange({ ...options, fillGaps: checked })}
            />
            <div id={summaryId} className="hs-type-label" data-hs-midi-pitch-participation>
                {summary}
            </div>
        </AppForm>
    );
}
