/**
 * Pitch-source rules: participating channels, overlap choice, gap filling and
 * the derived-segment summary.
 *
 * This is the shared form behind the rules dialog. It only displays values and
 * emits changes; the caller owns the draft and the single commit (one undo step).
 *
 * The old single-column matrix was 52px wide inside a 520px dialog, leaving ~300px
 * empty and a hint that merely read the selected mask back to the user. The 4x4
 * channel picker fills the width and reports "selected n / 16" directly.
 */
import { useId } from "react";

import { AppField, AppForm, AppSwitchRow } from "../../../ui/Field";
import { AppSegmentedControl } from "../../../ui";
import { MidiChannelPicker } from "./MidiChannelPicker";
import { type MidiPitchSourceOptions } from "../../../features/midiEditor/pitchSource";
import type { MidiChannelTheme } from "../../../features/midiEditor/channelIdentity";
import type { MidiText } from "./midiTransformScope";

export interface MidiPitchSourceFormProps extends MidiText {
    readonly options: MidiPitchSourceOptions;
    /** How many notes the derived line contains (from the snapshot). */
    readonly derivedNotes: number;
    readonly theme: MidiChannelTheme;
    readonly onChange: (next: MidiPitchSourceOptions) => void;
}

export function MidiPitchSourceForm({
    options,
    derivedNotes,
    theme,
    onChange,
    t,
    tVars,
}: MidiPitchSourceFormProps) {
    const summaryId = useId();
    const summary =
        derivedNotes > 0
            ? tVars("midi_pitch_source_bake_summary", { notes: derivedNotes })
            : t("midi_pitch_source_mask_none");

    return (
        <AppForm labelWidth="sm" booleanRow="aligned">
            <AppField label={t("midi_pitch_source_channels")}>
                <MidiChannelPicker
                    value={options.channels}
                    onChange={(channels) => onChange({ ...options, channels })}
                    theme={theme}
                    ariaLabel={t("midi_pitch_source_channels")}
                    describedBy={summaryId}
                    t={t}
                    tVars={tVars}
                />
            </AppField>
            <AppField
                label={t("midi_pitch_source_overlap_label")}
                hint={t("midi_pitch_source_overlap_hint")}
            >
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
            <div id={summaryId} className="hs-type-label">
                {summary}
            </div>
        </AppForm>
    );
}
