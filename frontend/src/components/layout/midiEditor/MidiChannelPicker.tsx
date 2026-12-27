/**
 * 4×4 channel picker for a single channel mask.
 *
 * The pitch-reference rule asks one question: which channels participate. The
 * three-column {@link MidiChannelMatrix} answers three different questions
 * (monitor / visible / write), so squeezing one of its columns into this form
 * produced a 52px vertical strip. This picker is purpose-built for one mask:
 * four equal columns, 48×32 buttons, and the selected count right above it.
 */
import { AppButton } from "../../../ui";
import type { MessageKey } from "../../../i18n/messages";
import {
    midiChannelPaint,
    type MidiChannelTheme,
} from "../../../features/midiEditor/channelIdentity";
import {
    MIDI_CHANNEL_ALL,
    MIDI_CHANNEL_INDICES,
    countChannels,
    toggleChannelBit,
} from "../../../features/midiEditor/channels";

export interface MidiChannelPickerProps {
    readonly value: number;
    readonly onChange: (next: number) => void;
    readonly theme: MidiChannelTheme;
    readonly ariaLabel: string;
    /** The derived-segment summary that describes what this mask produces. */
    readonly describedBy?: string;
    /** 每个通道的真实音符数（16 项）；给了就写进按钮的可视文字与无障碍名称。 */
    readonly noteCounts?: readonly number[];
    readonly t: (key: MessageKey) => string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
}

export function MidiChannelPicker({
    value,
    onChange,
    theme,
    ariaLabel,
    describedBy,
    noteCounts,
    t,
    tVars,
}: MidiChannelPickerProps) {
    const selected = countChannels(value);
    return (
        <div
            role="group"
            aria-label={ariaLabel}
            aria-describedby={describedBy}
            data-hs-midi-channel-picker
            className="flex min-w-0 flex-col gap-2"
        >
            <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
                <span className="hs-type-caption tabular-nums">
                    {tVars("midi_pitch_source_mask_count", {
                        selected,
                        total: MIDI_CHANNEL_INDICES.length,
                    })}
                </span>
                <span className="flex items-center gap-1">
                    <AppButton
                        size="sm"
                        className="h-6 px-1.5"
                        onClick={() => onChange(MIDI_CHANNEL_ALL)}
                    >
                        {t("midi_channel_select_all")}
                    </AppButton>
                    <AppButton size="sm" className="h-6 px-1.5" onClick={() => onChange(0)}>
                        {t("midi_channel_select_none")}
                    </AppButton>
                </span>
            </div>
            <div className="grid grid-cols-4 gap-1.5">
                {MIDI_CHANNEL_INDICES.map((channel) => {
                    const on = (value & (1 << channel)) !== 0;
                    const chip = midiChannelPaint(channel, theme).chip;
                    const label: string = noteCounts
                        ? tVars("midi_pitch_source_channel_option", {
                              channel: channel + 1,
                              count: noteCounts[channel] ?? 0,
                          })
                        : String(channel + 1);
                    return (
                        <button
                            key={channel}
                            type="button"
                            aria-pressed={on}
                            aria-label={noteCounts ? label : undefined}
                            data-hs-midi-channel-picker-button={channel}
                            data-on={on ? "true" : undefined}
                            className={
                                "flex min-h-8 w-full cursor-pointer flex-wrap items-center justify-center gap-1 rounded border px-1 py-1 text-qt-xs tabular-nums transition-colors " +
                                (on
                                    ? "border-qt-accent bg-qt-hover text-qt-text"
                                    : "border-qt-border bg-qt-base text-qt-text-muted hover:bg-qt-hover hover:text-qt-text")
                            }
                            onClick={() => onChange(toggleChannelBit(value, channel))}
                        >
                            <span
                                aria-hidden
                                className="inline-block size-2 shrink-0 rounded-[var(--qt-radius-sm)]"
                                style={{ background: chip }}
                            />
                            {label}
                        </button>
                    );
                })}
            </div>
        </div>
    );
}
