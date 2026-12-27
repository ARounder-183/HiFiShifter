/**
 * MIDI settings dialog: five sections, one place per field.
 *
 * The five sections used to be stacked into one 520px scrolling column with no
 * navigation. This version uses a 640px two-pane dialog: a vertical tablist on
 * the left and exactly one section panel on the right. The section ids remain
 * (data-hs-midi-settings-section) because shortcuts and gates address them.
 *
 * Every change is a view preference and still applies immediately + persists.
 * initialSection is the initially selected tab, not a scroll target.
 */
import React from "react";

import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm, AppFormSection, AppSwitchRow } from "../../../ui/Field";
import { AppNumberField, AppSelect, AppStatusChip, DialogSplit } from "../../../ui";
import type { MidiChannelTheme } from "../../../features/midiEditor/channelIdentity";
import type { MidiPreviewSettings } from "../../../features/midiEditor/types";
import { MidiChannelTable } from "./MidiChannelMatrix";
import {
    MIDI_CHANNEL_ALL,
    MIDI_CHANNEL_INDICES,
    countChannels,
    toggleChannelBit,
} from "../../../features/midiEditor/channels";
import {
    isTimeUnit,
    MIDI_GRID_SIZE_CHOICES,
    MIDI_NOTE_LABELS,
    type MidiEditorSettings,
    type MidiNoteLabels,
} from "../../../features/midiEditor/settings";
import {
    MIDI_NOTE_COLOR_MODES,
    normalizeNoteColorMode,
    noteColorModeLabelKey,
} from "../../../features/midiEditor/noteColor";
import { DEFAULT_MIDI_AUDITION_SETTINGS } from "../../../features/midiEditor/audition";
import { clampNoteVelocity } from "../../../features/midiEditor/clamps";
import { formatKeybinding, isNoneBinding } from "../../../features/keybindings/keybindingsSlice";
import type { Keybinding } from "../../../features/keybindings/types";
import type { MessageKey } from "../../../i18n/messages";
import type { MidiSettingsSection } from "./midiDialogs";
import type { MidiText } from "./midiTransformScope";

export interface MidiSettingsDialogProps extends MidiText {
    /** Main binding for the no-snap modifier: used only to explain it here. */
    readonly snapModifierKeybinding: Keybinding;
    readonly settings: MidiEditorSettings;
    /** Audition settings. null means no snapshot is available yet. */
    readonly preview: MidiPreviewSettings | null;
    readonly applyPreview: (draft: MidiPreviewSettings) => void;
    readonly channelTheme: MidiChannelTheme;
    readonly patchSettings: (patch: Partial<MidiEditorSettings>) => void;
    readonly scaleHighlightAlways: boolean;
    readonly toggleScaleHighlight: () => void;
    /** Whether the parameter editor draws the MIDI background layer. */
    readonly showMidiLayer: boolean;
    readonly onToggleMidiLayer: () => void;
    /** Initially selected section (speaker context menu = sound). */
    readonly initialSection?: MidiSettingsSection;
    readonly onClose: () => void;
}

/** Label dropdown choices (value = field value, text = dictionary key). */
const NOTE_LABEL_TEXT: Record<MidiNoteLabels, MessageKey> = {
    none: "midi_note_labels_none",
    channel: "midi_note_labels_channel",
    length: "midi_note_labels_length",
    both: "midi_note_labels_both",
};

const SECTION_ORDER: readonly MidiSettingsSection[] = [
    "notes",
    "grid",
    "display",
    "channels",
    "sound",
];

const SECTION_TITLE_KEY: Record<MidiSettingsSection, MessageKey> = {
    notes: "midi_settings_section_notes",
    grid: "midi_settings_section_grid",
    display: "midi_settings_section_display",
    channels: "midi_settings_section_channels",
    sound: "midi_settings_section_sound",
};

export function MidiSettingsDialog({
    snapModifierKeybinding,
    settings,
    preview,
    applyPreview,
    channelTheme,
    patchSettings,
    scaleHighlightAlways,
    toggleScaleHighlight,
    showMidiLayer,
    onToggleMidiLayer,
    initialSection,
    onClose,
    t,
    tVars,
}: MidiSettingsDialogProps) {
    const gridOptions = MIDI_GRID_SIZE_CHOICES.map((value) => ({ value, label: value }));
    const snapModifierLabel = isNoneBinding(snapModifierKeybinding)
        ? ""
        : formatKeybinding(snapModifierKeybinding, "");

    const [activeSection, setActiveSection] = React.useState<MidiSettingsSection>(
        initialSection ?? "notes",
    );
    const [panelElement, setPanelElement] = React.useState<HTMLDivElement | null>(null);
    const tablistRef = React.useRef<HTMLDivElement | null>(null);
    const idBase = React.useId().replace(/[^a-zA-Z0-9_-]/g, "");
    const panelId = idBase + "-panel";

    // Radix moves focus after mount and portal content can arrive after the first
    // effect. Waiting until the panel node actually exists lets the requested tab win.
    React.useEffect(() => {
        if (!initialSection || !panelElement) return;
        const timer = window.setTimeout(() => panelElement.focus(), 0);
        return () => window.clearTimeout(timer);
    }, [initialSection, panelElement]);

    const tabId = (section: MidiSettingsSection) => idBase + "-tab-" + section;

    const selectTabFromKeyboard = (
        event: React.KeyboardEvent<HTMLButtonElement>,
        section: MidiSettingsSection,
    ) => {
        const current = SECTION_ORDER.indexOf(section);
        let next = -1;
        if (event.key === "ArrowDown") next = (current + 1) % SECTION_ORDER.length;
        else if (event.key === "ArrowUp")
            next = (current - 1 + SECTION_ORDER.length) % SECTION_ORDER.length;
        else if (event.key === "Home") next = 0;
        else if (event.key === "End") next = SECTION_ORDER.length - 1;
        if (next < 0) return;
        event.preventDefault();
        const nextSection = SECTION_ORDER[next];
        setActiveSection(nextSection);
        tablistRef.current?.querySelectorAll<HTMLElement>('[role="tab"]')[next]?.focus();
    };

    const patchPreview = React.useCallback(
        (delta: Partial<MidiPreviewSettings>) => {
            if (!preview) return;
            applyPreview({ ...preview, ...delta });
        },
        [applyPreview, preview],
    );

    const hiddenChannelCount =
        MIDI_CHANNEL_INDICES.length - countChannels(settings.visibleChannels);
    const audibleChannelCount = preview ? countChannels(preview.channels) : 0;

    const channelColumns = [
        {
            key: "audible" as const,
            label: t("midi_settings_audible_channels"),
            shortLabel: t("midi_channel_col_audible_short"),
            ariaLabel: t("midi_settings_audible_channels"),
            mode: "multi" as const,
            value: preview?.channels ?? MIDI_CHANNEL_ALL,
            onToggle: (channel: number) => {
                if (!preview) return;
                patchPreview({ channels: toggleChannelBit(preview.channels, channel) });
            },
            onAll: () => preview && patchPreview({ channels: MIDI_CHANNEL_ALL }),
            onNone: () => preview && patchPreview({ channels: 0 }),
        },
        {
            key: "visible" as const,
            label: t("midi_settings_visible_channels"),
            shortLabel: t("midi_channel_col_visible_short"),
            ariaLabel: t("midi_settings_visible_channels"),
            mode: "multi" as const,
            value: settings.visibleChannels,
            onToggle: (channel: number) =>
                patchSettings({
                    visibleChannels: toggleChannelBit(settings.visibleChannels, channel),
                }),
            onAll: () => patchSettings({ visibleChannels: MIDI_CHANNEL_ALL }),
            onNone: () => patchSettings({ visibleChannels: 0 }),
        },
        {
            key: "write" as const,
            label: t("midi_settings_channel"),
            shortLabel: t("midi_channel_col_write_short"),
            ariaLabel: t("midi_settings_channel"),
            mode: "single" as const,
            value: settings.defaultChannel,
            onToggle: (channel: number) => patchSettings({ defaultChannel: channel }),
        },
    ];

    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_settings")}
            description={t("midi_settings_desc_autosave")}
            size="lg"
            bodyLayout="pane"
            actions={[{ id: "close", label: t("close"), onClick: onClose }]}
        >
            <DialogSplit leftWidth={156} className="min-h-0 flex-1">
                <div
                    ref={tablistRef}
                    role="tablist"
                    aria-orientation="vertical"
                    aria-label={t("midi_settings")}
                    className="hs-scroll-gutter flex min-h-0 flex-col gap-1 overflow-y-auto pr-1"
                >
                    {SECTION_ORDER.map((section) => {
                        const active = section === activeSection;
                        return (
                            <button
                                key={section}
                                id={tabId(section)}
                                type="button"
                                role="tab"
                                aria-selected={active}
                                aria-controls={panelId}
                                tabIndex={active ? 0 : -1}
                                data-hs-midi-settings-tab={section}
                                className={
                                    "flex w-full cursor-pointer items-center rounded px-2.5 py-1.5 text-left hs-type-label transition-colors " +
                                    (active
                                        ? "bg-qt-accent text-white"
                                        : "text-qt-text-muted hover:bg-qt-hover hover:text-qt-text")
                                }
                                onClick={() => setActiveSection(section)}
                                onKeyDown={(event) => selectTabFromKeyboard(event, section)}
                            >
                                {t(SECTION_TITLE_KEY[section])}
                            </button>
                        );
                    })}
                </div>

                <div
                    ref={setPanelElement}
                    id={panelId}
                    role="tabpanel"
                    aria-labelledby={tabId(activeSection)}
                    tabIndex={-1}
                    className="hs-scroll-gutter min-h-0 min-w-0 flex-1 overflow-y-auto pr-1"
                >
                    <AppForm labelWidth="md" booleanRow="aligned">
                        {activeSection === "notes" ? (
                            <div data-hs-midi-settings-section="notes">
                                <AppFormSection
                                    title={t("midi_settings_section_notes")}
                                    description={t("midi_settings_section_notes_desc")}
                                >
                                    {/*
                                     * No default-channel dropdown here: the write
                                     * column of the channel table is its single home.
                                     */}
                                    <AppField label={t("midi_settings_velocity")}>
                                        <AppNumberField
                                            value={settings.defaultVelocity}
                                            unit="integer"
                                            min={0}
                                            max={127}
                                            onCommit={(value) =>
                                                patchSettings({
                                                    defaultVelocity: clampNoteVelocity(value),
                                                })
                                            }
                                        />
                                    </AppField>
                                    <AppField label={t("midi_settings_note_length")}>
                                        <AppSelect
                                            value={settings.noteLength}
                                            onValueChange={(value) =>
                                                patchSettings({
                                                    noteLength:
                                                        value as (typeof MIDI_GRID_SIZE_CHOICES)[number],
                                                })
                                            }
                                            options={gridOptions}
                                        />
                                    </AppField>
                                    <AppField label={t("midi_color_mode")}>
                                        <AppSelect
                                            value={settings.noteColorMode}
                                            onValueChange={(value) =>
                                                patchSettings({
                                                    noteColorMode: normalizeNoteColorMode(value),
                                                })
                                            }
                                            options={MIDI_NOTE_COLOR_MODES.map((mode) => ({
                                                value: mode,
                                                label: t(noteColorModeLabelKey(mode)),
                                            }))}
                                        />
                                    </AppField>
                                    <AppField label={t("midi_settings_note_labels")}>
                                        <AppSelect
                                            value={settings.noteLabels}
                                            onValueChange={(value) => {
                                                if (
                                                    !(
                                                        MIDI_NOTE_LABELS as readonly string[]
                                                    ).includes(value)
                                                )
                                                    return;
                                                patchSettings({
                                                    noteLabels: value as MidiNoteLabels,
                                                });
                                            }}
                                            options={MIDI_NOTE_LABELS.map((value) => ({
                                                value,
                                                label: t(NOTE_LABEL_TEXT[value]),
                                            }))}
                                        />
                                    </AppField>
                                </AppFormSection>
                            </div>
                        ) : null}

                        {activeSection === "grid" ? (
                            <div data-hs-midi-settings-section="grid">
                                <AppFormSection
                                    title={t("midi_settings_section_grid")}
                                    description={t("midi_settings_section_grid_desc")}
                                >
                                    <AppSwitchRow
                                        label={t("midi_settings_follow_grid")}
                                        checked={settings.followArrangeGrid}
                                        onCheckedChange={(checked) =>
                                            patchSettings({ followArrangeGrid: checked })
                                        }
                                    />
                                    <fieldset className="m-0 flex min-w-0 flex-col gap-3 border-0 p-0">
                                        <legend className="hs-type-label mb-1 p-0">
                                            {t("midi_snap")}
                                        </legend>
                                        <AppSwitchRow
                                            label={t("midi_snap_target_grid")}
                                            checked={settings.snapTargets.grid}
                                            onCheckedChange={(checked) =>
                                                patchSettings({
                                                    snapTargets: {
                                                        ...settings.snapTargets,
                                                        grid: checked,
                                                    },
                                                })
                                            }
                                        />
                                        <AppSwitchRow
                                            label={t("midi_snap_target_content_end")}
                                            checked={settings.snapTargets.contentEnd}
                                            onCheckedChange={(checked) =>
                                                patchSettings({
                                                    snapTargets: {
                                                        ...settings.snapTargets,
                                                        contentEnd: checked,
                                                    },
                                                })
                                            }
                                        />
                                        <AppSwitchRow
                                            label={t("midi_snap_target_playhead")}
                                            checked={settings.snapTargets.playhead}
                                            onCheckedChange={(checked) =>
                                                patchSettings({
                                                    snapTargets: {
                                                        ...settings.snapTargets,
                                                        playhead: checked,
                                                    },
                                                })
                                            }
                                        />
                                        <AppSwitchRow
                                            label={t("midi_snap_target_note")}
                                            checked={settings.snapTargets.note}
                                            onCheckedChange={(checked) =>
                                                patchSettings({
                                                    snapTargets: {
                                                        ...settings.snapTargets,
                                                        note: checked,
                                                    },
                                                })
                                            }
                                        />
                                    </fieldset>
                                    <AppSwitchRow
                                        label={t("midi_settings_swing")}
                                        checked={settings.swingEnabled}
                                        onCheckedChange={(checked) =>
                                            patchSettings({ swingEnabled: checked })
                                        }
                                    />
                                    <AppField label={t("midi_settings_swing_percent")}>
                                        <AppNumberField
                                            value={settings.swingPercent}
                                            unit="percent"
                                            min={0}
                                            max={100}
                                            disabled={!settings.swingEnabled}
                                            onCommit={(value) =>
                                                patchSettings({
                                                    swingPercent: Math.max(0, Math.min(100, value)),
                                                })
                                            }
                                        />
                                    </AppField>
                                    {snapModifierLabel ? (
                                        <p
                                            className="hs-type-caption"
                                            data-hs-midi-snap-modifier-hint={snapModifierLabel}
                                        >
                                            {tVars("midi_settings_snap_modifier", {
                                                key: snapModifierLabel,
                                            })}
                                        </p>
                                    ) : null}
                                </AppFormSection>
                            </div>
                        ) : null}

                        {activeSection === "display" ? (
                            <div data-hs-midi-settings-section="display">
                                <AppFormSection
                                    title={t("midi_settings_section_display")}
                                    description={t("midi_settings_section_display_desc")}
                                >
                                    <div className="flex flex-col gap-3">
                                        <h4 className="hs-type-label m-0">
                                            {t("midi_settings_display_roll")}
                                        </h4>
                                        <AppField label={t("midi_ruler_unit")}>
                                            <AppSelect
                                                value={settings.rulerUnit}
                                                ariaLabel={t("midi_ruler_unit")}
                                                onValueChange={(value) =>
                                                    patchSettings({
                                                        rulerUnit: isTimeUnit(value)
                                                            ? value
                                                            : settings.rulerUnit,
                                                    })
                                                }
                                                options={[
                                                    {
                                                        value: "barBeats",
                                                        label: t("time_unit_bar_beats"),
                                                    },
                                                    {
                                                        value: "barDivisions",
                                                        label: t("time_unit_bar_divisions"),
                                                    },
                                                    {
                                                        value: "seconds",
                                                        label: t("time_unit_seconds"),
                                                    },
                                                    { value: "clock", label: t("time_unit_clock") },
                                                ]}
                                            />
                                        </AppField>
                                        <AppSwitchRow
                                            label={t("midi_scale_snap")}
                                            checked={settings.scaleSnap}
                                            onCheckedChange={(checked) =>
                                                patchSettings({ scaleSnap: checked })
                                            }
                                        />
                                        <AppSwitchRow
                                            label={t("midi_scale_highlight")}
                                            checked={scaleHighlightAlways}
                                            onCheckedChange={() => toggleScaleHighlight()}
                                        />
                                        <AppSwitchRow
                                            label={t("midi_settings_take_diff")}
                                            checked={settings.highlightTakeDiff}
                                            onCheckedChange={(checked) =>
                                                patchSettings({ highlightTakeDiff: checked })
                                            }
                                        />
                                    </div>
                                    <div className="flex flex-col gap-3">
                                        <h4 className="hs-type-label m-0">
                                            {t("midi_settings_display_param_editor")}
                                        </h4>
                                        <AppSwitchRow
                                            label={t("midi_settings_preview_follow_channels")}
                                            checked={settings.previewFollowsChannelFilter}
                                            onCheckedChange={(checked) =>
                                                patchSettings({
                                                    previewFollowsChannelFilter: checked,
                                                })
                                            }
                                        />
                                        <AppSwitchRow
                                            label={t("midi_show_notes_in_param_editor")}
                                            checked={showMidiLayer}
                                            onCheckedChange={onToggleMidiLayer}
                                        />
                                    </div>
                                </AppFormSection>
                            </div>
                        ) : null}

                        {activeSection === "channels" ? (
                            <div data-hs-midi-settings-section="channels">
                                <AppFormSection
                                    title={t("midi_settings_section_channels")}
                                    description={t("midi_settings_section_channels_desc")}
                                >
                                    <div className="flex flex-wrap items-start justify-between gap-2">
                                        <p className="hs-type-caption m-0">
                                            {t("midi_settings_visible_channels_hint")}
                                        </p>
                                        <AppStatusChip tabular>
                                            {tVars("midi_settings_channel_summary", {
                                                hidden: hiddenChannelCount,
                                                audible: audibleChannelCount,
                                            })}
                                        </AppStatusChip>
                                    </div>
                                    <MidiChannelTable
                                        label={t("midi_settings_section_channels")}
                                        columns={channelColumns}
                                        t={t}
                                        tVars={tVars}
                                        theme={channelTheme}
                                    />
                                    <p className="hs-type-caption m-0">
                                        {t("midi_settings_audible_channels_hint")}
                                    </p>
                                </AppFormSection>
                            </div>
                        ) : null}

                        {activeSection === "sound" ? (
                            <div data-hs-midi-settings-section="sound">
                                <AppFormSection
                                    title={t("midi_settings_section_sound")}
                                    description={t("midi_settings_section_sound_desc")}
                                >
                                    <AppSwitchRow
                                        label={t("midi_settings_audition_enabled")}
                                        checked={settings.auditionEnabled}
                                        onCheckedChange={(checked) =>
                                            patchSettings({ auditionEnabled: checked })
                                        }
                                    />
                                    <AppSwitchRow
                                        className="pl-4"
                                        label={t("midi_settings_audition_while_editing")}
                                        checked={settings.auditionWhileEditing}
                                        disabled={!settings.auditionEnabled}
                                        onCheckedChange={(checked) =>
                                            patchSettings({ auditionWhileEditing: checked })
                                        }
                                    />
                                    {preview === null ? (
                                        <p className="hs-type-caption m-0">
                                            {t("midi_settings_audition_unavailable")}
                                        </p>
                                    ) : null}
                                    <fieldset
                                        disabled={!preview}
                                        className="m-0 flex min-w-0 flex-col gap-3 border-0 p-0"
                                    >
                                        <AppField label={t("midi_monitor_gain")}>
                                            <AppNumberField
                                                value={
                                                    preview?.gainDb ??
                                                    DEFAULT_MIDI_AUDITION_SETTINGS.gainDb
                                                }
                                                unit="gainDb"
                                                disabled={!preview}
                                                onCommit={(value) =>
                                                    patchPreview({ gainDb: value })
                                                }
                                            />
                                        </AppField>
                                        <AppField label={t("midi_monitor_polyphony")}>
                                            <AppNumberField
                                                value={
                                                    preview?.polyphony ??
                                                    DEFAULT_MIDI_AUDITION_SETTINGS.polyphony
                                                }
                                                unit="integer"
                                                disabled={!preview}
                                                onCommit={(value) =>
                                                    patchPreview({
                                                        polyphony: Math.max(
                                                            1,
                                                            Math.min(64, Math.round(value)),
                                                        ),
                                                    })
                                                }
                                            />
                                        </AppField>
                                        <AppField label={t("midi_monitor_timbre")}>
                                            <AppSelect
                                                value={
                                                    preview?.timbre ??
                                                    DEFAULT_MIDI_AUDITION_SETTINGS.timbre
                                                }
                                                disabled={!preview}
                                                onValueChange={(value) =>
                                                    patchPreview({
                                                        timbre: value as MidiPreviewSettings["timbre"],
                                                    })
                                                }
                                                options={[
                                                    {
                                                        value: "soft_sine",
                                                        label: t("midi_timbre_soft_sine"),
                                                    },
                                                    {
                                                        value: "triangle",
                                                        label: t("midi_timbre_triangle"),
                                                    },
                                                    { value: "saw", label: t("midi_timbre_saw") },
                                                ]}
                                            />
                                        </AppField>
                                    </fieldset>
                                </AppFormSection>
                            </div>
                        ) : null}
                    </AppForm>
                </div>
            </DialogSplit>
        </AppDialog>
    );
}
