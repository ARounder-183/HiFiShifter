/**
 * MIDI 设置对话框：**新音符 + 网格与吸附 + 控制器行**三节。
 *
 * 【为什么必须有】`MidiEditorSettings` 里有多个字段在 UI 上从来没有入口：
 * `noteLength` / `defaultVelocity` / `defaultChannel` / `swingEnabled` /
 * `swingPercent` / `laneHeightPx`。设置项有字段、没入口，等于没有这个设置。
 *
 * 【为什么写一次就落盘】走 `patchSettings`（内含 `persistUiSettings`）。对话框没有
 * 「确定 / 取消」：这些都是**视图偏好**，不是一次编辑事务；每次改动立刻生效、立刻记住。
 *
 * 【为什么不再持有草稿】它改的每一项都是"立即生效的偏好"，草稿在这里只会制造
 * "对话框里的值和实际值不一致"的窗口。
 */
import type { ReactNode } from "react";

import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm, AppSwitchRow } from "../../../ui/Field";
import { AppNumberField, AppSelect } from "../../../ui";
import { MIDI_GRID_SIZE_CHOICES, MIDI_LANE_HEIGHT } from "../../../features/midiEditor/settings";
import type { MidiEditorSettings } from "../../../features/midiEditor/settings";
import { midiChannelOptions } from "../../../features/midiEditor/channels";
import type { MidiText } from "./midiTransformScope";

function Section({ title, children }: { title: string; children: ReactNode }) {
    return (
        <div className="flex flex-col gap-2">
            <div className="text-qt-xs font-medium text-qt-text-muted">{title}</div>
            {children}
        </div>
    );
}

export interface MidiSettingsDialogProps extends MidiText {
    readonly settings: MidiEditorSettings;
    readonly patchSettings: (patch: Partial<MidiEditorSettings>) => void;
    readonly scaleHighlightAlways: boolean;
    readonly toggleScaleHighlight: () => void;
    readonly onClose: () => void;
}

export function MidiSettingsDialog({
    settings,
    patchSettings,
    scaleHighlightAlways,
    toggleScaleHighlight,
    onClose,
    t,
}: MidiSettingsDialogProps) {
    const gridOptions = MIDI_GRID_SIZE_CHOICES.map((value) => ({ value, label: value }));

    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_settings")}
            size="sm"
            actions={[{ id: "close", label: t("close"), onClick: onClose }]}
        >
            <AppForm>
                <Section title={t("midi_settings_section_notes")}>
                    <div className="grid grid-cols-2 gap-3">
                        <AppField label={t("midi_settings_velocity")}>
                            <AppNumberField
                                value={settings.defaultVelocity}
                                unit="integer"
                                min={0}
                                max={127}
                                onCommit={(value) =>
                                    patchSettings({
                                        defaultVelocity: Math.max(
                                            0,
                                            Math.min(127, Math.round(value)),
                                        ),
                                    })
                                }
                            />
                        </AppField>
                        <AppField label={t("midi_settings_channel")}>
                            <AppSelect
                                value={String(settings.defaultChannel)}
                                onValueChange={(value) =>
                                    patchSettings({ defaultChannel: Number(value) })
                                }
                                options={midiChannelOptions()}
                            />
                        </AppField>
                    </div>
                    <AppSwitchRow
                        label={t("midi_settings_channel_badge")}
                        checked={settings.showChannelBadge}
                        onCheckedChange={(checked) => patchSettings({ showChannelBadge: checked })}
                    />
                    <AppSwitchRow
                        label={t("midi_settings_audition_while_drawing")}
                        checked={settings.auditionWhileDrawing}
                        onCheckedChange={(checked) =>
                            patchSettings({ auditionWhileDrawing: checked })
                        }
                    />
                    <AppSwitchRow
                        label={t("midi_settings_audition_while_dragging")}
                        checked={settings.auditionWhileDragging}
                        onCheckedChange={(checked) =>
                            patchSettings({ auditionWhileDragging: checked })
                        }
                    />
                    <AppField label={t("midi_settings_note_length")}>
                        <AppSelect
                            value={settings.noteLength}
                            onValueChange={(value) =>
                                patchSettings({
                                    noteLength: value as (typeof MIDI_GRID_SIZE_CHOICES)[number],
                                })
                            }
                            options={gridOptions}
                        />
                    </AppField>
                </Section>

                <div className="my-1 h-px bg-qt-border" />

                <Section title={t("midi_settings_section_grid")}>
                    <AppSwitchRow
                        label={t("midi_settings_follow_grid")}
                        checked={settings.followArrangeGrid}
                        onCheckedChange={(checked) => patchSettings({ followArrangeGrid: checked })}
                    />
                    <AppSwitchRow
                        label={t("midi_scale_snap")}
                        checked={settings.scaleSnap}
                        onCheckedChange={(checked) => patchSettings({ scaleSnap: checked })}
                    />
                    <AppSwitchRow
                        label={t("midi_scale_highlight")}
                        checked={scaleHighlightAlways}
                        onCheckedChange={() => toggleScaleHighlight()}
                    />
                    <div className="grid grid-cols-2 gap-3">
                        <AppSwitchRow
                            label={t("midi_settings_swing")}
                            checked={settings.swingEnabled}
                            onCheckedChange={(checked) => patchSettings({ swingEnabled: checked })}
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
                    </div>
                </Section>

                <div className="my-1 h-px bg-qt-border" />

                <Section title={t("midi_settings_section_lane")}>
                    <div className="grid grid-cols-2 gap-3">
                        <AppField label={t("midi_settings_lane_height")}>
                            <AppNumberField
                                value={settings.laneHeightPx}
                                unit="integer"
                                min={MIDI_LANE_HEIGHT.min}
                                max={MIDI_LANE_HEIGHT.max}
                                disabled={!settings.laneVisible}
                                onCommit={(value) =>
                                    patchSettings({
                                        laneVisible: true,
                                        laneHeightPx: Math.max(
                                            MIDI_LANE_HEIGHT.min,
                                            Math.min(MIDI_LANE_HEIGHT.max, Math.round(value)),
                                        ),
                                    })
                                }
                            />
                        </AppField>
                        <AppSwitchRow
                            label={t("midi_settings_lane_visible")}
                            checked={settings.laneVisible}
                            onCheckedChange={(checked) => patchSettings({ laneVisible: checked })}
                        />
                    </div>
                </Section>
            </AppForm>
        </AppDialog>
    );
}
