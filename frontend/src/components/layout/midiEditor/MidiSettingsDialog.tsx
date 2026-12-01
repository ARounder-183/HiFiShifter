/**
 * MIDI 设置对话框：**新音符默认值 + Swing + 跟随时间轴网格**。
 *
 * 【为什么必须有】`MidiEditorSettings` 里有五个字段在 UI 上从来没有入口：
 * `noteLength` / `defaultVelocity` / `defaultChannel` / `swingEnabled` / `swingPercent`。
 * 其中前三个被绘制路径读取 —— 也就是说用户**画出来的音符**一直用着一份他改不了的
 * 默认值（100 / 通道 1 / 一个网格）。设置项有字段、没入口，等于没有这个设置。
 *
 * 【为什么写一次就落盘】走 `patchMidiSettings`（内含 `persistUiSettings`）。对话框没有
 * 「确定 / 取消」：这些都是**视图偏好**，不是一次编辑事务；每次改动立刻生效、立刻记住。
 * 关掉对话框不会丢失任何东西，这正是它们与「音符属性」的区别。
 */

import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm, AppSwitchRow } from "../../../ui/Field";
import { AppNumberField, AppSelect } from "../../../ui";
import { MIDI_GRID_SIZE_CHOICES } from "../../../features/midiEditor/settings";
import { midiChannelOptions } from "../../../features/midiEditor/channels";
import type { MidiEditorModel } from "./useMidiEditorModel";

export function MidiSettingsDialog({ model }: { model: MidiEditorModel }) {
    const { t } = model;
    const open = model.dialogs.settings;
    const settings = model.midiSettings;
    const close = () => model.setDialogs((previous) => ({ ...previous, settings: false }));

    const gridOptions = MIDI_GRID_SIZE_CHOICES.map((value) => ({ value, label: value }));

    return (
        <AppDialog
            open={open}
            onOpenChange={(next) => {
                if (!next) close();
            }}
            title={t("midi_settings")}
            size="sm"
            actions={[{ id: "close", label: t("close"), onClick: close }]}
        >
            <AppForm>
                <div className="text-qt-xs text-qt-text-muted">{t("midi_settings_defaults")}</div>
                <AppField label={t("midi_settings_velocity")}>
                    <AppNumberField
                        value={settings.defaultVelocity}
                        unit="integer"
                        min={0}
                        max={127}
                        onCommit={(value) =>
                            model.patchMidiSettings({
                                defaultVelocity: Math.max(0, Math.min(127, Math.round(value))),
                            })
                        }
                    />
                </AppField>
                <AppField label={t("midi_settings_channel")}>
                    <AppSelect
                        value={String(settings.defaultChannel)}
                        onValueChange={(value) =>
                            model.patchMidiSettings({ defaultChannel: Number(value) })
                        }
                        options={midiChannelOptions()}
                    />
                </AppField>
                <AppField label={t("midi_settings_note_length")}>
                    <AppSelect
                        value={settings.noteLength}
                        onValueChange={(value) =>
                            model.patchMidiSettings({
                                noteLength: value as (typeof MIDI_GRID_SIZE_CHOICES)[number],
                            })
                        }
                        options={gridOptions}
                    />
                </AppField>
                <AppSwitchRow
                    label={t("midi_settings_swing")}
                    checked={settings.swingEnabled}
                    onCheckedChange={(checked) =>
                        model.patchMidiSettings({ swingEnabled: checked })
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
                            model.patchMidiSettings({
                                swingPercent: Math.max(0, Math.min(100, value)),
                            })
                        }
                    />
                </AppField>
                <AppSwitchRow
                    label={t("midi_settings_follow_grid")}
                    checked={settings.followArrangeGrid}
                    onCheckedChange={(checked) =>
                        model.patchMidiSettings({ followArrangeGrid: checked })
                    }
                />
            </AppForm>
        </AppDialog>
    );
}
