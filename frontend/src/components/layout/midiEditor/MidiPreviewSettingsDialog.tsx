/**
 * 试听设置对话框：音色 / 复音 / 增益 / 通道掩码。
 *
 * 只影响**监听**：MIDI 预览永不进入 mixdown / 导出 / 渲染缓存 / 插件 Offline。
 */

import React from "react";

import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm, AppSwitchRow } from "../../../ui/Field";
import { AppNumberField, AppSelect } from "../../../ui";
import { MidiChannelMatrix } from "./MidiChannelMatrix";
import type { MidiEditorModel } from "./useMidiEditorModel";

interface Draft {
    enabled: boolean;
    gainDb: number;
    timbre: "soft_sine" | "triangle" | "saw";
    polyphony: number;
    channels: number;
}

const FALLBACK: Draft = {
    enabled: false,
    gainDb: -12,
    timbre: "soft_sine",
    polyphony: 32,
    channels: 0xffff,
};

export function MidiPreviewSettingsDialog({ model }: { model: MidiEditorModel }) {
    const t = model.t;
    const open = model.dialogs.preview;
    const settings = model.snapshot?.data.preview;
    const [draft, setDraft] = React.useState<Draft>(FALLBACK);

    React.useEffect(() => {
        if (!open) return;
        setDraft(
            settings
                ? {
                      enabled: settings.enabled,
                      gainDb: settings.gainDb,
                      timbre: settings.timbre,
                      polyphony: settings.polyphony,
                      channels: settings.channels,
                  }
                : FALLBACK,
        );
    }, [open, settings]);

    const close = () => model.setDialogs((previous) => ({ ...previous, preview: false }));

    return (
        <AppDialog
            open={open}
            onOpenChange={(next) => {
                if (!next) close();
            }}
            title={t("midi_preview_settings")}
            size="sm"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: close },
                {
                    id: "apply",
                    label: t("ok"),
                    intent: "primary",
                    onClick: () => {
                        void model.applyPreview(draft);
                        close();
                    },
                },
            ]}
        >
            <AppForm>
                <AppSwitchRow
                    label={t("midi_preview_toggle")}
                    checked={draft.enabled}
                    onCheckedChange={(checked) =>
                        setDraft((current) => ({ ...current, enabled: checked }))
                    }
                />
                <AppField label={t("midi_preview_gain")}>
                    <AppNumberField
                        value={draft.gainDb}
                        unit="gainDb"
                        onCommit={(value) => setDraft((current) => ({ ...current, gainDb: value }))}
                    />
                </AppField>
                <AppField label={t("midi_preview_timbre")}>
                    <AppSelect
                        value={draft.timbre}
                        onValueChange={(value) =>
                            setDraft((current) => ({
                                ...current,
                                timbre: value as Draft["timbre"],
                            }))
                        }
                        options={[
                            { value: "soft_sine", label: t("midi_timbre_soft_sine") },
                            { value: "triangle", label: t("midi_timbre_triangle") },
                            { value: "saw", label: t("midi_timbre_saw") },
                        ]}
                    />
                </AppField>
                <AppField label={t("midi_preview_polyphony")}>
                    <AppNumberField
                        value={draft.polyphony}
                        unit="integer"
                        onCommit={(value) =>
                            setDraft((current) => ({
                                ...current,
                                polyphony: Math.max(1, Math.min(64, Math.round(value))),
                            }))
                        }
                    />
                </AppField>
                <AppField label={t("midi_preview_channels")}>
                    {/* 与工具条右键菜单**同一份**矩阵实现（见 MidiChannelMatrix 头注）。 */}
                    <MidiChannelMatrix
                        value={draft.channels}
                        onPatch={(updater) =>
                            setDraft((current) => ({
                                ...current,
                                channels: updater(current.channels) & 0xffff,
                            }))
                        }
                        t={t}
                        theme={model.isDark ? "dark" : "light"}
                    />
                </AppField>
            </AppForm>
        </AppDialog>
    );
}
