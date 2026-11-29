/**
 * 试听设置对话框：音色 / 复音 / 增益 / 通道掩码。
 *
 * 只影响**监听**：MIDI 预览永不进入 mixdown / 导出 / 渲染缓存 / 插件 Offline。
 */

import React from "react";

import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm, AppSwitchRow } from "../../../ui/Field";
import { AppNumberField, AppSelect } from "../../../ui";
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
                    <div className="flex flex-wrap gap-1">
                        {Array.from({ length: 16 }, (_, channel) => {
                            const on = (draft.channels & (1 << channel)) !== 0;
                            return (
                                <button
                                    key={channel}
                                    type="button"
                                    aria-pressed={on}
                                    className={
                                        on
                                            ? "h-6 w-7 rounded border border-qt-accent bg-qt-accent/20 text-qt-xs text-qt-accent"
                                            : "h-6 w-7 rounded border border-qt-border bg-qt-button text-qt-xs text-qt-text-muted"
                                    }
                                    onClick={() =>
                                        setDraft((current) => ({
                                            ...current,
                                            channels: current.channels ^ (1 << channel),
                                        }))
                                    }
                                >
                                    {channel + 1}
                                </button>
                            );
                        })}
                    </div>
                </AppField>
            </AppForm>
        </AppDialog>
    );
}
