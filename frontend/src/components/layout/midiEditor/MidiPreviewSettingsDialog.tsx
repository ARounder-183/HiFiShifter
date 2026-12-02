/**
 * 试听设置对话框：音色 / 复音 / 增益 / 通道掩码。
 *
 * 只影响**监听**：MIDI 预览永不进入 mixdown / 导出 / 渲染缓存 / 插件 Offline。
 *
 * 【为什么草稿留在这里】它有一对"确定 / 取消"，而试听参数是一次显式的应用；
 * 草稿因此是本组件的局部状态，不进 `MidiDialog` 联合的载荷（联合只装"取消后仍要
 * 记住"的那些参数）。
 */

import React from "react";

import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm, AppSwitchRow } from "../../../ui/Field";
import { AppNumberField, AppSelect } from "../../../ui";
import type { MidiPreviewSettings } from "../../../features/midiEditor/types";
import { MidiChannelMatrix } from "./MidiChannelMatrix";
import type { MidiText } from "./midiTransformScope";

export interface MidiPreviewSettingsDialogProps extends MidiText {
    /** 草稿优先的那一份（与工具条、画布同一份真值）。`null` = 还没有快照。 */
    readonly preview: MidiPreviewSettings | null;
    readonly isDark: boolean;
    readonly applyPreview: (draft: MidiPreviewSettings) => void;
    readonly onClose: () => void;
}

const FALLBACK: MidiPreviewSettings = {
    enabled: false,
    gainDb: -12,
    timbre: "soft_sine",
    polyphony: 32,
    channels: 0xffff,
};

export function MidiPreviewSettingsDialog({
    preview,
    isDark,
    applyPreview,
    onClose,
    t,
    tVars,
}: MidiPreviewSettingsDialogProps) {
    /*
     * 【读草稿，不读快照】上一次 patch 可能还在 IPC 里：此时打开对话框若读
     * `snapshot`，显示的是旧值 —— 用户会以为"我刚才改的没保存"。
     * `preview` 是草稿优先的那一份（与工具条、画布同一份真值）。
     */
    const [draft, setDraft] = React.useState<MidiPreviewSettings>(preview ?? FALLBACK);
    /**
     * 用户是否已经在对话框里改过值。
     *
     * 【为什么需要】打开期间 `preview` 可能因为一次外部回读而变化。用户正在
     * 输入时被覆盖是灾难；没动过时不同步则显示旧值。用一比特区分即可。
     */
    const dirtyRef = React.useRef(false);

    const patch = React.useCallback(
        (updater: (current: MidiPreviewSettings) => MidiPreviewSettings) => {
            dirtyRef.current = true;
            setDraft(updater);
        },
        [],
    );

    React.useEffect(() => {
        if (dirtyRef.current) return;
        setDraft(preview ?? FALLBACK);
    }, [preview]);

    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_preview_settings")}
            size="sm"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: onClose },
                {
                    id: "apply",
                    label: t("ok"),
                    intent: "primary",
                    onClick: () => {
                        dirtyRef.current = false;
                        void applyPreview(draft);
                        onClose();
                    },
                },
            ]}
        >
            <AppForm>
                <AppSwitchRow
                    label={t("midi_preview_toggle")}
                    checked={draft.enabled}
                    onCheckedChange={(checked) =>
                        patch((current) => ({ ...current, enabled: checked }))
                    }
                />
                <AppField label={t("midi_preview_gain")}>
                    <AppNumberField
                        value={draft.gainDb}
                        unit="gainDb"
                        onCommit={(value) => patch((current) => ({ ...current, gainDb: value }))}
                    />
                </AppField>
                <AppField label={t("midi_preview_timbre")}>
                    <AppSelect
                        value={draft.timbre}
                        onValueChange={(value) =>
                            patch((current) => ({
                                ...current,
                                timbre: value as MidiPreviewSettings["timbre"],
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
                            patch((current) => ({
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
                            patch((current) => ({
                                ...current,
                                channels: updater(current.channels) & 0xffff,
                            }))
                        }
                        t={t}
                        tVars={tVars}
                        theme={isDark ? "dark" : "light"}
                    />
                </AppField>
            </AppForm>
        </AppDialog>
    );
}
