/**
 * 「MIDI 设置」按钮的右键菜单。
 *
 * 与同一排的控制器行 / 试听 / 通道**同构**：左键做那件事（打开对话框），
 * 右键展开它的第二层设置。四项都直接改设置片（立即生效、立即落盘）。
 */
import React from "react";

import { AppConfirmDialog } from "../../../ui";
import { AppAnchoredMenu, type AppMenuItemSpec } from "../../../ui/Menu";
import { DEFAULT_MIDI_EDITOR_SETTINGS } from "../../../features/midiEditor/settings";
import type { MidiEditorModel } from "./useMidiEditorModel";

function buildMidiSettingsMenu(
    model: MidiEditorModel,
    requestReset: () => void,
): AppMenuItemSpec[] {
    const { t } = model;
    const openSettings = () => model.setDialogs((previous) => ({ ...previous, settings: true }));
    return [
        {
            key: "defaults",
            label: t("midi_settings_defaults_menu"),
            onSelect: openSettings,
        },
        {
            key: "swing",
            label: t("midi_settings_swing"),
            onSelect: openSettings,
        },
        {
            key: "follow-grid",
            label: t("midi_settings_follow_grid"),
            checked: model.followArrangeGrid,
            keepOpen: true,
            onSelect: () =>
                model.patchMidiSettings({ followArrangeGrid: !model.followArrangeGrid }),
        },
        {
            key: "reset",
            label: t("midi_settings_reset"),
            separatorBefore: true,
            danger: true,
            onSelect: requestReset,
        },
    ];
}

export function MidiSettingsMenu({
    model,
    open,
    anchorRef,
    menuRef,
    onClose,
}: {
    readonly model: MidiEditorModel;
    readonly open: boolean;
    readonly anchorRef: React.RefObject<HTMLButtonElement | null>;
    readonly menuRef: React.RefObject<HTMLDivElement | null>;
    readonly onClose: () => void;
}) {
    const [confirmReset, setConfirmReset] = React.useState(false);
    const items = React.useMemo(
        () => buildMidiSettingsMenu(model, () => setConfirmReset(true)),
        [model],
    );
    return (
        <>
            <AppAnchoredMenu
                open={open}
                anchorRef={anchorRef}
                menuRef={menuRef}
                items={items}
                onClose={onClose}
                ariaLabel={model.t("midi_settings_menu")}
            />
            <AppConfirmDialog
                open={confirmReset}
                onOpenChange={(next) => {
                    if (!next) setConfirmReset(false);
                }}
                title={model.t("midi_settings_reset")}
                message={model.t("midi_settings_reset_confirm")}
                confirmLabel={model.t("midi_settings_reset")}
                cancelLabel={model.t("cancel")}
                intent="danger"
                onConfirm={() => {
                    model.patchMidiSettings({ ...DEFAULT_MIDI_EDITOR_SETTINGS });
                    setConfirmReset(false);
                }}
            />
        </>
    );
}
