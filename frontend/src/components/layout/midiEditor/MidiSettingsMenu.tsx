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
import type { MidiToolbarModel } from "./midiModelFacades";

function buildMidiSettingsMenu(
    toolbar: MidiToolbarModel,
    requestReset: () => void,
): AppMenuItemSpec[] {
    const { t } = toolbar;
    const openSettings = () => toolbar.openDialog("settings");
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
            checked: toolbar.followArrangeGrid,
            keepOpen: true,
            onSelect: () =>
                toolbar.patchMidiSettings({ followArrangeGrid: !toolbar.followArrangeGrid }),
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
    toolbar,
    open,
    anchorRef,
    menuRef,
    onClose,
}: {
    readonly toolbar: MidiToolbarModel;
    readonly open: boolean;
    readonly anchorRef: React.RefObject<HTMLButtonElement | null>;
    readonly menuRef: React.RefObject<HTMLDivElement | null>;
    readonly onClose: () => void;
}) {
    const [confirmReset, setConfirmReset] = React.useState(false);
    const items = React.useMemo(
        () => buildMidiSettingsMenu(toolbar, () => setConfirmReset(true)),
        [toolbar],
    );
    return (
        <>
            <AppAnchoredMenu
                open={open}
                anchorRef={anchorRef}
                menuRef={menuRef}
                items={items}
                onClose={onClose}
                ariaLabel={toolbar.t("midi_settings_menu")}
            />
            <AppConfirmDialog
                open={confirmReset}
                onOpenChange={(next) => {
                    if (!next) setConfirmReset(false);
                }}
                title={toolbar.t("midi_settings_reset")}
                message={toolbar.t("midi_settings_reset_confirm")}
                confirmLabel={toolbar.t("midi_settings_reset")}
                cancelLabel={toolbar.t("cancel")}
                intent="danger"
                onConfirm={() => {
                    toolbar.patchMidiSettings({ ...DEFAULT_MIDI_EDITOR_SETTINGS });
                    setConfirmReset(false);
                }}
            />
        </>
    );
}
