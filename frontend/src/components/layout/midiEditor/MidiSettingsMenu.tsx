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
import {
    MIDI_NOTE_COLOR_MODES,
    noteColorModeLabelKey,
} from "../../../features/midiEditor/noteColor";
import type { MidiToolbarModel } from "./midiModelFacades";

/**
 * 构建「MIDI 设置」按钮的右键菜单。
 *
 * 【为什么只剩一个"设置…"】旧实现有两条**行为完全相同**的项（"新音符默认值…"与
 * "Swing"都调 `openSettings()`），标签不同、结果一样（F-14）。现在一条打开对话框，
 * 其余是**就地开关** —— 布尔值不需要进对话框再点确定。
 */
function buildMidiSettingsMenu(
    toolbar: MidiToolbarModel,
    requestReset: () => void,
): AppMenuItemSpec[] {
    const { t } = toolbar;
    const openSettings = () => toolbar.openDialog("settings");
    const swingEnabled = toolbar.midiSettings?.swingEnabled === true;
    return [
        {
            key: "settings",
            label: t("midi_settings_defaults_menu"),
            onSelect: openSettings,
        },
        /*
         * 快捷键参考（F-09）：它是**查**的地方，改绑定在设置里。
         * 放在菜单而不是工具条：它是偶尔看一眼的东西，不值得一个常驻槽位。
         */
        /*
         * 循环试听（F-10）：Loop 片段才有意义 —— 非 Loop 的"一圈"就是整段，
         * 重复播它只是在重复同一段内容，没有接缝可听。
         *
         * 【为什么在设置菜单里】它是"听一下"的一次性动作，不是常驻工具；工具条的
         * 传输组已经占满（locate / play / stop），再挤一个图标会把源下拉压到读不出。
         */
        ...(toolbar.loopAudition.available
            ? [
                  {
                      key: "loop-audition",
                      label: t("midi_loop_audition"),
                      checked: toolbar.loopAudition.active,
                      keepOpen: false,
                      onSelect: () => toolbar.loopAudition.toggle(),
                  },
              ]
            : []),
        /*
         * 事件列表（F-04）：卷帘上点不到的（3 ms / 力度 1）音符在这里能找到。
         */
        /*
         * 和弦印章（F-03）：对选中的音符叠出和弦音。没有选中时只禁用而不隐藏 ——
         * "为什么点不了"比"这里什么都没有"更容易理解。
         */
        {
            key: "chord-stamp",
            label: t("midi_chord_stamp"),
            disabled: toolbar.selectedCount === 0,
            onSelect: () => toolbar.openDialog("chord"),
        },
        {
            key: "event-list",
            label: t("midi_event_list"),
            onSelect: () => toolbar.openDialog("eventList"),
        },
        {
            key: "shortcuts",
            label: t("midi_shortcuts"),
            onSelect: () => toolbar.openDialog("shortcuts"),
        },
        {
            key: "swing",
            label: t("midi_settings_swing"),
            checked: swingEnabled,
            keepOpen: true,
            onSelect: () => toolbar.patchMidiSettings({ swingEnabled: !swingEnabled }),
        },
        /*
         * 着色模式（F-06）：三项**互斥**，所以是 radio 而不是三个复选。
         * 放进右键菜单而不是工具条：它是"我习惯怎么看"，不是每次编辑都要切换的工具。
         */
        {
            key: "color-mode",
            label: t("midi_color_mode"),
            items: MIDI_NOTE_COLOR_MODES.map((mode) => ({
                key: "color-" + mode,
                label: t(noteColorModeLabelKey(mode)),
                checked: toolbar.midiSettings?.noteColorMode === mode,
                radio: true,
                onSelect: () => toolbar.patchMidiSettings({ noteColorMode: mode }),
            })),
        },
        {
            key: "note-length",
            label: t("midi_show_note_length"),
            checked: toolbar.midiSettings?.showNoteLength === true,
            keepOpen: true,
            onSelect: () =>
                toolbar.patchMidiSettings({
                    showNoteLength: toolbar.midiSettings?.showNoteLength !== true,
                }),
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
