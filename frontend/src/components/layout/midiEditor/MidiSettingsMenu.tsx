/**
 * 「MIDI 设置」按钮的右键菜单。
 *
 * 与同一排的控制器行 / 试听 / 通道**同构**：左键做那件事（打开设置对话框），
 * 右键展开它的第二层。
 *
 * # 为什么只剩两项
 *
 * 它此前有九项，其中四项（Swing / 着色模式 / 在音符上显示时值 / 跟随时间轴网格）与
 * 设置对话框里的开关**完全重复** —— 而本项目在别处已经明确禁止这件事：
 * 「一个开关只留一个入口，否则'面板里关了、工具条上还亮着'这类分叉迟早出现。」
 *
 * 另外三项（和弦印章 / 事件列表 / 快捷键）与"设置"无关，它们只是"没别处可去"才
 * 落在这里。它们现在各有自己的家：音符菜单的变换盒子与空白菜单的视图盒子
 * （见 `midiCommandSpecs` 的 `chordStamp` / `eventList` / `shortcuts`）。
 *
 * # 为什么「恢复默认设置」也不在这里
 *
 * 它是**设置的一部分**（它改的是同一批字段），却住在按钮的第二层里 —— 用户要在
 * 两个地方理解同一件事。它已经移进设置对话框的页脚，并且只恢复**偏好**、不动行栈
 * （见 `midiSettingsDefaultsForReset`）。
 */
import React from "react";

import { AppAnchoredMenu, type AppMenuItemSpec } from "../../../ui/Menu";
import type { MidiToolbarModel } from "./midiModelFacades";

/** 齿轮右键菜单的两项（导出让门禁按结构读，而不是按文案数）。 */
export function buildMidiSettingsMenu(toolbar: MidiToolbarModel): AppMenuItemSpec[] {
    const { t } = toolbar;
    return [
        {
            key: "settings",
            /*
             * 名词是"MIDI 设置"，不是"新音符默认值" —— 这一项打开的是**整个**设置
             * 对话框（网格 / 吸附 / 显示 / 新音符默认值都在里面）。旧标签只说了其中
             * 一节，用户点开之后看到的东西比标签承诺的多。
             */
            label: t("midi_settings"),
            onSelect: () => toolbar.openDialog("settings"),
        },
        {
            key: "reset",
            label: t("midi_settings_reset"),
            separatorBefore: true,
            danger: true,
            onSelect: () => toolbar.openDialog("resetSettings"),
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
    const items = React.useMemo(() => buildMidiSettingsMenu(toolbar), [toolbar]);
    return (
        <AppAnchoredMenu
            open={open}
            anchorRef={anchorRef}
            menuRef={menuRef}
            items={items}
            onClose={onClose}
            ariaLabel={toolbar.t("midi_settings_menu")}
        />
    );
}
