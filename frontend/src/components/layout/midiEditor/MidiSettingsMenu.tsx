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
 * # 「恢复默认设置」为什么就在这第二层里
 *
 * 它改的是**同一批偏好字段**（见 `midiSettingsDefaultsForReset`：只恢复偏好、
 * 不动行栈），所以它属于"设置"这件事；而设置按钮的第二层正是"设置"这个动作的
 * 次级入口。放进对话框页脚反而会让"重置"与它重置的那些字段隔着一层模态。
 *
 * 【2026-12-10 更正】这段注释此前写的是"它已经移进设置对话框的页脚" —— 而代码里
 * 它一直在这张右键菜单里。注释领先于实现，于是下一个读代码的人会去页脚找一个
 * 不存在的按钮。
 */
import React from "react";

import { AppAnchoredMenu } from "../../../ui/Menu";
import type { MidiToolbarModel } from "./midiModelFacades";
import { buildMidiSettingsMenu } from "./midiSettingsMenuModel";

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
    /*
     * 两项都是**命令**（`openSettings` / `resetSettings`），与设置按钮的右键、
     * 工具条「⋯」里的「MIDI 设置」走同一条路（I309）。
     */
    const items = React.useMemo(
        () => buildMidiSettingsMenu({ t: toolbar.t, runCommand: toolbar.runMenuCommand }),
        [toolbar.t, toolbar.runMenuCommand],
    );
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
