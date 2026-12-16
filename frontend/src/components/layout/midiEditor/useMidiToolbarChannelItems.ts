/**
 * 工具条「通道」按钮的右键菜单（16 × 3 的**菜单形态**）。
 *
 * 【为什么是一个 hook 而不是写在工具条里】工具条已经 700 行：它的职责是"摆控件"，
 * 而"这一枚控件的菜单由哪几列组成"是**菜单**的事。抽出来之后，工具条只留下一行
 * 调用，而这条菜单可以在别处被复用（命令带、将来的帮助页）。
 *
 * 【为什么依赖列的是字段而不是对象】`state` 每次渲染都是新对象 —— 把它写进依赖
 * 等于宣布"这个 memo 永不命中"，于是每帧重建 3 × 18 个菜单项。
 */
import React from "react";

import type { AppMenuItemSpec } from "../../../ui/Menu";
import type { MessageKey } from "../../../i18n/messages";
import type { MidiChannelState } from "../../../features/midiEditor/channelState";
import type { MidiChannelTheme } from "../../../features/midiEditor/channelIdentity";
import type { MidiRunCommand } from "./midiCommandSpecs";
import { midiChannelMenuItems } from "./midiChannelMenu";

export function useMidiToolbarChannelItems(args: {
    readonly state: MidiChannelState;
    readonly runCommand: MidiRunCommand;
    readonly t: (key: MessageKey) => string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
    readonly theme: MidiChannelTheme;
}): AppMenuItemSpec[] {
    const { runCommand, state, t, tVars, theme } = args;
    return React.useMemo(
        () =>
            midiChannelMenuItems({
                state,
                /* 三列的列头就是它们各自的字段名 —— 与设置对话框里的网格同一组词。 */
                columnLabels: {
                    audible: t("midi_channel_filter"),
                    visible: t("midi_settings_visible_channels"),
                    write: t("midi_settings_channel"),
                },
                runCommand,
                t,
                tVars,
                theme,
            }),
        /*
         * 依赖列的是字段而不是 `state` 对象：它每次渲染都是新的，写进依赖等于宣布
         * "这个 memo 永不命中"（3 × 18 个菜单项每帧重建）。
         */
        // eslint-disable-next-line react-hooks/exhaustive-deps
        [runCommand, state.audible, state.visible, state.write, t, tVars, theme],
    );
}
