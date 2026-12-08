/**
 * 「MIDI 设置」按钮右键菜单的**条目表**（纯函数，不渲染）。
 *
 * 【为什么与组件分开】它是门禁按**结构**读的东西（两个条目、各自打开哪个对话框），
 * 而组件只需要把结果交给 `AppAnchoredMenu`。放在同一个文件里会让 React 的
 * Fast Refresh 因为"文件里有非组件导出"整块失效。
 */

import type { AppMenuItemSpec } from "../../../ui/Menu";
import type { MidiToolbarModel } from "./midiModelFacades";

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
