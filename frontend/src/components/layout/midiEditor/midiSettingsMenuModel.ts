/**
 * 「MIDI 设置」按钮右键菜单的**条目表**（纯函数，不渲染）。
 *
 * 【为什么与组件分开】它是门禁按**结构**读的东西（两个条目、各自打开哪个对话框），
 * 而组件只需要把结果交给 `AppAnchoredMenu`。放在同一个文件里会让 React 的
 * Fast Refresh 因为"文件里有非组件导出"整块失效。
 *
 * 【为什么动作是 `runCommand`】这一族曾经是两条内联回调（`openDialog("settings")` /
 * `openDialog("resetSettings")`）。内联之后它们对注册表隐形：没有键位、不进
 * 「有家」检查、命令带的「位置」列里没有它们（I309）。
 */
import type { AppMenuItemSpec } from "../../../ui/Menu";
import type { MessageKey } from "../../../i18n/messages";
import type { MidiRunCommand } from "./midiCommandSpecs";

export interface MidiSettingsMenuArgs {
    readonly t: (key: MessageKey) => string;
    /** 命令分发（与右键菜单、命令带同一条路径）。 */
    readonly runCommand: MidiRunCommand;
}

export function buildMidiSettingsMenu(args: MidiSettingsMenuArgs): AppMenuItemSpec[] {
    const { runCommand, t } = args;
    return [
        {
            key: "settings",
            /*
             * 名词是"MIDI 设置"，不是"新音符默认值" —— 这一项打开的是**整个**设置
             * 对话框（网格 / 吸附 / 显示 / 新音符默认值都在里面）。旧标签只说了其中
             * 一节，用户点开之后看到的东西比标签承诺的多。
             */
            label: t("midi_settings"),
            onSelect: () => runCommand("openSettings"),
        },
        {
            key: "reset",
            label: t("midi_settings_reset"),
            separatorBefore: true,
            danger: true,
            onSelect: () => runCommand("resetSettings"),
        },
    ];
}
