/**
 * MIDI 吸附按钮（**纯开关**）。
 *
 * # 为什么不再带一个划分菜单
 *
 * 它曾经右键弹出 `MIDI_GRID_SIZE_CHOICES` —— 而工具条左侧已经有一个网格下拉，
 * 溢出菜单里还有第三个。同一个设置三个入口，用户在任一处改了，另外两处**看起来**
 * 还是旧的（它们共用同一个 state，但界面没说这件事）。
 *
 * 现在职责是干净的：
 *
 * - 网格划分 ⇒ 工具条的下拉（窄面板时由「⋯」里的网格子菜单兜底）；
 * - 吸附开关 ⇒ 这个按钮。
 *
 * 两者共用同一个 `midiEditor.grid`，但开关是独立的：关掉吸附之后网格仍然显示，
 * 只是不再吸。"我看到格子但不想吸"与"我不要看格子"是两件事。
 *
 * # tooltip 为什么不写“开 / 关”
 *
 * 与项目其余按钮一致：**功能名：模式名**。状态由 `aria-pressed` 与高亮表达，
 * 写进 tooltip 会让同一句话在两种状态间跳变，读屏与截图都更难对齐。
 *
 * # 为什么高亮读 `effective` 而不是开关本身
 *
 * 按住免吸附修饰键时，这一次拖动**不**吸 —— 按钮必须当场变灰。这条行为与参数编辑器
 * 的音高吸附按钮逐字同构（那边叫 `effectivePitchSnapVisual`），而它的可发现性
 * 就来自"按住键时按钮灭了"。
 *
 * 【为什么 tooltip 里没有修饰键说明】上一版在这里写了一句"按住 X 临时关闭吸附"，
 * 右键菜单里还有一条同样的。参数编辑器从来没有这类提示：一句话讲同一件事、而且
 * 只在一个面板里讲，读者学到的是一条只在一个地方成立的规则。说明搬去设置对话框
 * （"网格与吸附"节），那是"学一次"的地方；工具条是"每天用"的地方。
 */

import { ViewGridIcon } from "@radix-ui/react-icons";

import { AppIconButton } from "../../../ui";

export function MidiSnapMenu({
    effective,
    label,
    onToggle,
}: {
    /**
     * 这一次拖动**实际**会不会吸附（见 `useMidiSnapVisual`）。
     *
     * 它同时承担两件事：开关关着时是假；开关开着但手势中按住免吸附键时也是假。
     * 按钮只有这一个亮度来源 —— 所以"按下免吸附键"与"关掉吸附"长得一样，
     * 而这两种情况下用户看到的拖动行为确实一样。
     */
    effective: boolean;
    /** 固定文案“MIDI 吸附：1/16”。 */
    label: string;
    onToggle: () => void;
}) {
    return (
        <AppIconButton
            className="shrink-0"
            icon={<ViewGridIcon />}
            tooltip={label}
            active={effective}
            emphasis="accent"
            // 工具条上的按钮一律不进 Tab 序（Tab 从面板外直接进入卷帘与琴键）。
            tabIndex={-1}
            data-toolbar-control="midiSnap"
            /* 门禁用：手势中按住免吸附键时这里必须是 "off"，而开关仍是开的。 */
            data-hs-midi-snap-effective={effective ? "on" : "off"}
            aria-pressed={effective}
            onClick={onToggle}
        />
    );
}
