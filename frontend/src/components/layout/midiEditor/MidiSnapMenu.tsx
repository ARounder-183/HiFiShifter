/**
 * MIDI 吸附按钮（左键开关、右键选划分）。
 *
 * # 为什么不是一个普通开关 + 一个下拉
 *
 * 工具条只有 32px 高，而“吸附”与“吸附到哪一格”是同一个心智模型的两半：
 * 分成两个控件会让“我要 1/16”变成两步（先找下拉、再找开关），而 DAW 里的
 * 惯例是**一个磁铁按钮**：点一下开关，右键改划分。
 *
 * # 与网格下拉的分工
 *
 * - 网格下拉（工具条左侧）= **显示**网格的划分；
 * - 本按钮（磁铁）= **吸附**开关 + 吸附划分。
 *
 * 两者默认同步（改任一个都改 `midiEditor.grid`），但开关是独立的：关掉吸附之后
 * 网格仍然显示，只是不再吸。这样“我看到格子但不想吸”和“我不要看格子”是两件事。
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

import React from "react";
import { ViewGridIcon } from "@radix-ui/react-icons";

import { AppIconButton } from "../../../ui";
import { AppAnchoredMenu, type AppMenuItemSpec } from "../../../ui/Menu";
import type { GridSize } from "../../../features/session/sessionTypes";

export function MidiSnapMenu({
    effective,
    grid,
    label,
    menuLabel,
    choices,
    onToggle,
    onSelectGrid,
    gridLocked = false,
}: {
    /**
     * 这一次拖动**实际**会不会吸附（见 `useMidiSnapVisual`）。
     *
     * 它同时承担两件事：开关关着时是假；开关开着但手势中按住免吸附键时也是假。
     * 按钮只有这一个亮度来源 —— 所以"按下免吸附键"与"关掉吸附"长得一样，
     * 而这两种情况下用户看到的拖动行为确实一样。
     */
    effective: boolean;
    grid: GridSize;
    /** 固定文案“MIDI 吸附：1/16”。 */
    label: string;
    /** 右键菜单的无障碍名（同一个 tooltip 即可）。 */
    menuLabel: string;
    choices: readonly GridSize[];
    onToggle: () => void;
    onSelectGrid: (grid: GridSize) => void;
    /** 网格跟随时间轴时为真：划分项只读（改了也不会生效）。 */
    gridLocked?: boolean;
}) {
    const anchorRef = React.useRef<HTMLButtonElement | null>(null);
    const menuRef = React.useRef<HTMLDivElement | null>(null);
    const [open, setOpen] = React.useState(false);

    const items: AppMenuItemSpec[] = choices.map((choice) => ({
        key: choice,
        label: choice,
        radio: true,
        checked: choice === grid,
        disabled: gridLocked,
        onSelect: () => onSelectGrid(choice),
    }));
    return (
        <>
            <AppIconButton
                ref={anchorRef}
                className="shrink-0"
                icon={<ViewGridIcon />}
                tooltip={label}
                active={effective}
                emphasis="accent"
                // 右下角小三角 = "右键还有东西"（与参数编辑器的 PitchSnapMenu 同一个记号）。
                menuCaret
                // 工具条上的按钮一律不进 Tab 序（Tab 从菜单栏直接进入卷帘与琴键）。
                tabIndex={-1}
                data-toolbar-control="midiSnap"
                /* 门禁用：手势中按住免吸附键时这里必须是 "off"，而开关仍是开的。 */
                data-hs-midi-snap-effective={effective ? "on" : "off"}
                aria-pressed={effective}
                onClick={onToggle}
                onContextMenu={(event) => {
                    event.preventDefault();
                    setOpen(true);
                }}
            />
            <AppAnchoredMenu
                open={open}
                anchorRef={anchorRef}
                menuRef={menuRef}
                items={items}
                onClose={() => setOpen(false)}
                ariaLabel={menuLabel}
            />
        </>
    );
}
