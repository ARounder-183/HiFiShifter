/**
 * 菜单渲染：把 `midiMenuModel` 的纯数据映射成 `AppContextMenu` 的条目。
 *
 * 只做三件事：portal 到菜单容器、映射条目、接回调。**没有**任何可见性判断 ——
 * 那是模型的事（能力位、情境、分隔线收敛都在模型里算完）。
 */

import { createPortal } from "react-dom";

import { AppContextMenu } from "../../../ui/Menu";
import { menuPortalContainer } from "../../../ui/portalContainer";
import type { MidiEditCommand, MidiMenuEntry } from "./midiMenuModel";
import { toMenuSpecs } from "./midiMenuSpecs";

/** 音符 / 空白菜单（指针锚定）。 */
export function MidiEditorMenu({
    menu,
    entries,
    onCommand,
    onClose,
    ariaLabel,
}: {
    menu: { x: number; y: number } | null;
    entries: readonly MidiMenuEntry[];
    onCommand: (command: MidiEditCommand, payload?: string | number) => void;
    onClose: () => void;
    ariaLabel?: string;
}) {
    if (!menu) return null;
    return createPortal(
        <AppContextMenu
            x={menu.x}
            y={menu.y}
            items={toMenuSpecs(entries, onCommand)}
            onClose={onClose}
            ariaLabel={ariaLabel}
        />,
        menuPortalContainer(),
    );
}
