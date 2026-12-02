/**
 * 菜单渲染：把纯数据条目交给共享的 `AppContextMenu`。
 *
 * 只做两件事：portal 到菜单容器、接关闭回调。**没有**任何可见性判断 ——
 * 那是模型的事（能力位、情境、分隔线收敛都在模型里算完）。
 *
 * 【为什么不再有适配层】旧实现有一个 `MidiMenuEntry` → `AppMenuItemSpec` 的
 * `toMenuSpecs`：两份字段一一对应，于是"适配层忘了搬一个字段"永远只能靠人眼发现。
 * 现在模型直接产出 `AppMenuItemSpec`（见 `midiMenuModel`），这一层随之消失。
 */

import { createPortal } from "react-dom";

import { AppContextMenu, type AppMenuItemSpec } from "../../../ui/Menu";
import { menuPortalContainer } from "../../../ui/portalContainer";

/** 音符 / 空白 / 控制器行菜单（指针锚定）。 */
export function MidiEditorMenu({
    menu,
    items,
    onClose,
    ariaLabel,
}: {
    menu: { x: number; y: number } | null;
    items: readonly AppMenuItemSpec[];
    onClose: () => void;
    ariaLabel?: string;
}) {
    if (!menu) return null;
    return createPortal(
        <AppContextMenu
            x={menu.x}
            y={menu.y}
            items={[...items]}
            onClose={onClose}
            ariaLabel={ariaLabel}
        />,
        menuPortalContainer(),
    );
}
