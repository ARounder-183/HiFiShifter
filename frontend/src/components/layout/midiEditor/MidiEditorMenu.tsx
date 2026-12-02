/**
 * 菜单渲染：把纯数据条目交给共享的 `AppContextMenu`。
 *
 * 只做两件事：portal 到菜单容器、接关闭回调。**没有**任何可见性判断 ——
 * 那是模型的事（能力位、情境、分隔线收敛都在模型里算完）。
 *
 * 【为什么不再有适配层】旧实现有一个 `MidiMenuEntry` → `AppMenuItemSpec` 的
 * `toMenuSpecs`：两份字段一一对应，于是"适配层忘了搬一个字段"永远只能靠人眼发现。
 * 现在模型直接产出 `AppMenuItemSpec`（见 `midiMenuModel`），这一层随之消失。
 *
 * 【为什么菜单也要进面板的层级栈】`AppContextMenu` 自己在 `document` 上处理 Esc，
 * 但全局快捷键分发器挂在 **window 捕获**阶段：`midiEditor.deselect` 绑的就是裸 Esc，
 * 命中后 `preventDefault()` + `stopPropagation()` —— 菜单永远收不到那一次按键，
 * 于是**菜单开着按 Esc 关不掉**，被清空的却是选区。把它登记成面板的一层之后，
 * Esc 的出口只剩一个（面板模型的捕获监听），顺序是"手势 → 层栈 → 选区"。
 */

import React from "react";
import { createPortal } from "react-dom";

import { AppContextMenu, type AppMenuItemSpec } from "../../../ui/Menu";
import { menuPortalContainer } from "../../../ui/portalContainer";
import { pushMidiLayer } from "./midiLayerStack";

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
    /*
     * 【关闭回调走 ref】调用方传的是内联箭头函数，身份每次渲染都变；把它放进
     * effect 依赖会让"登记 → 注销 → 再登记"跟着每次渲染跑，而**层栈的顺序就是
     * "谁在最上面"** —— 菜单只要重渲染一次就会排到别的层之上。
     */
    const closeRef = React.useRef(onClose);
    React.useLayoutEffect(() => {
        closeRef.current = onClose;
    });
    const open = menu !== null;
    React.useEffect(() => {
        if (!open) return;
        return pushMidiLayer({
            id: "midi-context-menu",
            close: () => closeRef.current(),
        });
    }, [open]);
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
