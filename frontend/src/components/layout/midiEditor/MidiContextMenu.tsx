/**
 * MIDI 面板的上下文菜单：**唯一**的菜单渲染入口。
 *
 * 【它做三件事，而且只做三件事】
 *
 * 1. **portal 到 `menuPortalContainer()`**。菜单是视口级弹出面，不能留在调用方的
 *    布局盒里。留在布局盒里会同时踩两个坑：祖先的 `overflow: hidden` 会裁掉它
 *    （参数编辑器工具按钮的下拉实测可视高度 0px），祖先的 `pointer-events: none`
 *    会让它"看得见、点不到"—— 而 `pointer-events` 是**继承属性**，菜单自己不会
 *    把它改回来。
 *
 *    内容长度手柄的菜单正是如此：它挂在面板那条 `pointer-events-none` 的浮层里，
 *    `document.elementFromPoint` 在菜单项中心返回的是底下的画布，点任何一项
 *    都只关菜单、不执行命令 —— 三条命令从上线那天起没有生效过一次。
 *
 * 2. **登记到 `midiLayerStack`**。Esc 只有一个出口（面板模型的捕获监听），
 *    菜单必须能被那一个出口关掉。见 `midiLayerStack` 头注里那条教训。
 *
 * 3. **渲染共享的 `AppContextMenu`**。chrome、键盘导航、dismiss 层栈全部复用；
 *    这一层不重新实现任何一项。
 *
 * 【为什么 MIDI 目录里不许再直接 import `AppContextMenu`】上面两件事是**每一张**
 * 菜单都必须做的。让每个组件自己记得写，就等于让"漏一处"变成默认结果 —— 已经漏过
 * 三处（内容长度菜单没 portal、琴键菜单没登记层、两个游离对话框绕过挂载点）。
 * 收成一个入口之后，漏一处会变成编译错误或门禁红。
 *
 * 【为什么 `id` 必填】层栈用**身份**查找而不是 `pop()`（别的层可能先自己关了）。
 * id 同时是门禁 G-POPUP-REGISTERED 数表面时读的那个名字：两个菜单共用一个 id，
 * "面板里有几张菜单"就再也数不清了。
 */
import React from "react";
import { createPortal } from "react-dom";

import { AppContextMenu, type AppMenuItemSpec } from "../../../ui/Menu";
import { menuPortalContainer } from "../../../ui/portalContainer";
import { pushMidiLayer } from "./midiLayerStack";

export interface MidiContextMenuProps {
    /** 层栈里的稳定标识（`noteMenu` / `emptyMenu` / `keysMenu` / `takeLengthMenu`）。 */
    readonly id: string;
    /** 视口坐标（`clientX` / `clientY`）。 */
    readonly x: number;
    readonly y: number;
    readonly items: readonly AppMenuItemSpec[];
    readonly onClose: () => void;
    readonly ariaLabel?: string;
}

export function MidiContextMenu({ id, x, y, items, onClose, ariaLabel }: MidiContextMenuProps) {
    /*
     * 【关闭回调走 ref】调用方传的通常是内联箭头函数，身份每次渲染都变；把它放进
     * effect 依赖会让"登记 → 注销 → 再登记"跟着每次渲染跑，而**层栈的顺序就是
     * "谁在最上面"** —— 菜单只要重渲染一次就会排到别的层之上。
     */
    const closeRef = React.useRef(onClose);
    React.useLayoutEffect(() => {
        closeRef.current = onClose;
    });
    React.useEffect(() => pushMidiLayer({ id, close: () => closeRef.current() }), [id]);
    return createPortal(
        <AppContextMenu x={x} y={y} items={[...items]} onClose={onClose} ariaLabel={ariaLabel} />,
        menuPortalContainer(),
    );
}
