/**
 * 音符 / 空白 / 控制器行菜单：**薄封装**。
 *
 * 它只剩"关着就什么都不渲染"这一件事 —— portal 与层栈登记都在
 * `MidiContextMenu` 里（那是 MIDI 面板唯一的菜单渲染入口）。
 *
 * 【为什么不直接让调用方用 `MidiContextMenu`】这三张菜单的开关是 `null | {x,y}`
 * 形态（"指针在哪就开在哪"），而 `MidiContextMenu` 的坐标是必填的。把那个
 * `null` 判断留在这里，调用点就仍然只写一次 `<MidiEditorMenu menu={...} />`，
 * 而不是每处各写一次三目。
 *
 * 【为什么 id 可以缺省】面板里这三张菜单共用同一个渲染器、同一个 id 已经够用
 * （它们同一时刻只可能开一张 —— 打开另一张必然先关掉前一张）。琴键菜单与内容
 * 长度菜单是**另一处**开关，各有自己的 id。
 */
import type { AppMenuItemSpec } from "../../../ui/Menu";
import { MidiContextMenu } from "./MidiContextMenu";

export function MidiEditorMenu({
    id = "midi-context-menu",
    menu,
    items,
    onClose,
    ariaLabel,
}: {
    id?: string;
    menu: { x: number; y: number } | null;
    items: readonly AppMenuItemSpec[];
    onClose: () => void;
    ariaLabel?: string;
}) {
    if (!menu) return null;
    return (
        <MidiContextMenu
            id={id}
            x={menu.x}
            y={menu.y}
            items={items}
            onClose={onClose}
            ariaLabel={ariaLabel}
        />
    );
}
