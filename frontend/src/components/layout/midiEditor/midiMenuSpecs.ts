/**
 * 菜单条目 → `AppMenuItemSpec` 的映射（纯函数，与组件分开）。
 *
 * 【为什么单独成文件】`MidiEditorMenu.tsx` 导出的是组件；混进一个普通函数会让
 * Fast Refresh 失效（`react-refresh/only-export-components`）。而工具条的「⋯」
 * 菜单也需要同一份映射 —— 两处各写一遍就会出现"同一份数据在工具栏菜单里少一层
 * 子菜单"这类分裂。
 */

import type { AppMenuItemSpec } from "../../../ui/Menu";
import type { MidiEditCommand, MidiMenuEntry } from "./midiMenuModel";

/**
 * 条目 → 原语 spec（递归处理子菜单）。
 *
 * 【这里**不产生** `description`】菜单项不解释"为什么点不了"。
 *
 * 与 `ClipContextMenu` 的明文约定一致：结构性不可用的项不渲染，情境性不可用的项
 * 只用 disabled 表示。此前 `hint` 被映射成第二行灰字（"请先复制音符"），
 * 于是空剪贴板时那一项比别人高一行、整个菜单被撑成两倍高，而信息量只有一句话。
 */
export function toMenuSpecs(
    entries: readonly MidiMenuEntry[],
    onCommand: (command: MidiEditCommand, payload?: string | number) => void,
): AppMenuItemSpec[] {
    return entries.map((entry) => {
        if (entry.items) {
            return {
                key: entry.key,
                label: entry.label,
                separatorBefore: entry.separatorBefore,
                items: toMenuSpecs(entry.items, onCommand),
            };
        }
        return {
            key: entry.key,
            label: entry.label,
            shortcut: entry.shortcut,
            danger: entry.danger,
            disabled: entry.disabled,
            checked: entry.checked,
            radio: entry.radio,
            separatorBefore: entry.separatorBefore,
            onSelect:
                entry.command == null ? undefined : () => onCommand(entry.command!, entry.payload),
        };
    });
}
