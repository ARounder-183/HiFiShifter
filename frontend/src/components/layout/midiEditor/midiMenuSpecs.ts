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
 * 【为什么 `description` 而不是 `tooltip`】菜单弹出期间项目的自定义气泡通道被
 * 全局抑制，所以"为什么点不了"必须写在正立可见的 `description` 里。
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
            description: entry.disabled ? entry.hint : undefined,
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
