/**
 * 工具栏的「⋯」：宽度不足时把控件**搬进菜单**，而不是藏掉。
 *
 * 【它不做什么】它不决定"收哪些"——那是各编辑器的档位表；它也不测量。这里只有
 * "一个常挂载的槽位 + 一个按钮 + 一个锚定菜单"。
 *
 * 【为什么触发器常挂载】见 `ToolbarSlot.showAt`：若按层级条件渲染，测量低层级时按钮
 * 仍在 DOM 里、被算进宽度，于是同一宽度会出现两个答案（收窄到某一级后要再拉宽 28px
 * 才恢复）。
 *
 * 【两种内容形态】
 * - `items`：命令式菜单（MIDI 编辑器收走的是六个控件各自的菜单形态）；
 * - `children`：控件原样搬进菜单（参数编辑器收走的是药丸与静态参数控件本身）。
 *
 * 两者都是"同一批控件的第二入口"，因此共用同一个外壳：菜单定位、关闭、无障碍名、
 * 「菜单里再开菜单」的层栈行为只有一份实现。
 */
import React from "react";

import { DotsHorizontalIcon } from "@radix-ui/react-icons";

import { AppIconButton } from "../../../ui";
import { AppAnchoredMenu, type AppMenuItemSpec } from "../../../ui/Menu";
import { ToolbarSlot } from "./ToolbarSlot";

export interface ToolbarOverflowButtonProps {
    /** 当前层级（来自 `useToolbarOverflowTier`）。 */
    readonly tier: number;
    /** 从这一级起才显示（= 第一个槽位开始让位的层级）。 */
    readonly showAt: number;
    /** 无障碍名与 tooltip（同一个词）。 */
    readonly label: string;
    /** 槽位的 `data-toolbar-control`（浏览器门禁按它定位）。 */
    readonly control: string;
    readonly icon?: React.ReactNode;
    /** 命令式内容（与 `children` 二选一）。 */
    readonly items?: AppMenuItemSpec[];
    /** 控件式内容（与 `items` 二选一）。 */
    readonly children?: React.ReactNode;
    /** 触发器贴右缘时用 `end`，否则左对齐会横跨整个面板。 */
    readonly align?: "start" | "end";
}

export function ToolbarOverflowButton({
    tier,
    showAt,
    label,
    control,
    icon,
    items,
    children,
    align = "end",
}: ToolbarOverflowButtonProps) {
    const anchorRef = React.useRef<HTMLButtonElement | null>(null);
    const menuRef = React.useRef<HTMLDivElement | null>(null);
    const [open, setOpen] = React.useState(false);

    return (
        <>
            <ToolbarSlot showAt={showAt} tier={tier}>
                <AppIconButton
                    ref={anchorRef}
                    className="shrink-0"
                    icon={icon ?? <DotsHorizontalIcon />}
                    tooltip={label}
                    active={open}
                    emphasis="accent"
                    tabIndex={-1}
                    data-toolbar-control={control}
                    aria-haspopup="menu"
                    aria-expanded={open}
                    onClick={() => setOpen((value) => !value)}
                />
            </ToolbarSlot>
            <AppAnchoredMenu
                open={open}
                anchorRef={anchorRef}
                menuRef={menuRef}
                items={items}
                onClose={() => setOpen(false)}
                align={align}
                ariaLabel={label}
            >
                {children}
            </AppAnchoredMenu>
        </>
    );
}
