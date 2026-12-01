/**
 * 工具条的「⋯」：**只在真的收走了东西时出现**。
 *
 * 【为什么这个「⋯」可以有】上一轮把「⋯」删掉，理由是"它塞了六组命令，既不是按钮也
 * 不是菜单栏"。现在前提变了：(a) 菜单栏有了「MIDI 音符」段，每条命令都有第二个入口；
 * (b) 实测最小宽度已经越界，没有让位机制时控件会互相压住。一个只搬运工具条槽位、
 * 且每项都有第二入口的「⋯」是**让位机制**，不是兜底菜单。
 *
 * 【为什么它自己不做任何判断】收哪些槽位是工具条的事（它知道当前档位）。这里只负责
 * "一个按钮 + 一个锚定菜单"。
 */

import React from "react";

import { DotsHorizontalIcon } from "@radix-ui/react-icons";

import { AppIconButton } from "../../../ui";
import { AppAnchoredMenu, type AppMenuItemSpec } from "../../../ui/Menu";

export function MidiToolbarOverflow({
    items,
    label,
}: {
    readonly items: AppMenuItemSpec[];
    readonly label: string;
}) {
    const anchorRef = React.useRef<HTMLButtonElement | null>(null);
    const menuRef = React.useRef<HTMLDivElement | null>(null);
    const [open, setOpen] = React.useState(false);

    // 一项都没收走时**不渲染**：一个点开是空菜单的按钮比没有按钮更糟。
    if (items.length === 0) return null;

    return (
        <>
            <AppIconButton
                ref={anchorRef}
                className="shrink-0"
                icon={<DotsHorizontalIcon />}
                tooltip={label}
                active={open}
                tabIndex={-1}
                data-toolbar-control="midiOverflow"
                aria-haspopup="menu"
                aria-expanded={open}
                onClick={() => setOpen((value) => !value)}
            />
            <AppAnchoredMenu
                open={open}
                anchorRef={anchorRef}
                menuRef={menuRef}
                items={items}
                onClose={() => setOpen(false)}
                ariaLabel={label}
            />
        </>
    );
}
