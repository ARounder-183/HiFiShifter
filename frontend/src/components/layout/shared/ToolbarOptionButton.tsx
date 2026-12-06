/**
 * 编辑器工具条里的**文字选项按钮**。
 *
 * 图标只表达"有这么一个东西"，而"现在是什么"必须由文字说出来。本原语把
 * 名词、当前值、右键菜单记号放进同一个点击区域：左键执行、右键展开设置。
 *
 * 与图标按钮共用 `MenuCaret` 原子，因此两个工具条里的"还有右键菜单"记号
 * 不会分叉。
 */
import React from "react";
import { AppButton } from "../../../ui";
import { MenuCaret } from "../../../ui/MenuCaret";

export function ToolbarOptionButton({
    ref,
    label,
    value,
    active,
    menuCaret,
    onClick,
    onContextMenu,
    control,
    ariaLabel,
    disabled,
    dataAttributes,
}: {
    readonly ref?: React.Ref<HTMLButtonElement>;
    readonly label: string;
    readonly value?: string;
    readonly active?: boolean;
    readonly menuCaret?: boolean;
    readonly onClick: () => void;
    readonly onContextMenu?: (event: React.MouseEvent) => void;
    readonly control: string;
    readonly ariaLabel?: string;
    readonly disabled?: boolean;
    /** 额外的 data-* 事实（门禁用；不参与样式）。 */
    readonly dataAttributes?: Readonly<Record<string, string>>;
}) {
    return (
        <AppButton
            ref={ref}
            size="sm"
            intent={active ? "primary" : "default"}
            data-toolbar-control={control}
            aria-pressed={active}
            tabIndex={-1}
            aria-label={ariaLabel ?? label}
            disabled={disabled}
            onClick={onClick}
            onContextMenu={onContextMenu}
            style={{ position: "relative", gap: 4 }}
            {...dataAttributes}
        >
            <span className="hs-type-muted">{label}</span>
            {value ? <span className="tabular-nums">{value}</span> : null}
            {menuCaret ? <MenuCaret /> : null}
        </AppButton>
    );
}
