/**
 * 面板工具条原语 —— 面板头部**唯一**的共享外观定义。
 *
 * 【为什么需要它】`文件浏览器` 与 `记事本` 各自手写了一套头部：一个用 Radix
 * `Text size="2"` + `IconButton` + `h-8`，另一个用原生 `span text-qt-xs` + emoji 字形
 * + `py-1.5`。结果是一大一小、一粗一细、图标与 emoji 混排，同一屏里看得出不协调。
 * 把度量收进一个原语后，"像不像一家人"就不再依赖每个面板作者的自觉。
 *
 * 【为什么没有标题槽】标题与关闭属于**窗框**（停靠时是标签行、浮动时是浮动标题栏、
 * 独立窗口时是操作系统标题栏），不属于面板。面板在这里重复画一遍就是三处重复。
 * 因此本组件只承载**面板独有的功能按钮**——那些窗框不可能知道的东西
 * （打开目录 / 刷新 / 富文本-源码-分屏切换 / 附件 / 设置）。
 */
import type { ReactNode } from "react";

import { AppToolbar } from "../../../ui/Toolbar";

/**
 * 面板工具条容器。
 *
 * 已改为薄封装 `AppToolbar`：高度不再由本文件写死一个魔法数字（曾经是
 * `PANEL_TOOLBAR_PX = 26`），而是取 `--qt-bar-compact` 令牌。这样"面板条多高"
 * 与应用其它横条一起由一处决定。
 *
 * @param leading 左侧按钮组（如记事本的模式切换）；可省略。
 * @param trailing 右侧按钮组（图标按钮为主）。
 */
export function PanelToolbar({ leading, trailing }: { leading?: ReactNode; trailing?: ReactNode }) {
    return <AppToolbar height="compact" leading={leading} trailing={trailing} />;
}

/**
 * 工具条图标按钮。
 *
 * @param icon 图标节点（Radix 图标；尺寸由本组件统一覆盖）。
 * @param tooltip 悬停提示文本，走项目自定义 tooltip（`data-tooltip`）。
 * @param active 是否为激活态（用于可切换的按钮）。
 * @param buttonRef 按钮元素引用。给需要**按按钮位置定位浮层**的调用方用
 *   （例如文件浏览器的"常用位置"菜单）—— 没有它，调用方只能在外面套一层
 *   `onClick` 容器来读坐标，那会让按钮的点击语义变成两个嵌套处理器。
 */
export function PanelToolbarButton({
    icon,
    tooltip,
    active = false,
    disabled = false,
    buttonRef,
    onClick,
}: {
    icon: ReactNode;
    tooltip: string;
    active?: boolean;
    disabled?: boolean;
    buttonRef?: React.Ref<HTMLButtonElement>;
    onClick: () => void;
}) {
    return (
        <button
            ref={buttonRef}
            type="button"
            data-tooltip={tooltip}
            aria-label={tooltip}
            aria-pressed={active || undefined}
            disabled={disabled}
            onClick={onClick}
            className="flex items-center justify-center rounded text-qt-text-muted transition-colors hover:bg-qt-hover hover:text-qt-text disabled:cursor-default disabled:opacity-40 disabled:hover:bg-transparent disabled:hover:text-qt-text-muted"
            style={{
                width: "var(--qt-ctl-sm)",
                height: "var(--qt-ctl-sm)",
                color: active ? "var(--qt-highlight)" : undefined,
                background: active
                    ? "color-mix(in srgb, var(--qt-highlight) 16%, transparent)"
                    : undefined,
            }}
        >
            {icon}
        </button>
    );
}

/**
 * 工具条文字按钮（用于"富文本 / 源码 / 分屏"这类需要可读标签的互斥切换）。
 *
 * 与 `PanelToolbarButton` 共用同一套高度、字号、圆角与 hover，只是内容为文字。
 */
export function PanelToolbarTextButton({
    label,
    tooltip,
    active = false,
    icon,
    trailing,
    size = "sm",
    disabled = false,
    className,
    buttonRef,
    onClick,
}: {
    label: string;
    tooltip?: string;
    active?: boolean;
    /** 真禁用（不是"看起来灰"）：点不动、键盘跳过、读屏报 disabled。 */
    disabled?: boolean;
    /**
     * 字号档位：`sm` = 面板条默认；`micro` = 极窄的分区标签（MIDI 行栈的 56px 列）。
     *
     * 【为什么必须是一个 prop】字号写在内联 style 里（`--qt-fs-sm`），而内联 style
     * 永远压过 `className` 里的 `text-qt-micro`。MIDI 行标签因此一直按 12px 排版，
     * 56px 的列里「力度」被截成「力...」—— 调 class 是调不动的。
     */
    size?: "sm" | "micro";
    /**
     * 文字前的小图标（可选）。
     *
     * 【为什么允许它】MIDI 力度 lane 的标签需要一枚"只读锁"——"这里画不了"的唯一
     * 提示。为它另写一个按钮就等于又开一套外观；给原语加一个可选槽位，外观仍然
     * 只有这一份。
     */
    icon?: ReactNode;
    /** 文字后的小图标（可选，例如下拉箭头）。 */
    trailing?: ReactNode;
    /** 追加的布局类（宽度、对齐等由调用方决定；外观仍由本组件决定）。 */
    className?: string;
    /** 按钮元素引用（需要按按钮位置定位浮层的调用方用）。 */
    buttonRef?: React.Ref<HTMLButtonElement>;
    onClick: () => void;
}) {
    const tip = tooltip ?? label;
    return (
        <button
            ref={buttonRef}
            type="button"
            data-tooltip={tip}
            aria-label={tip}
            aria-pressed={active}
            aria-disabled={disabled || undefined}
            disabled={disabled}
            onClick={onClick}
            className={
                "flex min-w-0 items-center justify-center gap-1 rounded px-1.5 text-qt-text-muted transition-colors hover:bg-qt-hover hover:text-qt-text disabled:cursor-default disabled:opacity-40 disabled:hover:bg-transparent disabled:hover:text-qt-text-muted " +
                (className ?? "")
            }
            style={{
                /*
                 * 高度走**共享档位**（不是字面量）：文字按钮与图标按钮并排时，1px 的差
                 * 会让那一排看起来是"贴上去的"。`--qt-ctl-md` 是同一套控件档位里的中档。
                 */
                height: "var(--qt-ctl-md)",
                fontSize: size === "micro" ? "var(--qt-fs-micro)" : "var(--qt-fs-sm)",
                lineHeight: "var(--qt-ctl-md)",
                color: active ? "var(--qt-highlight)" : undefined,
                background: active
                    ? "color-mix(in srgb, var(--qt-highlight) 16%, transparent)"
                    : undefined,
            }}
        >
            {icon}
            <span className="truncate">{label}</span>
            {trailing}
        </button>
    );
}
