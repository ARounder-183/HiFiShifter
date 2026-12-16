/**
 * 对话框的「可折叠分栏」原语：宽档左右两栏，窄档上下堆叠。
 *
 * 【为什么要有它】两栏对话框此前各自写 `<Flex gap="4">` + 定宽左列
 * （例如 VibratoDialog 的 `LIST_WIDTH = 208`）。对话框窄到 560px 以下时，
 * 208px 的定宽列会把右栏压成一条缝 —— 而全仓 0 个 container query，没有任何
 * 东西能随「对话框自己的宽度」响应（媒体查询看到的是宿主窗口，不是对话框）。
 *
 * 本组件把布局交给 `index.css` 的 `.hs-dialog-split`：外层是容器查询
 * `app-dialog` 的后代，窄档自动 `flex-direction: column`。左栏宽度走
 * `--hs-dialog-split-left-width` 自定义属性（不写死像素）。
 *
 * 【children 的约定】**恰好两个**直接子元素：第一个 = 左栏，第二个 = 右栏。
 * 它们会被各包一层 `.hs-dialog-split__left` / `.hs-dialog-split__right`。
 * 用两个 slot 而不是具名 prop，是为了让调用点的 JSX 结构保持原样（不把
 * 几百行列表/表单搬进变量）。
 */
import { Children, type CSSProperties, type ReactNode } from "react";

import { cx } from "./cx";

export interface DialogSplitProps {
    /**
     * 左栏宽度（px）。省略 = 由左栏自己决定（例如按内容取宽的导航栏）。
     * 窄档（对话框 ≤ 560px）会忽略它、改为上下堆叠。
     */
    leftWidth?: number;
    className?: string;
    children: ReactNode;
}

export function DialogSplit({ leftWidth, className, children }: DialogSplitProps) {
    const columns = Children.toArray(children);
    return (
        <div
            className={cx("hs-dialog-split", className)}
            style={
                leftWidth === undefined
                    ? undefined
                    : ({
                          "--hs-dialog-split-left-width": `${leftWidth}px`,
                      } as CSSProperties)
            }
        >
            <div className="hs-dialog-split__left">{columns[0] ?? null}</div>
            <div className="hs-dialog-split__right">{columns[1] ?? null}</div>
        </div>
    );
}
