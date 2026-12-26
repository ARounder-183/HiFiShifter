/**
 * 捕获计时读数 —— 传输栏专用，不复用通用 `SlotText`。
 *
 * 这里的目标是「固定宽度、真正居中、无需测量」：`mm:ss.t` 在 0–99 分钟内恒为
 * 7 个等宽字符，`inline-grid` 同时负责水平与垂直居中。旧的 `SlotText` 通过隐藏的
 * 1800.0s 探针预留宽度，文字仍从左侧起排，视觉上就是右侧一大块空气 —— 典型地
 * 解决了宽度抖动，却牺牲了真的居中。
 */
import type { CSSProperties } from "react";

import { formatCaptureElapsed } from "./captureTimeFormat";

export interface CaptureElapsedProps {
    seconds: number;
    /** 只有上限预警为真时才切到 danger；普通录制读数保持中性的 accent。 */
    limitWarning?: boolean;
    /** 每秒更新一次的本地化无障碍标签。 */
    ariaLabel?: string;
    tooltip?: string;
}

export function CaptureElapsed({
    seconds,
    limitWarning = false,
    ariaLabel,
    tooltip,
}: CaptureElapsedProps) {
    const tone = limitWarning ? "danger" : "accent";
    const style: CSSProperties = {
        display: "inline-grid",
        placeItems: "center",
        justifyItems: "center",
        justifyContent: "center",
        alignItems: "center",
        textAlign: "center",
        height: 20,
        lineHeight: "20px",
        paddingInline: 8,
        minWidth: "calc(7ch + 16px)",
        boxSizing: "border-box",
        // 【为什么用语义令牌】--red-3 / --accent-11 是 Radix 的固定档位（主题切换不生效）：
        // 底色 = danger-bg / accent-subtle，文字 = danger-text / accent-text。
        background: limitWarning ? "var(--qt-danger-bg)" : "var(--qt-accent-subtle)",
        color: limitWarning ? "var(--qt-danger-text)" : "var(--qt-accent-text)",
        fontVariantNumeric: "tabular-nums",
        fontFeatureSettings: '"tnum" 1',
        whiteSpace: "nowrap",
    };
    return (
        <span
            role="timer"
            aria-live="off"
            aria-atomic="true"
            aria-label={ariaLabel}
            data-tooltip={tooltip || undefined}
            data-testid="capture-elapsed"
            data-capture-elapsed
            data-capture-elapsed-tone={tone}
            className="hs-type-mono shrink-0 rounded font-medium"
            style={style}
        >
            {formatCaptureElapsed(seconds)}
        </span>
    );
}
