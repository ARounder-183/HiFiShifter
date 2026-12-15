/**
 * 对话框宽度档位：`wide`（> 560px） / `narrow`（≤ 560px）。
 *
 * 【与 CSS 容器查询的分工】纯样式（字号、页脚换行）用 `@container app-dialog`
 * 就够了。需要**改结构**（例如把两栏换成上下堆叠、把导航栏换成下拉）的窗口
 * 读不到 CSS 的结论，只能在 JS 里量。这里沿用 `useToolbarOverflowTier` 的
 * ResizeObserver 写法：量到的就是对话框自己的宽度，而不是宿主窗口。
 *
 * 【为什么返回 `wide` 作为初值】首帧还没量到宽度（0）时不要把窄档样式闪出来 ——
 * 与 `useToolbarOverflowTier` 的「量不到就不动」同一取向。useLayoutEffect 会在
 * 首次绘制前量完并提交，用户看不到中间态。
 */
import { useLayoutEffect, useState, type RefObject } from "react";

export type DialogWidthTier = "wide" | "narrow";

/** 与 `index.css` 的 `@container app-dialog (max-width: 560px)` 同一阈值。 */
export const DIALOG_NARROW_MAX_WIDTH = 560;

export function useDialogWidthTier(
    ref: RefObject<HTMLElement | null>,
    maxWidth: number = DIALOG_NARROW_MAX_WIDTH,
): DialogWidthTier {
    const [tier, setTier] = useState<DialogWidthTier>("wide");

    useLayoutEffect(() => {
        const el = ref.current;
        if (!el) return;
        const measure = () => {
            const width = el.clientWidth;
            // 0 = 尚未布局 / 不可见：保留上一次的档位，不把「量不到」当成「很窄」。
            if (width <= 0) return;
            const next: DialogWidthTier = width <= maxWidth ? "narrow" : "wide";
            setTier((previous) => (previous === next ? previous : next));
        };
        measure();
        if (typeof ResizeObserver === "undefined") {
            window.addEventListener("resize", measure);
            return () => window.removeEventListener("resize", measure);
        }
        const observer = new ResizeObserver(measure);
        observer.observe(el);
        return () => observer.disconnect();
    }, [ref, maxWidth]);

    return tier;
}
