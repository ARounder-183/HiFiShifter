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

/**
 * 对话框是否**真的被视口压缩了**。
 *
 * 【与 useDialogWidthTier 的区别】档位回答的是「对话框现在多宽」（绝对量），
 * 用来决定要不要切到窄档排版；它分不清「sm 对话框本来就 400 宽」与「800 宽的
 * 对话框被挤到 400 宽」。把后者当成前者，就会让 83% 的常态对话框永远命中
 * 「窄档」—— 这正是上一轮 `@container (max-width: 560px)` 把页脚按钮撑满的
 * 根因。
 *
 * 这里量的是**相对设计宽度**：实际渲染宽度 < 该 size 的 `SIZE_PX` 才算被压缩。
 * 1280×800 的 sm（400/400）→ false；360×640 的 sm（336/400）→ true。
 *
 * 【为什么用 offsetWidth 而不是 getBoundingClientRect】Radix 的进场动画把
 * Dialog.Content 从 scale(0.97) 放大到 1（200ms）——getBoundingClientRect 返回的是
 * **变换后**的矩形：动画第一帧 400 × 0.97 = 388，会被误判成「被压缩」（1280×800
 * 下实测）。offsetWidth 是布局宽，不受 transform 影响 —— 要量的本来就是
 * 「布局有没有被视口挤窄」。测量取不到（0）时不判压缩，避免首帧闪烁。
 *
 * 【为什么收元素而不是 ref】Radix 的 Portal 在 layout effect 里 `setMounted(true)`
 * 才挂内容 —— 宿主组件第一次跑 layout effect 时 ref.current 还是 null，而 effect
 * 的依赖不变就再也不会重跑（useDialogWidthTier 的老写法在这个时机上量不到）。
 * 这里收 React state 里的元素：内容真正挂上时它从 null 变节点，effect 自然重跑。
 */
export function useDialogCompressed(element: HTMLElement | null, designWidthPx: number): boolean {
    const [compressed, setCompressed] = useState(false);

    useLayoutEffect(() => {
        if (!element) return;
        const measure = () => {
            const width = element.offsetWidth;
            // 0 = 尚未布局 / 不可见：保留上一次结论，不要把「量不到」当成「被压缩」。
            if (width <= 0) return;
            const next = width < designWidthPx - 1;
            setCompressed((previous) => (previous === next ? previous : next));
        };
        measure();
        if (typeof ResizeObserver === "undefined") {
            window.addEventListener("resize", measure);
            return () => window.removeEventListener("resize", measure);
        }
        const observer = new ResizeObserver(measure);
        observer.observe(element);
        return () => observer.disconnect();
    }, [element, designWidthPx]);

    return compressed;
}
