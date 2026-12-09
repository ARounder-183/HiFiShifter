/**
 * 「这个窗体现在有多高」—— **从布局树算，不从 DOM 量**。
 *
 * # 为什么不能在 dispatch 之后量 DOM
 *
 * 「打开 MIDI 编辑器时，如果面板太矮就最大化一次」必须在 `openPanel` 之后的
 * **同一段同步代码**里决定。而 React 19 把 dispatch 引起的重渲染排到事件处理器
 * 返回之后 —— 此刻 `getBoundingClientRect()` 读到的还是**上一次布局**。表现是
 * 一个"差一次"的缺陷：第一次双击片段不最大化，第二次才最大化。
 *
 * # 所以量什么
 *
 * 量**根**（`[data-dock-root]`），不量窗体。根矩形只随窗口尺寸变化，打开一个
 * 标签**不会**改变它 —— 因此它不是过期值，而是布局的输入。窗体的高度由
 * `formRectInRoot` 从这棵树上切出来（纯几何，与渲染侧的 flex 分配等价）。
 *
 * 根元素缺失（面板还没挂载 / 没有 DOM）时返回 `null`：调用方据此"什么都不做"。
 * 抢布局比少给一点空间更糟。
 */

import { formRectInRoot, rootOfForm } from "./dockTree";
import { DOCK_SPLITTER_PX, type DockLayout } from "./dockTypes";

/** 一棵根的矩形（只关心高度时也必须给宽度：`splitRect` 要用它切横向分割）。 */
export interface DockRootRect {
    readonly w: number;
    readonly h: number;
}

/** 根 id → 矩形。返回 `null` = 量不到。 */
export type DockRootRectReader = (rootId: string) => DockRootRect | null;

/**
 * 从 DOM 量一棵根。
 *
 * 【为什么用 `querySelector` 而不是传元素】本模块的两个调用点（打开面板、
 * 浏览器验收）都只拿得到 store。按 id 查元素是唯一不需要把 ref 一路传下去的做法，
 * 而 `[data-dock-root]` 是停靠宿主早就写在根容器上的稳定标记（拖拽落点判定也读它）。
 */
export function measureDockRootRect(rootId: string): DockRootRect | null {
    if (typeof document === "undefined") return null;
    const element = document.querySelector<HTMLElement>(`[data-dock-root="${rootId}"]`);
    if (!element) return null;
    const rect = element.getBoundingClientRect();
    if (rect.width < 1 || rect.height < 1) return null;
    return { w: rect.width, h: rect.height };
}

/**
 * 窗体当前的高度（CSS px）；量不到返回 `null`。
 *
 * 浮窗直接读它记住的几何 —— 那本来就是用户/系统给它的尺寸，不需要量。
 */
export function readFormHeightPx(
    layout: DockLayout,
    formId: string,
    readRootRect: DockRootRectReader = measureDockRootRect,
): number | null {
    const form = layout.forms[formId];
    if (!form) return null;
    if (form.floating) {
        const height = form.float?.h;
        return Number.isFinite(height) && (height as number) > 0 ? (height as number) : null;
    }
    const rootId = rootOfForm(layout, formId);
    if (!rootId) return null;
    const tree = layout.roots[rootId];
    const rootRect = readRootRect(rootId);
    if (!tree || !rootRect) return null;
    const rect = formRectInRoot(
        tree,
        { x: 0, y: 0, w: rootRect.w, h: rootRect.h },
        formId,
        DOCK_SPLITTER_PX,
    );
    return rect ? rect.h : null;
}
