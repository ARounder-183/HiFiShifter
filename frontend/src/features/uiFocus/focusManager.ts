/**
 * 网页内的焦点归还管理器。
 *
 * 原生窗口在 `WM_SETFOCUS` 到来时只调用 `window.hfsFocus.restore()`，不再用
 * WebView2 的 `MoveFocus(NEXT)` —— 那会把焦点送给页面第一个 tabbable（「文件」菜单）。
 * 这里记住用户最后一次真实聚焦的非菜单元素；丢失时退回活动编辑表面，最后落到
 * AppChrome 上的中性焦点锚点。
 */
import { getActiveSurface, type EditSurfaceId } from "./focusSurface";

export interface HfsFocusSnapshot {
    activeSurface: EditSurfaceId | null;
    activeTag: string | null;
    activeTestId: string | null;
    hasRestorable: boolean;
}

export interface HfsFocusBridge {
    snapshot: () => HfsFocusSnapshot;
    restore: () => boolean;
}

declare global {
    interface Window {
        hfsFocus?: HfsFocusBridge;
    }
}

const MENU_RELATED_SELECTOR =
    '[data-hs-menu-trigger],[role="menu"],[role="menubar"],[data-hs-context-menu="1"]';
const ANCHOR_ID = "hs-app-focus-anchor";

let lastFocusedElement: HTMLElement | null = null;

function focusElement(element: HTMLElement | null): boolean {
    if (!element || !element.isConnected) return false;
    try {
        element.focus({ preventScroll: true });
    } catch {
        return false;
    }
    return document.activeElement === element;
}

function isMenuRelated(element: Element | null): boolean {
    return element?.closest(MENU_RELATED_SELECTOR) != null;
}

function isRestorable(element: HTMLElement | null): element is HTMLElement {
    if (!element || !element.isConnected || isMenuRelated(element)) return false;
    if (element === document.body || element === document.documentElement) return false;
    if (element.closest('[hidden],[inert],[aria-hidden="true"]')) return false;
    if ((element as HTMLButtonElement).disabled) return false;
    if (element.getAttribute("aria-disabled") === "true") return false;
    return true;
}

/** 活动编辑表面的回退焦点：优先真实可聚焦的编辑表面入口，再退回内部第一个可聚焦元素。 */
function surfaceFocusTarget(surface: EditSurfaceId | null): HTMLElement | null {
    if (surface === null) return null;
    const root = document.querySelector<HTMLElement>(`[data-hs-surface="${surface}"]`);
    if (!root) return null;
    if (surface === "pianoRoll") {
        const scroller = root.querySelector<HTMLElement>("[data-piano-roll-scroller]");
        if (scroller) return scroller;
    }
    if (root.tabIndex >= 0) return root;
    return root.querySelector<HTMLElement>(
        'input:not([disabled]), textarea:not([disabled]), select:not([disabled]), button:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])',
    );
}

/** 供原生脚本与菜单模式共用的焦点归还入口。 */
export function restoreAppFocus(): boolean {
    if (isRestorable(lastFocusedElement) && focusElement(lastFocusedElement)) return true;
    lastFocusedElement = null;
    const surfaceTarget = surfaceFocusTarget(getActiveSurface());
    if (isRestorable(surfaceTarget) && focusElement(surfaceTarget)) return true;
    const anchor = document.getElementById(ANCHOR_ID);
    if (anchor instanceof HTMLElement && focusElement(anchor)) return true;
    return false;
}

export function snapshotAppFocus(): HfsFocusSnapshot {
    const active = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    return {
        activeSurface: getActiveSurface(),
        activeTag: active?.tagName.toLowerCase() ?? null,
        activeTestId: active?.getAttribute("data-testid") ?? null,
        hasRestorable: isRestorable(lastFocusedElement),
    };
}

/** 安装 `window.hfsFocus` 与记录真实焦点的 focusin 监听。可重复安装，返回解绑函数。 */
export function installFocusManager(): () => void {
    if (typeof window === "undefined") return () => undefined;
    window.hfsFocus = { snapshot: snapshotAppFocus, restore: restoreAppFocus };
    const onFocusIn = (event: FocusEvent) => {
        const target = event.target;
        if (!(target instanceof HTMLElement)) return;
        if (target.id === ANCHOR_ID) return;
        if (isMenuRelated(target)) return;
        lastFocusedElement = target;
    };
    document.addEventListener("focusin", onFocusIn, true);
    const current = document.activeElement;
    if (current instanceof HTMLElement && isRestorable(current)) {
        lastFocusedElement = current;
    }
    return () => document.removeEventListener("focusin", onFocusIn, true);
}

/** 仅测试用：清空记住的焦点元素。 */
export function resetFocusManagerForTests(): void {
    lastFocusedElement = null;
}
