/**
 * 菜单栏的显式键盘模式。
 *
 * 默认状态下任何裸 Space/Enter 都是传输/编辑键，绝不能因为菜单触发器恰好被自动恢复
 * 了焦点就变成「打开文件菜单」。只有用户明确进入该模式（Windows 标准的 Alt 点按；
 * F10 留给系统菜单，不抢占）后，方向键才归菜单栏；Space/Enter 永远不归菜单模式，
 * 只有真正**已打开**的弹出表面才拥有它们。
 *
 * 【Alt 点按的判定】Alt 在本项目同时是常用拖拽修饰键（clipSlipEdit / clipStretch /
 * paramStretch / fadeCurvatureDrag…）。Alt 按下 → 拖拽 → 松 Alt 期间没有任何 keydown，
 * 因此不能只凭 keydown 记 chord：pointerdown / pointermove(buttons) / wheel /
 * contextmenu / touchstart 全部计作"Alt 被当作修饰键用过"，否则松手会被误判成 Alt
 * 点按，把焦点挪到「文件」触发器上。
 */
import { restoreAppFocus } from "../features/uiFocus/focusManager";
import { isShortcutSuppressed } from "./shortcutScope";

let active = false;
let altPressed = false;
let altChordUsed = false;
const listeners = new Set<() => void>();

export function isMenuKeyboardMode(): boolean {
    return active;
}

export function subscribeMenuKeyboardMode(listener: () => void): () => void {
    listeners.add(listener);
    return () => listeners.delete(listener);
}

function syncMenuBarAttribute(): void {
    for (const bar of Array.from(document.querySelectorAll<HTMLElement>("[data-hs-menu-bar]"))) {
        if (active) bar.setAttribute("data-hs-menu-mode", "keyboard");
        else bar.removeAttribute("data-hs-menu-mode");
    }
}

function notify(): void {
    syncMenuBarAttribute();
    for (const listener of Array.from(listeners)) listener();
}

export function menuTriggers(): HTMLElement[] {
    return Array.from(
        document.querySelectorAll<HTMLElement>("[data-hs-menu-bar] [data-hs-menu-trigger]"),
    );
}

/** 用户明确进入菜单模式：焦点移到第一个菜单触发器，但不展开菜单。 */
export function enterMenuKeyboardMode(): boolean {
    if (isShortcutSuppressed()) return false;
    const triggers = menuTriggers();
    if (triggers.length === 0) return false;
    if (!active) {
        active = true;
        notify();
    }
    triggers[0].focus({ preventScroll: true });
    return document.activeElement === triggers[0];
}

/** 退出菜单模式；默认把焦点还给最近的编辑表面或中性锚点。 */
export function exitMenuKeyboardMode(options: { restoreFocus?: boolean } = {}): void {
    if (!active) return;
    active = false;
    altPressed = false;
    altChordUsed = false;
    notify();
    if (options.restoreFocus !== false) restoreAppFocus();
}

/**
 * 安装菜单模式的全局守卫：Alt 点按进入、焦点离开菜单/弹层或指针落下时退出。
 * 返回解绑函数；重复安装只保留各自的监听（正常只有一个 MenuBar）。
 */
export function installMenuKeyboardModeGuards(): () => void {
    const markAltChord = () => {
        if (altPressed) altChordUsed = true;
    };
    const onKeyDown = (event: KeyboardEvent) => {
        if (event.key === "Alt") {
            // Alt 自动重复会把"已用过的和弦"重新清零（按住 Alt + 组合键后松手
            // 变成 Alt 点按），因此重复事件一律忽略。
            if (event.repeat) return;
            altPressed = true;
            altChordUsed = false;
            return;
        }
        markAltChord();
    };
    const onKeyUp = (event: KeyboardEvent) => {
        if (event.key !== "Alt") return;
        const tap =
            altPressed && !altChordUsed && !event.ctrlKey && !event.shiftKey && !event.metaKey;
        altPressed = false;
        altChordUsed = false;
        if (tap) {
            event.preventDefault();
            enterMenuKeyboardMode();
        }
    };
    const onWindowBlur = () => {
        altPressed = false;
        altChordUsed = false;
    };
    const onFocusIn = (event: FocusEvent) => {
        if (!active) return;
        const target = event.target instanceof Element ? event.target : null;
        if (target?.closest('[data-hs-menu-bar],[role="menu"],[data-hs-context-menu="1"]')) return;
        exitMenuKeyboardMode({ restoreFocus: false });
    };
    const onPointerDown = () => {
        if (active) exitMenuKeyboardMode({ restoreFocus: false });
    };
    document.addEventListener("keydown", onKeyDown, true);
    document.addEventListener("keyup", onKeyUp, true);
    document.addEventListener("focusin", onFocusIn, true);
    document.addEventListener("pointerdown", onPointerDown, true);
    // Alt 拖拽期间不会产生 keydown；任何指针/滚轮/触摸交互都算"Alt 被当修饰键用了"。
    const onPointerMove = (event: PointerEvent) => {
        if (event.buttons !== 0) markAltChord();
    };
    document.addEventListener("pointerdown", markAltChord, true);
    document.addEventListener("pointermove", onPointerMove, true);
    document.addEventListener("wheel", markAltChord, true);
    document.addEventListener("contextmenu", markAltChord, true);
    document.addEventListener("touchstart", markAltChord, true);
    window.addEventListener("blur", onWindowBlur, true);
    return () => {
        document.removeEventListener("keydown", onKeyDown, true);
        document.removeEventListener("keyup", onKeyUp, true);
        document.removeEventListener("focusin", onFocusIn, true);
        document.removeEventListener("pointerdown", onPointerDown, true);
        document.removeEventListener("pointerdown", markAltChord, true);
        document.removeEventListener("pointermove", onPointerMove, true);
        document.removeEventListener("wheel", markAltChord, true);
        document.removeEventListener("contextmenu", markAltChord, true);
        document.removeEventListener("touchstart", markAltChord, true);
        window.removeEventListener("blur", onWindowBlur, true);
    };
}

/** 仅测试用。 */
export function resetMenuKeyboardModeForTests(): void {
    active = false;
    altPressed = false;
    altChordUsed = false;
    listeners.clear();
}
