/**
 * 中键拖拽平移的**唯一原语**。
 *
 * 三个面板此前各写一套：时间轴写 `document.body.style.cursor`（被子元素内联 cursor
 * 覆盖）、参数编辑器只挂画布、MIDI 只挂卷帘。这里把"按下 → 捕获 → 按轴累加 →
 * 松手"收成一份，光标只由根属性 `data-hs-middle-pan` 表达。
 */
export type MiddlePanAxis = "x" | "y" | "xy" | "none";

export interface MiddlePanRegion {
    readonly axis: MiddlePanAxis;
    readonly matches: (target: Element) => boolean;
    readonly onPan: (delta: { readonly dx: number; readonly dy: number }) => void;
}

export const MIDDLE_PAN_ATTR = "data-hs-middle-pan";

function isEditableTarget(target: EventTarget | null): boolean {
    const element = target as HTMLElement | null;
    if (element == null) return false;
    const tag = element.tagName;
    return (
        tag === "INPUT" ||
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        element.isContentEditable === true
    );
}

/** 找到事件目标所属的区域；没有区域 = 不启动。 */
export function resolveMiddlePanRegion(
    target: EventTarget | null,
    regions: readonly MiddlePanRegion[],
): MiddlePanRegion | null {
    const element = target as Element | null;
    if (!element) return null;
    for (const region of regions) {
        if (region.axis === "none") continue;
        if (region.matches(element)) return region;
    }
    return null;
}

/**
 * 开始一次中键平移。返回幂等的卸载函数（松手 / 取消 / 失焦都会调用它）。
 */
export function beginMiddlePan(args: {
    readonly event: PointerEvent;
    readonly root: HTMLElement;
    readonly regions: readonly MiddlePanRegion[];
}): (() => void) | null {
    const { event, root, regions } = args;
    if (event.button !== 1 || event.pointerType !== "mouse") return null;
    if (isEditableTarget(event.target)) return null;
    const region = resolveMiddlePanRegion(event.target, regions);
    if (!region) return null;

    event.preventDefault();
    event.stopPropagation();
    const pointerId = event.pointerId;
    let lastX = event.clientX;
    let lastY = event.clientY;
    let pendingDx = 0;
    let pendingDy = 0;
    let frame: number | null = null;
    let disposed = false;

    const flush = () => {
        frame = null;
        if (disposed) return;
        if (pendingDx === 0 && pendingDy === 0) return;
        const dx = pendingDx;
        const dy = pendingDy;
        pendingDx = 0;
        pendingDy = 0;
        region.onPan({ dx, dy });
    };

    const onMove = (move: PointerEvent) => {
        if (move.pointerId !== pointerId) return;
        const dx = move.clientX - lastX;
        const dy = move.clientY - lastY;
        lastX = move.clientX;
        lastY = move.clientY;
        if (region.axis === "x" || region.axis === "xy") pendingDx += dx;
        if (region.axis === "y" || region.axis === "xy") pendingDy += dy;
        if (frame == null) frame = requestAnimationFrame(flush);
    };

    const dispose = () => {
        if (disposed) return;
        disposed = true;
        if (frame != null) cancelAnimationFrame(frame);
        frame = null;
        pendingDx = 0;
        pendingDy = 0;
        window.removeEventListener("pointermove", onMove, true);
        window.removeEventListener("pointerup", onUp, true);
        window.removeEventListener("pointercancel", onUp, true);
        window.removeEventListener("blur", onBlur);
        root.removeAttribute(MIDDLE_PAN_ATTR);
        try {
            root.releasePointerCapture(pointerId);
        } catch {
            // 已释放 / 未捕获：忽略。
        }
    };

    const onUp = (up: PointerEvent) => {
        if (up.pointerId !== pointerId) return;
        dispose();
    };
    const onBlur = () => dispose();

    root.setAttribute(MIDDLE_PAN_ATTR, "1");
    try {
        root.setPointerCapture(pointerId);
    } catch {
        // 指针捕获失败不影响平移：window 监听仍会收到事件。
    }
    window.addEventListener("pointermove", onMove, true);
    window.addEventListener("pointerup", onUp, true);
    window.addEventListener("pointercancel", onUp, true);
    window.addEventListener("blur", onBlur);
    return dispose;
}
