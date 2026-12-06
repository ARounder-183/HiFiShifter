/**
 * 框选模式的两个切换入口：**左键**与**快捷键**。
 *
 * 两个入口调用同一个 `cycle()`，不存在"左键走一条、快捷键走另一条"。
 * 安装时给 `document.body` 加 `data-hs-marquee-mode-active`，卸载时移除；
 * `useKeybindings` 在这个属性存在时放行 `selection.cycleMarqueeMode`，
 * 避免同一次按键既被本地消费又被全局派发。
 */
import { matchKeybindingAllowingFineModifier } from "../keybindings/keybindingMatch";
import type { Keybinding } from "../keybindings/types";
import { nextMarqueeMode, type MarqueeMode } from "./marqueeMode";

export const MARQUEE_MODE_ACTIVE_ATTR = "data-hs-marquee-mode-active";

export function installMarqueeModeCycler(args: {
    readonly cycleKeybinding: Keybinding | null;
    readonly fineAdjust: Keybinding | null;
    readonly getMode: () => MarqueeMode;
    readonly setMode: (mode: MarqueeMode) => void;
    readonly onChanged: () => void;
}): () => void {
    const cycle = () => {
        args.setMode(nextMarqueeMode(args.getMode()));
        args.onChanged();
    };

    const onPointerDown = (event: PointerEvent) => {
        if (event.button !== 0) return;
        event.preventDefault();
        event.stopPropagation();
        cycle();
    };

    const onKeyDown = (event: KeyboardEvent) => {
        if (event.repeat) return;
        if (!args.cycleKeybinding) return;
        if (
            !matchKeybindingAllowingFineModifier(
                event,
                [args.cycleKeybinding],
                args.fineAdjust ?? undefined,
            )
        ) {
            return;
        }
        event.preventDefault();
        event.stopPropagation();
        cycle();
    };

    document.body.setAttribute(MARQUEE_MODE_ACTIVE_ATTR, "true");
    document.addEventListener("pointerdown", onPointerDown, true);
    window.addEventListener("keydown", onKeyDown, true);
    return () => {
        document.removeEventListener("pointerdown", onPointerDown, true);
        window.removeEventListener("keydown", onKeyDown, true);
        document.body.removeAttribute(MARQUEE_MODE_ACTIVE_ATTR);
    };
}
