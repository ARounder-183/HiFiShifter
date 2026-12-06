/**
 * 框选模式的两个切换入口：**左键**与**快捷键**。
 *
 * 两个入口调用同一个 `cycle()`，不存在"左键走一条、快捷键走另一条"。
 * 安装时给 `document.body` 加 `data-hs-marquee-mode-active`，卸载时移除；
 * `useKeybindings` 在这个属性存在时放行 `selection.cycleMarqueeMode`，
 * 避免同一次按键既被本地消费又被全局派发。
 *
 * # 左键为什么不能只监听 `pointerdown`
 *
 * 指针已经处于按下状态（右键拖拽中）时，再按下左键**不会**产生第二次
 * `pointerdown` —— Pointer Events 只为"从无按键到有按键"的那次跃迁派发
 * `pointerdown`，第二个按键只以 `pointermove` 的 `buttons` 变化出现。
 * 而 MIDI 画布的右键 `pointerdown` 会 `preventDefault()`，兼容鼠标事件
 * （`mousedown`）在那条指针序列里不可依赖。因此左键统一从 pointer 事件认：
 * `pointerdown`（指针空闲时）与 `pointermove`（拖拽中补按）共用一份 buttons
 * 状态去重。
 *
 * # 失焦
 *
 * 本切换器也装了 document 级 `pointermove`，与项目所有拖拽手势同一条规矩：
 * 把自己的清理注册进 `registerDragAbort`。失焦时若手势层先收尾，本清理是幂等的；
 * 若没收到 pointerup，至少监听器与 body 标记不会冻结到下一次交互。
 */
import { registerDragAbort } from "../../utils/gestureFocusGuard";
import { matchKeybindingAllowingFineModifier } from "../keybindings/keybindingMatch";
import type { Keybinding } from "../keybindings/types";
import { nextMarqueeMode, type MarqueeMode } from "./marqueeMode";

export const MARQUEE_MODE_ACTIVE_ATTR = "data-hs-marquee-mode-active";

/** 左键在 `buttons` 位掩码里的位。 */
const PRIMARY_BUTTON_BIT = 1;

export function installMarqueeModeCycler(args: {
    readonly cycleKeybinding: Keybinding | null;
    readonly fineAdjust: Keybinding | null;
    readonly getMode: () => MarqueeMode;
    readonly setMode: (mode: MarqueeMode) => void;
    /**
     * 模式改变后的回调。
     *
     * `event` 是**触发这次切换的那次指针事件**（左键按下），快捷键切换时为
     * `null`。调用方据此按当前指针位置立刻重算框选矩形 —— 用户所见即所得，
     * 不需要先动一下鼠标才能看到框更新。
     */
    readonly onChanged: (event: PointerEvent | null) => void;
}): () => void {
    /**
     * 最近一次看到的按键位掩码。
     *
     * 从 0 开始：安装点发生在右键拖拽越过阈值之后，因此第一次
     * `pointermove`（buttons=2）只会把状态初始化成"右键按着"，不会被误判成
     * "左键刚按下"。若平台在安装后直接送来 buttons=3，那说明左键确实是在
     * 安装之后才按下的，切换是正确的。
     */
    let lastButtons = 0;
    let disposed = false;
    let unregisterAbort: (() => void) | null = null;

    const cycle = (event: PointerEvent | null) => {
        args.setMode(nextMarqueeMode(args.getMode()));
        args.onChanged(event);
    };

    const dispose = () => {
        if (disposed) return;
        disposed = true;
        unregisterAbort?.();
        unregisterAbort = null;
        document.removeEventListener("pointerdown", onPointerDown, true);
        document.removeEventListener("pointermove", onPointerMove, true);
        window.removeEventListener("keydown", onKeyDown, true);
        document.body.removeAttribute(MARQUEE_MODE_ACTIVE_ATTR);
    };

    const onPointerDown = (event: PointerEvent) => {
        lastButtons = event.buttons;
        if (event.button !== 0) return;
        event.preventDefault();
        event.stopPropagation();
        cycle(event);
    };

    const onPointerMove = (event: PointerEvent) => {
        const previousButtons = lastButtons;
        lastButtons = event.buttons;
        const primaryWasDown = (previousButtons & PRIMARY_BUTTON_BIT) !== 0;
        const primaryIsDown = (event.buttons & PRIMARY_BUTTON_BIT) !== 0;
        if (!primaryIsDown || primaryWasDown) return;
        // 不 stopPropagation：手势层还要用这次 move 的坐标更新自己的落点，
        // 而切换本身已经通过 onChanged 拿到同一个事件。
        event.preventDefault();
        cycle(event);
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
        cycle(null);
    };

    document.body.setAttribute(MARQUEE_MODE_ACTIVE_ATTR, "true");
    document.addEventListener("pointerdown", onPointerDown, true);
    document.addEventListener("pointermove", onPointerMove, true);
    window.addEventListener("keydown", onKeyDown, true);
    unregisterAbort = registerDragAbort(dispose);
    return dispose;
}
