/**
 * **约束循环器**：拖动过程中按一个键，在几种"约束"之间循环。
 *
 * # 为什么是一台状态机、两个消费者
 *
 * 框选有「普通 / 仅水平 / 仅竖直」，音符拖动有「自由 / 仅水平 / 仅竖直」—— 它们是
 * **同一件事**（"这一笔现在只允许往哪个方向走"），只是被约束的对象不同。旧实现把
 * 它写死在框选里（`marqueeModeCycler`），于是音符拖动想有同一个能力时只能再写一份。
 * 现在"被约束的对象"由调用方通过 `apply(mode)` 给出，机器本身只有一台。
 *
 * # 两个切换入口，一条路径
 *
 * 左键与快捷键都调同一个 `cycle()`。安装时给 `document.body` 加一个属性，
 * 卸载时移除；`useKeybindings` 在这个属性存在时放行那把键，避免同一次按键既被本地
 * 消费又被全局派发。
 *
 * # 左键为什么不能只监听 `pointerdown`
 *
 * 指针已经处于按下状态（右键拖拽中）时，再按下左键**不会**产生第二次
 * `pointerdown` —— Pointer Events 只为"从无按键到有按键"的那次跃迁派发
 * `pointerdown`，第二个按键只以 `pointermove` 的 `buttons` 变化出现。
 * 因此左键统一从 pointer 事件认：`pointerdown`（指针空闲时）与 `pointermove`
 * （拖拽中补按）共用一份 buttons 状态去重。
 *
 * # 失焦
 *
 * 本切换器也装了 document 级 `pointermove`，与项目所有拖拽手势同一条规矩：把自己的
 * 清理注册进 `registerDragAbort`。失焦时若手势层先收尾，本清理是幂等的；若没收到
 * pointerup，至少监听器与 body 标记不会冻结到下一次交互。
 */
import { registerDragAbort } from "../../utils/gestureFocusGuard";
import { matchKeybindingAllowingFineModifier } from "../keybindings/keybindingMatch";
import type { Keybinding } from "../keybindings/types";

/** 循环器生效期间的 body 标记（`useKeybindings` 读它决定让路）。 */
export const CONSTRAINT_CYCLER_ACTIVE_ATTR = "data-hs-constraint-cycler-active";

/** 左键在 `buttons` 位掩码里的位。 */
const PRIMARY_BUTTON_BIT = 1;

export interface ConstraintCyclerArgs<M extends string> {
    /** 循环顺序（长度 ≥ 2；每一项都是调用方自己的词表）。 */
    readonly modes: readonly M[];
    readonly getMode: () => M;
    /**
     * 应用一种模式。
     *
     * 【为什么是回调而不是"返回新模式"】框选要把模式写进手势并把矩形重算一遍，
     * 音符拖动要写进手势并重画 —— 这两件事只有调用方知道。
     */
    readonly setMode: (mode: M) => void;
    readonly cycleKeybinding: Keybinding | null;
    readonly fineAdjust: Keybinding | null;
    /**
     * 安装那一刻**已经按着**的按键位掩码。
     *
     * 【为什么必须给】循环器通常在"拖拽已经成立"之后才安装，而安装之前的那次
     * `pointerdown` 不会被它看到。若从 0 开始记，安装后的第一次 `pointermove` 就会
     * 被当成"左键刚按下"—— 于是音符刚开始拖就被切成了"仅水平"（用户报的现象是
     * "竖着拖不动"）。框选安装时按着右键（2），音符拖动安装时按着左键（1）。
     */
    readonly buttonsAtInstall?: number;
    /**
     * 模式改变后的回调。
     *
     * `event` 是**触发这次切换的那次指针事件**（左键按下），快捷键切换时为
     * `null`。调用方据此按当前指针位置立刻重算，用户所见即所得。
     */
    readonly onChanged: (event: PointerEvent | null) => void;
}

export function installConstraintCycler<M extends string>(
    args: ConstraintCyclerArgs<M>,
): () => void {
    /**
     * 最近一次看到的按键位掩码。
     *
     * 从 0 开始：安装点发生在拖拽越过阈值之后，因此第一次 `pointermove`（buttons=2）
     * 只会把状态初始化成"右键按着"，不会被误判成"左键刚按下"。若平台在安装后直接
     * 送来 buttons=3，那说明左键确实是在安装之后才按下的，切换是正确的。
     */
    let lastButtons = args.buttonsAtInstall ?? 0;
    let disposed = false;
    let unregisterAbort: (() => void) | null = null;

    const cycle = (event: PointerEvent | null) => {
        const index = args.modes.indexOf(args.getMode());
        const next = args.modes[(index + 1) % args.modes.length]!;
        args.setMode(next);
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
        document.body.removeAttribute(CONSTRAINT_CYCLER_ACTIVE_ATTR);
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
        // 不 stopPropagation：手势层还要用这次 move 的坐标更新自己的落点。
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

    document.body.setAttribute(CONSTRAINT_CYCLER_ACTIVE_ATTR, "true");
    document.addEventListener("pointerdown", onPointerDown, true);
    document.addEventListener("pointermove", onPointerMove, true);
    window.addEventListener("keydown", onKeyDown, true);
    unregisterAbort = registerDragAbort(dispose);
    return dispose;
}
