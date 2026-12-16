/**
 * MIDI 工具条"吸附"按钮的**有效视觉状态**（I24）。
 *
 * # 它回答的问题
 *
 * "这一次拖动会不会真的吸附" —— 不是"吸附开关是开的吗"。两者在用户按住
 * 免吸附修饰键时不同：开关开着、键按着，这一次**不**吸。按钮必须当场变灰，
 * 否则用户按住键之后盯着一个亮着的磁铁，以为吸附没生效。
 *
 * # 为什么必须限定在**手势期间**
 *
 * 参数编辑器的音高吸附按钮就是这么做的（`usePianoRollPanelModel` 的
 * `effectivePitchSnapVisual`）：只有真的在拖，修饰键才影响按钮。不限定的话，
 * 用户只是把手指搭在 Shift 上准备拖，按钮就先灭了 —— 那是"按钮在预测未来"，
 * 而它应该报告"现在"。
 *
 * # 为什么手势登记要分主人
 *
 * 时间轴与 MIDI 各有一次拖拽，两边各有一个磁铁按钮。登记表不分域时，MIDI 的手势
 * 结束会把深度降到 0，顺手清掉**时间轴**的吸附高亮（见 `timelineSnapping` 的
 * `SnapGestureOwner`）。这里读的是 `"midi"` 那一份，别的主人的深度变化不影响它。
 *
 * # 为什么订阅不按主人过滤
 *
 * 通知的语义是"某个主人的深度变了"；读者自己问"是不是我"。按主人过滤只会让
 * 订阅方多背一份账。
 */
import React from "react";

import { isModifierActive, isNoneBinding } from "../../../features/keybindings/keybindingsSlice";
import type { Keybinding } from "../../../features/keybindings/types";
import {
    computeEffectiveSnap,
    isSnapGestureActive,
    subscribeSnapGesture,
} from "../../../utils/timelineSnapping";

export interface MidiSnapVisual {
    /** 这一次拖动**实际**会不会吸附（按钮高亮与 `aria-pressed` 读它）。 */
    readonly effective: boolean;
    /** MIDI 编辑器里是否有一次吸附感知的手势正在进行。 */
    readonly gestureActive: boolean;
    /** 免吸附修饰键此刻是否按住。 */
    readonly modifierHeld: boolean;
}

/**
 * 求 MIDI 吸附按钮的有效视觉状态。
 *
 * 【为什么绑定由调用方注入】与 `isNoSnapEvent` 同一条绑定（`modifier.noteNoSnap`），
 * 而"用户把它绑到哪个键"是面板的知识。注入之后这个 hook 不依赖 store，
 * 也就不需要为了测它搭一个 Redux Provider。
 *
 * @param args.snapEnabled 吸附总开关（`midiSettings.snapEnabled`）。
 * @param args.keybinding 免吸附修饰键的主绑定（不写死 Shift）。缺失等价于"无绑定"，
 *   于是没有这条绑定的外壳（只读形态、测试夹具）得到的是"永远不按住"，而不是异常。
 */
export function useMidiSnapVisual(args: {
    readonly snapEnabled: boolean;
    readonly keybinding: Keybinding | undefined;
}): MidiSnapVisual {
    const { keybinding } = args;

    const [modifierHeld, setModifierHeld] = React.useState(false);
    React.useEffect(() => {
        if (!keybinding || isNoneBinding(keybinding)) {
            // 没有绑定 = 永远不按住。先归零：改绑成"无"时不能留着上一次的 true。
            setModifierHeld(false);
            return undefined;
        }
        const onKey = (event: KeyboardEvent) => {
            setModifierHeld(isModifierActive(keybinding, event));
        };
        window.addEventListener("keydown", onKey);
        window.addEventListener("keyup", onKey);
        /*
         * 失焦必归零：切走窗口时 keyup 不会送达，否则回来之后按钮一直反着亮。
         * 与参数编辑器同一条兜底。
         */
        const onBlur = () => setModifierHeld(false);
        window.addEventListener("blur", onBlur);
        return () => {
            window.removeEventListener("keydown", onKey);
            window.removeEventListener("keyup", onKey);
            window.removeEventListener("blur", onBlur);
        };
    }, [keybinding]);

    const gestureActive = React.useSyncExternalStore(
        subscribeSnapGesture,
        () => isSnapGestureActive("midi"),
        () => false,
    );

    return {
        effective: computeEffectiveSnap(args.snapEnabled, gestureActive && modifierHeld),
        gestureActive,
        modifierHeld,
    };
}
