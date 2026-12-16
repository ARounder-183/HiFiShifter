/**
 * 面板的 Esc：**手势 → 层栈 → 选区**，一次按键只做一件事。
 *
 * # 为什么它必须是一个函数
 *
 * 这条优先级链此前是面板模型里的一段内联 `if` 链。它有一个只在浏览器里才看得见的
 * 缺陷：最后一条分支只 `preventDefault()`、不 `stopPropagation()`。于是"清空选区"
 * 与"菜单自己关掉"同时发生 —— 而 `AppContextMenu` 的 Esc 监听第一条是
 * `if (event.defaultPrevented) return;`（为子面板让路），所以它把这一次按键当成
 * "别人已经处理了"，**菜单反而关不掉**。
 *
 * 抽出来之后，"消费"这件事只有一个定义（`consume`），三条分支都走它；而它是否
 * 真的拦住了下游，可以用**真 DOM 事件**量出来（见 `midiEscapeOrder.test.tsx`）。
 *
 * # 为什么手势排在层栈之前
 *
 * 拖到一半按 Esc 应当取消这一次拖动（回到 confirmed），而不是关掉用户正开着的菜单。
 * 对话框有遮罩、拖动中不可能有对话框，但检查器右轨与菜单都是非模态的 —— 用户完全
 * 可能一边开着它们一边拖。
 *
 * # 为什么"什么都没有"时不吃按键
 *
 * Esc 在别处还有意义（关一个非面板的浮层、退出全屏）。面板只有在**自己确实做了一件
 * 事**的时候才接管这一次按键。
 */

/** 一次 Esc 能被交给谁（按优先级排列）。 */
export interface MidiEscapeHandlers {
    /** 正在拖动（手势未收尾）。 */
    readonly hasGesture: boolean;
    /** 取消当前手势。 */
    readonly endGesture: () => void;
    /** 关掉层栈最上面一层；没有层可关时返回 `false`。 */
    readonly popLayer: () => boolean;
    /** 当前选中的音符数。 */
    readonly selectionSize: number;
    /** 清空选区（不触发"用户主动选择"的副作用）。 */
    readonly clearSelection: () => void;
}

/**
 * 消费一次按键。
 *
 * 【为什么两件事必须成对出现】只 `preventDefault` 会让下游把这一次按键当成
 * "已经有人处理了"而让路（`AppContextMenu` 正是如此），于是该关的东西关不掉；
 * 只 `stopPropagation` 又会让浏览器的默认行为（退出全屏 / 取消输入法候选）
 * 在菜单已经关掉之后仍然发生。
 */
function consume(event: Pick<KeyboardEvent, "preventDefault" | "stopPropagation">): void {
    event.preventDefault();
    event.stopPropagation();
}

/**
 * 处理一次 Esc。
 *
 * @returns 是否消费了这一次按键（`false` = 面板什么都没做，事件应当继续传下去）。
 */
export function handleMidiEscape(
    event: Pick<KeyboardEvent, "preventDefault" | "stopPropagation">,
    handlers: MidiEscapeHandlers,
): boolean {
    if (handlers.hasGesture) {
        consume(event);
        handlers.endGesture();
        return true;
    }
    if (handlers.popLayer()) {
        consume(event);
        return true;
    }
    if (handlers.selectionSize > 0) {
        consume(event);
        handlers.clearSelection();
        return true;
    }
    return false;
}
