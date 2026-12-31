/**
 * 面板的**层级栈**：Esc 只关最上面那一层。
 *
 * # 为什么需要它
 *
 * 旧实现里检查器自己在 window 捕获阶段注册了一个 Esc 监听，面板模型也注册了一个。
 * 同一个 target 上的两个捕获监听按注册顺序执行，`stopPropagation` 拦不住同 target
 * 的另一个 —— 于是"打开检查器 + 选中 3 枚音符 + 按 Esc"会**同时**关检查器并清空选区。
 *
 * 现在只有一个 Esc 监听（在面板模型里），它问这个栈："最上面还有东西吗？"。
 * 有就关掉并吃掉这一次按键；没有才轮到清空选区。
 *
 * # 层序
 *
 * ```text
 * 手势（拖动中按 Esc = 取消这一次拖动）
 *   ↓
 * 上下文菜单
 *   ↓
 * 对话框
 *   ↓
 * 检查器右轨
 *   ↓
 * 选区
 * ```
 *
 * 手势排在对话框之前：对话框打开时不可能有手势（它有遮罩），而检查器是非模态的 ——
 * 用户完全可能一边开着右轨一边拖动音符，此时 Esc 该取消拖动，而不是关掉他正在看的
 * 属性面板。
 *
 * 【菜单为什么在栈里】`AppContextMenu` 自己会在 `document` 上处理 Esc，但全局
 * 快捷键分发器在 **window 捕获**阶段就命中裸 Esc（`midiEditor.deselect`）并
 * `stopPropagation()` —— 菜单收不到那一次按键，用户看到的是"Esc 关不掉菜单，
 * 选区却被清空了"。菜单登记成一层之后，Esc 的出口只剩面板模型那一个捕获监听。
 *
 * # 与 `ui/menuDismissStack` 同构
 *
 * 同一套"压栈 / 弹栈 / 只关最上面一层"的写法，只是这里的层是面板自己的（对话框、
 * 右轨），而不是菜单的。分开两份是为了让菜单的关闭策略不受面板状态影响。
 */

export interface MidiLayer {
    /** 调试与单测用的稳定标识（`midi-inspector` / `midi-dialog`）。 */
    readonly id: string;
    readonly close: () => void;
}

/** 活动层（模块级：一个面板实例一个栈，实例销毁时必须清空）。 */
let layers: MidiLayer[] = [];

/**
 * 压入一层，返回"弹出这一层"的清理函数（直接给 `useEffect` 返回）。
 *
 * 【为什么清理函数要按身份查找】层可能不是被 Esc 关掉的，而是被别处关掉的
 * （例如打开另一个对话框时旧的那层已经自己 close 了）。按 `lastIndexOf` 移除
 * 而不是 `pop`，才不会把别人那一层弹掉。
 */
export function pushMidiLayer(layer: MidiLayer): () => void {
    layers = [...layers, layer];
    return () => {
        const index = layers.lastIndexOf(layer);
        if (index >= 0) layers = layers.filter((_, at) => at !== index);
    };
}

/** 关掉最上面一层；没有层可关时返回 `false`（调用方据此决定要不要清空选区）。 */
export function popTopMidiLayer(): boolean {
    const top = layers[layers.length - 1];
    if (!top) return false;
    layers = layers.slice(0, -1);
    top.close();
    return true;
}

/** 清空（面板卸载时调用；防止一个已销毁实例的层留在栈上吃掉 Esc）。 */
export function clearMidiLayers(): void {
    layers = [];
}
