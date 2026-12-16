/**
 * MIDI 面板的“活跃实例”登记处。
 *
 * # 为什么需要
 *
 * 面板可以开多个实例（同时看两个片段的音符是真实需求），而 `hifi:midiEditOp` 是
 * window 级事件 —— 不认领的话所有实例会同时执行同一个命令，用户按一次 `[`
 * 两个面板都跳。
 *
 * # 为什么不是 React state
 *
 * “谁活跃”是一个模块级单值：它由 pointerdown 写入，由另一个面板的 pointerdown
 * 抢走。React 看不见它，所以这里把写入变成可订阅事件，面板用
 * `useSyncExternalStore` 读 —— 于是“点了另一个 MIDI 面板”会让两个实例各重渲染一次。
 *
 * # 为什么允许“无人认领”
 *
 * `activeRoot === null` 时返回 true（谁都处理）：面板刚挂载、还没人点过它的时候，
 * 快捷键仍然应当生效。同理，已登记的根节点被卸载（`isConnected === false`）之后
 * 不能让全局面板一起失聪。
 */

let activeMidiEditorRoot: HTMLElement | null = null;

/** 活跃实例的订阅者。 */
const activeRootListeners = new Set<() => void>();

/** 声明某个实例为活跃实例（面板在 pointerdown / focus 捕获阶段调用）。 */
export function setActiveMidiEditorRoot(root: HTMLElement | null): void {
    if (activeMidiEditorRoot === root) return;
    activeMidiEditorRoot = root;
    for (const listener of activeRootListeners) listener();
}

/** 订阅活跃实例变化（`useSyncExternalStore` 用）。 */
export function subscribeActiveMidiEditorRoot(listener: () => void): () => void {
    activeRootListeners.add(listener);
    return () => {
        activeRootListeners.delete(listener);
    };
}

/**
 * 当前活跃实例的根节点（没人认领时返回 null）。
 *
 * 【为什么需要读它】命令的可用性要问"活跃那个面板的播放头在不在片段内" —— 那是一个
 * **此刻**的事实，不是上一次渲染时发布到 session 里的快照（见
 * `midiEditorCommandState`）。
 */
export function readActiveMidiEditorRoot(): HTMLElement | null {
    return activeMidiEditorRoot;
}

/*
 * ── Esc 的归属 ──────────────────────────────────────────────────────
 *
 * 面板的 Esc 有一条**优先级链**（手势 → 层栈 → 选区），它必须独占这一次按键。
 * 而全局快捷键分发器也绑着裸 Esc（`midiEditor.deselect`），且它挂在 window 捕获
 * 阶段、注册得**更早** —— 同一 target 上的两个捕获监听按注册顺序执行，
 * `stopPropagation` 拦不住同 target 的另一个。于是"拖到一半按 Esc"会同时
 * **取消手势**和**清空选区**。
 *
 * 【为什么是"声明归属"而不是抢注册顺序】注册顺序由挂载时机决定，任何"我先挂"
 * 的写法都会在下一次重构里失效。而"谁拥有这个键"本来就该由**表面**回答 ——
 * 与 `ARROW_OWNING_SELECTOR` 让方向键归列表所有是同一条规则。
 *
 * 只要有 MIDI 面板挂载着，Esc 就归它；分发器见到这个声明就让路（不
 * `preventDefault`、不派发），面板自己的捕获监听接手完整优先级链。
 */
let mountedMidiEditors = 0;

/** 声明"有一个 MIDI 面板在场"，返回卸载时的注销函数。 */
export function claimMidiEscape(): () => void {
    mountedMidiEditors += 1;
    return () => {
        mountedMidiEditors = Math.max(0, mountedMidiEditors - 1);
    };
}

/** Esc 是否归 MIDI 面板所有（分发器据此让路）。 */
export function midiEditorOwnsEscape(): boolean {
    return mountedMidiEditors > 0;
}

/** 该实例是否应当处理 window 级的 MIDI 命令。 */
export function isActiveMidiEditorRoot(root: HTMLElement | null): boolean {
    if (root === null) return false;
    if (activeMidiEditorRoot === null) return true;
    if (!activeMidiEditorRoot.isConnected) return true;
    return activeMidiEditorRoot === root;
}
