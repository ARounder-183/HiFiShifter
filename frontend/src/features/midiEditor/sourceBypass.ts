/**
 * 音高来源的 **A/B 旁通**（M-18）。
 *
 * # 它解决什么
 *
 * 一条来源片段到底"派生得对不对"，只能靠**听**：取最高音还是最低音、掩码有没有
 * 选错，都要和原始音符对比才知道。而当前的对比方式是打开菜单、关掉来源、听一遍、
 * 再打开 —— 三次点击、两次 IPC、一次撤销记录，而且关掉的那一刻状态已经变了。
 *
 * 按住 Shift 时临时按"没有来源"渲染与试听：**不改状态、不进撤销**，松手立刻恢复。
 *
 * # 为什么是一个模块级原子而不是 React state
 *
 * 按住 / 松开 Shift 会发生在**手势中途**（例如拖着音符时想确认一下）。把它做成
 * React state 会让整个面板在按键的每一帧重渲一次；而消费者只有两个：画布的
 * `readPitchSource` 与一次重绘请求。模块级布尔 + 订阅刚好够用。
 */

let bypassed = false;
const listeners = new Set<() => void>();

/** 当前是否处于旁通态（Shift 按住）。 */
export function isSourceBypassed(): boolean {
    return bypassed;
}

/**
 * 设置旁通态。
 *
 * 【为什么允许重复设置】键盘事件会连发（长按 Shift 的自动重复）；值没变时直接
 * 返回，订阅者不会因为"还是按住"而被反复唤醒。
 */
export function setSourceBypassed(next: boolean): void {
    if (bypassed === next) return;
    bypassed = next;
    for (const listener of listeners) listener();
}

/** 订阅旁通态变化（返回取消订阅）。 */
export function subscribeSourceBypass(listener: () => void): () => void {
    listeners.add(listener);
    return () => {
        listeners.delete(listener);
    };
}

/** 测试用：清空状态与订阅者。 */
export function resetSourceBypassForTests(): void {
    bypassed = false;
    listeners.clear();
}
