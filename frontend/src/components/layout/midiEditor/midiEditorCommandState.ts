/**
 * 菜单栏用的**模块级读取器**：让"此刻的事实"能在打开菜单那一刻被问到。
 *
 * # 为什么不能读 session 里的快照
 *
 * 面板把"活跃 / 可写 / 选中数 / 播放头在不在片段内"发布到 `session.midiEditorUi`，
 * 菜单栏读它。问题出在**播放头**：它由传输层以 33Hz 推进，为它订阅一条重渲染
 * 通路是不可接受的，于是发布出去的那个布尔只在"别的字段变化时"顺带更新 ——
 * 用户选了三个音符、再把播放头移进片段，「在播放头处分割」仍然是灰的。
 *
 * 现在菜单栏在**构建菜单时**向活跃实例要一次实时答案：读的是一个函数，不是快照。
 * 面板卸载即注销（`WeakMap` 键是根节点，不会泄漏）。
 */
import { readActiveMidiEditorRoot } from "./midiEditorActiveRoot";

/** 每个面板实例的"播放头是否在片段内"读取器。 */
const readers = new WeakMap<HTMLElement, () => boolean>();

/** 登记一个实例的读取器（面板挂载时调用，返回注销函数）。 */
export function registerMidiPlayheadReader(root: HTMLElement, reader: () => boolean): () => void {
    readers.set(root, reader);
    return () => {
        readers.delete(root);
    };
}

/**
 * 问活跃实例"播放头现在在片段内吗"。
 *
 * 【为什么带 fallback】没人认领（面板还没被点过）或读取器缺失时，退回 session 里
 * 发布的那份快照 —— 它可能略旧，但总比"永远 false"好：那会让分割项永久灰着。
 */
export function readActiveMidiPlayheadInClip(fallback: boolean): boolean {
    const root = readActiveMidiEditorRoot();
    if (!root) return fallback;
    return readers.get(root)?.() ?? fallback;
}
