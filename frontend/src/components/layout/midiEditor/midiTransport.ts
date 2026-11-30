/**
 * 面板内传输按钮的事件通道（\`hifi:transportAction\`）。
 *
 * # 为什么是事件而不是直接 dispatch
 *
 * 播放/停止不是"面板自己的状态"，而是**应用级**动作：插件形态下要按能力矩阵
 * 决定"宿主可控制 / 仅提示"，独立 App 下要走 \`playOriginal\` / \`stopAudioPlayback\`
 * （后者还负责 Stop 的锚点恢复）。把这些判断复制进面板，就等于开了第二条传输实现
 * —— 两条实现迟早会分叉（一个恢复锚点、一个不恢复）。
 *
 * 因此面板只发一条**动作**，由 App 的 \`handleKeybindingAction\` 统一执行 ——
 * 与键盘、菜单、移动端抽屉走同一个入口。面板不知道也不关心当前是独立 App 还是插件。
 *
 * # 为什么带一个 stroke
 *
 * \`handleKeybindingAction\` 的签名要求一个按键，因为它要用它判断"这次操作要不要
 * 让给宿主"（见 \`hostKeyRelay\`）。按钮没有按键，因此给一个显式的合成值 ——
 * 一眼能看出"这不是键盘按的"。
 *
 * # 与 \`hifi:midiEditOp\` 的关系
 *
 * 两者是同一类 window 级通道：\`hifi:midiEditOp\` 传**编辑命令**（复制/分割/量化…），
 * \`hifi:transportAction\` 传**传输动作**（播放/停止）。分开是因为前者只在 MIDI 表面
 * 生效、后者是全局的；合成一条会让"在 MIDI 编辑器里按空格"与"在 MIDI 编辑器里点
 * 播放键"走两条不同的裁决路径。
 */

import type { HostKeyStroke } from "../../../services/hostKeyRelay";

/** 面板能请求的传输动作（全部是既有的全局 ActionId）。 */
export type TransportActionId = "playback.toggle" | "playback.stop";

/** \`hifi:transportAction\` 的事件载荷。 */
export interface TransportActionDetail {
    readonly action: TransportActionId;
    /** 合成按键；缺省用 {@link EDITOR_TRANSPORT_STROKE}。 */
    readonly stroke?: HostKeyStroke;
}

/** 事件名（window 级）。 */
export const TRANSPORT_ACTION_EVENT = "hifi:transportAction";

/**
 * 面板按钮用的合成按键。
 *
 * 【为什么不用 "Space"】插件形态下 \`classifyHostKeyRelay\` 会按 code 分支；
 * 一个假的 Space 可能被当成"用户按了空格"，从而多走一次让路判定。
 * \`"__editor__"\` 是一个不会与任何真实按键相撞的值。
 */
export const EDITOR_TRANSPORT_STROKE: HostKeyStroke = {
    code: "__editor__",
    ctrl: false,
    shift: false,
    alt: false,
    meta: false,
};

/**
 * 请求一次传输动作。
 *
 * @param action 动作 id（只会是 \`playback.toggle\` / \`playback.stop\`）。
 * @param stroke 合成按键；缺省用 {@link EDITOR_TRANSPORT_STROKE}。
 */
export function dispatchTransportAction(action: TransportActionId, stroke?: HostKeyStroke): void {
    if (typeof window === "undefined") return;
    window.dispatchEvent(
        new CustomEvent<TransportActionDetail>(TRANSPORT_ACTION_EVENT, {
            detail: { action, stroke: stroke ?? EDITOR_TRANSPORT_STROKE },
        }),
    );
}
