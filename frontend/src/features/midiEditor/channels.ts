/**
 * MIDI 1.0 的 16 个通道：**一处定义**。
 *
 * 【为什么单独一个文件】同一个 16 位掩码 / 同一个通道下拉此前有**六份**手写循环
 * （工具条右键矩阵、试听设置对话框的 4×4、音符右键子菜单、控制器行子菜单、音符
 * 属性与 MIDI 设置两个对话框的通道下拉）。六份的取值、顺序、"第 13 个是第几位"
 * 必然漂移，而这类错位在截图上根本看不出来 —— 它只是把 13 拨成了 12。
 *
 * 【为什么不是写在 MidiChannelMatrix.tsx 里】那个文件是 React 组件，会被 UI 桶
 * （`../../../ui`）带进来。纯模型（`midiMenuModel` / `midiLaneMenu`）要在 node 里
 * 被测试，不能为了一个常量就把组件树拖进纯函数的依赖图。UI 从这份数据渲染。
 */

/** 通道数（MIDI 1.0）。 */
export const MIDI_CHANNEL_COUNT = 16;

/** 全开掩码（16 位）。 */
export const MIDI_CHANNEL_ALL = 0xffff;

/** 0–15 的通道下标，**顺序即显示顺序**。 */
export const MIDI_CHANNEL_INDICES: readonly number[] = Object.freeze(
    Array.from({ length: MIDI_CHANNEL_COUNT }, (_unused, index) => index),
);

/**
 * 通道的**三列**（I305）：听 / 看 / 写。
 *
 * 【为什么是一个类型而不是三个字段名】矩阵是三列 × 16 行，每一格的点击都是
 * 「改这一列的这一位」。列名写成一个联合之后，那条命令的载荷、矩阵的表头、
 * 与设置里的三个字段名可以共用同一组词 —— 而不是三处各写一遍字符串。
 *
 * `write` 不是掩码：它是"新音符写进哪个通道"（单值）。因此同一个矩阵里
 * 前两列是开关、第三列是单选 —— 这一点由这个类型的分支说明，而不是靠注释。
 */
export type MidiChannelColumn = "audible" | "visible" | "write";

/** 通道下拉的选项（值用字符串，与 `AppSelect` 的取值形态一致）。 */
export function midiChannelOptions(): { readonly value: string; readonly label: string }[] {
    return MIDI_CHANNEL_INDICES.map((channel) => ({
        value: String(channel),
        label: String(channel + 1),
    }));
}

/**
 * 取某一通道的掩码位。
 *
 * 【为什么包一层】`1 << channel` 写在各处时，越界（channel >= 32）会静默变成负数；
 * 这里夹到 0–15，越界返回 0（"没有这一位"），不会污染掩码。
 */
export function midiChannelBit(channel: number): number {
    if (!Number.isInteger(channel) || channel < 0 || channel >= MIDI_CHANNEL_COUNT) return 0;
    return 1 << channel;
}

/**
 * 翻转一位（并夹在 16 位内）。
 *
 * 【为什么是"翻转"而不是"置位"】16 位矩阵的两条路径（工具条右键菜单、对话框 4×4）
 * 都是**开关**：点一下选中、再点一下取消。两份各自实现时，最典型的漂移是一边用
 * `^=`、另一边用 `|=` —— 后者永远关不掉。
 */
export function toggleChannelBit(current: number, channel: number): number {
    return (current ^ midiChannelBit(channel)) & MIDI_CHANNEL_ALL;
}

/**
 * 掩码里有几位是亮的（= 有几个通道）。
 *
 * 【为什么需要它】"已隐藏 N 个通道"要一个数，而不是一个 16 位整数。
 * 直接 `toString(2)` 数 '1' 会在负数与越界值上给出无意义的结果；这里先夹到 16 位。
 */
export function countChannels(mask: number): number {
    if (!Number.isFinite(mask)) return 0;
    let bits = Math.trunc(mask) & MIDI_CHANNEL_ALL;
    let count = 0;
    while (bits !== 0) {
        bits &= bits - 1;
        count += 1;
    }
    return count;
}

/**
 * 一组音符出现过的通道（升序、去重）。
 *
 * 【为什么要有这个函数】菜单的"准入"与命令的"效果"必须读同一个数组（I25）。
 * 旧的模型在 `useMemo` 里依赖 `selectedIndices` / `baseNotes` 这两个**身份恒定**的
 * ref 读取器，于是选区变了、掩码不变 —— 菜单项一直灰着，点快捷键却真的动手。
 * 现在两侧都从这里取，派生只依赖"选中的那几枚音符"这个值本身。
 *
 * 【为什么排序】通道号是掩码位序，用户读到的顺序必须与 16 位矩阵一致；
 * 用 `Set` 的去重顺序会让结果随选中顺序漂移。
 */
export function selectionChannelsOf(notes: readonly { readonly channel: number }[]): number[] {
    const channels = new Set<number>();
    for (const note of notes) channels.add(note.channel);
    return [...channels].sort((a, b) => a - b);
}
