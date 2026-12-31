/**
 * MIDI 里那几个**有物理域**的量的唯一夹取。
 *
 * # 为什么必须只有一个实现
 *
 * 同一个字段被两套夹取夹过，是"同一枚音符在两个路径上是两个值"的根源。这一轮
 * 修掉的三处都是这个形状：
 *
 * | 量 | 旧实现 | 症状 |
 * |---|---|---|
 * | 音符力度 | 一份 1..127、一份 0..127 | 拖柱到地板 ⇒ 静音；按 Home ⇒ 0（等于 note-off） |
 * | 音高 | 一份取整、一份不取整 | 半音偏移被截断的位置取决于走哪条路径 |
 * | 通道掩码 | 三份，NaN 三种行为 | 坏配置有时"全部通道"、有时"一个都没有" |
 *
 * # 什么**不**在这里
 *
 * 这里只收"物理域"，不收"业务范围"：
 *
 * - 力度行的**值轴**画 0..127（显示范围），写入才走 {@link clampNoteVelocity}；
 * - 对话框里的滑块范围（例如"渐变从 0 到 127"）是 UI 控件范围，不是这个量的域；
 * - 片段长度、内容长度、播放速率各有自己的常量与夹取（它们不是 MIDI 语义）。
 */

/** 16 位通道掩码的满值（"全部通道"）。 */
export const MIDI_ALL_CHANNELS = 0xffff;

/**
 * 音符力度的下界：**0**。
 *
 * 【为什么是 0 而不是 1】力度是 `0..127` 的整数字段，而 0 是用户能表达的"最轻"。
 * 把它从域里排除，等于让"拖到地板"与"按 Home"给出一个用户没要求的值。想让它
 * **完全不响**有两条更明确的路径：静音（可见、可撤销、有专门样式）或者删掉它。
 *
 * 【那"缩放把 1 算成 0"怎么办】那是**相对**编辑的破坏性，属于 `scaleVelocities`
 * 自己的纪律（它保一个 1 的下限，见 `velocity.ts`），不是这个字段的域。两件事分开
 * 之后，"同一个量有两个下界"就不再存在。
 */
export const MIDI_NOTE_VELOCITY_MIN = 0;

/** 音符力度的上界。 */
export const MIDI_NOTE_VELOCITY_MAX = 127;

/** 音高的合法域（MIDI 的 128 个键）。 */
export const MIDI_PITCH_MIN = 0;
export const MIDI_PITCH_MAX = 127;

/** 把任意数字夹成合法**音符力度**（0..127，取整）。非有限值取下界。 */
export function clampNoteVelocity(value: number): number {
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) return MIDI_NOTE_VELOCITY_MIN;
    return Math.max(MIDI_NOTE_VELOCITY_MIN, Math.min(MIDI_NOTE_VELOCITY_MAX, Math.round(numeric)));
}

/**
 * 把任意数字夹成合法**音高**（0..127，取整）。
 *
 * 【为什么要取整】音高是离散的键号。不取整会让 `60.4` 这种值流进音符数据，
 * 于是"画在 60 和 61 之间"变成一条只有渲染端才知道怎么处理的边界情形。
 */
export function clampPitchValue(value: number): number {
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) return MIDI_PITCH_MIN;
    return Math.max(MIDI_PITCH_MIN, Math.min(MIDI_PITCH_MAX, Math.round(numeric)));
}

/**
 * 把任意值夹成合法的 **16 位通道掩码**。
 *
 * 规则（三条都是"坏值有一个确定答案"）：
 *
 * - 非有限值 ⇒ {@link MIDI_ALL_CHANNELS}（读不懂的掩码 = 全部通道：宁可多看见，
 *   不要静默地让一半音符消失）；
 * - 负数 ⇒ 0；
 * - 超出 16 位 ⇒ **饱和**到 0xffff（而不是取低 16 位：一个带第 17 位的掩码是坏值，
 *   不是"通道 0 和 1"）。
 */
export function clampChannelMask(value: unknown): number {
    const numeric = Math.round(Number(value));
    if (!Number.isFinite(numeric)) return MIDI_ALL_CHANNELS;
    if (numeric < 0) return 0;
    return Math.min(MIDI_ALL_CHANNELS, numeric);
}

/** 通道的合法域（16 个 MIDI 通道）。 */
export const MIDI_CHANNEL_MIN = 0;
export const MIDI_CHANNEL_MAX = 15;

/** 控制器值 / 力度的合法域（7 位）。 */
export const MIDI_CONTROLLER_MIN = 0;
export const MIDI_CONTROLLER_MAX = 127;

/**
 * 把任意数字夹成合法**通道号**（0..15，取整）。
 *
 * 【为什么它必须在这里】通道号此前在两个目录里有 **9 处** 手写的
 * `Math.max(0, Math.min(15, …))`。它们的坏值行为各不相同（有的给 0、有的给 NaN），
 * 而"通道 16"不是"通道 0"，它是**不存在**。一个函数回答一次，就不会有两种答案。
 */
export function clampMidiChannel(value: number): number {
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) return MIDI_CHANNEL_MIN;
    return Math.max(MIDI_CHANNEL_MIN, Math.min(MIDI_CHANNEL_MAX, Math.round(numeric)));
}

/**
 * 把任意数字夹成合法**控制器值**（0..127，取整）。
 *
 * 与 {@link clampNoteVelocity} 同域不同义：力度是"这一枚音符多响"，控制器值是
 * "这条曲线在这一刻是多少"。两者的域恰好相同，但**语义**不同 —— 合成一个名字会
 * 让"把 CC 值当力度夹"看起来是合理的。
 */
export function clampControllerValue(value: number): number {
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) return MIDI_CONTROLLER_MIN;
    return Math.max(MIDI_CONTROLLER_MIN, Math.min(MIDI_CONTROLLER_MAX, Math.round(numeric)));
}
