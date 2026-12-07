/**
 * MIDI take 的**内容长度**（内容长度 / 循环周期）—— 唯一的纯算术。
 *
 * # 内容长度是什么
 *
 * `MidiTakeData.lengthSec` 是这份 take 自己的内容总长：它同时是 Loop 的循环
 * 周期、标尺上"内容长度手柄"的位置、以及时间轴 `midiTakeLengthSec` 的来源。
 * 它与 `clip.lengthSec`（片段在时间轴上的放置长度）**互不投影**：
 *
 * - 改内容长度不移动片段边界；
 * - 改片段长度（trim / Alt+拖边缘 / 速率）不改内容长度。
 *
 * # 为什么是 max 而不是"显式值优先"
 *
 * 内容长度描述的是"这段内容有多长"，而内容的末端由最后一个音符决定。允许显式值
 * **小于**内容末端，就会造出一条"内容长度 4 秒、却有一个 12 秒的音符"的 take：
 * Loop 周期 4 秒，12 秒的音符永远落在循环之外，试听里根本听不到它，而画布上
 * 它明明在。所以只有一条规则：
 *
 * ```text
 * 内容长度 = clamp(max(显式内容长度, 最后一个音符末端), MIN, MAX)
 * ```
 *
 * 它可以比内容更长（尾部静音 / 循环留白），但永远不会更短。
 *
 * 【内容末端包含**控制器事件**】CC / 弯音也是内容：在 8 秒处画一个 CC，而 take
 * 长度停在 4 秒，Loop 周期就是 4 秒 —— 那个 CC **永远不会播**，而它明明画在画布上。
 * 旧实现只看音符，于是"画一条 CC，画布松手后又缩回去"是一个稳定可复现的现象。
 *
 * # 与后端的关系
 *
 * `backend/hifishifter-kernel/src/midi_take.rs` 的 `MidiTakeData::effective_length_sec`
 * 与本文件的 `resolveTakeLength` **逐字同构**（同一组测试向量钉住）。两条实现
 * 必须一起改：前端在提交前就要知道"我这一改会不会被抬高"，后端则是唯一写入者。
 */

/** 内容长度的物理范围（秒）。上限 24 小时：再长的工程也不该有更长的单条 take。 */
export const MIDI_TAKE_LENGTH = {
    min: 0.05,
    max: 86_400,
} as const;

/**
 * 编辑时间的**唯一**上界（秒）：24 小时。
 *
 * # 为什么它是上界，而画布长度不是
 *
 * 编辑器**没有"编辑域"**：用户可以在这条 take 的任意位置画、拖、粘贴。上界只剩
 * 这一个数，理由不是产品限制而是算术 —— `resolveTakeLength` 会把内容长度夹到
 * `MIDI_TAKE_LENGTH.max`，音符若超过它就会落在内容之外：那是一枚"画得出来、
 * 听不到"的音符，比拒绝更糟。
 *
 * 【为什么与内容长度共用同一个数】它们本来就是同一份物理约束的两个位置：
 * "这条 take 能有多长"与"这枚音符能落在多晚"。两个数一旦分家，就会出现一段
 * "可以画、但存不下"的区间。
 */
export const MIDI_TIME_MAX_SEC = MIDI_TAKE_LENGTH.max;

/**
 * 内容末端：所有音符 `endSec` 的最大值（空表 / 缺数据为 0）。
 *
 * 【为什么接受 null / undefined】lite 载荷里的 `midi_take_note_data` 可能是 `null`
 * （见 `payload.rs`）。把"没有数组"当成"没有内容"是对的，但把它当成"遍历一个
 * 不存在的数组"会让工具条在打开的一瞬间崩掉。
 */
export function noteContentEndSec(
    notes: readonly { readonly endSec: number }[] | null | undefined,
): number {
    if (!notes) return 0;
    let end = 0;
    for (const note of notes) {
        const value = Number(note.endSec);
        if (Number.isFinite(value) && value > end) end = value;
    }
    return end;
}

/** 控制器事件的末端：所有 `timeSec` 的最大值（空表 / 缺数据为 0）。 */
export function expressionContentEndSec(
    events: readonly { readonly timeSec: number }[] | null | undefined,
): number {
    if (!events) return 0;
    let end = 0;
    for (const event of events) {
        const value = Number(event.timeSec);
        if (Number.isFinite(value) && value > end) end = value;
    }
    return end;
}

/**
 * 内容末端：音符末端与控制器事件末端的**最大值**。
 *
 * 【为什么只有这一个函数】"内容有多长"有四个消费者（内容长度、画布范围、收口到
 * 内容、缩放适配）。各写一遍就必然分叉 —— 而分叉的表现是"画布上看得见、
 * Loop 播不到"这种最难查的现象。
 */
export function contentEndSec(args: {
    readonly notes: readonly { readonly endSec: number }[] | null | undefined;
    readonly expression?: readonly { readonly timeSec: number }[] | null;
}): number {
    return Math.max(noteContentEndSec(args.notes), expressionContentEndSec(args.expression));
}

/**
 * 解析 take 的内容长度。
 *
 * @param args.explicitLengthSec 用户显式设置的内容长度（`MidiTakeData.lengthSec`）。
 * @param args.notes 当前音符（用于算内容末端）。
 * @param args.expression 当前控制器事件（同样是内容）。
 */
export function resolveTakeLength(args: {
    readonly explicitLengthSec: number;
    readonly notes: readonly { readonly endSec: number }[];
    readonly expression?: readonly { readonly timeSec: number }[] | null;
}): number {
    const explicit = Number(args.explicitLengthSec);
    return Math.min(
        MIDI_TAKE_LENGTH.max,
        Math.max(
            MIDI_TAKE_LENGTH.min,
            Number.isFinite(explicit) ? explicit : 0,
            contentEndSec({ notes: args.notes, expression: args.expression }),
        ),
    );
}

/** 内容长度是否已经等于内容末端（"收口到内容"按钮的禁用判据）。 */
export function isTakeLengthAtContent(args: {
    readonly takeLengthSec: number;
    readonly notes: readonly { readonly endSec: number }[];
    readonly expression?: readonly { readonly timeSec: number }[] | null;
}): boolean {
    return (
        Math.abs(
            args.takeLengthSec - contentEndSec({ notes: args.notes, expression: args.expression }),
        ) <= 1e-6
    );
}
