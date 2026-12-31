/**
 * 通道的**一个模型，三列**（I305）：听 / 看 / 写。
 *
 * # 它取代了什么
 *
 * 同一个"通道"此前有四个字段、住在三个地方：
 *
 * | 字段 | 住在哪 | 回答的问题 |
 * |---|---|---|
 * | `preview.channels` | take 快照 | 播放时响哪几路 |
 * | `settings.lastAudibleChannels` | 设置 | "上次那组"是多少（工具条左键要还原它） |
 * | `settings.visibleChannels` | 设置 | 画布上画哪几路 |
 * | `settings.defaultChannel` | 设置 | 新音符落到哪一路 |
 *
 * 四个字段回答三个问题，而"哪两个是同一件事"从来没有一处写下来 —— 于是工具条
 * 的矩阵改的是试听、设置里的两枚矩阵改的是可见与试听、而"写入通道"只在音符
 * 属性的下拉里出现。用户要拼出"这条 take 的通道状态"必须打开三个地方。
 *
 * # 为什么 `write` 不是掩码
 *
 * 听与看是**集合**（16 位掩码）；写是**一个值**（新音符落到哪一路）。同一个矩阵
 * 里前两列是多选、第三列是单选 —— 这不是实现细节，是语义。
 *
 * # 为什么拆分函数返回两个袋子
 *
 * 听住在 take 快照里（`preview`，走 IPC），看与写住在设置里（`settings`，走
 * UI 设置落盘）。模型不抹平这个差异：它只说"这三列各自属于哪个袋子"，调用方
 * 各自写各自的那一份。
 */
import { MIDI_CHANNEL_ALL, countChannels } from "./channels";
import { clampChannelMask, clampMidiChannel } from "./clamps";
import type { MidiEditorSettings } from "./settings";
import type { MidiPreviewSettings } from "./types";

/** 一条 take 的通道状态。 */
export interface MidiChannelState {
    /** 听：播放 / 试听时响哪几路（快照 `preview.channels`）。 */
    readonly audible: number;
    /** 看：画布上画哪几路、参与框选与全选（`settings.visibleChannels`）。 */
    readonly visible: number;
    /** 写：新音符落到哪一路（`settings.defaultChannel`，0–15）。 */
    readonly write: number;
}

/** 三列的名字（矩阵的列头、命令的载荷共用同一组词）。 */
export const MIDI_CHANNEL_STATE_COLUMNS = ["audible", "visible", "write"] as const;

/** 从两个来源拼出同一个模型。 */
export function midiChannelStateOf(input: {
    /** 快照里的试听掩码；`null` = 还没有快照（草稿态），按"全响"处理。 */
    readonly previewChannels: number | null;
    readonly visibleChannels: number;
    readonly defaultChannel: number;
}): MidiChannelState {
    return {
        audible: clampChannelMask(input.previewChannels ?? MIDI_CHANNEL_ALL),
        visible: clampChannelMask(input.visibleChannels),
        write: clampMidiChannel(input.defaultChannel),
    };
}

/**
 * 一次改动落在哪个袋子里。
 *
 * 【为什么两个袋子都可能为空】调用方据此判断"要不要发那一次写"：改"看"不该
 * 顺手发一次 IPC，改"听"也不该顺手写一次 UI 设置。
 */
export function patchChannelState(
    state: MidiChannelState,
    patch: Partial<MidiChannelState>,
): {
    readonly settings: Partial<MidiEditorSettings>;
    readonly preview: Partial<MidiPreviewSettings>;
} {
    const settings: Partial<MidiEditorSettings> = {};
    const preview: Partial<MidiPreviewSettings> = {};
    if (patch.visible != null && patch.visible !== state.visible) {
        settings.visibleChannels = clampChannelMask(patch.visible);
    }
    if (patch.write != null && patch.write !== state.write) {
        settings.defaultChannel = clampMidiChannel(patch.write);
    }
    if (patch.audible != null && patch.audible !== state.audible) {
        preview.channels = clampChannelMask(patch.audible);
    }
    return { settings, preview };
}

/**
 * "这一组通道"的人话读数（"全部" / "无" / "3 路"）。
 *
 * 【为什么不用 `countChannels` 直接拼】三种边界各有各的说法：全选说"全部"、
 * 空集说"无"，中间才说数字。把这件事留给调用方，五处调用点就会有三套说法。
 */
export function midiChannelStateSummary(mask: number): "all" | "none" | "some" {
    const bits = clampChannelMask(mask);
    if (bits === MIDI_CHANNEL_ALL) return "all";
    return countChannels(bits) === 0 ? "none" : "some";
}
