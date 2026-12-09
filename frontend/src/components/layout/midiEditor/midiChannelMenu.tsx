/**
 * 16 × 3 通道矩阵的**菜单形态**（纯数据）。
 *
 * 【为什么与组件分文件】组件文件只导出组件（`react-refresh/only-export-components`），
 * 而这份构造器要能在 node 里被断言"逐位切换只翻转那一位、不清空其它位"。
 *
 * 【为什么菜单里是三个子菜单而不是一张网格】菜单的宽度由最长的一项决定，
 * 一张 3 × 16 的网格放进菜单要么挤成一条，要么把菜单撑到半屏。三个子菜单
 * （听 / 看 / 写）摆的是**同一份模型的三列** —— 与对话框里的网格逐格对应。
 *
 * 【为什么动作是 `runCommand`】矩阵的条目曾经是一条注入的 `onPatch` 回调。
 * 回调让"这一格改的是哪一列"对注册表隐形：命令带里没有它、也没有任何地方能回答
 * 「试听通道的那一位是怎么被改掉的」（I309）。现在每一格都是
 * `setChannelState(列, 通道)`，列名来自 `MidiChannelColumn`。
 */
import type { AppMenuItemSpec } from "../../../ui/Menu";
import { midiChannelPaint } from "../../../features/midiEditor/channelIdentity";
import type { MidiChannelTheme } from "../../../features/midiEditor/channelIdentity";
import type { MidiChannelColumn } from "../../../features/midiEditor/channels";
import type { MessageKey } from "../../../i18n/messages";
import type { MidiRunCommand } from "./midiCommandSpecs";
import { encodeChannelState } from "./midiCommandPayloads";
import {
    MIDI_CHANNEL_ALL,
    MIDI_CHANNEL_INDICES,
    midiChannelBit,
} from "../../../features/midiEditor/channels";
import type { MidiChannelState } from "../../../features/midiEditor/channelState";

export interface MidiChannelMenuProps {
    /** 三列的当前值（听 / 看 / 写）。 */
    readonly state: MidiChannelState;
    /** 三列的列头文案（与对话框里的网格同一组词）。 */
    readonly columnLabels: Record<MidiChannelColumn, string>;
    readonly t: (key: MessageKey) => string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
    readonly theme: MidiChannelTheme;
    /** 命令分发（与右键菜单、命令带同一条路径）。 */
    readonly runCommand: MidiRunCommand;
}

/** 一列的值怎么读：多选看掩码位，单选看是不是这个通道。 */
function columnChecked(state: MidiChannelState, column: MidiChannelColumn, channel: number) {
    return column === "write"
        ? state.write === channel
        : (state[column] & midiChannelBit(channel)) !== 0;
}

export function midiChannelMenuItems(props: MidiChannelMenuProps): AppMenuItemSpec[] {
    const { columnLabels, runCommand, state, t, theme } = props;
    const columns: readonly MidiChannelColumn[] = ["audible", "visible", "write"];
    return columns.map((column) => ({
        key: column,
        label: columnLabels[column],
        separatorBefore: column !== "audible",
        items: [
            ...MIDI_CHANNEL_INDICES.map((channel) => ({
                key: column + "-" + String(channel),
                /*
                 * 【菜单项必须有色块】它是用户唯一能"查表"的地方：只写数字 13，用户
                 * 看不出 13 对应卷帘里哪一种颜色。色块与音符填充取自同一份身份板
                 * （`midiChannelPaint`），因此两处永远是同一个颜色。
                 */
                icon: (
                    <span
                        aria-hidden
                        data-hs-midi-channel-chip={channel}
                        /* 圆角走类而不是数值：用户的圆角风格设置要能影响它。 */
                        className="inline-block size-1.5 rounded-[var(--qt-radius-sm)]"
                        style={{ background: midiChannelPaint(channel, theme).chip }}
                    />
                ),
                label: String(channel + 1),
                radio: true,
                checked: columnChecked(state, column, channel),
                // 勾选是"连点多个通道"的动作：关掉菜单就等于每点一次都要重开一次。
                keepOpen: true,
                separatorBefore: channel === 0,
                onSelect: () => runCommand("setChannelState", encodeChannelState(column, channel)),
            })),
            /*
             * 「全部 / 全不选」只对**掩码列**有意义。写列是单选值：把"全部通道"
             * 当成写入通道是说不通的（新音符必须落到某一路）。
             */
            ...(column === "write"
                ? []
                : [
                      {
                          key: column + "-all",
                          label: t("midi_channel_all"),
                          disabled: state[column] === MIDI_CHANNEL_ALL,
                          separatorBefore: true,
                          onSelect: () =>
                              runCommand("setChannelState", encodeChannelState(column, "all")),
                      },
                      {
                          key: column + "-none",
                          label: t("midi_channel_none"),
                          disabled: state[column] === 0,
                          onSelect: () =>
                              runCommand("setChannelState", encodeChannelState(column, "none")),
                      },
                  ]),
        ],
    }));
}
