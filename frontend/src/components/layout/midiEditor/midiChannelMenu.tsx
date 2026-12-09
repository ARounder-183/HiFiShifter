/**
 * 16 位通道矩阵的**菜单形态**（纯数据）。
 *
 * 【为什么与组件分文件】组件文件只导出组件（`react-refresh/only-export-components`），
 * 而这份构造器要能在 node 里被断言"逐位切换只翻转那一位、不清空其它位"。
 *
 * 【为什么它和 4×4 共用 channels.ts】掩码语义只有一份：见 `toggleChannelBit`。
 *
 * 【为什么动作是 `runCommand`】矩阵的 18 个条目曾经是一条注入的 `onPatch` 回调。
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

export interface MidiChannelMenuProps {
    /** 16 位掩码：bit i 置位 = 通道 i 被勾选。 */
    readonly value: number;
    /** 这一枚矩阵改的是**哪一列**（听 / 看 / 写，见 I305）。 */
    readonly column: MidiChannelColumn;
    readonly t: (key: MessageKey) => string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
    readonly theme: MidiChannelTheme;
    /** 命令分发（与右键菜单、命令带同一条路径）。 */
    readonly runCommand: MidiRunCommand;
}

/**
 * 工具条右键菜单里的 16 位矩阵。
 *
 * 【为什么"全选 / 全不选"也在这一份里】它们是同一个掩码的两种边界值；只放在对话框里
 * （或只放在菜单里）会让两条路径的能力不一致。
 */
export function midiChannelMenuItems(props: MidiChannelMenuProps): AppMenuItemSpec[] {
    const { column, runCommand, t, theme, value } = props;
    return [
        {
            key: "all",
            label: t("midi_channel_all"),
            disabled: value === MIDI_CHANNEL_ALL,
            onSelect: () => runCommand("setChannelState", encodeChannelState(column, "all")),
        },
        {
            key: "none",
            label: t("midi_channel_none"),
            disabled: value === 0,
            onSelect: () => runCommand("setChannelState", encodeChannelState(column, "none")),
        },
        ...MIDI_CHANNEL_INDICES.map((channel) => ({
            key: "ch-" + String(channel),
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
            checked: (value & midiChannelBit(channel)) !== 0,
            // 勾选是"连点多个通道"的动作：关掉菜单就等于每点一次都要重开一次。
            keepOpen: true,
            separatorBefore: channel === 0,
            onSelect: () => runCommand("setChannelState", encodeChannelState(column, channel)),
        })),
    ];
}
