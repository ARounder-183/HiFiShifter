/**
 * 16 位通道矩阵的**菜单形态**（纯数据）。
 *
 * 【为什么与组件分文件】组件文件只导出组件（`react-refresh/only-export-components`），
 * 而这份构造器要能在 node 里被断言"逐位切换只翻转那一位、不清空其它位"。
 *
 * 【为什么它和 4×4 共用 channels.ts】掩码语义只有一份：见 `toggleChannelBit`。
 */

import type { AppMenuItemSpec } from "../../../ui/Menu";
import { midiChannelPaint } from "../../../features/midiEditor/channelIdentity";
import type { MidiChannelMatrixProps } from "./MidiChannelMatrix";
import {
    MIDI_CHANNEL_ALL,
    MIDI_CHANNEL_INDICES,
    midiChannelBit,
    toggleChannelBit,
} from "../../../features/midiEditor/channels";

/**
 * 工具条右键菜单里的 16 位矩阵。
 *
 * 【为什么"全选 / 全不选"也在这一份里】它们是同一个掩码的两种边界值；只放在对话框里
 * （或只放在菜单里）会让两条路径的能力不一致。
 */
export function midiChannelMenuItems(props: MidiChannelMatrixProps): AppMenuItemSpec[] {
    const { value, onPatch, t, theme } = props;
    return [
        {
            key: "all",
            label: t("midi_channel_all"),
            onSelect: () => onPatch(() => MIDI_CHANNEL_ALL),
        },
        {
            key: "none",
            label: t("midi_channel_none"),
            onSelect: () => onPatch(() => 0),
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
                    style={{
                        display: "inline-block",
                        width: 8,
                        height: 8,
                        borderRadius: 2,
                        background: midiChannelPaint(channel, theme).chip,
                    }}
                />
            ),
            label: String(channel + 1),
            checked: (value & midiChannelBit(channel)) !== 0,
            // 勾选是"连点多个通道"的动作：关掉菜单就等于每点一次都要重开一次。
            keepOpen: true,
            separatorBefore: channel === 0,
            onSelect: () => onPatch((current) => toggleChannelBit(current, channel)),
        })),
    ];
}
