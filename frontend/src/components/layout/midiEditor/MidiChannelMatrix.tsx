/**
 * 16 位通道矩阵：**一份实现，两种形态**。
 *
 * 【为什么必须只有一份】同一个 16 位掩码此前有两套 UI：工具条右键菜单里 16 个
 * `AppMenuItemSpec`，试听设置对话框里 16 个手写 `<button className="h-6 w-7 …">`。
 * 两份的取值、顺序、`aria` 语义必然漂移，而"第 13 个通道是哪一位"这种错位在
 * 截图上根本看不出来（它只是把 13 拨成了 12）。
 *
 * 【为什么不再整颗刷强调色】旧实现 `intent={on ? "primary" : "default"}`：16 颗按钮
 * 全部点亮时是一片同样的强调色，通道身份（16 种色相）在这块唯一的"查表"界面里
 * 完全消失。现在**激活 = 通道色描边 + 左侧 2px 通道色条**，填充保持透明 ——
 * 颜色只表达"是哪个通道"，不表达"开没开"（后者由 `aria-pressed` 与描边承担）。
 *
 * 【为什么通道表不在这里】见 `features/midiEditor/channels.ts`：纯模型也要用它，
 * 而它们不能被拖进组件树。菜单形态的构造器见 `midiChannelMenu.ts`。
 */

import { AppButton } from "../../../ui";
import type { MessageKey } from "../../../i18n/messages";
import {
    midiChannelPaint,
    type MidiChannelTheme,
} from "../../../features/midiEditor/channelIdentity";
import {
    MIDI_CHANNEL_INDICES,
    midiChannelBit,
    toggleChannelBit,
} from "../../../features/midiEditor/channels";

export interface MidiChannelMatrixProps {
    /** 16 位掩码：bit i 置位 = 通道 i 被勾选。 */
    readonly value: number;
    /**
     * **函数式** patch：入参是「当前掩码」，出参是新掩码。
     *
     * 【为什么不是 onChange(next)】每次切换都要发一次 IPC 并回读快照。连点两个通道
     * 时第二次点击发生在回包之前，若按渲染闭包里的旧掩码算补集，就会把第一次的结果
     * 抹掉 —— 用户看到的是「点了没反应」。函数式 patch 读到的是草稿里的最新值。
     */
    readonly onPatch: (updater: (current: number) => number) => void;
    readonly t: (key: MessageKey) => string;
    /** 模板文案（「通道 {channel}」这类需要插值的标签）。 */
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
    /**
     * 这一枚矩阵的**无障碍名**。
     *
     * 【为什么必须能覆盖】设置对话框里并排两枚（可见 / 试听），它们此前共用一个
     * 名字 —— 屏幕阅读器读到的是两个同名分组，用户分不清哪一个是哪一个。
     */
    readonly label?: string;
    /**
     * 当前主题（决定色块取哪一套身份色）。
     *
     * 【为什么必填】两套主题同色相、不同明度：拿错一套不会报错，只会让矩阵里的
     * 色块与卷帘里的音符"看起来是两个颜色"。必填把这次判断留给调用方（它知道主题）。
     */
    readonly theme: MidiChannelTheme;
}

/**
 * 对话框里的 4×4 矩阵。
 *
 * 【为什么是 4×4 而不是 16×1】对话框有横向空间、没有纵向空间；16 行会把
 * 试听设置撑成两屏。4×4 也让"通道 1–4 / 5–8"这类分组一眼可数。
 */
export function MidiChannelMatrix(props: MidiChannelMatrixProps) {
    const { value, onPatch, t, tVars, theme, label } = props;
    return (
        <div
            role="group"
            aria-label={label ?? t("midi_preview_channels")}
            className="grid grid-cols-4 gap-1"
        >
            {MIDI_CHANNEL_INDICES.map((channel) => {
                const on = (value & midiChannelBit(channel)) !== 0;
                const paint = midiChannelPaint(channel, theme);
                return (
                    <AppButton
                        key={channel}
                        size="sm"
                        intent="default"
                        aria-pressed={on}
                        /* 数字本身可读，但读屏需要"通道"这个词（「13」是什么？）。 */
                        aria-label={tVars("midi_channel_number", { channel: channel + 1 })}
                        data-hs-midi-channel-button={channel}
                        data-on={on ? "true" : undefined}
                        className="relative overflow-hidden"
                        /* 激活态只换描边颜色：填充保持透明，通道色相才是身份。 */
                        style={on ? { borderColor: paint.chip } : undefined}
                        onClick={() => onPatch((current) => toggleChannelBit(current, channel))}
                    >
                        {on ? (
                            // 左侧 2px 通道色条：与时间轴片段上的通道条同一个记号。
                            <span
                                aria-hidden
                                className="absolute left-0 top-0 h-full w-0.5"
                                style={{ background: paint.chip }}
                            />
                        ) : null}
                        {/* 色块 = 通道身份的唯一图例。矩阵是用户"查表"的地方，
                            没有它就等于让用户去猜音符颜色。 */}
                        <span
                            aria-hidden
                            data-hs-midi-channel-chip={channel}
                            className="mr-1 inline-block size-1.5 shrink-0 rounded-[var(--qt-radius-sm)]"
                            style={{ background: paint.chip }}
                        />
                        {String(channel + 1)}
                    </AppButton>
                );
            })}
        </div>
    );
}
