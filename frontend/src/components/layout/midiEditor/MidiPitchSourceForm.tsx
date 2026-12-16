/**
 * 音高来源的**表单**：通道掩码、压平方式、填充空隙，外加一份派生摘要。
 *
 * # 为什么抽成组件
 *
 * 同一份规则有两个表面：设置对话框（草稿 + 确定）与检查器的「来源」页（即时生效）。
 * 两处各写一遍等于给"来源规则"维护两套控件与两份默认值 —— 而它们必然漂移，
 * 表现为"对话框里选的是通道 3、检查器里显示通道 1"。
 *
 * 本组件只做**展示与回调**：`value` 是当前规则，`onChange` 是"用户改了一条"。
 * 谁持有草稿、什么时候落盘，由调用方决定。
 *
 * # 为什么摘要读快照而不是自己算
 *
 * 派生行由内核算（`MidiTakeData::flatten_with` 是唯一实现）。前端再算一遍就是
 * 第二份 flatten：两份算法在"静音 / 通道 / 相邻同值合并"上必然漂移，而漂移的表现
 * 是"对话框说 12 枚，画布上画了 9 枚"。
 */
import { AppField, AppForm, AppSwitchRow } from "../../../ui/Field";
import { AppSelect } from "../../../ui";
import { MidiChannelMatrix } from "./MidiChannelMatrix";
import { MIDI_CHANNEL_ALL, toggleChannelBit } from "../../../features/midiEditor/channels";
import {
    pitchSourceChannels,
    type MidiPitchSourceOptions,
} from "../../../features/midiEditor/pitchSource";
import type { MidiChannelTheme } from "../../../features/midiEditor/channelIdentity";
import type { MidiText } from "./midiTransformScope";

export interface MidiPitchSourceFormProps extends MidiText {
    readonly options: MidiPitchSourceOptions;
    /** 派生行里有几枚音符（快照给出）。 */
    readonly derivedNotes: number;
    readonly theme: MidiChannelTheme;
    readonly onChange: (next: MidiPitchSourceOptions) => void;
}

export function MidiPitchSourceForm({
    options,
    derivedNotes,
    theme,
    onChange,
    t,
    tVars,
}: MidiPitchSourceFormProps) {
    /*
     * 【为什么没有"全部 / 无"两个按钮】矩阵只有 16 格：全选与清空各要点一次，
     * 而"清空掩码"与"关掉来源"在结果上完全一致（派生行空）。多两个按钮等于
     * 给用户两条通往同一个空结果的路。
     */
    const channels = pitchSourceChannels(options);
    const summary =
        derivedNotes > 0
            ? tVars("midi_pitch_source_bake_summary", { notes: derivedNotes })
            : t("midi_pitch_source_mask_none");

    return (
        <AppForm>
            <AppField
                label={t("midi_pitch_source_channels")}
                hint={tVars("midi_pitch_source_mask_list", {
                    channels: channels
                        .map((channel) => String(channel + 1))
                        .join(t("midi_list_separator")),
                })}
            >
                <MidiChannelMatrix
                    label={t("midi_pitch_source_channels")}
                    /*
                     * **一列**：音高来源问的是"这条规则用哪几路"，那是同一张通道表
                     * 的一列 —— 与工具条的三列共用同一个组件（I305 的"一份实现"）。
                     */
                    columns={[
                        {
                            key: "visible",
                            label: t("midi_pitch_source_channels"),
                            mode: "multi",
                            value: options.channels,
                            onToggle: (channel) =>
                                onChange({
                                    ...options,
                                    channels: toggleChannelBit(options.channels, channel),
                                }),
                            onAll: () => onChange({ ...options, channels: MIDI_CHANNEL_ALL }),
                            onNone: () => onChange({ ...options, channels: 0 }),
                        },
                    ]}
                    t={t}
                    tVars={tVars}
                    theme={theme}
                />
            </AppField>
            <AppField label={t("midi_pitch_source_flatten")}>
                <AppSelect
                    value={options.flatten}
                    onValueChange={(value) =>
                        onChange({ ...options, flatten: value === "lowest" ? "lowest" : "highest" })
                    }
                    options={[
                        { value: "highest", label: t("midi_pitch_source_highest") },
                        { value: "lowest", label: t("midi_pitch_source_lowest") },
                    ]}
                    ariaLabel={t("midi_pitch_source_flatten")}
                />
            </AppField>
            <AppSwitchRow
                label={t("midi_pitch_source_fill_gaps")}
                checked={options.fillGaps === true}
                onCheckedChange={(checked) => onChange({ ...options, fillGaps: checked })}
            />
            <div className="text-qt-xs leading-relaxed text-qt-text-muted">{summary}</div>
            <div className="text-qt-xs leading-relaxed text-qt-text-muted">
                {t("midi_pitch_source_help")}
            </div>
        </AppForm>
    );
}
