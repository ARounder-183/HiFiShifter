/**
 * 音高来源设置：**通道掩码**、**压平方式**、**填充空隙**，外加一份派生摘要。
 *
 * # 为什么是 16 位矩阵而不是"最高 / 最低 / 通道 N"三选一
 *
 * "只要通道 3"与"通道 1 和 3"是同一个概念的两个取值，不是两种模式。旧的
 * `Channel(u8)` 只能表达前者，于是"按通道提取"不得不为每个通道各建一条片段 ——
 * 而用户想说的是"这两路都是我的贝斯"。
 *
 * # 为什么摘要读快照而不是自己算
 *
 * 派生行由内核算（`MidiTakeData::flatten_with` 是唯一实现）。前端再算一遍就是
 * 第二份 flatten：两份算法在"静音 / 通道 / 相邻同值合并"上必然漂移，而漂移的表现
 * 是"对话框说 12 枚，画布上画了 9 枚"。
 */
import React from "react";

import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm, AppSwitchRow } from "../../../ui/Field";
import { AppSelect } from "../../../ui";
import { MidiChannelMatrix } from "./MidiChannelMatrix";
import { MIDI_CHANNEL_ALL, toggleChannelBit } from "../../../features/midiEditor/channels";
import {
    MIDI_PITCH_SOURCE_ALL_CHANNELS,
    normalizePitchSourceState,
    pitchSourceChannels,
    type MidiPitchSourceOptions,
} from "../../../features/midiEditor/pitchSource";
import type { MidiChannelTheme } from "../../../features/midiEditor/channelIdentity";
import type { MidiText } from "./midiTransformScope";

export interface MidiPitchSourceDialogProps extends MidiText {
    /** 快照里的来源规则（`unknown`：归一化在这一层做）。 */
    readonly pitchSource: unknown;
    /** 派生行里有几枚音符（快照给出）。 */
    readonly derivedNotes: number;
    readonly theme: MidiChannelTheme;
    readonly setOptions: (options: MidiPitchSourceOptions) => void;
    readonly onClose: () => void;
}

export function MidiPitchSourceDialog({
    pitchSource,
    derivedNotes,
    theme,
    setOptions,
    onClose,
    t,
    tVars,
}: MidiPitchSourceDialogProps) {
    const current = React.useMemo(
        // 对话框编辑的是**规则**：从状态里取 options（关闭时规则仍然在）。
        () => (pitchSource == null ? null : normalizePitchSourceState(pitchSource).options),
        [pitchSource],
    );
    const [draft, setDraft] = React.useState<MidiPitchSourceOptions | null>(current);
    const dirtyRef = React.useRef(false);

    React.useEffect(() => {
        if (dirtyRef.current) return;
        setDraft(current);
    }, [current]);

    const patch = React.useCallback(
        (updater: (value: MidiPitchSourceOptions) => MidiPitchSourceOptions) => {
            dirtyRef.current = true;
            setDraft((state) => (state ? updater(state) : state));
        },
        [],
    );

    /*
     * 【为什么没有"全部 / 无"两个按钮】矩阵只有 16 格：全选与清空各要点一次，
     * 而"清空掩码"与"关掉来源"在结果上完全相同（派生行空）。多两个按钮等于
     * 给用户两条通往同一个空结果的路。
     */
    const channels = draft ? pitchSourceChannels(draft) : [];
    const summary =
        derivedNotes > 0
            ? tVars("midi_pitch_source_bake_summary", { notes: derivedNotes })
            : t("midi_pitch_source_mask_none");

    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_pitch_source_settings")}
            size="md"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: onClose },
                {
                    id: "apply",
                    label: t("ok"),
                    intent: "primary",
                    disabled: draft == null,
                    onClick: () => {
                        if (!draft) return;
                        dirtyRef.current = false;
                        setOptions(draft);
                        onClose();
                    },
                },
            ]}
        >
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
                                value: draft?.channels ?? MIDI_PITCH_SOURCE_ALL_CHANNELS,
                                onToggle: (channel) =>
                                    patch((state) => ({
                                        ...state,
                                        channels: toggleChannelBit(state.channels, channel),
                                    })),
                                onAll: () =>
                                    patch((state) => ({ ...state, channels: MIDI_CHANNEL_ALL })),
                                onNone: () => patch((state) => ({ ...state, channels: 0 })),
                            },
                        ]}
                        t={t}
                        tVars={tVars}
                        theme={theme}
                    />
                </AppField>
                <AppField label={t("midi_pitch_source_flatten")}>
                    <AppSelect
                        value={draft?.flatten ?? "highest"}
                        onValueChange={(value) =>
                            patch((state) => ({
                                ...state,
                                flatten: value === "lowest" ? "lowest" : "highest",
                            }))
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
                    checked={draft?.fillGaps === true}
                    onCheckedChange={(checked) =>
                        patch((state) => ({ ...state, fillGaps: checked }))
                    }
                />
                <div className="text-qt-xs leading-relaxed text-qt-text-muted">{summary}</div>
                <div className="text-qt-xs leading-relaxed text-qt-text-muted">
                    {t("midi_pitch_source_help")}
                </div>
            </AppForm>
        </AppDialog>
    );
}
