/**
 * MIDI 设置对话框：**六节**，每个字段恰好一个入口。
 *
 * | 节 | 装什么 |
 * |---|---|
 * | 音符 | 默认力度 / 通道 / 长度 / 着色模式 / 标签 |
 * | 网格与吸附 | 跟随工程网格 / 四个吸附目标 / Swing / 免吸附提示 |
 * | 显示 | 标尺单位 / 音阶吸附 / 音阶高亮 / 差异高亮 |
 * | 通道 | 可见矩阵 / 试听矩阵 |
 * | 试听 | 总开关 / 编辑时试听 / 增益 / 音色 / 复音 |
 * | 预览 | 参数编辑器跟随过滤 / 显示 MIDI 层 |
 *
 * # 为什么"试听"并进来了
 *
 * 试听参数曾经分居两个对话框：增益 / 音色 / 复音 / 通道在一个，试听开关 / 绘制 /
 * 拖动在另一个，而**通道矩阵出现了两次**。一个子系统两个表面，用户要在两个窗口
 * 之间拼出一份完整的"试听现在是什么"。合成一节之后，通道矩阵只出现在"通道"节，
 * 试听节只留"响不响、多响、什么音色"。
 *
 * # 为什么没有「确定 / 取消」
 *
 * 这些全是**视图偏好**，不是一次编辑事务：每次改动立刻生效、立刻记住（`patchSettings`
 * 内含 `persistUiSettings`）。草稿在这里只会制造"对话框里的值和实际值不一致"的窗口。
 *
 * # 为什么 `initialSection` 是入参而不是内部 state
 *
 * 工具条的扬声器右键要直接落到"试听"节。跳转目标是**打开这个对话框的人**知道的
 * 事实，不是对话框自己的状态 —— 写成 state 之后，"同一个入口第二次打开不跳转"
 * 会变成一条要靠 effect 补的补丁。
 */
import React from "react";

import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm, AppFormSection, AppSwitchRow } from "../../../ui/Field";
import { AppNumberField, AppSelect } from "../../../ui";
import type { MidiChannelTheme } from "../../../features/midiEditor/channelIdentity";
import type { MidiPreviewSettings } from "../../../features/midiEditor/types";
import { MidiChannelMatrix } from "./MidiChannelMatrix";
import { MIDI_CHANNEL_ALL, toggleChannelBit } from "../../../features/midiEditor/channels";
import {
    isTimeUnit,
    MIDI_GRID_SIZE_CHOICES,
    MIDI_NOTE_LABELS,
    type MidiEditorSettings,
    type MidiNoteLabels,
} from "../../../features/midiEditor/settings";
import {
    MIDI_NOTE_COLOR_MODES,
    normalizeNoteColorMode,
    noteColorModeLabelKey,
} from "../../../features/midiEditor/noteColor";
import { midiChannelOptions } from "../../../features/midiEditor/channels";
import { DEFAULT_MIDI_AUDITION_SETTINGS } from "../../../features/midiEditor/audition";
import { clampNoteVelocity } from "../../../features/midiEditor/clamps";
import { formatKeybinding, isNoneBinding } from "../../../features/keybindings/keybindingsSlice";
import type { Keybinding } from "../../../features/keybindings/types";
import type { MidiSettingsSection } from "./midiDialogs";
import type { MidiText } from "./midiTransformScope";

export interface MidiSettingsDialogProps extends MidiText {
    /** 免吸附修饰键的主绑定（`modifier.noteNoSnap`）：这里只用来**解释**它。 */
    readonly snapModifierKeybinding: Keybinding;
    readonly settings: MidiEditorSettings;
    /**
     * 试听设置（`null` = 还没有快照）。
     *
     * 【为什么设置对话框要它】"可见通道"与"试听通道"是同一个 16 位矩阵的两种
     * 语义。放在同一份对话框里，"隐藏 ≠ 静音"才有地方讲。
     */
    readonly preview: MidiPreviewSettings | null;
    readonly applyPreview: (draft: MidiPreviewSettings) => void;
    readonly channelTheme: MidiChannelTheme;
    readonly patchSettings: (patch: Partial<MidiEditorSettings>) => void;
    readonly scaleHighlightAlways: boolean;
    readonly toggleScaleHighlight: () => void;
    /** 参数编辑器是否绘制 MIDI 背景层（跨面板视图设置）。 */
    readonly showMidiLayer: boolean;
    readonly onToggleMidiLayer: () => void;
    /** 打开时滚到哪一节（扬声器右键 = `audition`）。 */
    readonly initialSection?: MidiSettingsSection;
    readonly onClose: () => void;
}

/** 标签下拉的四个选项（值 = 字段值，文案 = 词典键）。 */
const NOTE_LABEL_TEXT: Record<MidiNoteLabels, string> = {
    none: "midi_note_labels_none",
    channel: "midi_note_labels_channel",
    length: "midi_note_labels_length",
    both: "midi_note_labels_both",
};

export function MidiSettingsDialog({
    snapModifierKeybinding,
    settings,
    preview,
    applyPreview,
    channelTheme,
    patchSettings,
    scaleHighlightAlways,
    toggleScaleHighlight,
    showMidiLayer,
    onToggleMidiLayer,
    initialSection,
    onClose,
    t,
    tVars,
}: MidiSettingsDialogProps) {
    const gridOptions = MIDI_GRID_SIZE_CHOICES.map((value) => ({ value, label: value }));
    /*
     * 没有绑定就**不写**这句话。"按住 — 临时翻转吸附"不是说明，是一条错话；
     * 而"没有绑定"本身是用户在快捷键设置里做的选择，不需要在这里再劝一次。
     */
    const snapModifierLabel = isNoneBinding(snapModifierKeybinding)
        ? ""
        : formatKeybinding(snapModifierKeybinding, "");

    /*
     * 跳到 `initialSection`：滚到它、把焦点放在它的第一个控件上。
     *
     * 【为什么是回调 ref 而不是 useEffect】Radix 的 Dialog 在**挂载之后**才把内容
     * 放进 portal，因此第一次 effect 跑的时候这棵子树还不存在（`ref.current` 是
     * null）。回调 ref 在节点真正接上的那一刻触发，与"什么时候渲染"无关。
     *
     * 【为什么用 `querySelector` 而不是六个 ref】节是**数据**（节名进联合载荷），
     * 六个 ref 会让"再加一节"变成两处改动。选择器读的是同一份 `data-hs-*`，
     * 而那正是门禁用来枚举节的属性 —— 跳转目标与门禁目标因此永远是同一个。
     */
    const focusSectionRef = React.useCallback(
        (node: HTMLDivElement | null) => {
            if (!node || !initialSection) return;
            const section = node.querySelector(
                '[data-hs-midi-settings-section="' + initialSection + '"]',
            );
            if (!(section instanceof HTMLElement)) return;
            // jsdom 没有 scrollIntoView：判据是"跳过去"，不是"调用它"。
            if (typeof section.scrollIntoView === "function") {
                section.scrollIntoView({ block: "start" });
            }
            const focusable = section.querySelector<HTMLElement>(
                'button, [role="switch"], input, select, [tabindex]:not([tabindex="-1"])',
            );
            /*
             * 【为什么焦点要延后一帧】Radix 的 Dialog 会做一次自己的焦点管理
             * （FocusScope），同步调用的 `focus()` 会被它随后覆盖 —— 用户看到的
             * 焦点仍然停在对话框的第一个控件上，而不是他要求的那一节。
             */
            window.setTimeout(() => focusable?.focus(), 0);
        },
        [initialSection],
    );

    /** 试听参数的一次补丁（没有快照时整节不可用）。 */
    const patchPreview = React.useCallback(
        (delta: Partial<MidiPreviewSettings>) => {
            if (!preview) return;
            applyPreview({ ...preview, ...delta });
        },
        [applyPreview, preview],
    );

    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_settings")}
            size="md"
            actions={[{ id: "close", label: t("close"), onClick: onClose }]}
        >
            <div ref={focusSectionRef}>
                <AppForm>
                    <div data-hs-midi-settings-section="notes">
                        <AppFormSection title={t("midi_settings_section_notes")}>
                            <div className="grid grid-cols-2 gap-3">
                                <AppField label={t("midi_settings_velocity")}>
                                    <AppNumberField
                                        value={settings.defaultVelocity}
                                        unit="integer"
                                        min={0}
                                        max={127}
                                        onCommit={(value) =>
                                            patchSettings({
                                                defaultVelocity: clampNoteVelocity(value),
                                            })
                                        }
                                    />
                                </AppField>
                                <AppField label={t("midi_settings_channel")}>
                                    <AppSelect
                                        value={String(settings.defaultChannel)}
                                        onValueChange={(value) =>
                                            patchSettings({ defaultChannel: Number(value) })
                                        }
                                        options={midiChannelOptions()}
                                    />
                                </AppField>
                            </div>
                            <AppField label={t("midi_settings_note_length")}>
                                <AppSelect
                                    value={settings.noteLength}
                                    onValueChange={(value) =>
                                        patchSettings({
                                            noteLength:
                                                value as (typeof MIDI_GRID_SIZE_CHOICES)[number],
                                        })
                                    }
                                    options={gridOptions}
                                />
                            </AppField>
                            {/*
                             * 着色模式（F-06）：一块像素只能有一种含义，因此它是**单选**
                             * 而不是三个开关。默认「通道」= 既有的身份编码。
                             */}
                            <AppField label={t("midi_color_mode")}>
                                <AppSelect
                                    value={settings.noteColorMode}
                                    onValueChange={(value) =>
                                        patchSettings({
                                            noteColorMode: normalizeNoteColorMode(value),
                                        })
                                    }
                                    options={MIDI_NOTE_COLOR_MODES.map((mode) => ({
                                        value: mode,
                                        label: t(noteColorModeLabelKey(mode)),
                                    }))}
                                />
                            </AppField>
                            {/*
                             * 标签：一个下拉取代两个开关（见 `MidiEditorSettings.noteLabels`）。
                             */}
                            <AppField label={t("midi_settings_note_labels")}>
                                <AppSelect
                                    value={settings.noteLabels}
                                    onValueChange={(value) => {
                                        if (
                                            !(MIDI_NOTE_LABELS as readonly string[]).includes(value)
                                        )
                                            return;
                                        patchSettings({ noteLabels: value as MidiNoteLabels });
                                    }}
                                    options={MIDI_NOTE_LABELS.map((value) => ({
                                        value,
                                        label: t(NOTE_LABEL_TEXT[value] as never),
                                    }))}
                                />
                            </AppField>
                        </AppFormSection>
                    </div>

                    <div data-hs-midi-settings-section="grid">
                        <AppFormSection title={t("midi_settings_section_grid")}>
                            <AppSwitchRow
                                label={t("midi_settings_follow_grid")}
                                checked={settings.followArrangeGrid}
                                onCheckedChange={(checked) =>
                                    patchSettings({ followArrangeGrid: checked })
                                }
                            />
                            <div className="grid grid-cols-2 gap-3">
                                <AppSwitchRow
                                    label={t("midi_snap_target_grid")}
                                    checked={settings.snapTargets.grid}
                                    onCheckedChange={(checked) =>
                                        patchSettings({
                                            snapTargets: {
                                                ...settings.snapTargets,
                                                grid: checked,
                                            },
                                        })
                                    }
                                />
                                <AppSwitchRow
                                    label={t("midi_snap_target_content_end")}
                                    checked={settings.snapTargets.contentEnd}
                                    onCheckedChange={(checked) =>
                                        patchSettings({
                                            snapTargets: {
                                                ...settings.snapTargets,
                                                contentEnd: checked,
                                            },
                                        })
                                    }
                                />
                                <AppSwitchRow
                                    label={t("midi_snap_target_playhead")}
                                    checked={settings.snapTargets.playhead}
                                    onCheckedChange={(checked) =>
                                        patchSettings({
                                            snapTargets: {
                                                ...settings.snapTargets,
                                                playhead: checked,
                                            },
                                        })
                                    }
                                />
                                <AppSwitchRow
                                    label={t("midi_snap_target_note")}
                                    checked={settings.snapTargets.note}
                                    onCheckedChange={(checked) =>
                                        patchSettings({
                                            snapTargets: {
                                                ...settings.snapTargets,
                                                note: checked,
                                            },
                                        })
                                    }
                                />
                            </div>
                            <div className="grid grid-cols-2 gap-3">
                                <AppSwitchRow
                                    label={t("midi_settings_swing")}
                                    checked={settings.swingEnabled}
                                    onCheckedChange={(checked) =>
                                        patchSettings({ swingEnabled: checked })
                                    }
                                />
                                <AppField label={t("midi_settings_swing_percent")}>
                                    <AppNumberField
                                        value={settings.swingPercent}
                                        unit="percent"
                                        min={0}
                                        max={100}
                                        disabled={!settings.swingEnabled}
                                        onCommit={(value) =>
                                            patchSettings({
                                                swingPercent: Math.max(0, Math.min(100, value)),
                                            })
                                        }
                                    />
                                </AppField>
                            </div>
                            {/*
                             * 免吸附修饰键的说明**只在这里**说一次（见 MidiSnapMenu 头注）。
                             * 工具条是"每天用"的地方，这里是"学一次"的地方。
                             */}
                            {snapModifierLabel ? (
                                <p
                                    className="hs-type-caption"
                                    data-hs-midi-snap-modifier-hint={snapModifierLabel}
                                >
                                    {tVars("midi_settings_snap_modifier", {
                                        key: snapModifierLabel,
                                    })}
                                </p>
                            ) : null}
                        </AppFormSection>
                    </div>

                    <div data-hs-midi-settings-section="display">
                        <AppFormSection title={t("midi_settings_section_display")}>
                            {/*
                             * 标尺单位：卷帘自己的一个设置（不是工程的 primaryTimeUnit）。
                             * 默认"小节.拍" —— 网格是音乐时值，刻度就该是音乐时值。
                             */}
                            <AppField label={t("midi_ruler_unit")}>
                                <AppSelect
                                    value={settings.rulerUnit}
                                    ariaLabel={t("midi_ruler_unit")}
                                    onValueChange={(value) =>
                                        patchSettings({
                                            rulerUnit: isTimeUnit(value)
                                                ? value
                                                : settings.rulerUnit,
                                        })
                                    }
                                    options={[
                                        { value: "barBeats", label: t("time_unit_bar_beats") },
                                        {
                                            value: "barDivisions",
                                            label: t("time_unit_bar_divisions"),
                                        },
                                        { value: "seconds", label: t("time_unit_seconds") },
                                        { value: "clock", label: t("time_unit_clock") },
                                    ]}
                                />
                            </AppField>
                            <AppSwitchRow
                                label={t("midi_scale_snap")}
                                checked={settings.scaleSnap}
                                onCheckedChange={(checked) => patchSettings({ scaleSnap: checked })}
                            />
                            <AppSwitchRow
                                label={t("midi_scale_highlight")}
                                checked={scaleHighlightAlways}
                                onCheckedChange={() => toggleScaleHighlight()}
                            />
                            {/*
                             * 差异高亮（F-07）。「显示鬼影」不在这里：它在工具条上有一个
                             * 常驻按钮（同一个字段两个入口只会让人怀疑它们不同步）。
                             */}
                            <AppSwitchRow
                                label={t("midi_settings_take_diff")}
                                checked={settings.highlightTakeDiff}
                                onCheckedChange={(checked) =>
                                    patchSettings({ highlightTakeDiff: checked })
                                }
                            />
                        </AppFormSection>
                    </div>

                    {/*
                     * 通道一节（I305）：**一张三列表**。
                     *
                     * 【为什么合成一张】"听 / 看 / 写"是同一个通道的三列，而它们此前分居
                     * 两枚 4×4 矩阵（可见 / 试听）与音符属性的一个下拉（写入通道）。用户要
                     * 回答"这条 take 的通道状态"必须打开三个地方 —— 而三处的"第 13 个是哪
                     * 一位"还可能不一致。
                     *
                     * 【为什么列还是分开的】合成一张表**不**等于合并语义：听仍然只影响响不响，
                     * 看仍然只影响画不画。表只是让它们并排，让"我看不见它，所以它也听不见"
                     * 这条错误推论一眼就能被推翻。
                     */}
                    <div data-hs-midi-settings-section="channels">
                        <AppFormSection title={t("midi_settings_section_channels")}>
                            <MidiChannelMatrix
                                label={t("midi_settings_section_channels")}
                                columns={[
                                    {
                                        key: "audible",
                                        label: t("midi_settings_audible_channels"),
                                        mode: "multi",
                                        value: preview?.channels ?? MIDI_CHANNEL_ALL,
                                        onToggle: (channel) => {
                                            if (!preview) return;
                                            patchPreview({
                                                channels: toggleChannelBit(
                                                    preview.channels,
                                                    channel,
                                                ),
                                            });
                                        },
                                        onAll: () =>
                                            preview && patchPreview({ channels: MIDI_CHANNEL_ALL }),
                                        onNone: () => preview && patchPreview({ channels: 0 }),
                                    },
                                    {
                                        key: "visible",
                                        label: t("midi_settings_visible_channels"),
                                        mode: "multi",
                                        value: settings.visibleChannels,
                                        onToggle: (channel) =>
                                            patchSettings({
                                                visibleChannels: toggleChannelBit(
                                                    settings.visibleChannels,
                                                    channel,
                                                ),
                                            }),
                                        onAll: () =>
                                            patchSettings({ visibleChannels: MIDI_CHANNEL_ALL }),
                                        onNone: () => patchSettings({ visibleChannels: 0 }),
                                    },
                                    {
                                        key: "write",
                                        label: t("midi_settings_channel"),
                                        mode: "single",
                                        value: settings.defaultChannel,
                                        onToggle: (channel) =>
                                            patchSettings({ defaultChannel: channel }),
                                    },
                                ]}
                                t={t}
                                tVars={tVars}
                                theme={channelTheme}
                            />
                            <div className="hs-type-caption">
                                {t("midi_settings_visible_channels_hint")}
                            </div>
                            <div className="hs-type-caption">
                                {t("midi_settings_audible_channels_hint")}
                            </div>
                        </AppFormSection>
                    </div>

                    {/*
                     * 试听一节：**界面反馈**，不是工程监听（见 `useMidiAudition` 头注）。
                     *
                     * 【为什么增益 / 音色 / 复音在这里而不在第二个对话框】它们是"试听听起来
                     * 怎么样"，与"点音符要不要响"是同一件事的五个参数。分成两个窗口之后，
                     * 用户要在两个地方拼出一份完整的试听状态，而通道矩阵还出现了两次。
                     */}
                    <div data-hs-midi-settings-section="audition">
                        <AppFormSection title={t("midi_settings_section_audition")}>
                            {/*
                             * **两个开关**（I306）：监听（工具条扬声器）与试听（这里）。
                             * "编辑时也发声"不是第三个开关 —— 它是**试听的子项**：试听关着
                             * 的时候，"画的时候要不要响"这个问题不存在。
                             */}
                            <AppSwitchRow
                                label={t("midi_settings_audition_enabled")}
                                checked={settings.auditionEnabled}
                                onCheckedChange={(checked) =>
                                    patchSettings({ auditionEnabled: checked })
                                }
                            />
                            {/* 缩进 + 父项关掉时整行灰掉：层级与可用性说的是同一件事。 */}
                            <AppSwitchRow
                                className="pl-4"
                                label={t("midi_settings_audition_while_editing")}
                                checked={settings.auditionWhileEditing}
                                disabled={!settings.auditionEnabled}
                                onCheckedChange={(checked) =>
                                    patchSettings({ auditionWhileEditing: checked })
                                }
                            />
                            <div className="grid grid-cols-2 gap-3">
                                <AppField label={t("midi_preview_gain")}>
                                    <AppNumberField
                                        value={
                                            preview?.gainDb ?? DEFAULT_MIDI_AUDITION_SETTINGS.gainDb
                                        }
                                        unit="gainDb"
                                        disabled={!preview}
                                        onCommit={(value) => patchPreview({ gainDb: value })}
                                    />
                                </AppField>
                                <AppField label={t("midi_preview_polyphony")}>
                                    <AppNumberField
                                        value={
                                            preview?.polyphony ??
                                            DEFAULT_MIDI_AUDITION_SETTINGS.polyphony
                                        }
                                        unit="integer"
                                        disabled={!preview}
                                        onCommit={(value) =>
                                            patchPreview({
                                                polyphony: Math.max(
                                                    1,
                                                    Math.min(64, Math.round(value)),
                                                ),
                                            })
                                        }
                                    />
                                </AppField>
                            </div>
                            <AppField label={t("midi_preview_timbre")}>
                                <AppSelect
                                    value={preview?.timbre ?? DEFAULT_MIDI_AUDITION_SETTINGS.timbre}
                                    disabled={!preview}
                                    onValueChange={(value) =>
                                        patchPreview({
                                            timbre: value as MidiPreviewSettings["timbre"],
                                        })
                                    }
                                    options={[
                                        { value: "soft_sine", label: t("midi_timbre_soft_sine") },
                                        { value: "triangle", label: t("midi_timbre_triangle") },
                                        { value: "saw", label: t("midi_timbre_saw") },
                                    ]}
                                />
                            </AppField>
                        </AppFormSection>
                    </div>

                    {/*
                     * 参数编辑器预览一节。
                     *
                     * 【为什么没有"显示片段"这个下拉了】参数编辑器现在**映射工程里的全部
                     * MIDI 片段**：用户要看的是整段编曲的 MIDI 轮廓，不是当前一条片段的
                     * 孤立轮廓。焦点片段只提高浓度，不再排除其它片段 —— 一个"只看焦点"
                     * 的开关只会让用户以为自己丢了内容。
                     */}
                    <div data-hs-midi-settings-section="preview">
                        <AppFormSection title={t("midi_settings_section_preview")}>
                            <AppSwitchRow
                                label={t("midi_settings_preview_follow_channels")}
                                checked={settings.previewFollowsChannelFilter}
                                onCheckedChange={(checked) =>
                                    patchSettings({ previewFollowsChannelFilter: checked })
                                }
                            />
                            <AppSwitchRow
                                label={t("midi_show_notes_in_param_editor")}
                                checked={showMidiLayer}
                                onCheckedChange={onToggleMidiLayer}
                            />
                        </AppFormSection>
                    </div>

                    {/*
                     * 【为什么没有"控制器行"一节】它此前只有一个"显示行栈"开关 ——
                     * 与工具条上那个按钮**完全重复**。行栈的显隐在工具条按钮 / 溢出菜单；
                     * 行高在行带抓手；行源 / 通道 / 删除在行头菜单。对话框里没有真正
                     * 属于"全局"的行栈设置，因此这一节整个不存在，而不是留一个空壳。
                     */}
                </AppForm>
            </div>
        </AppDialog>
    );
}
