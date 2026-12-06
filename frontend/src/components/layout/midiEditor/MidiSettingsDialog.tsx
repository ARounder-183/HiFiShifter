/**
 * MIDI 设置对话框：**新音符 + 网格与吸附 + 控制器行**三节。
 *
 * 【为什么必须有】`MidiEditorSettings` 里有多个字段在 UI 上从来没有入口：
 * `noteLength` / `defaultVelocity` / `defaultChannel` / `swingEnabled` /
 * `swingPercent` / `laneHeightPx`。设置项有字段、没入口，等于没有这个设置。
 *
 * 【为什么写一次就落盘】走 `patchSettings`（内含 `persistUiSettings`）。对话框没有
 * 「确定 / 取消」：这些都是**视图偏好**，不是一次编辑事务；每次改动立刻生效、立刻记住。
 *
 * 【为什么不再持有草稿】它改的每一项都是"立即生效的偏好"，草稿在这里只会制造
 * "对话框里的值和实际值不一致"的窗口。
 */
import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm, AppFormSection, AppSwitchRow } from "../../../ui/Field";
import { AppNumberField, AppSelect } from "../../../ui";
import { MIDI_CHANNEL_ALL } from "../../../features/midiEditor/channels";
import type { MidiChannelTheme } from "../../../features/midiEditor/channelIdentity";
import type { MidiPreviewSettings } from "../../../features/midiEditor/types";
import { MidiChannelMatrix } from "./MidiChannelMatrix";
import { MIDI_GRID_SIZE_CHOICES } from "../../../features/midiEditor/settings";
import {
    MIDI_NOTE_COLOR_MODES,
    normalizeNoteColorMode,
    noteColorModeLabelKey,
} from "../../../features/midiEditor/noteColor";
import type { MidiEditorSettings, MidiPreviewScope } from "../../../features/midiEditor/settings";
import { midiChannelOptions } from "../../../features/midiEditor/channels";
import { formatKeybinding, isNoneBinding } from "../../../features/keybindings/keybindingsSlice";
import type { Keybinding } from "../../../features/keybindings/types";
import type { MidiText } from "./midiTransformScope";

export interface MidiSettingsDialogProps extends MidiText {
    /** 免吸附修饰键的主绑定（`modifier.noteNoSnap`）：这里只用来**解释**它。 */
    readonly snapModifierKeybinding: Keybinding;
    readonly settings: MidiEditorSettings;
    /**
     * 试听设置（`null` = 还没有快照）。
     *
     * 【为什么设置对话框要它】"可见通道"与"试听通道"是同一个 16 位矩阵的两种
     * 语义，而它们此前分居两个对话框：一个藏起来就不见了（可见性只在工具条右键
     * 菜单里），一个要再开一个窗口。放在同一节里，"隐藏 ≠ 静音"才有地方讲。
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
    readonly onClose: () => void;
}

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
            <AppForm>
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
                                        defaultVelocity: Math.max(
                                            0,
                                            Math.min(127, Math.round(value)),
                                        ),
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
                    {/* 差异高亮（F-07）：与鬼影是两件事（见 settings 头注）。 */}
                    <AppSwitchRow
                        label={t("midi_settings_take_diff")}
                        checked={settings.highlightTakeDiff}
                        onCheckedChange={(checked) => patchSettings({ highlightTakeDiff: checked })}
                    />
                    <AppSwitchRow
                        label={t("midi_settings_channel_badge")}
                        checked={settings.showChannelBadge}
                        onCheckedChange={(checked) => patchSettings({ showChannelBadge: checked })}
                    />
                    {/*
                     * 着色模式（F-06）：一块像素只能有一种含义，因此它是**单选**而不是
                     * 三个开关。默认「通道」= 既有的身份编码。
                     */}
                    <AppField label={t("midi_color_mode")}>
                        <AppSelect
                            value={settings.noteColorMode}
                            onValueChange={(value) =>
                                patchSettings({ noteColorMode: normalizeNoteColorMode(value) })
                            }
                            options={MIDI_NOTE_COLOR_MODES.map((mode) => ({
                                value: mode,
                                label: t(noteColorModeLabelKey(mode)),
                            }))}
                        />
                    </AppField>
                    {/* 时值标签（F-05）：只在放得下时出现，因此默认开是安全的。 */}
                    <AppSwitchRow
                        label={t("midi_show_note_length")}
                        checked={settings.showNoteLength}
                        onCheckedChange={(checked) => patchSettings({ showNoteLength: checked })}
                    />
                    <AppSwitchRow
                        label={t("midi_settings_audition_enabled")}
                        checked={settings.auditionEnabled}
                        onCheckedChange={(checked) => patchSettings({ auditionEnabled: checked })}
                    />
                    <AppSwitchRow
                        label={t("midi_settings_audition_while_drawing")}
                        checked={settings.auditionWhileDrawing}
                        onCheckedChange={(checked) =>
                            patchSettings({ auditionWhileDrawing: checked })
                        }
                    />
                    <AppSwitchRow
                        label={t("midi_settings_audition_while_dragging")}
                        checked={settings.auditionWhileDragging}
                        onCheckedChange={(checked) =>
                            patchSettings({ auditionWhileDragging: checked })
                        }
                    />
                    <AppField label={t("midi_settings_note_length")}>
                        <AppSelect
                            value={settings.noteLength}
                            onValueChange={(value) =>
                                patchSettings({
                                    noteLength: value as (typeof MIDI_GRID_SIZE_CHOICES)[number],
                                })
                            }
                            options={gridOptions}
                        />
                    </AppField>
                </AppFormSection>

                <AppFormSection title={t("midi_settings_section_grid")}>
                    <AppSwitchRow
                        label={t("midi_settings_follow_grid")}
                        checked={settings.followArrangeGrid}
                        onCheckedChange={(checked) => patchSettings({ followArrangeGrid: checked })}
                    />
                    {/*
                     * 免吸附修饰键的说明**只在这里**说一次（见 MidiSnapMenu 头注）。
                     * 工具条是"每天用"的地方，这里是"学一次"的地方。
                     */}
                    {snapModifierLabel ? (
                        <p
                            className="text-qt-xs text-qt-text-muted"
                            data-hs-midi-snap-modifier-hint={snapModifierLabel}
                        >
                            {tVars("midi_settings_snap_modifier", { key: snapModifierLabel })}
                        </p>
                    ) : null}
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
                    <div className="grid grid-cols-2 gap-3">
                        <AppSwitchRow
                            label={t("midi_settings_swing")}
                            checked={settings.swingEnabled}
                            onCheckedChange={(checked) => patchSettings({ swingEnabled: checked })}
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
                </AppFormSection>

                {/*
                 * 吸附**目标**一节（M-02）。
                 *
                 * 【为什么网格之外还要有目标】网格只回答"最近的音乐位置"。把音符拖到
                 * 片段末端时，用户要的是"到了"，而不是"顶住了"—— 那是一次吸附，落点
                 * 不在格上。
                 *
                 * 【为什么默认只开前两项】音符吸附在密集处会"到处吸"：用户想挪半格，
                 * 结果吸到了隔壁音符的尾巴。它存在，但默认关。
                 */}
                <AppFormSection title={t("midi_snap_targets")}>
                    <div className="grid grid-cols-2 gap-3">
                        <AppSwitchRow
                            label={t("midi_snap_target_grid")}
                            checked={settings.snapTargets.grid}
                            onCheckedChange={(checked) =>
                                patchSettings({
                                    snapTargets: { ...settings.snapTargets, grid: checked },
                                })
                            }
                        />
                        <AppSwitchRow
                            label={t("midi_snap_target_item")}
                            checked={settings.snapTargets.item}
                            onCheckedChange={(checked) =>
                                patchSettings({
                                    snapTargets: { ...settings.snapTargets, item: checked },
                                })
                            }
                        />
                        <AppSwitchRow
                            label={t("midi_snap_target_playhead")}
                            checked={settings.snapTargets.playhead}
                            onCheckedChange={(checked) =>
                                patchSettings({
                                    snapTargets: { ...settings.snapTargets, playhead: checked },
                                })
                            }
                        />
                        <AppSwitchRow
                            label={t("midi_snap_target_note")}
                            checked={settings.snapTargets.note}
                            onCheckedChange={(checked) =>
                                patchSettings({
                                    snapTargets: { ...settings.snapTargets, note: checked },
                                })
                            }
                        />
                    </div>
                </AppFormSection>

                {/*
                 * 通道一节（D-12 / S-08）：可见性与试听各一枚矩阵。
                 *
                 * 【为什么两枚而不是一枚】它们是**两件事**：隐藏只影响画什么，试听只影响
                 * 听什么。合成一枚会造出"我看不见它，所以它也听不见"这条错误推论 ——
                 * 而这正是用户最常问的那个问题。
                 */}
                <AppFormSection title={t("midi_settings_section_channels")}>
                    <AppField
                        label={t("midi_settings_visible_channels")}
                        hint={t("midi_settings_visible_channels_hint")}
                    >
                        <MidiChannelMatrix
                            label={t("midi_settings_visible_channels")}
                            value={settings.visibleChannels}
                            onPatch={(updater) =>
                                patchSettings({
                                    visibleChannels:
                                        updater(settings.visibleChannels) & MIDI_CHANNEL_ALL,
                                })
                            }
                            t={t}
                            tVars={tVars}
                            theme={channelTheme}
                        />
                    </AppField>
                    {preview ? (
                        <AppField
                            label={t("midi_settings_audible_channels")}
                            hint={t("midi_settings_audible_channels_hint")}
                        >
                            <MidiChannelMatrix
                                label={t("midi_settings_audible_channels")}
                                value={preview.channels}
                                onPatch={(updater) =>
                                    applyPreview({
                                        ...preview,
                                        channels: updater(preview.channels) & MIDI_CHANNEL_ALL,
                                    })
                                }
                                t={t}
                                tVars={tVars}
                                theme={channelTheme}
                            />
                        </AppField>
                    ) : null}
                </AppFormSection>

                {/*
                 * 参数编辑器预览一节（D-13 / N-01）。
                 *
                 * 【为什么紧跟在通道一节之后】这一节的两项都在回答"参数编辑器的背景层
                 * 画什么"：作用域决定画**哪些片段**，跟随开关决定通道掩码要不要**跟过来**。
                 * 后者离开"可见通道"就没有上下文，所以不能挪到别处。
                 */}
                <AppFormSection title={t("midi_settings_section_preview")}>
                    <AppField
                        label={t("midi_settings_preview_scope")}
                        hint={t("midi_settings_preview_scope_hint")}
                    >
                        <AppSelect
                            value={settings.previewScope}
                            onValueChange={(value) =>
                                patchSettings({ previewScope: value as MidiPreviewScope })
                            }
                            options={[
                                {
                                    value: "focused",
                                    label: t("midi_settings_preview_scope_focused"),
                                },
                                {
                                    value: "track",
                                    label: t("midi_settings_preview_scope_track"),
                                },
                            ]}
                        />
                    </AppField>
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

                <AppFormSection title={t("midi_settings_section_lane")}>
                    {/*
                     * 【为什么这里没有"行高"】行高是**每一条** lane 的属性，而且
                     * 最高频的调法是直接拖它左列顶边的那条手柄（见 MidiLaneLabel）。
                     * 在对话框里再放一个"行高"数字框，等于给同一件事造第二个入口，
                     * 而它只能改"某一条"——对话框却不知道用户指的是哪一条。
                     */}
                    <div className="grid grid-cols-2 gap-3">
                        <AppSwitchRow
                            label={t("midi_settings_lane_visible")}
                            checked={settings.laneVisible}
                            onCheckedChange={(checked) => patchSettings({ laneVisible: checked })}
                        />
                    </div>
                </AppFormSection>
            </AppForm>
        </AppDialog>
    );
}
