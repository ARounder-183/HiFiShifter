/**
 * 音高参考设置：**压平方式**与**填充空隙**。
 *
 * # 为什么需要一个对话框
 *
 * 后端早就有 `MidiFlattenMode`（最高音 / 最低音 / 指定通道），但前端把它当
 * `unknown` 存着、没有任何入口。用户唯一能做的是"整体转成音高参考"，
 * 于是 16 通道鼓组只能得到一条"最高音"折线 —— 那不是他想要的贝斯线。
 *
 * # 为什么不能借用试听通道
 *
 * 试听是**监听状态**：不持久、不进内容哈希、切换 solo 就变。音高参考是**内容**：
 * 它决定 `clip_pitch_data`、参数编辑器曲线、时间轴折线、导出与 ARA 读回。
 * 把两者接在一起，同一份工程在不同监听状态下会显示不同曲线 —— 不可复现。
 *
 * 因此这里的选项显式、可保存、可读回；试听掩码永远不参与压平。
 */
import React from "react";

import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm, AppSwitchRow } from "../../../ui/Field";
import { AppSelect } from "../../../ui";
import {
    DEFAULT_MIDI_PITCH_REFERENCE,
    clampPitchChannel,
    normalizeMidiPitchReference,
    type MidiPitchFlatten,
    type MidiPitchReferenceOptions,
} from "../../../features/midiEditor/pitchReference";
import type { MidiText } from "./midiTransformScope";

/** 下拉里"通道 N"选项的前缀（与压平方式的字面量区分开）。 */
const CHANNEL_PREFIX = "channel:";

/** 把当前压平方式折成下拉值。 */
function flattenToValue(flatten: MidiPitchFlatten): string {
    return typeof flatten === "string" ? flatten : CHANNEL_PREFIX + String(flatten.channel);
}

/** 下拉值 → 压平方式（越界通道夹到 0..15）。 */
function valueToFlatten(value: string): MidiPitchFlatten {
    if (value === "lowest") return "lowest";
    if (value === "highest") return "highest";
    if (value.startsWith(CHANNEL_PREFIX)) {
        return { channel: clampPitchChannel(value.slice(CHANNEL_PREFIX.length)) };
    }
    return "highest";
}

export interface MidiPitchReferenceDialogProps extends MidiText {
    /** 快照里的原始值（`unknown`：宿主可能给任何形态，归一化在这一层做）。 */
    readonly pitchReference: unknown;
    readonly setOptions: (options: MidiPitchReferenceOptions) => void;
    readonly onClose: () => void;
}

export function MidiPitchReferenceDialog({
    pitchReference,
    setOptions,
    onClose,
    t,
    tVars,
}: MidiPitchReferenceDialogProps) {
    const current = React.useMemo(
        () => normalizeMidiPitchReference(pitchReference),
        [pitchReference],
    );
    const [draft, setDraft] = React.useState<MidiPitchReferenceOptions>(
        DEFAULT_MIDI_PITCH_REFERENCE,
    );
    const dirtyRef = React.useRef(false);

    React.useEffect(() => {
        if (dirtyRef.current) return;
        setDraft(current);
    }, [current]);

    const patch = React.useCallback(
        (updater: (value: MidiPitchReferenceOptions) => MidiPitchReferenceOptions) => {
            dirtyRef.current = true;
            setDraft(updater);
        },
        [],
    );

    /** 18 个选项：三种策略 + 16 个通道（通道是"再在通道内取最高音"）。 */
    const options = React.useMemo(() => {
        const base = [
            { value: "highest", label: t("midi_pitch_reference_highest") },
            { value: "lowest", label: t("midi_pitch_reference_lowest") },
        ];
        for (let channel = 0; channel < 16; channel += 1) {
            base.push({
                value: CHANNEL_PREFIX + String(channel),
                label: tVars("midi_pitch_reference_channel", { channel: channel + 1 }),
            });
        }
        return base;
    }, [t, tVars]);

    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_pitch_reference_settings")}
            size="sm"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: onClose },
                {
                    id: "apply",
                    label: t("ok"),
                    intent: "primary",
                    onClick: () => {
                        dirtyRef.current = false;
                        void setOptions(draft);
                        onClose();
                    },
                },
            ]}
        >
            <AppForm>
                <AppField label={t("midi_pitch_reference_flatten")}>
                    <AppSelect
                        value={flattenToValue(draft.flatten)}
                        onValueChange={(value) =>
                            patch((state) => ({ ...state, flatten: valueToFlatten(value) }))
                        }
                        options={options}
                        ariaLabel={t("midi_pitch_reference_flatten")}
                    />
                </AppField>
                <AppSwitchRow
                    label={t("midi_pitch_reference_fill_gaps")}
                    checked={draft.fillGaps}
                    onCheckedChange={(checked) =>
                        patch((state) => ({ ...state, fillGaps: checked }))
                    }
                />
                {/* 只读说明：让"试听不影响曲线"这条语义在用户面前说清楚。 */}
                <div className="text-qt-xs leading-relaxed text-qt-text-muted">
                    {t("midi_pitch_reference_help")}
                </div>
                {/*
                 * 指向"提取"的下一步。
                 *
                 * 【为什么是说明而不是按钮】这个对话框只改**本片段**的角色选项；
                 * 提取要建新片段、还要选作用域与目标轨道。在这里放一个按钮等于把
                 * 两个对话框串成流程，用户中途关掉就得到半个状态。指路即可。
                 */}
                <div className="text-qt-xs leading-relaxed text-qt-text-muted">
                    {t("midi_pitch_reference_help_extract")}
                </div>
            </AppForm>
        </AppDialog>
    );
}
