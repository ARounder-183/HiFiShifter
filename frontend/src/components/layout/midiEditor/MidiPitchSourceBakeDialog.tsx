/**
 * 提取为独立片段：**把派生行物化**。
 *
 * 三个字段：目标、名称、（只读）摘要。没有第四个 —— 作用域已经由"当前来源规则"
 * 决定了（掩码 + 压平 + 填充），再让用户在这里选一次就会与设置对话框打架。
 */
import React from "react";

import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm } from "../../../ui/Field";
import { AppSelect, AppTextField } from "../../../ui";
import {
    defaultBakeDraft,
    planBake,
    toBakeRequest,
    type MidiBakeContext,
    type MidiBakeDraft,
    type MidiBakeRequestPayload,
    type MidiBakeTarget,
} from "../../../features/midiEditor/pitchSourceBake";
import type { MidiText } from "./midiTransformScope";

export interface MidiPitchSourceBakeDialogProps extends MidiText {
    readonly context: MidiBakeContext;
    readonly clipId: string | null;
    readonly takeId: string | null;
    readonly contentHash: string;
    readonly busy: boolean;
    readonly submit: (request: MidiBakeRequestPayload) => void;
    readonly onClose: () => void;
}

export function MidiPitchSourceBakeDialog({
    context,
    clipId,
    takeId,
    contentHash,
    busy,
    submit,
    onClose,
    t,
    tVars,
}: MidiPitchSourceBakeDialogProps) {
    const [draft, setDraft] = React.useState<MidiBakeDraft>(() => defaultBakeDraft());
    const plan = planBake(draft, context);

    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_pitch_source_bake")}
            size="sm"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: onClose },
                {
                    id: "bake",
                    label: t("midi_pitch_source_bake"),
                    intent: "primary",
                    disabled: busy || plan.error != null || clipId == null,
                    onClick: () => {
                        if (!clipId || plan.error != null) return;
                        submit(toBakeRequest(draft, { clipId, takeId, contentHash, ctx: context }));
                    },
                },
            ]}
        >
            <AppForm>
                <AppField label={t("midi_new_clip_track")}>
                    <AppSelect
                        value={draft.target}
                        onValueChange={(value) =>
                            setDraft((state) => ({ ...state, target: value as MidiBakeTarget }))
                        }
                        options={[
                            { value: "newTrackBelow", label: t("midi_bake_target_below") },
                            { value: "newTrackAbove", label: t("midi_bake_target_above") },
                            { value: "sameTrack", label: t("midi_bake_target_same") },
                        ]}
                    />
                </AppField>
                <AppField label={t("midi_new_clip_name")}>
                    <AppTextField
                        type="text"
                        maxLength={200}
                        value={draft.name}
                        placeholder={context.sourceName}
                        onChange={(event) =>
                            setDraft((state) => ({ ...state, name: event.target.value }))
                        }
                    />
                </AppField>
                <div className="text-qt-xs leading-relaxed text-qt-text-muted">
                    {plan.error
                        ? t("midi_pitch_source_mask_none")
                        : tVars("midi_pitch_source_bake_summary", { notes: plan.notes })}
                </div>
            </AppForm>
        </AppDialog>
    );
}
