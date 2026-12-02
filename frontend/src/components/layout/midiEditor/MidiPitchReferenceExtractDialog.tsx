/**
 * 从选中的音符 / 通道提取**音高参考片段**（F-11 / M-01 / M-02）。
 *
 * # 为什么是一个对话框而不是菜单里的几条命令
 *
 * "提取"有四个必须由用户决定的事：作用域（选区 / 通道）、输出（合并 / 每通道一条）、
 * 落点（同轨 / 新轨上下）、是否移动源音符。把它们拆成菜单项就是 2×2×3×2 种组合，
 * 而每一种都需要一个名字。一个对话框把这些维度放在同一屏上，用户看得见自己选了
 * 什么，也看得见"将创建 N 条片段"。
 *
 * # 为什么默认"新轨下方 + 复制"
 *
 * 新轨下方：不遮挡源片段、不改源、不制造重叠。复制：提取的默认语义是"派生一份参考"，
 * 删除源音符是一个**破坏性**动作，必须显式勾选（按钮文案也会随之变化）。
 *
 * # 为什么草稿是本地 state
 *
 * 它的默认值依赖"此刻的选区"。放进对话框联合的记忆表（`useMidiDialogs`）会把上一次
 * 的选区带过来 —— 用户这次选了另外三枚音符，打开却看到上一次的通道集合。对话框卸载
 * 即重置，正是这里想要的语义。
 */
import React from "react";

import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm, AppSwitchRow, AppTextField } from "../../../ui/Field";
import { AppSelect } from "../../../ui";
import {
    allowedFlattenModes,
    defaultExtractDraft,
    normalizeExtractDraft,
    planExtract,
    toExtractRequest,
    type MidiExtractContext,
    type MidiExtractRequestPayload,
    type MidiExtractScope,
    type MidiExtractTarget,
    type MidiPitchReferenceExtractDraft,
} from "../../../features/midiEditor/pitchReferenceExtract";
import type { MidiPitchFlatten } from "../../../features/midiEditor/pitchReference";
import type { MidiText } from "./midiTransformScope";

export interface MidiPitchReferenceExtractDialogProps extends MidiText {
    readonly scope: MidiExtractScope;
    readonly context: MidiExtractContext;
    readonly clipId: string;
    readonly takeId: string | null;
    readonly contentHash: string;
    /** 草稿态 / 只读 take：整张对话框只说明"先物化"或"源不可写"。 */
    readonly canExtract: boolean;
    readonly busy: boolean;
    readonly onSubmit: (request: MidiExtractRequestPayload) => void;
    readonly onClose: () => void;
}

/** 压平方式 → 菜单项（Channel(n) 用同一个模板键，与状态片同源）。 */
function flattenOption(mode: MidiPitchFlatten, text: MidiText): { value: string; label: string } {
    if (mode === "highest") {
        return { value: "highest", label: text.t("midi_pitch_reference_highest") };
    }
    if (mode === "lowest") {
        return { value: "lowest", label: text.t("midi_pitch_reference_lowest") };
    }
    return {
        value: "channel-" + String(mode.channel),
        label: text.tVars("midi_pitch_reference_channel", { channel: mode.channel + 1 }),
    };
}

function parseFlatten(value: string, fallback: MidiPitchFlatten): MidiPitchFlatten {
    if (value === "highest" || value === "lowest") return value;
    const match = /^channel-(\d+)$/.exec(value);
    if (!match) return fallback;
    return { channel: Math.max(0, Math.min(15, Number(match[1]))) };
}

export function MidiPitchReferenceExtractDialog({
    scope,
    context,
    clipId,
    takeId,
    contentHash,
    canExtract,
    busy,
    onSubmit,
    onClose,
    t,
    tVars,
}: MidiPitchReferenceExtractDialogProps) {
    const text: MidiText = { t, tVars };
    const [draft, setDraft] = React.useState<MidiPitchReferenceExtractDraft>(() =>
        defaultExtractDraft(context, scope),
    );
    const patch = (next: Partial<MidiPitchReferenceExtractDraft>) =>
        setDraft((previous) => normalizeExtractDraft({ ...previous, ...next }, context));

    const plan = planExtract(draft, context);
    const modes = allowedFlattenModes(draft, context);
    const channelsInTake = React.useMemo(() => {
        const seen = new Set<number>();
        for (const note of context.notes)
            seen.add(Math.max(0, Math.min(15, Math.round(note.channel))));
        return [...seen].sort((left, right) => left - right);
    }, [context.notes]);

    const errorText = plan.error
        ? t(
              plan.error === "midi_extract_invalid_index"
                  ? "midi_extract_invalid_index"
                  : "midi_extract_empty",
          )
        : !canExtract
          ? t("midi_extract_needs_clip")
          : null;
    const canSubmit = canExtract && plan.error == null && !busy;

    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_extract_title")}
            size="md"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: onClose },
                {
                    id: "apply",
                    label: draft.removeFromSource
                        ? t("midi_extract_apply_move")
                        : t("midi_extract_apply"),
                    intent: "primary",
                    disabled: !canSubmit,
                    onClick: () => {
                        if (!canSubmit) return;
                        onSubmit(
                            toExtractRequest(draft, {
                                clipId,
                                takeId,
                                contentHash,
                                ctx: context,
                            }),
                        );
                    },
                },
            ]}
        >
            <AppForm labelWidth="lg">
                <AppField label={t("midi_extract_scope")}>
                    <AppSelect
                        value={draft.scope}
                        onValueChange={(value) => patch({ scope: value as MidiExtractScope })}
                        options={[
                            {
                                value: "selection",
                                label: tVars("midi_extract_scope_selection", {
                                    n: context.indices.length,
                                }),
                            },
                            { value: "channels", label: t("midi_extract_scope_channels") },
                        ]}
                    />
                </AppField>

                {draft.scope === "channels" ? (
                    <AppField label={t("midi_extract_channels")}>
                        {/*
                         * 用 AppSwitchRow（control="checkbox"）而不是裸 <input>：系统默认
                         * 复选框与 Radix 控件的高度差 1px，表单里会看出锯齿（见设计系统门禁）。
                         * 只列 take 里真的出现过的通道 —— 列 16 行是噪音。
                         */}
                        <div className="flex flex-col gap-1">
                            {channelsInTake.map((channel) => {
                                const checked = draft.channels.includes(channel);
                                return (
                                    <AppSwitchRow
                                        key={channel}
                                        control="checkbox"
                                        label={String(channel + 1)}
                                        checked={checked}
                                        onCheckedChange={() =>
                                            patch({
                                                channels: checked
                                                    ? draft.channels.filter(
                                                          (entry) => entry !== channel,
                                                      )
                                                    : [...draft.channels, channel],
                                            })
                                        }
                                    />
                                );
                            })}
                        </div>
                    </AppField>
                ) : null}

                {draft.scope === "channels" ? (
                    <AppSwitchRow
                        label={t("midi_extract_per_channel")}
                        checked={draft.perChannel}
                        onCheckedChange={(checked) => patch({ perChannel: checked })}
                    />
                ) : null}

                <AppField label={t("midi_extract_flatten")}>
                    {modes.length === 0 ? (
                        <div className="text-qt-xs text-qt-text-muted">
                            {t("midi_extract_flatten_fixed")}
                        </div>
                    ) : (
                        <AppSelect
                            value={
                                typeof draft.flatten === "string"
                                    ? draft.flatten
                                    : "channel-" + String(draft.flatten.channel)
                            }
                            onValueChange={(value) =>
                                patch({ flatten: parseFlatten(value, draft.flatten) })
                            }
                            options={modes.map((mode) => flattenOption(mode, text))}
                        />
                    )}
                </AppField>

                <AppSwitchRow
                    label={t("midi_extract_fill_gaps")}
                    checked={draft.fillGaps}
                    onCheckedChange={(checked) => patch({ fillGaps: checked })}
                />

                <AppField label={t("midi_extract_target")}>
                    <AppSelect
                        value={draft.target}
                        onValueChange={(value) => patch({ target: value as MidiExtractTarget })}
                        options={[
                            { value: "newTrackBelow", label: t("midi_extract_target_below") },
                            { value: "newTrackAbove", label: t("midi_extract_target_above") },
                            { value: "sameTrack", label: t("midi_extract_target_same") },
                        ]}
                    />
                </AppField>

                <AppField label={t("midi_extract_name")} hint={t("midi_extract_name_hint")}>
                    <AppTextField
                        type="text"
                        maxLength={200}
                        value={draft.name}
                        placeholder={tVars("midi_extract_name_placeholder", {
                            clip: context.sourceName,
                        })}
                        onChange={(event) => patch({ name: event.target.value })}
                    />
                </AppField>

                <AppSwitchRow
                    label={t("midi_extract_move")}
                    checked={draft.removeFromSource}
                    disabled={!context.canRemoveFromSource}
                    onCheckedChange={(checked) => patch({ removeFromSource: checked })}
                />

                <div
                    data-hs-midi-extract-summary={plan.error ?? "ok"}
                    className="text-qt-xs text-qt-text-muted"
                >
                    {tVars("midi_extract_summary", {
                        clips: plan.clips,
                        tracks: plan.tracks,
                        notes: plan.notes,
                    })}
                </div>
                {errorText ? (
                    <div className="text-qt-xs text-qt-danger-text">{errorText}</div>
                ) : null}
            </AppForm>
        </AppDialog>
    );
}
