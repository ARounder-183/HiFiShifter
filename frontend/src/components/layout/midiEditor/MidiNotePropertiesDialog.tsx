/**
 * 音符属性：**一个对话框**，七枚字段一次提交。
 *
 * # 它取代了检查器的「音符」页
 *
 * 那个页签是常驻右轨 —— 面板里永久少掉 300px 画布，只为了回答"这枚音符是什么"。
 * 而改音高与起止本来就是一次**精确输入**：用户知道要 64，不是要"往右拖一点"。
 * 对话框把这件事收成一次提交，右轨整列消失（D1 / D3）。
 *
 * # 一次提交 = 一个撤销步
 *
 * 检查器是逐字段即时提交：改一个和弦的音高与力度是两次撤销，用户按一次 Ctrl+Z
 * 只退一半。这里七枚字段在同一次 `commitNotes` 里落盘，与"一次操作一个撤销单元"
 * 的既有语义对齐。
 *
 * # 多选时只开放可批量字段
 *
 * 音高与起止是**逐音符**的：把第一枚的值刷给整批和弦不是编辑，是破坏。多选时
 * 这三枚字段禁用并标 `—`。可批量字段（力度 / 释放力度 / 通道 / 静音）在选区内
 * 取值不一致时同样标 `—`，而不是假装整批都是第一枚的值。
 */
import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm, AppFormSection, AppSwitchRow } from "../../../ui/Field";
import { AppNumberField, AppSelect } from "../../../ui";
import type { MidiNote } from "../../../features/midiEditor/types";
import { midiChannelOptions } from "../../../features/midiEditor/channels";
import {
    clampNoteVelocity,
    clampMidiChannel,
    clampPitchValue,
} from "../../../features/midiEditor/clamps";
import { indicesOfHandles, type MidiNoteHandle } from "./midiNoteIdentity";
import type { MidiDialog, MidiNotePropertiesDraft } from "./midiDialogs";
import type { MidiText } from "./midiTransformScope";

/** 对话框需要的全部句柄（由 `MidiDialogHost` 从面板模型里取）。 */
export interface MidiNotePropertiesContext extends MidiText {
    readonly notes: readonly MidiNote[];
    /** 选区（handle 集合）：用来算"这次改哪几枚"。 */
    readonly selection: ReadonlySet<MidiNoteHandle>;
    /** 选中的音符（顺序与 `notes` 一致，用于"混着不同的值"的判据）。 */
    readonly selectedNotes: readonly MidiNote[];
    readonly commitNotes: (next: readonly MidiNote[], indices: readonly number[]) => Promise<void>;
    /** 秒 → 位置读数（标尺那一套，用户已经会读）。 */
    readonly readoutPosition: (sec: number) => string;
    /** 释放力度能不能写回宿主（不能时给一句提示，而不是假装它生效了）。 */
    readonly releaseVelocityRoundTrip: boolean;
}

/** 混合值标记：一个破折号，而不是"第一枚的值"。 */
function MixedMark({ show }: { show: boolean }) {
    if (!show) return null;
    return (
        <span aria-hidden className="hs-type-caption" data-hs-midi-note-properties-mixed>
            —
        </span>
    );
}

/** 一组取值是否完全一致。 */
function allEqual<T>(values: readonly T[]): boolean {
    return values.every((value) => value === values[0]);
}

export function MidiNotePropertiesDialog({
    dialog,
    ctx,
    onPatch,
    onClose,
}: {
    dialog: Extract<MidiDialog, { kind: "noteProperties" }>;
    ctx: MidiNotePropertiesContext;
    onPatch: (next: MidiDialog) => void;
    onClose: () => void;
}) {
    const { t, tVars } = ctx;
    const draft = dialog.draft;
    const targets = indicesOfHandles(ctx.notes, ctx.selection);
    const selected = ctx.selectedNotes;
    const multi = targets.length > 1;

    const update = (patch: Partial<MidiNotePropertiesDraft>) =>
        onPatch({ kind: "noteProperties", draft: { ...draft, ...patch } });

    const apply = () => {
        if (targets.length === 0) {
            onClose();
            return;
        }
        const velocity = clampNoteVelocity(draft.velocity);
        const releaseVelocity = clampNoteVelocity(draft.releaseVelocity);
        const channel = clampMidiChannel(draft.channel);
        const pitch = clampPitchValue(draft.note);
        const target = new Set(targets);
        const next: MidiNote[] = ctx.notes.map((base, index) => {
            if (!target.has(index)) return base;
            if (multi) {
                // 多选：只写可批量字段，音高与起止保持各自的原值。
                return { ...base, velocity, releaseVelocity, channel, muted: draft.muted };
            }
            return {
                ...base,
                note: pitch,
                startSec: draft.startSec,
                endSec: draft.endSec,
                velocity,
                releaseVelocity,
                channel,
                muted: draft.muted,
            };
        });
        void ctx.commitNotes(next, targets);
        onClose();
    };

    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_note_properties_title")}
            size="md"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: onClose },
                { id: "apply", label: t("ok"), intent: "primary", onClick: apply },
            ]}
        >
            <AppForm labelWidth="md" booleanRow="aligned">
                <AppFormSection title={t("midi_note_properties_section_pitch_time")}>
                    <AppField
                        label={t("common_pitch")}
                        hint={multi ? <MixedMark show /> : undefined}
                    >
                        <AppNumberField
                            value={draft.note}
                            unit="semitone"
                            min={0}
                            max={127}
                            disabled={multi}
                            onCommit={(value) => update({ note: value })}
                        />
                    </AppField>
                    <AppField
                        label={t("midi_note_start")}
                        hint={ctx.readoutPosition(draft.startSec)}
                    >
                        <AppNumberField
                            value={draft.startSec}
                            unit="seconds"
                            disabled={multi}
                            onCommit={(value) => update({ startSec: value })}
                        />
                    </AppField>
                    <AppField label={t("midi_note_end")} hint={ctx.readoutPosition(draft.endSec)}>
                        <AppNumberField
                            value={draft.endSec}
                            unit="seconds"
                            disabled={multi}
                            onCommit={(value) => update({ endSec: value })}
                        />
                    </AppField>
                </AppFormSection>
                <AppFormSection title={t("midi_note_properties_section_velocity_voicing")}>
                    <AppField
                        label={t("midi_note_velocity")}
                        hint={
                            multi && !allEqual(selected.map((note) => note.velocity)) ? (
                                <MixedMark show />
                            ) : undefined
                        }
                    >
                        <AppNumberField
                            value={draft.velocity}
                            unit="integer"
                            min={0}
                            max={127}
                            onCommit={(value) => update({ velocity: value })}
                        />
                    </AppField>
                    <AppField
                        label={t("midi_note_release_velocity")}
                        hint={
                            (multi && !allEqual(selected.map((note) => note.releaseVelocity))) ||
                            !ctx.releaseVelocityRoundTrip ? (
                                <>
                                    {multi &&
                                    !allEqual(selected.map((note) => note.releaseVelocity)) ? (
                                        <MixedMark show />
                                    ) : null}
                                    {!ctx.releaseVelocityRoundTrip ? (
                                        <span className="block">
                                            {t("midi_note_release_velocity_hint")}
                                        </span>
                                    ) : null}
                                </>
                            ) : undefined
                        }
                    >
                        <AppNumberField
                            value={draft.releaseVelocity}
                            unit="integer"
                            min={0}
                            max={127}
                            onCommit={(value) => update({ releaseVelocity: value })}
                        />
                    </AppField>
                    <AppField
                        label={t("midi_note_channel")}
                        hint={
                            multi && !allEqual(selected.map((note) => note.channel)) ? (
                                <MixedMark show />
                            ) : undefined
                        }
                    >
                        <AppSelect
                            value={String(draft.channel)}
                            onValueChange={(value) => update({ channel: Number(value) })}
                            options={midiChannelOptions()}
                            ariaLabel={t("midi_note_channel")}
                        />
                    </AppField>
                    <AppSwitchRow
                        label={t("midi_note_muted")}
                        checked={draft.muted}
                        hint={
                            multi && !allEqual(selected.map((note) => note.muted)) ? (
                                <MixedMark show />
                            ) : undefined
                        }
                        onCheckedChange={(checked) => update({ muted: checked })}
                    />
                </AppFormSection>
                {/* 作用域行：与变换对话框同一条语言 —— 用户要看到"这次改几枚"。 */}
                <div
                    className="hs-type-caption"
                    data-hs-midi-note-properties-scope={targets.length}
                >
                    {tVars("midi_scope_selected", { n: targets.length })}
                </div>
            </AppForm>
        </AppDialog>
    );
}
