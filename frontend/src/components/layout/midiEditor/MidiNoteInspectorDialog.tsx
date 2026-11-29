/**
 * 音符属性对话框。
 *
 * 【为什么从"常驻检查器"改成对话框】旧实现把 4 个裸 `<input type="number">` 与
 * 1 个裸 checkbox 常驻在面板底部，吃掉约 40px 高度，且违反两条设计系统门禁
 * （裸 number 输入是硬失败、裸 checkbox 是规则失效后没人发现的漏网）。改成
 * `AppDialog` + `AppForm` 之后：省 40px、Esc/焦点/快捷键抑制都由壳负责、
 * 数值输入带滚轮与精细调整。
 *
 * 【为什么提交一次只发一个 IPC】对话框里的每一次键入都不写后端；确定时把改动
 * 合成一条 `update_notes`。旧实现 450ms 防抖提交，卸载时 `clearTimeout`
 * —— 用户改完最后一个数字直接关面板，改动静默丢失。
 */

import React from "react";

import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm, AppSwitchRow } from "../../../ui/Field";
import { AppNumberField, AppSelect } from "../../../ui";
import { toBackendNote, type MidiNote } from "../../../features/midiEditor/types";
import { noteId } from "./midiEditorState";
import type { MidiEditorModel } from "./useMidiEditorModel";

interface Draft {
    note: number;
    startSec: number;
    endSec: number;
    velocity: number;
    channel: number;
    muted: boolean;
}

function toDraft(note: MidiNote): Draft {
    return {
        note: note.note,
        startSec: note.startSec,
        endSec: note.endSec,
        velocity: note.velocity,
        channel: note.channel,
        muted: note.muted,
    };
}

export function MidiNoteInspectorDialog({ model }: { model: MidiEditorModel }) {
    const t = model.t;
    const open = model.dialogs.inspector;
    const note = model.selectedNotes[0] ?? null;
    const [draft, setDraft] = React.useState<Draft | null>(null);

    React.useEffect(() => {
        if (!open) return;
        setDraft(note ? toDraft(note) : null);
    }, [open, note]);

    const close = () => model.setDialogs((previous) => ({ ...previous, inspector: false }));

    const commit = () => {
        if (!note || !draft) {
            close();
            return;
        }
        const indices = model.selectedNotes.map((entry) =>
            model.notes.findIndex((candidate) => noteId(candidate) === noteId(entry)),
        );
        const index = indices[0];
        if (index == null || index < 0) {
            close();
            return;
        }
        const startSec = Math.max(0, Math.min(draft.startSec, draft.endSec - 0.001));
        const endSec = Math.max(startSec + 0.001, draft.endSec);
        const next: MidiNote = {
            ...note,
            note: Math.max(0, Math.min(127, Math.round(draft.note))),
            startSec,
            endSec,
            velocity: Math.max(0, Math.min(127, Math.round(draft.velocity))),
            channel: Math.max(0, Math.min(15, Math.round(draft.channel))),
            muted: draft.muted,
        };
        const ops = [
            {
                type: "update_notes" as const,
                updates: [{ index, note: toBackendNote(next) }],
            },
        ];
        void model.commitOps(ops, new Set([noteId(next)]));
        close();
    };

    return (
        <AppDialog
            open={open}
            onOpenChange={(next) => {
                if (!next) close();
            }}
            title={t("midi_note_properties")}
            size="sm"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: close },
                { id: "apply", label: t("ok"), intent: "primary", onClick: commit },
            ]}
        >
            {!draft ? (
                <div className="text-qt-xs text-qt-text-muted">{t("midi_inspector_empty")}</div>
            ) : (
                <AppForm>
                    {model.selectedCount > 1 ? (
                        <div className="text-qt-xs text-qt-text-muted">
                            {model.tVars("midi_inspector_selected", { n: model.selectedCount })}
                        </div>
                    ) : null}
                    <AppField label={t("midi_inspector_note")}>
                        <AppNumberField
                            value={draft.note}
                            unit="semitone"
                            onCommit={(value) =>
                                setDraft((current) =>
                                    current ? { ...current, note: value } : current,
                                )
                            }
                        />
                    </AppField>
                    <AppField label={t("midi_inspector_start")}>
                        <AppNumberField
                            value={draft.startSec}
                            unit="seconds"
                            onCommit={(value) =>
                                setDraft((current) =>
                                    current ? { ...current, startSec: value } : current,
                                )
                            }
                        />
                    </AppField>
                    <AppField label={t("midi_inspector_end")}>
                        <AppNumberField
                            value={draft.endSec}
                            unit="seconds"
                            onCommit={(value) =>
                                setDraft((current) =>
                                    current ? { ...current, endSec: value } : current,
                                )
                            }
                        />
                    </AppField>
                    <AppField label={t("midi_inspector_velocity")}>
                        <AppNumberField
                            value={draft.velocity}
                            unit="integer"
                            onCommit={(value) =>
                                setDraft((current) =>
                                    current ? { ...current, velocity: value } : current,
                                )
                            }
                        />
                    </AppField>
                    <AppField label={t("midi_inspector_channel")}>
                        <AppSelect
                            value={String(draft.channel)}
                            onValueChange={(value) =>
                                setDraft((current) =>
                                    current ? { ...current, channel: Number(value) } : current,
                                )
                            }
                            options={Array.from({ length: 16 }, (_, channel) => ({
                                value: String(channel),
                                label: String(channel + 1),
                            }))}
                        />
                    </AppField>
                    <AppSwitchRow
                        label={t("midi_inspector_muted")}
                        checked={draft.muted}
                        onCheckedChange={(checked) =>
                            setDraft((current) =>
                                current ? { ...current, muted: checked } : current,
                            )
                        }
                    />
                </AppForm>
            )}
        </AppDialog>
    );
}
