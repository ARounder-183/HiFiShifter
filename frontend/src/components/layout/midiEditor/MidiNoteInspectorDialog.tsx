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
import { toBackendNote, type MidiEditOp, type MidiNote } from "../../../features/midiEditor/types";
import { midiChannelOptions } from "../../../features/midiEditor/channels";
import { applyMidiOpsLocally } from "./midiEditorState";
import { handlesOfIndices, indicesOfHandles } from "./midiNoteIdentity";
import { midiChannelPaint } from "../../../features/midiEditor/channelIdentity";
import type { MidiEditorModel } from "./useMidiEditorModel";

interface Draft {
    note: number;
    startSec: number;
    endSec: number;
    velocity: number;
    releaseVelocity: number;
    channel: number;
    muted: boolean;
}

function toDraft(note: MidiNote): Draft {
    return {
        note: note.note,
        startSec: note.startSec,
        endSec: note.endSec,
        velocity: note.velocity,
        releaseVelocity: note.releaseVelocity,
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

    /*
     * 多选时只开放**逐音符无关**的三个字段（力度 / 通道 / 静音）。
     *
     * 【为什么不是"把第一个音符的值套给全部"】音高与起止时间是逐音符的：把第一枚的
     * 音高刷给整批和弦，等于把和弦压成一个音 —— 那不是编辑，是破坏。
     * 力度 / 通道 / 静音则天然可以整批设定，这也是 DAW 的通行做法。
     *
     * 【为什么仍然只发一条 IPC】N 枚音符 = 一条 update_notes = 一个撤销单元。
     */
    const multi = model.selectedNotes.length > 1;

    const commit = () => {
        if (!draft) {
            close();
            return;
        }
        // 【为什么从选区换下标，而不是按值反查】选区里存的是 handle，模型已经能把它
        // 一次性换成下标；按值反查（findIndex + 值键比较）会在两枚完全相同的音符上
        // 永远返回第一枚 —— 改第二枚会改成第一枚。
        const targets = indicesOfHandles(model.notes, model.selection).map((index) => ({
            index,
            base: model.notes[index]!,
        }));
        if (targets.length === 0) {
            close();
            return;
        }
        const velocity = Math.max(0, Math.min(127, Math.round(draft.velocity)));
        // 释放力度与力度同值域；宿主读不回来时它仍然是"写"，只是不回显。
        const releaseVelocity = Math.max(0, Math.min(127, Math.round(draft.releaseVelocity)));
        const channel = Math.max(0, Math.min(15, Math.round(draft.channel)));
        const startSec = Math.max(0, Math.min(draft.startSec, draft.endSec - 0.001));
        const endSec = Math.max(startSec + 0.001, draft.endSec);
        const pitch = Math.max(0, Math.min(127, Math.round(draft.note)));

        const next: MidiNote[] = targets.map(({ base }) =>
            multi
                ? { ...base, velocity, releaseVelocity, channel, muted: draft.muted }
                : {
                      ...base,
                      note: pitch,
                      startSec,
                      endSec,
                      velocity,
                      releaseVelocity,
                      channel,
                      muted: draft.muted,
                  },
        );
        const ops: MidiEditOp[] = [
            {
                type: "update_notes",
                updates: targets.map((target, at) => ({
                    index: target.index,
                    note: toBackendNote(next[at]!),
                })),
            },
        ];
        // 改完之后这些下标指向的音符已经换了值 ⇒ 必须在**新表**上重算 handle。
        const after = applyMidiOpsLocally(model.notes, ops);
        void model.commitOps(
            ops,
            after
                ? handlesOfIndices(
                      after,
                      targets.map((target) => target.index),
                  )
                : null,
        );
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
                    {multi ? null : (
                        <>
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
                            {/* 起点 / 终点：秒是**编辑**单位，音乐时间是**阅读**单位。 */}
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
                                <div className="text-qt-xs text-qt-text-muted">
                                    {model.readoutPosition(draft.startSec)}
                                </div>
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
                                <div className="text-qt-xs text-qt-text-muted">
                                    {model.readoutPosition(draft.endSec)}
                                </div>
                            </AppField>
                        </>
                    )}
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
                    {/*
                      释放力度与力度放在一起：它们是同一件事的两端（按下 / 抬起）。
                      插件里只写不读，因此下面挂一行说明 —— 否则用户会以为值被吃掉了。
                    */}
                    <AppField label={t("midi_inspector_release_velocity")}>
                        <AppNumberField
                            value={draft.releaseVelocity}
                            unit="integer"
                            min={0}
                            max={127}
                            onCommit={(value) =>
                                setDraft((current) =>
                                    current ? { ...current, releaseVelocity: value } : current,
                                )
                            }
                        />
                        {model.releaseVelocityRoundTrip ? null : (
                            <div className="text-qt-xs text-qt-text-muted">
                                {t("midi_inspector_release_velocity_hint")}
                            </div>
                        )}
                    </AppField>
                    <AppField label={t("midi_inspector_channel")}>
                        {/* 色块 + 通道号：与矩阵、lane 标签**同一份**身份色（§5.5）。 */}
                        <span
                            aria-hidden
                            data-hs-midi-inspector-channel={draft.channel}
                            className="mb-1 inline-block size-2 rounded-[2px]"
                            style={{
                                background: midiChannelPaint(
                                    draft.channel,
                                    model.isDark ? "dark" : "light",
                                ).chip,
                            }}
                        />
                        <AppSelect
                            value={String(draft.channel)}
                            onValueChange={(value) =>
                                setDraft((current) =>
                                    current ? { ...current, channel: Number(value) } : current,
                                )
                            }
                            options={midiChannelOptions()}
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
