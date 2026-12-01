/**
 * 音符检查器：**右侧非模态浮层**。
 *
 * # 为什么不是 AppDialog
 *
 * 模态对话框会挡住卷帘、抢走焦点，并且"改一个值 → 确定 → 再改一个"把一次连续
 * 调整拆成多次开关。检查器的职责是"看着画布改属性"：它必须与卷帘同时可见、
 * 同时可操作。因此这里是一个 absolute 浮层，没有遮罩、没有焦点陷阱。
 *
 * # 提交语义
 *
 * 每个字段在 blur / Enter 时提交一次（AppNumberField 的 onCommit），一次提交
 * 只发一条 update_notes = 一个撤销单元。Esc 关闭浮层且**不提交当前未 blur 的
 * 输入**；关闭按钮同理。选中变化时草稿按新音符重建。
 *
 * # 多选
 *
 * 只开放力度 / 通道 / 静音三个逐音符无关的字段。音高与起止时间是逐音符的，
 * 把第一枚的值刷给整批和弦不是编辑，是破坏。
 */
import React from "react";

import { AppButton } from "../../../ui";
import { AppField, AppForm, AppSwitchRow } from "../../../ui/Field";
import { AppNumberField, AppSelect } from "../../../ui";
import { ChevronDownIcon, ChevronUpIcon, Cross2Icon } from "@radix-ui/react-icons";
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
    const [collapsed, setCollapsed] = React.useState(false);

    React.useEffect(() => {
        if (!open) return;
        setDraft(note ? toDraft(note) : null);
    }, [open, note]);

    const close = React.useCallback(
        () => model.setDialogs((previous) => ({ ...previous, inspector: false })),
        [model],
    );

    /*
     * Esc 是**浮层级**快捷键，不是输入框级：用户可能刚点过卷帘，焦点不在面板里。
     * 捕获阶段拦一次，保证"打开检查器时按 Esc 先关它"，而不是先被全局"取消选择"
     * 吃掉。焦点在字段里时同一条监听也会命中，因此不需要两套。
     */
    React.useEffect(() => {
        if (!open) return;
        const onKeyDown = (event: KeyboardEvent) => {
            if (event.key !== "Escape") return;
            event.preventDefault();
            event.stopPropagation();
            close();
        };
        window.addEventListener("keydown", onKeyDown, true);
        return () => window.removeEventListener("keydown", onKeyDown, true);
    }, [close, open]);

    /*
     * 一次字段提交 = 一条 update_notes。
     *
     * 【为什么在这里把值夹紧】AppNumberField 只保证"数字"，不保证音高 / 力度 /
     * 通道的值域；夹紧必须在写后端之前做，否则宿主会收到越界音符。
     */
    const commitDraft = (nextDraft: Draft) => {
        const targets = indicesOfHandles(model.notes, model.selection).map((index) => ({
            index,
            base: model.notes[index]!,
        }));
        if (targets.length === 0) return;
        const multi = model.selectedNotes.length > 1;
        const velocity = Math.max(0, Math.min(127, Math.round(nextDraft.velocity)));
        const releaseVelocity = Math.max(0, Math.min(127, Math.round(nextDraft.releaseVelocity)));
        const channel = Math.max(0, Math.min(15, Math.round(nextDraft.channel)));
        const startSec = Math.max(0, Math.min(nextDraft.startSec, nextDraft.endSec - 0.001));
        const endSec = Math.max(startSec + 0.001, nextDraft.endSec);
        const pitch = Math.max(0, Math.min(127, Math.round(nextDraft.note)));

        const next: MidiNote[] = targets.map(({ base }) =>
            multi
                ? { ...base, velocity, releaseVelocity, channel, muted: nextDraft.muted }
                : {
                      ...base,
                      note: pitch,
                      startSec,
                      endSec,
                      velocity,
                      releaseVelocity,
                      channel,
                      muted: nextDraft.muted,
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
    };

    const update = (patch: Partial<Draft>) => {
        if (!draft) return;
        const next = { ...draft, ...patch };
        setDraft(next);
        commitDraft(next);
    };

    if (!open) return null;

    const multi = model.selectedNotes.length > 1;
    const channelColor = draft
        ? midiChannelPaint(draft.channel, model.isDark ? "dark" : "light").chip
        : "transparent";

    return (
        <div
            data-hs-midi-inspector
            role="region"
            aria-label={t("midi_note_properties")}
            className="absolute top-14 right-3 z-30 flex w-[300px] flex-col overflow-hidden rounded border border-qt-border bg-qt-panel shadow-lg"
            onKeyDownCapture={(event) => {
                if (event.key !== "Escape") return;
                event.stopPropagation();
                event.preventDefault();
                close();
            }}
        >
            <div className="flex items-center gap-2 border-b border-qt-border px-3 py-2">
                <div className="min-w-0 flex-1 truncate text-qt-sm font-medium text-qt-text">
                    {t("midi_note_properties")}
                </div>
                {model.selectedCount > 1 ? (
                    <div className="shrink-0 text-qt-xs text-qt-text-muted">
                        {model.tVars("midi_inspector_selected", { n: model.selectedCount })}
                    </div>
                ) : null}
                <AppButton
                    size="sm"
                    intent="subtle"
                    aria-label={
                        collapsed ? t("midi_inspector_expand") : t("midi_inspector_collapse")
                    }
                    onClick={() => setCollapsed((value) => !value)}
                >
                    {collapsed ? <ChevronDownIcon /> : <ChevronUpIcon />}
                </AppButton>
                <AppButton size="sm" intent="subtle" aria-label={t("close")} onClick={close}>
                    <Cross2Icon />
                </AppButton>
            </div>
            {/*
             * 字段列表会在 300px 宽的面板里滚动。用 `hs-scroll-gutter-flush` 而不是
             * `hs-scroll-gutter`：面板本来就有 `px-3` 的右侧留白，只预留槽位即可，
             * 再叠 padding 会让输入框比标题栏窄一截。
             */}
            {collapsed ? null : (
                <div className="hs-scroll-gutter-flush max-h-[60vh] overflow-y-auto px-3 py-2">
                    {!draft ? (
                        <div className="text-qt-xs text-qt-text-muted">
                            {t("midi_inspector_empty")}
                        </div>
                    ) : (
                        <AppForm>
                            {multi ? null : (
                                <>
                                    <AppField label={t("midi_inspector_note")}>
                                        <AppNumberField
                                            value={draft.note}
                                            unit="semitone"
                                            onCommit={(value) => update({ note: value })}
                                        />
                                    </AppField>
                                    <AppField label={t("midi_inspector_start")}>
                                        <AppNumberField
                                            value={draft.startSec}
                                            unit="seconds"
                                            onCommit={(value) => update({ startSec: value })}
                                        />
                                        <div className="text-qt-xs text-qt-text-muted">
                                            {model.readoutPosition(draft.startSec)}
                                        </div>
                                    </AppField>
                                    <AppField label={t("midi_inspector_end")}>
                                        <AppNumberField
                                            value={draft.endSec}
                                            unit="seconds"
                                            onCommit={(value) => update({ endSec: value })}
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
                                    onCommit={(value) => update({ velocity: value })}
                                />
                            </AppField>
                            <AppField label={t("midi_inspector_release_velocity")}>
                                <AppNumberField
                                    value={draft.releaseVelocity}
                                    unit="integer"
                                    min={0}
                                    max={127}
                                    onCommit={(value) => update({ releaseVelocity: value })}
                                />
                                {model.releaseVelocityRoundTrip ? null : (
                                    <div className="text-qt-xs text-qt-text-muted">
                                        {t("midi_inspector_release_velocity_hint")}
                                    </div>
                                )}
                            </AppField>
                            <AppField label={t("midi_inspector_channel")}>
                                <span
                                    aria-hidden
                                    data-hs-midi-inspector-channel={draft.channel}
                                    className="mb-1 inline-block size-2 rounded-[2px]"
                                    style={{ background: channelColor }}
                                />
                                <AppSelect
                                    value={String(draft.channel)}
                                    onValueChange={(value) => update({ channel: Number(value) })}
                                    options={midiChannelOptions()}
                                />
                            </AppField>
                            <AppSwitchRow
                                label={t("midi_inspector_muted")}
                                checked={draft.muted}
                                onCheckedChange={(checked) => update({ muted: checked })}
                            />
                        </AppForm>
                    )}
                </div>
            )}
        </div>
    );
}
