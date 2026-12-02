/**
 * 音符检查器：**卷帘内的右轨**（不是浮层，也不是对话框）。
 *
 * # 为什么是右轨而不是浮层
 *
 * 模态对话框会挡住卷帘、抢走焦点，并且"改一个值 → 确定 → 再改一个"把一次连续
 * 调整拆成多次开关。检查器的职责是"看着画布改属性"：它必须与卷帘同时可见、
 * 同时可操作。因此它是卷帘盒子里的一个 `absolute inset-y-0 right-0` 面板 ——
 * 没有遮罩、没有焦点陷阱。
 *
 * # 为什么必须绑定**卷帘盒子**而不是视口
 *
 * 旧实现用 `absolute top-14 right-3` + `max-h-[60vh]`：`60vh` 是**视口**高度的比例，
 * 不是面板高度。面板只有 220px 高时，浮层会溢出到面板之外，压在时间轴上；而且
 * 它恰好绕过了设计系统里"禁止有界滚动盒"那条门禁（正则只匹配 `max-h-[<数字>px]`）。
 * 现在它 `inset-y-0` 绑定卷帘盒子、`min-h-0 flex-1 overflow-y-auto` 参与 flex 布局，
 * 因此**永不溢出**，而且只有一条滚动条。
 *
 * # 它是覆盖，不是挤压
 *
 * 挤压会改变卷帘的布局高度，进而改变"用户看到几行"—— 那是一件与 `topPitch` 有关的
 * 事（见视口内核）。覆盖 300px 的右缘是可接受的代价：它是 opt-in，关闭后零占用。
 *
 * # 提交语义
 *
 * 每个字段在 blur / Enter 时提交一次（AppNumberField 的 onCommit），一次提交
 * 只发一条 update_notes = 一个撤销单元。Esc 经层栈关闭（见 `midiLayerStack`）。
 *
 * # 多选
 *
 * 只开放力度 / 释放力度 / 通道 / 静音这些可批量字段。音高与起止时间是逐音符的，
 * 把第一枚的值刷给整批和弦不是编辑，是破坏 —— 因此多选时它们**禁用**并标 `—`。
 * 可批量字段在选区内取值不一致时同样标 `—`，而不是假装整批都是第一枚的值。
 */
import React from "react";

import { AppButton } from "../../../ui";
import { AppField, AppForm, AppSwitchRow } from "../../../ui/Field";
import { AppNumberField, AppSelect } from "../../../ui";
import { Cross2Icon } from "@radix-ui/react-icons";
import { toBackendNote, type MidiEditOp, type MidiNote } from "../../../features/midiEditor/types";
import { midiChannelOptions } from "../../../features/midiEditor/channels";
import { applyMidiOpsLocally } from "./midiEditorState";
import { handlesOfIndices, indicesOfHandles } from "./midiNoteIdentity";
import { midiChannelPaint } from "../../../features/midiEditor/channelIdentity";
import { pushMidiLayer } from "./midiLayerStack";
import type { MidiRollModel } from "./midiModelFacades";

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

/** 一组值是否完全一致（不一致 = 多选里"混着不同的值"）。 */
function allEqual(values: readonly number[] | readonly boolean[]): boolean {
    return values.every((value) => value === values[0]);
}

/** 混合值标记：一个破折号，而不是"第一枚的值"。 */
function MixedMark({ show }: { show: boolean }) {
    if (!show) return null;
    return (
        <span aria-hidden className="text-qt-xs text-qt-text-muted" data-hs-midi-inspector-mixed>
            —
        </span>
    );
}

export function MidiNoteInspectorRail({ roll }: { roll: MidiRollModel }) {
    const t = roll.t;
    const open = roll.inspectorOpen;
    const selected = roll.selectedNotes;
    const note = selected[0] ?? null;
    const [draft, setDraft] = React.useState<Draft | null>(null);

    React.useEffect(() => {
        if (!open) return;
        setDraft(note ? toDraft(note) : null);
    }, [open, note]);

    const close = React.useCallback(() => roll.setInspectorOpen(false), [roll]);

    /*
     * Esc 只关这一层（见 `midiLayerStack`）。
     *
     * 【为什么不再自己注册 window 监听】旧实现在捕获阶段注册，而面板模型也注册了
     * 一个 —— 同一 target 上的两个监听按注册顺序执行，`stopPropagation` 拦不住
     * 同 target 的另一个，于是"关检查器"与"清空选区"同时发生。层栈是唯一出口。
     */
    React.useEffect(() => {
        if (!open) return;
        return pushMidiLayer({ id: "midi-inspector", close });
    }, [close, open]);

    /*
     * 一次字段提交 = 一条 update_notes。
     *
     * 【为什么在这里把值夹紧】AppNumberField 只保证"数字"，不保证音高 / 力度 /
     * 通道的值域；夹紧必须在写后端之前做，否则宿主会收到越界音符。
     */
    const commitDraft = (nextDraft: Draft) => {
        const targets = indicesOfHandles(roll.notes, roll.selection).map((index) => ({
            index,
            base: roll.notes[index]!,
        }));
        if (targets.length === 0) return;
        const multi = selected.length > 1;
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
        const after = applyMidiOpsLocally(roll.notes, ops);
        void roll.commitOps(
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

    const multi = selected.length > 1;
    const mixedVelocity = !allEqual(selected.map((entry) => entry.velocity));
    const mixedRelease = !allEqual(selected.map((entry) => entry.releaseVelocity));
    const mixedChannel = !allEqual(selected.map((entry) => entry.channel));
    const mixedMuted = !allEqual(selected.map((entry) => entry.muted));
    const channelColor = draft
        ? midiChannelPaint(draft.channel, roll.isDark ? "dark" : "light").chip
        : "transparent";

    return (
        <aside
            data-hs-midi-inspector
            role="region"
            aria-label={t("midi_note_properties")}
            /*
             * `inset-y-0` 绑定**卷帘盒子**（父级是 relative 的卷帘容器）——
             * 面板变矮时它跟着变矮，永不溢出。
             */
            /*
             * 宽度来自卷帘容器的 `--midi-inspector-w`：竖直滚动条按同一个值左移，
             * 因此检查器打开时滚动条仍然可见可点（F-08）。
             */
            className="absolute inset-y-0 right-0 z-30 flex flex-col border-l border-qt-border bg-qt-panel shadow-lg"
            style={{ width: "var(--midi-inspector-w, min(300px, 70%))" }}
        >
            <header className="flex shrink-0 items-center gap-2 border-b border-qt-border px-3 py-2">
                <div className="min-w-0 flex-1 truncate text-qt-sm font-medium text-qt-text">
                    {t("midi_note_properties")}
                </div>
                {roll.selectedCount > 1 ? (
                    <div className="shrink-0 text-qt-xs text-qt-text-muted">
                        {roll.tVars("midi_inspector_selected", { n: roll.selectedCount })}
                    </div>
                ) : null}
                <AppButton size="sm" intent="subtle" aria-label={t("close")} onClick={close}>
                    <Cross2Icon />
                </AppButton>
            </header>
            {/*
             * 字段列表在 300px 宽、可能只有 100px 高的右轨里滚动。
             * 用 `hs-scroll-gutter-flush` 而不是 `hs-scroll-gutter`：面板本来就有
             * `px-3` 的右侧留白，只预留槽位即可，再叠 padding 会让输入框比标题栏窄一截。
             */}
            <div className="hs-scroll-gutter-flush min-h-0 flex-1 overflow-y-auto px-3 py-2">
                {!draft ? (
                    <div className="text-qt-xs text-qt-text-muted">{t("midi_inspector_empty")}</div>
                ) : (
                    <AppForm>
                        <AppField label={t("midi_inspector_note")}>
                            <AppNumberField
                                value={draft.note}
                                unit="semitone"
                                disabled={multi}
                                onCommit={(value) => update({ note: value })}
                            />
                            <MixedMark show={multi} />
                        </AppField>
                        <AppField label={t("midi_inspector_start")}>
                            <AppNumberField
                                value={draft.startSec}
                                unit="seconds"
                                disabled={multi}
                                onCommit={(value) => update({ startSec: value })}
                            />
                            <div className="text-qt-xs text-qt-text-muted">
                                {roll.readoutPosition(draft.startSec)}
                            </div>
                        </AppField>
                        <AppField label={t("midi_inspector_end")}>
                            <AppNumberField
                                value={draft.endSec}
                                unit="seconds"
                                disabled={multi}
                                onCommit={(value) => update({ endSec: value })}
                            />
                            <div className="text-qt-xs text-qt-text-muted">
                                {roll.readoutPosition(draft.endSec)}
                            </div>
                        </AppField>
                        <AppField label={t("midi_inspector_velocity")}>
                            <AppNumberField
                                value={draft.velocity}
                                unit="integer"
                                onCommit={(value) => update({ velocity: value })}
                            />
                            <MixedMark show={mixedVelocity} />
                        </AppField>
                        <AppField label={t("midi_inspector_release_velocity")}>
                            <AppNumberField
                                value={draft.releaseVelocity}
                                unit="integer"
                                min={0}
                                max={127}
                                onCommit={(value) => update({ releaseVelocity: value })}
                            />
                            <MixedMark show={mixedRelease} />
                            {roll.releaseVelocityRoundTrip ? null : (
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
                            <MixedMark show={mixedChannel} />
                        </AppField>
                        <AppSwitchRow
                            label={t("midi_inspector_muted")}
                            checked={draft.muted}
                            onCheckedChange={(checked) => update({ muted: checked })}
                        />
                        <MixedMark show={mixedMuted} />
                    </AppForm>
                )}
            </div>
        </aside>
    );
}
