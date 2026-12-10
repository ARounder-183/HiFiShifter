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
 * # 四个页签
 *
 * 每页只回答一个问题（见 `midiInspector` 的页签表）：
 *
 * - 「音符」：选中音符的可编辑字段；
 * - 「片段」：片段与 take 的事实 + **内容长度**（这个数唯一的数值入口）；
 * - 「来源」：音高来源规则（即时生效，与来源对话框共用同一个表单）；
 * - 「列表」：窗口化的事件列表。
 *
 * 【为什么"片段"与"列表"分开了】两页合一时，读事件列表会把片段事实滚出视野；
 * 而它们回答的是两个不同的问题（"这条片段是什么" / "某枚音符在哪"）。
 *
 * 【为什么内容长度在这里】标尺手柄是它的**直接操作**，这里是它的**数值输入**——
 * 一个数一个字段加一个直接操作，工具条上不再有第三个入口。
 *
 * # 多选
 *
 * 只开放力度 / 释放力度 / 通道 / 静音这些可批量字段。音高与起止时间是逐音符的，
 * 把第一枚的值刷给整批和弦不是编辑，是破坏 —— 因此多选时它们**禁用**并标 `—`。
 * 可批量字段在选区内取值不一致时同样标 `—`，而不是假装整批都是第一枚的值。
 */
import React from "react";

import { AppButton, AppIconButton } from "../../../ui";
import { AppField, AppForm, AppSwitchRow } from "../../../ui/Field";
import { AppNumberField, AppSegmentedControl, AppSelect } from "../../../ui";
import { Cross2Icon } from "@radix-ui/react-icons";
import type { MidiNote } from "../../../features/midiEditor/types";
import { midiChannelOptions } from "../../../features/midiEditor/channels";
import {
    clampNoteVelocity,
    clampMidiChannel,
    clampPitchValue,
} from "../../../features/midiEditor/clamps";
import { indicesOfHandles } from "./midiNoteIdentity";
import { midiChannelPaint } from "../../../features/midiEditor/channelIdentity";
import { pushMidiLayer } from "./midiLayerStack";
import {
    MIDI_INSPECTOR_TABS,
    MIDI_INSPECTOR_TAB_LABELS,
    MIDI_INSPECTOR_TAB_STRIP_PX,
    MIDI_INSPECTOR_WIDTH_CSS,
    type MidiInspectorTab,
} from "./midiInspector";
import { MidiClipInfoPanel } from "./MidiClipInfoPanel";
import { MidiEventListPanel } from "./MidiEventListPanel";
import { MidiPitchSourceForm } from "./MidiPitchSourceForm";
import { MidiTakeLengthField } from "./MidiTakeLengthField";
import { normalizePitchSourceState } from "../../../features/midiEditor/pitchSource";
import type { MidiRollModel, MidiToolbarModel } from "./midiModelFacades";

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
        <span aria-hidden className="hs-type-caption" data-hs-midi-inspector-mixed>
            —
        </span>
    );
}

export function MidiNoteInspectorRail({
    roll,
    toolbar,
}: {
    roll: MidiRollModel;
    /** 内容长度字段读它（唯一的写路径是 `commitTakeLength`）。 */
    toolbar: MidiToolbarModel;
}) {
    const t = roll.t;
    const open = roll.inspectorOpen;
    const currentTab = roll.inspectorTab;
    const setInspectorTab = roll.setInspectorTab;
    const selected = roll.selectedNotes;
    const note = selected[0] ?? null;
    const [draft, setDraft] = React.useState<Draft | null>(null);
    /** 当前来源规则；`null` = 这条 take 还不是音高来源。 */
    const sourceOptions = React.useMemo(() => {
        const state = roll.snapshot?.pitchSource;
        return state == null ? null : normalizePitchSourceState(state).options;
    }, [roll.snapshot?.pitchSource]);

    React.useEffect(() => {
        if (!open) return;
        setDraft(note ? toDraft(note) : null);
    }, [open, note]);

    // `roll` 是每次 render 重建的门面；依赖整个对象会让 Esc 层在打开期间
    // 每次渲染都被重新压栈，从而盖到后打开的下拉菜单/对话框之上。
    // `setInspectorOpen` 本身是 useState 的稳定 setter。
    const setInspectorOpen = roll.setInspectorOpen;
    const close = React.useCallback(() => setInspectorOpen(false), [setInspectorOpen]);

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
     * 一次字段提交 = 一次写入，**经过同一个漏斗**（I21）。
     *
     * 【为什么这里不再自己拼 update_notes】旧实现把起点夹到 `0`、把终点夹到
     * "下一个字段"，于是同一个片段窗口在画布拖动里成立、在检查器里不成立（F-08）。
     * 现在检查器只回答"用户想改成什么"，夹取与提示都由 `commitNotes` 负责 ——
     * 它也因此不再需要知道 `editBounds`。
     *
     * 【仍然夹的是什么】音高 / 力度 / 通道的值域是 **MIDI 协议**的限制（0–127 /
     * 0–15），与片段边界无关；它们是字段本身的约束，属于这一层。
     */
    const commitDraft = (nextDraft: Draft) => {
        const targets = indicesOfHandles(roll.notes, roll.selection);
        if (targets.length === 0) return;
        const multi = selected.length > 1;
        const velocity = clampNoteVelocity(nextDraft.velocity);
        const releaseVelocity = clampNoteVelocity(nextDraft.releaseVelocity);
        const channel = clampMidiChannel(nextDraft.channel);
        const pitch = clampPitchValue(nextDraft.note);
        const target = new Set(targets);

        const next: MidiNote[] = roll.notes.map((base, index) => {
            if (!target.has(index)) return base;
            if (multi) {
                return { ...base, velocity, releaseVelocity, channel, muted: nextDraft.muted };
            }
            return {
                ...base,
                note: pitch,
                startSec: nextDraft.startSec,
                endSec: nextDraft.endSec,
                velocity,
                releaseVelocity,
                channel,
                muted: nextDraft.muted,
            };
        });
        void roll.commitNotes(next, targets);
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
            className="absolute inset-y-0 right-0 z-30 flex flex-col border-l border-qt-border bg-qt-panel"
            style={{ width: `var(--midi-inspector-w, ${MIDI_INSPECTOR_WIDTH_CSS})` }}
        >
            {/*
             * 页签条高 24px（与行带头部同档）。两个页签按内容自适应、不铺满：
             * 它们只有两个词，铺满会让"选中态"看起来像一整条状态栏。
             */}
            <header
                className="flex shrink-0 items-stretch gap-1 border-b border-qt-border px-2"
                style={{ height: MIDI_INSPECTOR_TAB_STRIP_PX }}
            >
                {/*
                 * 页签用**共享分段控件**，不再手写第三套选中语言（下划线 + 文字色）。
                 *
                 * 【为什么是 sm 而不是 md】页签条本身只有 24px（与行带头部同档），
                 * md 的 py-1.5 是 28px，会顶出条外。
                 *
                 * 【为什么不再挂 data-active】全局 [data-active]:focus 会给它套一圈
                 * 焦点环 —— 于是"当前页签"与"键盘焦点"在同一颗按钮上叠成两个框。
                 * 分段控件自己表达选中态。
                 */}
                <AppSegmentedControl<MidiInspectorTab>
                    value={currentTab}
                    size="sm"
                    ariaLabel={t("midi_inspector_tabs")}
                    onChange={(next) => setInspectorTab(next)}
                    options={MIDI_INSPECTOR_TABS.map((tab) => ({
                        value: tab,
                        label: (
                            <span data-hs-midi-inspector-tab={tab}>
                                {t(MIDI_INSPECTOR_TAB_LABELS[tab])}
                            </span>
                        ),
                    }))}
                />
                <div className="min-w-0 flex-1" />
                <AppIconButton
                    icon={<Cross2Icon />}
                    tooltip={t("close")}
                    aria-label={t("close")}
                    onClick={close}
                />
            </header>
            {/*
             * 字段列表在 300px 宽、可能只有 100px 高的右轨里滚动。
             * 用 `hs-scroll-gutter-flush` 而不是 `hs-scroll-gutter`：面板本来就有
             * `px-3` 的右侧留白，只预留槽位即可，再叠 padding 会让输入框比标题栏窄一截。
             */}
            {currentTab === "note" ? (
                <div className="hs-scroll-gutter-flush min-h-0 flex-1 overflow-y-auto px-3 py-2">
                    {!draft ? (
                        <div className="hs-type-caption">{t("midi_inspector_empty")}</div>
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
                                <div className="hs-type-caption">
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
                                <div className="hs-type-caption">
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
                                    <div className="hs-type-caption">
                                        {t("midi_inspector_release_velocity_hint")}
                                    </div>
                                )}
                            </AppField>
                            <AppField label={t("midi_inspector_channel")}>
                                <span
                                    aria-hidden
                                    data-hs-midi-inspector-channel={draft.channel}
                                    className="mb-1 inline-block size-1.5 rounded-[var(--qt-radius-sm)]"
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
            ) : currentTab === "clip" ? (
                /*
                 * 「片段」页：take 的事实 + **内容长度**（这个数唯一的数值入口）。
                 *
                 * 【为什么长度字段在事实列表之上】它是这一页唯一可写的字段；
                 * 埋在只读事实后面会让"改长度"变成一次寻找。
                 */
                <div className="hs-scroll-gutter-flush min-h-0 flex-1 overflow-y-auto px-3 py-2">
                    <div className="mb-2" data-hs-midi-inspector-length>
                        <MidiTakeLengthField
                            toolbar={toolbar}
                            writable={roll.itemTarget.writable}
                        />
                    </div>
                    <MidiClipInfoPanel
                        data={roll.snapshot?.data ?? null}
                        itemLengthSec={roll.clip?.lengthSec ?? null}
                        consumption={roll.consumption}
                        primaryTimeUnit={roll.primaryTimeUnit}
                        timeContext={roll.timeContext}
                        t={t}
                        tVars={roll.tVars}
                    />
                </div>
            ) : currentTab === "source" ? (
                /*
                 * 「来源」页：**即时生效**（与来源对话框共用同一个表单）。
                 *
                 * 【为什么这里没有"确定"】用户在这一页是"一边听一边试"：每次改动
                 * 立刻生效，否则听不到自己刚改的东西。对话框那条路保留草稿 + 一次
                 * 落盘，因为它是"进来一次性改三条规则"。
                 */
                <div className="hs-scroll-gutter-flush min-h-0 flex-1 overflow-y-auto px-3 py-2">
                    {sourceOptions ? (
                        <MidiPitchSourceForm
                            options={sourceOptions}
                            derivedNotes={roll.pitchSourceNotes.length}
                            theme={roll.isDark ? "dark" : "light"}
                            onChange={(next) => roll.setPitchSourceOptions(next)}
                            t={t}
                            tVars={roll.tVars}
                        />
                    ) : (
                        <div className="hs-type-caption" data-hs-midi-inspector-source-off>
                            {t("midi_pitch_source_off_hint")}
                        </div>
                    )}
                    <div className="mt-2">
                        <AppButton
                            size="sm"
                            onClick={() => roll.runMenuCommand("pitchSourceSettings")}
                        >
                            {t("midi_pitch_source_settings")}
                        </AppButton>
                    </div>
                </div>
            ) : (
                /*
                 * 「列表」页：窗口化的事件列表。
                 *
                 * 点一行 = 选中 + 把视口滚过去。这正是它作为**非模态**才可能有的
                 * 价值：选中之后画布上立刻能看见那一枚。
                 */
                <div className="flex min-h-0 flex-1 flex-col">
                    <MidiEventListPanel
                        notes={roll.notes}
                        onSelect={(index) => {
                            roll.selectNoteIndex(index);
                            roll.centerOnNote(index);
                        }}
                        formatPosition={roll.readoutPosition}
                        formatDuration={roll.readoutDuration}
                        t={t}
                    />
                </div>
            )}
        </aside>
    );
}
