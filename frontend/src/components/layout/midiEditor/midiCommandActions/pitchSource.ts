/**
 * 音高参考：状态读取、开关、规则、按命中音符的通道 / 按所选音符取参考。
 *
 * 所有入口共同维护**一份** `MidiPitchSourceState`（`enabled` + options）；掩码由
 * `selectionChannelMask` 一处算出。成功动作不发言（横幅 / 勾选 / 派生线已经是反馈）；
 * 开关也不碰试听 —— 试听是独立的轴。
 */
import { fetchTimeline } from "../../../../features/session/sessionSlice";
import { paramsApi } from "../../../../services/api/params";
import {
    MIDI_PITCH_SOURCE_ALL_CHANNELS,
    normalizePitchSourceState,
    pitchSourceChannelMask,
    toBackendPitchSource,
    toBackendPitchSourceUpdate,
    type MidiPitchSourceOptions,
    type MidiPitchSourceState,
} from "../../../../features/midiEditor/pitchSource";

import type { MidiCommandContext } from "./context";

/**
 * 选区出现的通道掩码（没有选区时退回「全部通道」）。
 *
 * 【为什么只读 `ctx.selectionChannels`】它与菜单项的 `disabled` 是同一个数组。
 * 旧实现自己又扫了一遍下标，于是「灰不灰」与「做什么」可以不同 —— 那正是 I25 要禁的。
 */
function selectionChannelMask(ctx: MidiCommandContext): number {
    const mask = pitchSourceChannelMask(ctx.selectionChannels);
    return mask === 0 ? MIDI_PITCH_SOURCE_ALL_CHANNELS : mask;
}

/**
 * 把来源规则写回内核（**唯一出口**）。
 *
 * 【为什么「来源」与「只让哪几枚参与」必须同一条命令】用户按一次菜单项，撤销也只有
 * 一步。拆成两条 IPC 会得到两个撤销步，而中间态是「来源已开、其余音符还没静音」 ——
 * 那一刻派生线是整条 take 的，不是用户选的那几枚。
 */
async function applyPitchSource(
    ctx: MidiCommandContext,
    update: { readonly enabled?: boolean; readonly options?: MidiPitchSourceOptions },
    keepIndices?: readonly number[],
) {
    const { clip, dispatch, refreshTake, showError, snapshotRef, t, takeId } = ctx;
    if (!clip) return;
    const result = await paramsApi.setMidiPitchSource(
        clip.id,
        takeId || null,
        toBackendPitchSourceUpdate(update),
        keepIndices ? [...keepIndices] : undefined,
        keepIndices ? (snapshotRef.current?.contentHash ?? undefined) : undefined,
    );
    if (result && result.ok === false) {
        const code = String(result.error ?? "");
        showError(
            t(
                code === "midi_pitch_source_stale"
                    ? "midi_pitch_source_stale"
                    : "midi_pitch_source_failed",
            ),
            code,
        );
        return;
    }
    await dispatch(fetchTimeline());
    await refreshTake({ silent: true });
}

/** 当前来源**状态**（开关 + 规则；关闭时规则仍然在）。 */
export function currentPitchSourceState(ctx: MidiCommandContext): MidiPitchSourceState {
    return normalizePitchSourceState(ctx.snapshotRef.current?.pitchSource);
}

/**
 * 取自 MIDI 片段：把**另一条片段的一条 take** 挂到这条片段上（§3.4 / D8 / I707）。
 *
 * # 它写的是什么
 *
 * 目标 take **自己**：`attach_midi_pitch_source` 把源 take 的音符写进目标 take 的
 * MIDI 数据（音频 + MIDI 同一 take），并打开音高参考。这正是 ARA 里宿主 item 的形状。
 * 不新建片段、不新建轨道、不新建 take —— 复制出来的第二份数据在用户改源时不会联动，
 * 而用户以为它们是一份。
 *
 * # 为什么规则取「当前的那一份」
 *
 * 用户可能已经调过通道掩码与压平方式。换一条来源不该把它重置成出厂默认 —— 那是
 * 一次「我只想换个人唱」的操作，不是「重新配置规则」。
 */
export async function attachPitchReference(ctx: MidiCommandContext, sourceClipId: string) {
    const { clip, dispatch, refreshTake, showError, t } = ctx;
    if (!clip || sourceClipId.length === 0) return;
    /*
     * `takeId` 是**源**片段的 take：空 = 源片段的 active take。目标 take 由内核自己
     * 取 active —— 用户右键的那条片段，它的 active take 就是屏幕上那一条。
     */
    const result = await paramsApi.attachMidiPitchSource(
        clip.id,
        sourceClipId,
        null,
        toBackendPitchSource(currentPitchSourceState(ctx).options),
    );
    if (result && result.ok === false) {
        const code = String(result.error ?? "");
        showError(
            t(
                code === "midi_pitch_source_stale"
                    ? "midi_pitch_source_stale"
                    : "midi_pitch_source_failed",
            ),
            code,
        );
        return;
    }
    await dispatch(fetchTimeline());
    await refreshTake({ silent: true });
}

/**
 * 打开 / 关闭来源（I20）。
 *
 * 【只翻开关】关闭不再等于「忘掉规则」：旧实现在关闭时把整份规则置空，重开时用
 * **当前选区**重新推一遍通道掩码；没有选区就退回「全部通道」，于是「选 3 枚音符 →
 * 关 → 不选 → 开」会得到一条完全不同的派生线。现在重开拿回的是同一份规则，
 * 「哪些音符参与」（静音位）也一个都没动过。
 */
export async function togglePitchSource(ctx: MidiCommandContext) {
    const state = currentPitchSourceState(ctx);
    await applyPitchSource(ctx, { enabled: !state.enabled });
}

/**
 * 以**命中音符的通道**为参考。
 *
 * 只写 `channels = 1 << channel` 与 `enabled: true`，其余 options 原样保留；不改
 * muted，不用 keep_indices。不需要先选中整个通道。
 */
export async function setPitchSourceFromNoteChannel(ctx: MidiCommandContext, channel: number) {
    const current = currentPitchSourceState(ctx).options;
    const safe = Math.round(Number(channel));
    if (!Number.isFinite(safe) || safe < 0 || safe >= 16) return;
    await applyPitchSource(ctx, {
        enabled: true,
        options: { ...current, channels: 1 << safe },
    });
}

/** 设置对话框的提交入口（整份规则）。 */
export async function setPitchSourceOptions(
    ctx: MidiCommandContext,
    options: MidiPitchSourceOptions,
) {
    // 改规则 = 以这条规则打开来源（一次点击、一个撤销步）。
    await applyPitchSource(ctx, { enabled: true, options });
}

/**
 * 仅以选中音符为来源（路径 B）。
 *
 * 【为什么用静音表达「只要这几枚」】静音是已有的、可见的、可撤销的、可编辑的内容
 * 属性，而 flatten 本来就跳过静音音符。用一个新的「是否参与派生」标志会造出第二个
 * 「音符是否有效」的概念，而它与静音的区别用户永远说不清。
 */
export async function setPitchSourceFromSelection(ctx: MidiCommandContext) {
    const indices = ctx.selectedIndices();
    if (indices.length === 0) return;
    const current = currentPitchSourceState(ctx).options;
    await applyPitchSource(
        ctx,
        { enabled: true, options: { ...current, channels: selectionChannelMask(ctx) } },
        indices,
    );
}
