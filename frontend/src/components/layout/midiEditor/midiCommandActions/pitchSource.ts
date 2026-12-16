/**
 * 音高来源：状态读取、开关、掩码、按选区 / 按通道 / 全通道。
 *
 * 九条命令共同维护**一份** `MidiPitchSourceState`；掩码由 `selectionChannelMask` 一处算出。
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

import { countParticipatingNotes } from "../midiReferenceScope";
import { applyPreview, type MidiCommandContext } from "./context";

/**
 * 选区出现的通道掩码（没有选区时退回"全部通道"）。
 *
 * 【为什么只读 `ctx.selectionChannels`】它与菜单项的 `disabled` 是同一个数组。
 * 旧实现自己又扫了一遍下标，于是"灰不灰"与"做什么"可以不同 —— 那正是 I25 要禁的。
 */
function selectionChannelMask(ctx: MidiCommandContext): number {
    const mask = pitchSourceChannelMask(ctx.selectionChannels);
    return mask === 0 ? MIDI_PITCH_SOURCE_ALL_CHANNELS : mask;
}

/**
 * 把来源规则写回内核（**唯一出口**）。
 *
 * 【为什么"来源"与"只让哪几枚参与"必须同一条命令】用户按一次菜单项，撤销也只有
 * 一步。拆成两条 IPC 会得到两个撤销步，而中间态是"来源已开、其余音符还没静音" ——
 * 那一刻派生线是整条 take 的，不是用户选的那几枚。
 */
async function applyPitchSource(
    ctx: MidiCommandContext,
    update: { readonly enabled?: boolean; readonly options?: MidiPitchSourceOptions },
    keepIndices?: readonly number[],
) {
    const { clip, dispatch, refreshTake, showError, showNotice, snapshotRef, t, tVars, takeId } =
        ctx;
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
    /*
     * 【成功也发言 —— 本面板唯一的例外（I706）】参考的结果在**画布之外**（另一条
     * 片段的声音）。不说一句"已作为音高参考 · 12 枚音符"，用户唯一能得出的结论是
     * "没生效"。这句话只在这条路径上出现，且 1.6 s 后自动消失。
     */
    if (update.enabled === false) {
        showNotice(t("midi_reference_cleared"));
    } else {
        const options = update.options ?? currentPitchSourceState(ctx).options;
        showNotice(
            tVars("midi_reference_set", {
                n: keepIndices?.length ?? countParticipatingNotes(options, ctx.baseNotes()),
            }),
        );
    }
    /*
     * 首次打开来源时把**监听**打开一次（Q4 的答案）。
     *
     * 【为什么只做一次】打开来源的语义是「这条 MIDI 现在是别的东西的音高来源」。
     * 若监听还关着，用户听不到任何变化，会以为没生效。但「之后要不要听」必须交回
     * 用户 —— 所以只在这次写入后检查一次，不持续强制。
     */
    if (update.enabled === true) {
        const preview = snapshotRef.current?.data?.preview;
        if (preview && !preview.enabled) {
            await applyPreview(ctx, { ...preview, enabled: true });
        }
    }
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
 * # 为什么规则取"当前的那一份"
 *
 * 用户可能已经调过通道掩码与压平方式。换一条来源不该把它重置成出厂默认 —— 那是
 * 一次"我只想换个人唱"的操作，不是"重新配置规则"。
 */
export async function attachPitchReference(ctx: MidiCommandContext, sourceClipId: string) {
    const { clip, dispatch, refreshTake, showError, showNotice, t, tVars } = ctx;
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
    /*
     * 一次性读数（I706 的唯一例外）：参考的结果在画布之外（另一条片段的声音），
     * 不给一句话用户无法确认它生效了。数字取**刷新之后**的派生行数 —— 与横幅
     * 上的「N 枚参与」是同一个来源，不会出现"读数说 12、横幅说 15"。
     */
    showNotice(
        tVars("midi_reference_set", {
            n: ctx.snapshotRef.current?.pitchSourceNotes.length ?? 0,
        }),
    );
}

/**
 * 打开 / 关闭来源（I20）。
 *
 * 【打开时的默认值由选区推出】"我想让这几枚当参考"是最常见的意图；选区恰好落在
 * 一个通道上时，取最高音会挑到别的乐器。用户不满意再进设置。
 */
export async function togglePitchSource(ctx: MidiCommandContext) {
    /*
     * 【只翻开关】这是报告 3 的修法：关闭不再等于"忘掉规则"。
     *
     * 旧实现在关闭时把整份规则置空，重开时用**当前选区**重新推一遍通道掩码；
     * 没有选区就退回"全部通道"，于是"选 3 枚音符 → 关 → 不选 → 开"会得到一条
     * 完全不同的派生线。现在重开拿回的是同一份规则，"哪些音符参与"（静音位）
     * 也一个都没动过。
     */
    const state = currentPitchSourceState(ctx);
    await applyPitchSource(ctx, { enabled: !state.enabled });
}

/**
 * 压平方式（取最高音 / 取最低音）。
 *
 * 【为什么来源关着时也要工作】这两个按钮是菜单里最常点的两项，而冷启动时来源是
 * 关着的 —— 上一版让它们 `disabled: !pitchSource`，于是用户的第一屏里 9 项有 8 项
 * 是灰的，唯一的出路是先去点"启用"。现在点它 = **以这条规则打开来源**：一次点击、
 * 一个撤销步（`applyPitchSource` 是唯一出口）。
 */
export async function setPitchSourceFlatten(
    ctx: MidiCommandContext,
    flatten: "highest" | "lowest",
) {
    const current = currentPitchSourceState(ctx).options;
    await applyPitchSource(ctx, { enabled: true, options: { ...current, flatten } });
}

/** 设置对话框的提交入口（整份规则）。 */
export async function setPitchSourceOptions(
    ctx: MidiCommandContext,
    options: MidiPitchSourceOptions,
) {
    // 改规则 = 以这条规则打开来源（一次点击、一个撤销步）。
    await applyPitchSource(ctx, { enabled: true, options });
}

export async function setPitchSourceAllChannels(ctx: MidiCommandContext) {
    const current = currentPitchSourceState(ctx).options;
    await applyPitchSource(ctx, {
        enabled: true,
        options: { ...current, channels: MIDI_PITCH_SOURCE_ALL_CHANNELS },
    });
}

export async function togglePitchSourceFillGaps(ctx: MidiCommandContext) {
    const current = currentPitchSourceState(ctx).options;
    await applyPitchSource(ctx, {
        enabled: true,
        options: { ...current, fillGaps: !current.fillGaps },
    });
}

export async function setPitchSourceFromChannels(ctx: MidiCommandContext) {
    const current = currentPitchSourceState(ctx).options;
    await applyPitchSource(ctx, {
        enabled: true,
        options: { ...current, channels: selectionChannelMask(ctx) },
    });
}

/**
 * 仅以选中音符为来源（路径 B）。
 *
 * 【为什么用静音表达"只要这几枚"】静音是已有的、可见的、可撤销的、可编辑的内容
 * 属性，而 flatten 本来就跳过静音音符。用一个新的"是否参与派生"标志会造出第二个
 * "音符是否有效"的概念，而它与静音的区别用户永远说不清。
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
