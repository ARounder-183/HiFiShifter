/**
 * 控制器行：力度行与表达式行的菜单动作。
 *
 * 这些函数只服务控制器行的表面（`laneVelocity*` / `laneExpr*`）。它们用 `laneContext` / `laneTarget` 把"命中的是哪几根柱 / 哪个点"解析一次，再调既有的纯函数。
 */
import { findMidiLane, type MidiLaneSpec } from "../../../../features/midiEditor/lanes";
import { toBackendExpression } from "../../../../features/midiEditor/types";
import { indicesByChannel } from "../midiEditorState";
import { scopedSelection } from "../../../../features/midiEditor/selectionScope";
import { clampNoteVelocity } from "../../../../features/midiEditor/clamps";
import { applyStroke, movePoint, removePoints, snapExpressionTime } from "../midiExpressionEdit";
import { MIDI_TIME_MAX_SEC } from "../../../../features/midiEditor/takeLength";
import type { MidiLaneMenuContext } from "../useMidiEditorMenu";

import { commitNotes, type MidiCommandContext } from "./context";

/* ── 控制器行（右键菜单）────────────────────────────────────────── */

/**
 * 九条控制器行命令的**共同前置**：读取打开菜单那一刻的上下文。
 *
 * 【为什么返回 null 而不是抛错】菜单可能已经被关掉（例如用户先点了菜单外的
 * 地方再触发快捷键）；此时命令静默不动，而不是对着一个空上下文改数据。
 */
function laneContext(ctx: MidiCommandContext): MidiLaneMenuContext | null {
    return ctx.laneMenuRef.current;
}

/**
 * 菜单那一行 + 它的规格。
 *
 * 【为什么必须按 id 找】行栈里可能同时有 CC11 与弯音：菜单只记"我落在哪一行的哪个
 * 点"，源与通道必须现查那一行。拿一个全局的"当前源"去写，等于把弯音的点写进 CC11。
 */
function laneTarget(
    ctx: MidiCommandContext,
): { readonly context: MidiLaneMenuContext; readonly spec: MidiLaneSpec } | null {
    const context = laneContext(ctx);
    if (!context) return null;
    const spec = findMidiLane(ctx.lanes, context.laneId);
    return spec ? { context, spec } : null;
}

/**
 * 菜单上下文里"命中的那几根柱"（没有命中时为空数组）。
 *
 * 【为什么单独成函数】力度行那两条"±力度"命令的作用域就是这个数组，而它住在
 * `laneMenuRef` 里。让两条命令各自去解引用同一个 ref，就会出现第三次"我知道柱在
 * 哪儿"的写法 —— 而它们本来就只是 `changeVelocity(ctx, ±10, 这几根)`。
 */
export function laneMenuBarIndices(ctx: MidiCommandContext): readonly number[] {
    return ctx.laneMenuRef.current?.barIndices ?? [];
}

/** 把命中的力度柱设成某个值（预设档位 / 菜单里的数值）。 */
export function laneSetVelocity(ctx: MidiCommandContext, payload?: string | number): void {
    const { baseNotes } = ctx;
    const context = laneContext(ctx);
    if (!context) return;
    const value = typeof payload === "number" ? payload : Number(payload);
    if (!Number.isFinite(value)) return;
    // 命中柱子 = 改这几根；空白处右键 = 改选中的音符（否则这是一条空命令）。
    const indices = context.barIndices.length > 0 ? [...context.barIndices] : ctx.selectedIndices();
    if (indices.length === 0) return;
    const wanted = new Set(indices);
    const next = baseNotes().map((note, index) =>
        wanted.has(index)
            ? // 下限 0：0 是合法的力度（见 `changeVelocity` 的头注）。
              { ...note, velocity: clampNoteVelocity(value) }
            : note,
    );
    void commitNotes(ctx, next, indices, "velocity");
}

/** 整组静音 / 取消静音。 */
export function laneMuteNotes(ctx: MidiCommandContext): void {
    const { baseNotes } = ctx;
    const context = laneContext(ctx);
    if (!context) return;
    const indices = context.barIndices;
    if (indices.length === 0) return;
    const muted = !context.muted;
    const next = baseNotes().map((note, index) =>
        indices.includes(index) ? { ...note, muted } : note,
    );
    void commitNotes(ctx, next, [...indices]);
}

/** 选中这几根柱对应的音符。 */
export function laneSelectNotes(ctx: MidiCommandContext): void {
    const { applySelectionIndices } = ctx;
    const context = laneContext(ctx);
    if (!context || context.barIndices.length === 0) return;
    applySelectionIndices([...context.barIndices], true);
}

/** 删除这几根柱对应的音符。 */
export function laneDeleteNotes(ctx: MidiCommandContext): void {
    const { commitOps } = ctx;
    const context = laneContext(ctx);
    // 同 `laneSetVelocity`：命中柱子删这几根，空白处删选中的。
    const indices =
        context && context.barIndices.length > 0 ? [...context.barIndices] : ctx.selectedIndices();
    if (indices.length === 0) return;
    void commitOps([{ type: "remove_notes", indices }], new Set());
}

/**
 * 选中与命中的力度柱**同通道**的音符。
 *
 * 【为什么值得有】力度行空白处最常见的下一步是"把这条通道整体调一遍" —— 而
 * 用户刚刚点在某个通道的柱子上，通道身份已经在上下文里了。
 */
export function laneSelectChannelNotes(ctx: MidiCommandContext): void {
    const { applySelectionIndices, baseNotes } = ctx;
    const context = laneContext(ctx);
    if (!context) return;
    const base = baseNotes();
    const channels = new Set<number>();
    for (const index of context.barIndices) {
        const note = base[index];
        if (note) channels.add(Math.round(note.channel) & 15);
    }
    if (channels.size === 0) {
        // 没有命中柱子时退回"这一行自己的通道"（行栈里那一行的过滤）。
        const spec = findMidiLane(ctx.lanes, context.laneId);
        if (spec?.channel != null) channels.add(spec.channel);
    }
    if (channels.size === 0) return;
    applySelectionIndices(
        scopedSelection(base, ctx.midiSettings.visibleChannels, indicesByChannel(base, channels)),
        true,
    );
}

/** 把命中的控制器点设成某个值（值域五档）。 */
export function laneSetPointValue(ctx: MidiCommandContext, payload?: string | number): void {
    const { commitOps, expressionEventsRef } = ctx;
    const target = laneTarget(ctx);
    if (!target) return;
    const { context, spec } = target;
    if (spec.source.kind === "velocity" || ctx.laneReadonlyFor(spec) || context.pointIndex < 0) {
        return;
    }
    const value = typeof payload === "number" ? payload : Number(payload);
    if (!Number.isFinite(value)) return;
    const events = expressionEventsRef.current;
    const event = events[context.pointIndex];
    if (!event) return;
    const next = movePoint({
        events,
        index: context.pointIndex,
        timeSec: event.timeSec,
        // movePoint 按事件类型夹取（pitch bend 是 -8192..8191，CC 才是 0..127）。
        // 这里提前按 CC 夹会毁掉弯音点的值。
        value,
        /*
         * 【上界是**物理**上界，不是片段窗口】旧实现用 `consumption.passEndSec`：
         * 一个本来就落在 8 秒、而片段 sourceEnd 只有 4 秒的点，改一下值就会被夹到
         * 4 秒 —— 用户看到点自己往左跳。内容长度由 `contentEndSec` 负责增长。
         */
        lengthSec: MIDI_TIME_MAX_SEC,
    });
    void commitOps([{ type: "set_expression", expression: next.map(toBackendExpression) }], null, {
        afterExpression: next,
    });
}

/** 在指针处插入一个控制器点。 */
export function laneInsertPoint(ctx: MidiCommandContext): void {
    const { commitOps, expressionEventsRef } = ctx;
    const target = laneTarget(ctx);
    if (!target) return;
    const { context, spec } = target;
    if (spec.source.kind === "velocity" || ctx.laneReadonlyFor(spec)) return;
    const next = applyStroke({
        events: expressionEventsRef.current,
        source: spec.source,
        channel: ctx.expressionEditChannelFor(spec),
        samples: [{ timeSec: context.timeSec, value: context.value }],
    });
    void commitOps([{ type: "set_expression", expression: next.map(toBackendExpression) }], null, {
        afterExpression: next,
    });
}

/** 删除命中的控制器点。 */
export function laneDeletePoint(ctx: MidiCommandContext): void {
    const { commitOps, expressionEventsRef } = ctx;
    const target = laneTarget(ctx);
    if (!target) return;
    const { context, spec } = target;
    if (spec.source.kind === "velocity" || ctx.laneReadonlyFor(spec) || context.pointIndex < 0) {
        return;
    }
    const next = removePoints({
        events: expressionEventsRef.current,
        indices: [context.pointIndex],
    });
    void commitOps([{ type: "set_expression", expression: next.map(toBackendExpression) }], null, {
        afterExpression: next,
    });
}

/** 把命中的控制器点吸到网格。 */
export function laneSnapPoint(ctx: MidiCommandContext): void {
    const { commitOps, expressionEventsRef, grid, snapEnabled } = ctx;
    const target = laneTarget(ctx);
    if (!target) return;
    const { context, spec } = target;
    if (spec.source.kind === "velocity" || ctx.laneReadonlyFor(spec) || context.pointIndex < 0) {
        return;
    }
    const events = expressionEventsRef.current;
    const event = events[context.pointIndex];
    if (!event) return;
    const snapped = snapExpressionTime({
        timeSec: event.timeSec,
        grid,
        snapEnabled,
        noSnap: false,
        // 同上：上界是物理上界，不是片段窗口。
        lengthSec: MIDI_TIME_MAX_SEC,
    });
    const next = movePoint({
        events,
        index: context.pointIndex,
        timeSec: snapped,
        value:
            event.kind.type === "pitch_bend" || event.kind.type === "control_change"
                ? event.kind.value
                : 0,
        lengthSec: MIDI_TIME_MAX_SEC,
    });
    void commitOps([{ type: "set_expression", expression: next.map(toBackendExpression) }], null, {
        afterExpression: next,
    });
}

/**
 * 清空这一行的那条曲线。
 *
 * 【只清**这一条行**】过滤条件是 `源 + 通道`：同一号 CC 在 CH 2 上还有一条曲线时，
 * 在 CH 1 的行里点"清空"不该把它一起删掉。旧实现只按源过滤，于是"清空 CC 11"
 * 会把 16 个通道的 CC 11 全部抹掉 —— 而用户只看得见其中一条。
 */
export function laneClearController(ctx: MidiCommandContext): void {
    const { commitOps, expressionEventsRef } = ctx;
    const target = laneTarget(ctx);
    if (!target) return;
    const { spec } = target;
    if (spec.source.kind === "velocity" || ctx.laneReadonlyFor(spec)) return;
    const source = spec.source;
    // 控制器行的通道永远是具体值（见 MidiLaneSpec.channel）。
    const channel = spec.channel;
    const kept = expressionEventsRef.current.filter((entry) => {
        const entryChannel = "channel" in entry.kind ? entry.kind.channel : null;
        if (channel != null && entryChannel !== channel) return true;
        if (source.kind === "pitch_bend") return entry.kind.type !== "pitch_bend";
        return !(
            entry.kind.type === "control_change" && entry.kind.controller === source.controller
        );
    });
    void commitOps([{ type: "set_expression", expression: kept.map(toBackendExpression) }], null, {
        afterExpression: kept,
    });
}
