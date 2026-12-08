/**
 * 力度与静音：三条改一个字段的命令。
 *
 * 力度增减在这里只有**一份**实现（`changeVelocity`）：卷帘的拖动、菜单的 ±10、控制器行的 ±力度全部走它。
 */
import { planVelocity } from "../midiEditorState";
import { clampNoteVelocity } from "../../../../features/midiEditor/clamps";

import { commitNotes, type MidiCommandContext } from "./context";

/**
 * 力度增减（**唯一实现**）。
 *
 * @param indices 作用域；缺省 = 当前选区。控制器行的菜单传"命中的那几根柱"
 *                （见 `laneMenuBarIndices`）。
 *
 * 【为什么合成一条】这里曾经有两份实现：卷帘的 `changeVelocity`（下限 0）与
 * 力度行的 `laneChangeVelocity`（下限 **1**）。同一个量两条规则，其中一条是错的 ——
 * 在力度行里把力度调到 0 是不可能的（菜单里的「设为力度 0」会静默变成 1）。
 *
 * 【为什么 0 是合法的】MIDI 的 note_on 力度 0 在协议上等价于 note_off，但 note_off
 * 用的是 **release velocity**，两者是不同的字段；力度 0 的音符在 DAW 里就是"听得见
 * 但几乎不出声"的一个值，用户有正当理由要它（做淡出、做测试）。一个把 0 静默改成 1
 * 的编辑器，是在替用户决定他的数据。
 */
export async function changeVelocity(
    ctx: MidiCommandContext,
    delta: number,
    indices?: readonly number[],
) {
    const { baseNotes, selectedIndices } = ctx;
    const scope = indices ?? selectedIndices();
    if (scope.length === 0) return;
    const base = baseNotes();
    const wanted = new Set(scope);
    const next = base.map((note, index) =>
        wanted.has(index)
            ? {
                  ...note,
                  velocity: clampNoteVelocity(note.velocity + delta),
              }
            : note,
    );
    await commitNotes(ctx, next, scope, "velocity");
}

export async function setVelocityFixed(ctx: MidiCommandContext, value: number) {
    const { baseNotes, selectedIndices } = ctx;
    const indices = selectedIndices();
    if (indices.length === 0) return;
    const next = planVelocity({
        base: baseNotes(),
        indices,
        edit: { kind: "absolute", value },
    });
    await commitNotes(ctx, next, indices, "velocity");
}

export async function toggleMuteSelected(ctx: MidiCommandContext) {
    const { baseNotes, selectedIndices } = ctx;
    const indices = selectedIndices();
    if (indices.length === 0) return;
    const base = baseNotes();
    const allMuted = indices.every((index) => base[index]?.muted === true);
    const next = base.map((note, index) =>
        indices.includes(index) ? { ...note, muted: !allMuted } : note,
    );
    await commitNotes(ctx, next, indices);
}
