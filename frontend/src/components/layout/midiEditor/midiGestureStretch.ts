/**
 * **时间伸缩**手势（`Alt` + 拖音符右缘）。
 *
 * 【为什么它单独成文件】它是一次手势的**几何**：把"拖到哪一秒"换算成比例，再让
 * 整组音符按比例缩放。手势表回答"哪种手势做什么"，不该同时装下每种手势的算术。
 */
import type { MidiGestureContext } from "./midiGestureTable";
import type { MidiGestureOf } from "./midiGestureState";
import { noSnapFor, snapGridFor } from "./midiGestureSnap";
import { stretchNotes } from "./midiTimeStretch";

/**
 * 时间伸缩：把"拖到哪一秒"换算成**比例**，整组按比例缩放（锚点 = 选区起点）。
 *
 * 【为什么按比例而不是按像素】伸缩的定义就是"变快 / 变慢"：拖到一半长，
 * 每个音符都该短一半。按像素加会让长音符变、短音符不变 —— 那不是伸缩，是变形。
 *
 * 【为什么锚点是选区起点】它与对话框里的「锚点 = 起点」是同一条规则；右键菜单 /
 * 对话框 / 拖拽三条入口因此说同一句话。
 */
export function stretchMove(
    gesture: MidiGestureOf<"stretch">,
    ctx: MidiGestureContext,
    event: globalThis.PointerEvent,
): void {
    const base = gesture.base;
    let minStart = Number.POSITIVE_INFINITY;
    let maxEnd = Number.NEGATIVE_INFINITY;
    for (const index of gesture.indices) {
        const note = base[index];
        if (!note) continue;
        minStart = Math.min(minStart, note.startSec);
        maxEnd = Math.max(maxEnd, note.endSec);
    }
    if (!Number.isFinite(minStart) || !Number.isFinite(maxEnd)) return;
    const originalSpan = maxEnd - minStart;
    if (originalSpan <= 1e-6) return;
    /* 落点先过吸附网格：伸缩到"下一格"是最常见的用法，而吸附关掉时它原样返回。 */
    const rawEnd = Math.max(minStart, gesture.lastPoint.sec);
    const endSec =
        ctx.snapEnabled && !noSnapFor(gesture, ctx, event)
            ? snapGridFor(gesture, ctx).snapSec(rawEnd)
            : rawEnd;
    const factor = Math.min(4, Math.max(0.1, (endSec - minStart) / originalSpan));
    const next = stretchNotes({
        notes: base,
        indices: gesture.indices,
        factor,
        anchor: "start",
        gridSec: ctx.grid.minStepSecAt(minStart),
    });
    if (!next) return;
    ctx.draftRef.current = next;
    const primary = next[gesture.primaryIndex];
    ctx.snapGuideRef.current = { startSec: null, endSec: primary?.endSec ?? null };
    if (primary) {
        ctx.readout.showPointer(event, [
            ctx.readoutPosition(primary.endSec),
            ctx.tVars("midi_readout_length_value", {
                label: ctx.t("midi_readout_length"),
                value: ctx.readoutDuration(primary.endSec - primary.startSec),
            }),
        ]);
    }
    ctx.repaint();
}
