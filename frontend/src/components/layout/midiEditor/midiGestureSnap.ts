/**
 * 手势期间的**吸附网格**（两个手势模块共用）。
 *
 * 【为什么单独成文件】"这一次移动要不要吸附"与"吸附到哪张网格"是两个纯判定，
 * 而移动、拉伸、时间伸缩三处都要问同一组问题。写在手势表里会让那张表再多 40 行，
 * 而它已经是一张"每种手势做什么"的表 —— 判定不该混进排版。
 */
import { isModifierActive } from "../../../features/keybindings/keybindingsSlice";
import { withMidiSnapTargets } from "../../../features/midiEditor/snapTargets";
import type { MidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import type { MidiGestureBase } from "./midiGestureState";
import type { MidiGestureContext } from "./midiGestureTable";

/** 这一次移动是否"免吸附"（按下时按住 Alt 的那一路永不吸附，与绘制同一条）。 */
export function noSnapFor(
    gesture: MidiGestureBase,
    ctx: MidiGestureContext,
    event: globalThis.PointerEvent,
): boolean {
    return gesture.downMods.altKeyDown ? false : isModifierActive(ctx.kbNoSnap, event);
}

/**
 * 带**目标集合**的吸附网格（见 `features/midiEditor/snapTargets`）。
 *
 * 网格本身不带目标；这一层装饰器让"拖到内容末端"变成一次**吸附**而不是"顶住了"。
 * 三个 planner 仍然只认识 `grid.snapSec(sec)` —— 它们不需要知道这里发生了什么。
 *
 * 【为什么只有一个末端】这条 take 只有一个用户定义过的末端：**内容长度**
 * （= 循环点）。旧实现还喂进来一个"片段边界"，而那其实是**画布长度**
 * （max(内容, 工程, 4 小节) + 1 小节）—— 一个用户没设过、还会随工程里别的片段
 * 变化的派生数。吸到它，等于让音符自己跳到一个没人画过的地方。
 */
export function snapGridFor(gesture: MidiGestureBase, ctx: MidiGestureContext): MidiMusicalGrid {
    return withMidiSnapTargets(ctx.grid, {
        contentEndSec: ctx.takeLengthSec,
        /*
         * 播放头与音符吸附默认关（见 `DEFAULT_MIDI_SNAP_TARGETS`）；关着时
         * `withMidiSnapTargets` 不看这个字段，所以取值本身没有成本。
         */
        playheadSourceSec: ctx.readPlayheadSourceSec(),
        notes: gesture.base,
        targets: ctx.midiSettings.snapTargets,
        pxPerSec: ctx.readViewport().pxPerSec,
    });
}
