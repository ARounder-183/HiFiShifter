/**
 * 手势的**收尾与装配**：松手时把草稿变成一次提交，以及手势期间的边缘自动滚屏。
 *
 * 两者都只关心"手势开始之后、结束之前"的生命周期：收尾决定这一次交互的结局，
 * 边缘滚屏决定指针停在边缘时视图怎么继续走。移动时怎么算住在 `midiGestureTable`。
 */
import type { MidiNote } from "../../../features/midiEditor/types";
import { midiToLabel } from "../pianoRoll/utils";
import {
    anchorFromPoint,
    applyRangeSelection,
    shouldCollapseSelectionOnDrag,
} from "./midiSelection";
import { buildOpsForNextNotes } from "./midiEditorState";
import { handleAt, type MidiNoteHandle } from "./midiNoteIdentity";
import type { MidiGestureBase, MidiGestureOf } from "./midiGestureState";
import type { MidiGestureContext } from "./midiGestureTable";
import {
    createEdgeScrollDriver,
    type EdgeScrollDriver,
} from "../pianoRoll/kernel/edgeScrollDriver";
import {
    DEFAULT_EDGE_SCROLL_AXIS_POLICY,
    EDGE_SCROLL_MAX_AXIS_FRAME_MS,
    EDGE_SCROLL_MIN_STEP,
    createHorizontalEdgeScrollAxis,
    type EdgeScrollAxis,
} from "../pianoRoll/kernel/edgeScrollAxis";
import type { MidiEditorViewportApi } from "./useMidiViewportState";
import type { EdgeScrollAxes } from "../../../features/midiEditor/drawAxisPolicy";
import { maxScrollTopPx } from "./midiViewport";

/** 移动读数：音名 + 音程（与绘制读数同一套模板键）。 */
export function showNoteMoveReadout(
    ctx: MidiGestureContext,
    event: globalThis.PointerEvent,
    note: MidiNote | undefined,
    deltaPitch: number,
    axis: "free" | "x" | "y" = "free",
): void {
    if (!note) return;
    const label = midiToLabel(Math.round(note.note));
    const lines = [
        deltaPitch === 0
            ? label
            : ctx.tVars("midi_note_move_delta", {
                  pitch: label,
                  delta: (deltaPitch > 0 ? "+" : "") + String(deltaPitch),
              }),
    ];
    /*
     * 约束是**当前生效的那一条规则**，不属于"这一枚音符是什么"：因此它是读数气泡的
     * 第二行，而不是标题的一部分。`free` 时不显示 —— 没有约束就是默认行为，写出来
     * 只会让每一帧都多一行噪音。
     */
    if (axis === "x") lines.push(ctx.t("midi_readout_axis_x"));
    if (axis === "y") lines.push(ctx.t("midi_readout_axis_y"));
    ctx.readout.showPointer(event, lines);
}

/**
 * 收尾：把草稿变成一次提交（移动 / 拉伸 / 力度共用）。
 *
 * 【先立 pending，再清 draft】`beginCommit` 是同步的：它把 pending 写进 ref 并立刻
 * `repaint()`。随后清 draft 再重绘，画布读到的就是 `pending.after` —— 用户看到
 * 音符**停在新位置**，而不是先回到原位。
 */
export function commitDraft(
    ctx: MidiGestureContext,
    gesture: MidiGestureBase,
    indices: readonly number[],
): void {
    const draft = ctx.draftRef.current;
    if (!draft) {
        ctx.repaint();
        return;
    }
    const keep = new Set<MidiNoteHandle>();
    for (const index of indices) {
        const handle = handleAt(draft, index);
        if (handle) keep.add(handle);
    }
    const ops = buildOpsForNextNotes(gesture.base, draft);
    if (ops.length === 0) {
        ctx.draftRef.current = null;
        ctx.repaint();
        return;
    }
    /*
     * 【顺序承重】只有 commitOps 明确报告“pending / hold 已立好”之后才清
     * draft。清早了，第一帧会按 confirmed 的旧位置重绘 —— 用户看到音符先闪回
     * 原位，等回包再跳回来。`onStaged` 把这条顺序变成 API 形状，而不是注释。
     */
    let staged = false;
    void ctx
        .commitOps(ops, keep, {
            onStaged: () => {
                staged = true;
                ctx.draftRef.current = null;
                ctx.repaint();
            },
        })
        .then((ok) => {
            if (ok || staged) return;
            // 没有 stage 成功（例如快照已失效）：保留 draft，下一次移动仍可重试；
            // 但手势已经结束，至少让读数/画布保持一致。
            ctx.repaint();
        });
}

/**
 * Shift 点击 = 范围选择（空白与音符两条收尾共用）。
 *
 * 【为什么两条都要调它】时间轴上 Shift 点击空白与 Shift 点击对象是同一个动作：
 * 从锚点到这里的"时间 × 音高"矩形内全部选中，其它选择取消。MIDI 编辑器若只在
 * 空白分支做，用户 Shift 点音符就什么都不会发生 —— 而那是更常见的用法。
 *
 * 【锚点取点击点而不是被点音符的起点】连续 Shift 点击时，"上一次点在哪里"才是
 * 用户心里的范围端点。取音符起点会让第二次点击的范围莫名其妙地缩短半拍。
 *
 * @returns 是否处理了这次点击（true = 调用方不要再 seek / 不要重复重绘）。
 */
export function releaseAsRangeSelection(
    gesture: MidiGestureBase,
    ctx: MidiGestureContext,
): boolean {
    if (!gesture.downMods.rangeSelectActive) return false;
    if (!ctx.snapshotRef.current) return false;
    const anchor =
        ctx.selectionAnchorRef.current ??
        anchorFromPoint(gesture.anchorPoint.sec, gesture.anchorPoint.pitch);
    const result = applyRangeSelection({
        notes: gesture.base,
        anchor,
        targetSec: gesture.lastPoint.sec,
        targetPitch: gesture.lastPoint.pitch,
    });
    ctx.applySelection(result.selection, true);
    ctx.selectionAnchorRef.current = anchorFromPoint(
        gesture.lastPoint.sec,
        gesture.lastPoint.pitch,
    );
    ctx.repaint();
    return true;
}

/**
 * **空白**单击（没有越过阈值）的收尾：范围选择或定位播放头。
 *
 * 【空白单击只移动播放光标，绝不创建音符】单击与拖拽的差别不是"做不做"，而是
 * "拖出来了没有"。
 *
 * 【为什么范围选择在这里才发生】范围修饰键在点击上是"扩展选区"、在拖拽上是"免吸附"。
 * 若按下就做范围选择，用户按住它想拖音符时会先把选区改掉。范围选择也不 seek：
 * 用户在做选择，不是在做定位。
 */
export function releaseAsBlankClick(gesture: MidiGestureBase, ctx: MidiGestureContext): void {
    ctx.draftRef.current = null;
    // 范围选择优先：用户在做选择，不是在定位。
    if (releaseAsRangeSelection(gesture, ctx)) return;
    ctx.repaint();
    ctx.seekToSource(gesture.anchorPoint.sec);
}

/**
 * **音符**单击（没有越过阈值）的收尾：只选择，**不定位**。
 *
 * 【为什么与空白单击分开】点一个对象是"选中它"，不是"从这里开始播"。
 * 时间轴上点一个片段只选中、播放头不动；MIDI 编辑器里点一枚音符却会把播放头
 * 拖走 —— 于是播放中选音符会不断让音频跳位，同一件事在两个面板两个结果。
 *
 * 旧实现把两者合在 `releaseAsClick` 里，7 种手势共用它，其中 5 种是音符手势。
 */
export function releaseAsNoteClick(gesture: MidiGestureBase, ctx: MidiGestureContext): void {
    ctx.draftRef.current = null;
    // Shift 点击音符 = 从锚点到这里的范围**替换**（与时间轴同一语义）。
    if (releaseAsRangeSelection(gesture, ctx)) return;
    ctx.repaint();
}

/**
 * 拖拽开始：把多选收成主音符。
 *
 * 【为什么不是所有拖拽都收】"点到选区里再拖"的意图是移动整组，所以收成一个；
 * 而 Ctrl 复制（`copy-move`）必须保留多选 —— 用户要复制的是整组，收成一个
 * 就只复制一枚。`shouldCollapseSelectionOnDrag` 里那条"故意多选"的判据
 * 是两者共用的。
 */
export function collapseSelectionOnDrag(
    gesture: MidiGestureOf<"move" | "resize-left" | "resize-right" | "stretch">,
    ctx: MidiGestureContext,
): void {
    const anchorKey = handleAt(gesture.base, gesture.primaryIndex);
    if (
        !shouldCollapseSelectionOnDrag({
            selectionSize: gesture.indices.length,
            intentional: ctx.selectionIntentionalRef.current,
            anchorInSelection: anchorKey != null && ctx.selectionRef.current.has(anchorKey),
            copyModifier: false,
        })
    ) {
        return;
    }
    ctx.selectAgainst(gesture.base, [gesture.primaryIndex], false);
}

/** 边缘自动滚屏的满带速度（CSS px / 秒）。与参数编辑器的 420 / 720 同一量级。 */
const MIDI_EDGE_SCROLL_X_PX_PER_SEC = 1080;
const MIDI_EDGE_SCROLL_Y_PX_PER_SEC = 720;

/**
 * 竖直边缘滚屏轴（像素域）。
 *
 * 【为什么不用 createHorizontalEdgeScrollAxis】那一支的语义是"时间轴横向"，
 * 名字与下界（可为负）都是为参数编辑器的值域代理设计的。音高轴的 scrollTop
 * 恒在 [0, max] 内，直接用像素域更清楚。
 */
function createVerticalEdgeScrollAxis(options: {
    getScrollTop: () => number;
    setScrollTop: (next: number) => void;
    getMaxScrollTop: () => number;
    maxSpeedPxPerSec: number;
}): EdgeScrollAxis {
    return {
        id: "y",
        policy: DEFAULT_EDGE_SCROLL_AXIS_POLICY,
        maxFrameMs: EDGE_SCROLL_MAX_AXIS_FRAME_MS,
        canScroll: () => options.getMaxScrollTop() > 0,
        apply: (ratio, frameMs) => {
            const max = options.getMaxScrollTop();
            if (!(max > 0)) return false;
            const before = options.getScrollTop();
            const delta = (ratio * options.maxSpeedPxPerSec * Math.max(0, frameMs)) / 1000;
            if (!Number.isFinite(delta) || Math.abs(delta) < EDGE_SCROLL_MIN_STEP) return false;
            const next = Math.min(max, Math.max(0, before + delta));
            if (Math.abs(next - before) < EDGE_SCROLL_MIN_STEP) return false;
            options.setScrollTop(next);
            return true;
        },
    };
}

/** 一条手势一个驱动：两条轴共用同一份矩形（每帧只取一次 getBoundingClientRect）。 */
export function createMidiEdgeScrollDriver(args: {
    readonly viewportRef: React.RefObject<MidiEditorViewportApi>;
    /** 滚屏改变了视图：用同一个指针位置重算一次手势。 */
    readonly onScrolled: () => void;
    /** 本帧允许的轴（绘制手势只有水平轴）。 */
    readonly resolveAxes: () => EdgeScrollAxes;
}): EdgeScrollDriver {
    const { viewportRef, onScrolled, resolveAxes } = args;
    return createEdgeScrollDriver({
        getBounds: () => {
            const el = viewportRef.current.scrollerRef.current;
            if (!el) return null;
            const rect = el.getBoundingClientRect();
            return { left: rect.left, right: rect.right, top: rect.top, bottom: rect.bottom };
        },
        resolveAxes,
        axes: [
            createHorizontalEdgeScrollAxis({
                getScrollLeft: () => viewportRef.current.readViewport().scrollLeftPx,
                setScrollLeft: (next) => {
                    const view = viewportRef.current.readViewport();
                    viewportRef.current.scrollToPx(next, view.scrollTopPx);
                },
                // 上限**就是**内容宽（与时间轴 / 参数编辑器同一个数，见 midiScrollRange）。
                getMaxScrollLeft: () => viewportRef.current.readViewport().contentWidthPx,
                getMinScrollLeft: () => 0,
                maxSpeedPxPerSec: MIDI_EDGE_SCROLL_X_PX_PER_SEC,
            }),
            createVerticalEdgeScrollAxis({
                getScrollTop: () => viewportRef.current.readViewport().scrollTopPx,
                setScrollTop: (next) => {
                    const view = viewportRef.current.readViewport();
                    viewportRef.current.scrollToPx(view.scrollLeftPx, next);
                },
                getMaxScrollTop: () => maxScrollTopPx(viewportRef.current.readViewport()),
                maxSpeedPxPerSec: MIDI_EDGE_SCROLL_Y_PX_PER_SEC,
            }),
        ],
        onScrolled,
    });
}
