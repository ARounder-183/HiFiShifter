/**
 * 卷帘手势的**唯一一张表**：每种手势"移动时做什么、松手时做什么"。
 *
 * # 为什么是表
 *
 * 旧实现是 900 多行 hook 里的一条 `if (gesture.kind === …)` 长链 —— 移动一条、
 * 收尾一条，两处各自 10 个分支。读的人要同时记住两张分支表才知道"拖到一半按 Esc
 * 会怎样"，而加一种手势要改两个地方、漏一个也不会有任何报错。
 *
 * 现在**种类是联合的判别式、表是穷尽的映射**（`satisfies` 对键做检查）：
 * 新增一种手势，联合里加一支，表里不加就编译失败。
 *
 * # 上下文
 *
 * 手势期间不能碰 React：表里的函数只写 ref（草稿、框选、吸附线）、只调稳定句柄
 * （提交、读数、试听）。这些句柄一次性打包成 `MidiGestureContext` —— 与旧实现
 * 的 30 个参数是同一批东西，但按需取用。
 */
import type React from "react";

import type { MidiEditOp, MidiNote } from "../../../features/midiEditor/types";
import type { MidiEditorSettings } from "../../../features/midiEditor/settings";
import type { MessageKey } from "../../../i18n/messages";
import { firstBinding, isModifierActive } from "../../../features/keybindings/keybindingsSlice";
import type { Keybinding } from "../../../features/keybindings/types";
import { midiToLabel } from "../pianoRoll/utils";
import type { MidiEditorViewportApi } from "./useMidiViewportState";
import type { MidiReadoutApi } from "./useMidiReadout";
import type { MidiCommitToken } from "./useMidiTakeSession";
import type { MidiSelectionAnchor } from "./midiSelection";
import {
    anchorFromPoint,
    applyRangeSelection,
    shouldCollapseSelectionOnDrag,
} from "./midiSelection";
import type { MidiCursor } from "./midiCursor";
import { liveEndLatch, type MidiSnapGuide, type MidiSnapLatch } from "./midiSnapLatch";
import {
    addErasedIndex,
    buildOpsForNextNotes,
    planDrawNote,
    planMoveNotes,
    planResizeNotes,
} from "./midiEditorState";
import { edgeBandForInput, hitNote } from "./midiHitTest";
import { handleAt, type MidiNoteHandle } from "./midiNoteIdentity";
import { planMidiGestureRelease } from "./midiGesturePlanner";
import type {
    MidiContentPoint,
    MidiGesture,
    MidiGestureBase,
    MidiGestureOf,
    MidiMarquee,
} from "./midiGestureState";
import { pitchAtY, xToSec, type MidiViewport } from "./midiViewport";
import type { MidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import { withMidiSnapTargets } from "../../../features/midiEditor/snapTargets";
import { installMarqueeModeCycler } from "../../../features/selection/marqueeModeCycler";

/**
 * 手势层需要的全部句柄。
 *
 * 字段与 `useMidiEditorGestures` 的入参一致 —— 那边只额外持有 `gestureRef` /
 * `gestureEndRef`（"同一时刻一个手势"的守卫，表本身不需要知道）。
 */
export interface MidiGestureContext {
    readonly canWrite: boolean;
    /**
     * 当前速度下**一小节**的秒数（= `midiBarSec(editorBpm, editorBeatsPerBar)`）。
     *
     * 【为什么手势层需要它】手势期间要按指针位置把可滚动的右界临时推出去
     * （`viewportRef.current.extendContentTo`），而"推多远"必须是一个**音乐**尺度：
     * 用户拖音符时按小节想事情，而"再给一小节"在任何速度下都够用。
     */
    readonly barSec: number;
    readonly marqueeRef: React.RefObject<MidiMarquee | null>;
    readonly snapGuideRef: React.RefObject<MidiSnapGuide | null>;
    readonly draftRef: React.RefObject<readonly MidiNote[] | null>;
    readonly snapshotRef: React.RefObject<unknown>;
    readonly selectionRef: React.RefObject<ReadonlySet<MidiNoteHandle>>;
    readonly selectionIntentionalRef: React.RefObject<boolean>;
    readonly selectionAnchorRef: React.RefObject<MidiSelectionAnchor | null>;
    readonly repaint: () => void;
    readonly canvasPoint: (event: { clientX: number; clientY: number }) => { x: number; y: number };
    readonly readViewport: () => MidiViewport;
    readonly viewportRef: React.RefObject<MidiEditorViewportApi>;
    readonly readout: MidiReadoutApi;
    readonly readoutPosition: (sec: number) => string;
    readonly readoutDuration: (sec: number) => string;
    readonly t: (key: MessageKey) => string;
    /** 模板文案（读数里的"标签 + 值"必须走模板键，不能拼接）。 */
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
    readonly clearHover: () => void;
    readonly showNoteHoverAt: (clientX: number, clientY: number) => void;
    /** 框选命中的下标（**只读**：矩形由收口清，见 midiInteractionScope）。 */
    readonly readMarqueeHits: () => ReadonlySet<number> | null;
    readonly commitMarqueeSelection: (
        gesture: MidiGestureBase,
        indices: ReadonlySet<number>,
    ) => void;
    readonly updateMarqueePreview: (gesture: MidiGesture, current: MidiContentPoint) => void;
    readonly selectAgainst: (
        table: readonly MidiNote[],
        indices: readonly number[],
        intentional: boolean,
    ) => void;
    readonly applySelection: (next: ReadonlySet<MidiNoteHandle>, intentional: boolean) => void;
    readonly openMenuAt: (
        clientX: number,
        clientY: number,
        point: { sec: number; pitch: number },
    ) => void;
    readonly beginCommit: (
        ops: MidiEditOp[],
        keepKeys?: ReadonlySet<MidiNoteHandle> | null,
    ) => MidiCommitToken | null;
    /**
     * 提交（**先保证有片段，再立 pending**）。
     *
     * 【为什么收尾必须走它】草稿态没有快照，`beginCommit` 会直接返回 null ——
     * 用户画出来的音符会因为"还没有 clip"而凭空消失。`commitOps` 是会话层
     * 唯一带物化的入口（见 `useMidiTakeSession`）。
     */
    readonly commitOps: (
        ops: MidiEditOp[],
        keepKeys?: ReadonlySet<MidiNoteHandle> | null,
    ) => Promise<boolean>;
    readonly flushCommit: (token: MidiCommitToken, attempt?: number) => Promise<boolean>;
    readonly insertNotesAt: (notes: readonly MidiNote[]) => Promise<unknown>;
    readonly createNoteAt: (
        sec: number,
        pitch: number,
        endSec?: number,
        latch?: MidiSnapLatch,
    ) => MidiNote;
    /** 定位播放头（导航，**不吸附**，见 I30）。 */
    readonly seekToSource: (sourceSec: number) => void;
    readonly stopAudition: () => void;
    readonly auditionDrawNote: (note: MidiNote) => void;
    /** 拖动已有音符时，主音符音高变化才发一个短音（去重 + 节流在 hook 里）。 */
    readonly auditionDragNote: (note: MidiNote | null) => void;
    readonly snapPitchRef: React.RefObject<(pitch: number) => number>;
    readonly kbNoSnap: Keybinding;
    readonly kbFineAdjust: Keybinding;
    /** 音乐网格（I18）：移动 / 拉伸 / 绘制的吸附都走它。 */
    readonly grid: MidiMusicalGrid;
    readonly snapEnabled: boolean;
    /** 片段边界（**源域**秒，见 I15）：移动 / 拉伸 / 绘制的硬边界。 */
    /** 新音符默认长度的时值网格（按落点所在段换算）。 */
    readonly noteLengthGrid: MidiMusicalGrid;
    readonly minLengthSec: number;
    readonly midiSettings: MidiEditorSettings;
    /** take 的内容长度（源域秒）：内容长度末端吸附的唯一来源。 */
    readonly takeLengthSec: number;
    /**
     * 播放头在**源域**的位置（`null` = 没有片段）。
     *
     * 【为什么必须有】"吸附到播放头"是一个用户能勾的设置项。旧实现在这里恒写
     * `null`，于是勾上之后`collectMidiSnapCandidates` 永远拿不到候选点 ——
     * 设置项在说谎。读取器由模型给（它已经持有 `playheadSecRef` 与片段）。
     */
    readonly readPlayheadSourceSec: () => number | null;
    readonly showNotice: (text: string) => void;
    /**
     * 拖拽开始时切换光标（右键拖动 = 框选，光标要变成十字）。
     *
     * 【复位为什么不在这里】复位属于"一次交互结束"，与草稿 / 框选 / 吸附线 / 读数
     * 一起由 `midiInteractionScope.end` 收口。表里再留一个 `resetCursor`，就等于
     * 承认"收尾时可能有人忘了复位" —— 那正是旧实现里平移结束后光标停在 grabbing
     * 的原因（D-03）。
     */
    readonly applyCursor: (next: MidiCursor, canvas: HTMLCanvasElement | null) => void;
    /** 键位表：框选模式的快捷键入口要用它。 */
    readonly keybindings: Readonly<Record<string, readonly Keybinding[]>>;
    /** 框选模式的安装/卸载句柄（收口统一 dispose）。 */
    readonly marqueeCyclerRef: React.RefObject<(() => void) | null>;
}

/** 一条手势的三个入口。 */
export interface MidiGestureHandler<G extends MidiGesture = MidiGesture> {
    /**
     * 越过 4px 阈值时的**一次性**副作用（光标、多选收拢）。
     *
     * 【为什么在表里】"右键拖动时显示十字""拖动多选时收成主音符"都是**这一种
     * 手势**的语义。写在状态机里就又是一条 `if (gesture.kind === …)`：加一种
     * 手势要改两个地方，漏一个不会有任何报错。
     *
     * 不写 = 这一种手势拖起来什么都不用额外做。
     */
    readonly onDragStart?: (gesture: G, ctx: MidiGestureContext) => void;
    readonly onMove: (
        gesture: G,
        ctx: MidiGestureContext,
        point: MidiContentPoint,
        event: globalThis.PointerEvent,
    ) => void;
    readonly onRelease: (
        gesture: G,
        ctx: MidiGestureContext,
        event: globalThis.PointerEvent | null,
    ) => void;
}

/** 这一次移动是否"免吸附"（按下时按住 Alt 的那一路永不吸附，与绘制同一条）。 */
function noSnapFor(
    gesture: MidiGestureBase,
    ctx: MidiGestureContext,
    event: globalThis.PointerEvent,
): boolean {
    return gesture.downMods.altKeyDown ? false : isModifierActive(ctx.kbNoSnap, event);
}

/** 移动读数：音名 + 音程（与绘制读数同一套模板键）。 */
function showNoteMoveReadout(
    ctx: MidiGestureContext,
    event: globalThis.PointerEvent,
    note: MidiNote | undefined,
    deltaPitch: number,
): void {
    if (!note) return;
    const label = midiToLabel(Math.round(note.note));
    ctx.readout.showPointer(event, [
        deltaPitch === 0
            ? label
            : ctx.tVars("midi_note_move_delta", {
                  pitch: label,
                  delta: (deltaPitch > 0 ? "+" : "") + String(deltaPitch),
              }),
    ]);
}

/**
 * 收尾：把草稿变成一次提交（移动 / 拉伸 / 力度共用）。
 *
 * 【先立 pending，再清 draft】`beginCommit` 是同步的：它把 pending 写进 ref 并立刻
 * `repaint()`。随后清 draft 再重绘，画布读到的就是 `pending.after` —— 用户看到
 * 音符**停在新位置**，而不是先回到原位。
 */
function commitDraft(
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
    ctx.draftRef.current = null;
    ctx.repaint();
    if (ops.length > 0) void ctx.commitOps(ops, keep);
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
function releaseAsRangeSelection(gesture: MidiGestureBase, ctx: MidiGestureContext): boolean {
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
function releaseAsBlankClick(gesture: MidiGestureBase, ctx: MidiGestureContext): void {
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
function releaseAsNoteClick(gesture: MidiGestureBase, ctx: MidiGestureContext): void {
    ctx.draftRef.current = null;
    // Shift 点击音符 = 从锚点到这里的范围**替换**（与时间轴同一语义）。
    if (releaseAsRangeSelection(gesture, ctx)) return;
    ctx.repaint();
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
function snapGridFor(gesture: MidiGestureBase, ctx: MidiGestureContext): MidiMusicalGrid {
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

/** 移动类手势（移动 / 左拉伸 / 右拉伸）的公共实现。 */
function moveLike(
    gesture: MidiGestureBase & {
        readonly indices: readonly number[];
        readonly primaryIndex: number;
    },
    ctx: MidiGestureContext,
    edge: "move" | "left" | "right",
    event: globalThis.PointerEvent,
): void {
    const view = ctx.readViewport();
    const dxPx = (gesture.lastPoint.sec - gesture.anchorPoint.sec) * view.pxPerSec;
    const dyPx = -(gesture.lastPoint.pitch - gesture.anchorPoint.pitch) * view.rowHeightPx;
    const noSnap = noSnapFor(gesture, ctx, event);

    if (edge === "move") {
        const plan = planMoveNotes({
            base: gesture.base,
            indices: gesture.indices,
            primaryIndex: gesture.primaryIndex,
            dxPx,
            dyPx,
            pxPerSec: view.pxPerSec,
            rowHeightPx: view.rowHeightPx,
            grid: snapGridFor(gesture, ctx),
            snapEnabled: ctx.snapEnabled && !noSnap,
            snapPitch: ctx.snapPitchRef.current,
        });
        if (!plan) return;
        ctx.draftRef.current = plan.notes;
        ctx.snapGuideRef.current = {
            startSec: null,
            endSec: plan.notes[gesture.primaryIndex]?.startSec ?? null,
        };
        showNoteMoveReadout(ctx, event, plan.notes[gesture.primaryIndex], plan.deltaPitch);
        ctx.auditionDragNote(plan.notes[gesture.primaryIndex] ?? null);
        ctx.repaint();
        return;
    }

    const plan = planResizeNotes({
        base: gesture.base,
        indices: gesture.indices,
        primaryIndex: gesture.primaryIndex,
        edge,
        dxPx,
        pxPerSec: view.pxPerSec,
        grid: snapGridFor(gesture, ctx),
        snapEnabled: ctx.snapEnabled && !noSnap,
    });
    if (!plan) return;
    ctx.draftRef.current = plan.notes;
    const primary = plan.notes[gesture.primaryIndex];
    ctx.snapGuideRef.current = {
        startSec: edge === "left" ? (primary?.startSec ?? null) : null,
        endSec: edge === "right" ? (primary?.endSec ?? null) : null,
    };
    if (primary) {
        ctx.readout.showPointer(event, [
            ctx.readoutPosition(edge === "left" ? primary.startSec : primary.endSec),
            ctx.tVars("midi_readout_length_value", {
                label: ctx.t("midi_readout_length"),
                value: ctx.readoutDuration(primary.endSec - primary.startSec),
            }),
        ]);
    }
    ctx.repaint();
}

/** 绘制：起点锁死、终点实时。 */
function drawMove(
    gesture: MidiGestureOf<"draw">,
    ctx: MidiGestureContext,
    point: MidiContentPoint,
    event: globalThis.PointerEvent,
): void {
    const endLatch = liveEndLatch(gesture.startLatch, isModifierActive(ctx.kbNoSnap, event));
    // 终点必须按实时 latch 重算：createNoteAt 的 endLatch 是起点那一份。
    const drawn = planDrawNote({
        anchorSec: gesture.anchorPoint.sec,
        anchorLatch: gesture.startLatch,
        endSec: point.sec,
        endLatch,
        pitch: Math.round(gesture.anchorPoint.pitch),
        grid: snapGridFor(gesture, ctx),
        lengthGrid: ctx.noteLengthGrid,
        velocity: ctx.midiSettings.defaultVelocity,
        channel: ctx.midiSettings.defaultChannel,
        snapPitch: ctx.snapPitchRef.current,
    });
    ctx.draftRef.current = [...gesture.base, drawn];
    ctx.snapGuideRef.current = { startSec: drawn.startSec, endSec: drawn.endSec };
    ctx.readout.showPointer(event, [
        ctx.readoutPosition(drawn.startSec),
        ctx.tVars("midi_readout_length_value", {
            label: ctx.t("midi_readout_length"),
            value: ctx.readoutDuration(drawn.endSec - drawn.startSec),
        }),
    ]);
    ctx.repaint();
}

/** 复制拖动：副本追加在 base 之后，原音符保持不动。 */
function copyMove(
    gesture: MidiGestureOf<"copy-move">,
    ctx: MidiGestureContext,
    event: globalThis.PointerEvent,
): void {
    const view = ctx.readViewport();
    const dxPx = (gesture.lastPoint.sec - gesture.anchorPoint.sec) * view.pxPerSec;
    const dyPx = -(gesture.lastPoint.pitch - gesture.anchorPoint.pitch) * view.rowHeightPx;
    const plan = planMoveNotes({
        base: gesture.base,
        indices: gesture.indices,
        primaryIndex: gesture.primaryIndex,
        dxPx,
        dyPx,
        pxPerSec: view.pxPerSec,
        rowHeightPx: view.rowHeightPx,
        grid: snapGridFor(gesture, ctx),
        snapEnabled: ctx.snapEnabled && !noSnapFor(gesture, ctx, event),
        // 音阶吸附：开启时整组落到音级上，和弦不变形（见 planMoveNotes）。
        snapPitch: ctx.snapPitchRef.current,
    });
    if (!plan) return;
    const copies: MidiNote[] = [];
    for (const index of gesture.indices) copies.push(plan.notes[index]!);
    ctx.draftRef.current = [...gesture.base, ...copies];
    ctx.snapGuideRef.current = {
        startSec: null,
        endSec: plan.notes[gesture.primaryIndex]?.startSec ?? null,
    };
    showNoteMoveReadout(ctx, event, plan.notes[gesture.primaryIndex], plan.deltaPitch);
    // 拖动试听：只有主音符的**音高真的变了**才发一个短音（去重 + 节流）。
    ctx.auditionDragNote(plan.notes[gesture.primaryIndex] ?? null);
    ctx.repaint();
}

/** 擦除：扫过哪一枚删哪一枚（手势期间只改草稿）。 */
function eraseMove(
    gesture: MidiGestureOf<"erase">,
    ctx: MidiGestureContext,
    _point: MidiContentPoint,
    event: globalThis.PointerEvent,
): void {
    const view = ctx.readViewport();
    const hit = hitNote({
        notes: gesture.base,
        v: view,
        xPx: gesture.lastX,
        yPx: gesture.lastY,
        edgeBandPx: edgeBandForInput(event.pointerType === "touch"),
        // 与初始命中 / 单击删除同一掩码：擦除拖动不能删掉隐藏通道里的音符。
        channelMask: ctx.midiSettings.visibleChannels,
    });
    if (!hit) return;
    if (!addErasedIndex(gesture.erased, hit.index)) return;
    ctx.draftRef.current = gesture.base.filter((_note, index) => !gesture.erased.has(index));
    ctx.repaint();
}

/** 框选（含右键拖动）：手势期间**不碰 React**，只更新预览 ref 并请求一帧。 */
function marqueeMove(gesture: MidiGesture, ctx: MidiGestureContext, point: MidiContentPoint): void {
    ctx.updateMarqueePreview(gesture, point);
}

/**
 * 拖拽开始：把多选收成主音符。
 *
 * 【为什么不是所有拖拽都收】"点到选区里再拖"的意图是移动整组，所以收成一个；
 * 而 Ctrl 复制（`copy-move`）必须保留多选 —— 用户要复制的是整组，收成一个
 * 就只复制一枚。`shouldCollapseSelectionOnDrag` 里那条"故意多选"的判据
 * 是两者共用的。
 */
function collapseSelectionOnDrag(
    gesture: MidiGestureOf<"move" | "resize-left" | "resize-right">,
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

/**
 * 拖拽开始：右键拖动 = 框选，光标切成十字。
 *
 * 【为什么要传画布】`applyCursor` 对 null 直接返回 —— 旧实现传 null，等于
 * 什么都没做（D-03）。捕获指针的那块画布才是有光标的那一块。
 */
function beginRightDrag(gesture: MidiGesture, ctx: MidiGestureContext): void {
    ctx.applyCursor("crosshair", gesture.captureTarget);
    if (gesture.kind !== "menu") return;
    ctx.marqueeCyclerRef.current?.();
    ctx.marqueeCyclerRef.current = installMarqueeModeCycler({
        cycleKeybinding: firstBinding(ctx.keybindings["selection.cycleMarqueeMode"]),
        fineAdjust: ctx.kbFineAdjust,
        getMode: () => (gesture.kind === "menu" ? gesture.marqueeMode : "normal"),
        setMode: (mode) => {
            if (gesture.kind !== "menu") return;
            gesture.marqueeMode = mode;
            const current = ctx.marqueeRef.current;
            if (current) ctx.marqueeRef.current = { ...current, mode };
        },
        onChanged: (pointer) => {
            if (gesture.kind !== "menu") return;
            /*
             * 左键切换时把**触发这次切换的事件**也算进落点：右键拖拽中补按左键
             * 产生的是 pointermove，若只等手势层的下一次 move，框会短暂停在
             * 上一次位置。快捷键没有指针事件，用 gesture.lastPoint（它本来就是
             * 最近一次指针位置）。
             */
            if (pointer) {
                const { x, y } = ctx.canvasPoint(pointer);
                const view = ctx.readViewport();
                gesture.lastPoint = { sec: xToSec(view, x), pitch: pitchAtY(view, y) };
                gesture.lastX = x;
                gesture.lastY = y;
            }
            ctx.updateMarqueePreview(gesture, gesture.lastPoint);
            ctx.repaint();
        },
    });
}

/**
 * 每种手势的移动 / 收尾。
 *
 * 【为什么 `satisfies` 而不是类型注解】它同时检查两件事：每个 `kind` 都有一条，
 * 且每条只接受自己那一支的参数类型。少了任何一条都是编译错误。
 */
export const MIDI_GESTURE_TABLE = {
    empty: {
        onMove: () => undefined,
        onRelease: (gesture, ctx) => releaseAsBlankClick(gesture, ctx),
    },
    draw: {
        onDragStart: (gesture, ctx) => ctx.applyCursor("crosshair", gesture.captureTarget),
        onMove: (gesture, ctx, point, event) => drawMove(gesture, ctx, point, event),
        onRelease: (gesture, ctx) => {
            if (!gesture.dragging) {
                releaseAsBlankClick(gesture, ctx);
                return;
            }
            const draft = ctx.draftRef.current;
            if (!draft) {
                ctx.repaint();
                return;
            }
            // 只提交**真正拖出来的那一枚**：drawIndex < 0 说明升级没有发生
            // （只读或起点在片段外），这时绝不能从 base 里捡一枚提交。
            const created = gesture.drawIndex >= 0 ? (draft[gesture.drawIndex] ?? null) : null;
            const release = planMidiGestureRelease({
                kind: "draw",
                dragging: true,
                hasDraftNote: created != null,
            });
            if (release !== "commit-draw" || !created) {
                ctx.draftRef.current = null;
                ctx.repaint();
                return;
            }
            /*
             * 【顺序：先提交，再清草稿】旧实现先清草稿再提交 —— 清的那一刻画布
             * 退回 confirmed（空编辑器里就是空），而建片段 + 绑定 + 等快照要几百
             * 毫秒，用户画下的第一枚音符会**先消失再出现**。
             *
             * 现在 `insertNotesAt` 的同步前缀会把结果立进**交接层**
             * （见 `commitOps` 的草稿分支），画布因此在同一帧里换了个来源继续画
             * 同一枚音符。草稿这时才可以安全清掉。
             */
            void ctx.insertNotesAt([created]);
            ctx.draftRef.current = null;
            ctx.repaint();
        },
    },
    move: {
        onDragStart: (gesture, ctx) => collapseSelectionOnDrag(gesture, ctx),
        onMove: (gesture, ctx, _point, event) => moveLike(gesture, ctx, "move", event),
        onRelease: (gesture, ctx) => {
            if (!gesture.dragging) {
                releaseAsNoteClick(gesture, ctx);
                return;
            }
            commitDraft(ctx, gesture, gesture.indices);
        },
    },
    "resize-left": {
        onDragStart: (gesture, ctx) => collapseSelectionOnDrag(gesture, ctx),
        onMove: (gesture, ctx, _point, event) => moveLike(gesture, ctx, "left", event),
        onRelease: (gesture, ctx) => {
            if (!gesture.dragging) {
                releaseAsNoteClick(gesture, ctx);
                return;
            }
            commitDraft(ctx, gesture, gesture.indices);
        },
    },
    "resize-right": {
        onDragStart: (gesture, ctx) => collapseSelectionOnDrag(gesture, ctx),
        onMove: (gesture, ctx, _point, event) => moveLike(gesture, ctx, "right", event),
        onRelease: (gesture, ctx) => {
            if (!gesture.dragging) {
                releaseAsNoteClick(gesture, ctx);
                return;
            }
            commitDraft(ctx, gesture, gesture.indices);
        },
    },
    "copy-move": {
        onMove: (gesture, ctx, _point, event) => copyMove(gesture, ctx, event),
        onRelease: (gesture, ctx) => {
            if (!gesture.dragging) {
                releaseAsNoteClick(gesture, ctx);
                return;
            }
            // 副本追加在 base 之后，取尾部即可（原音符保持不动）。
            const draft = ctx.draftRef.current;
            const copies = draft ? draft.slice(gesture.base.length) : [];
            ctx.draftRef.current = null;
            ctx.repaint();
            if (copies.length > 0) void ctx.insertNotesAt(copies);
        },
    },
    erase: {
        onMove: (gesture, ctx, point, event) => eraseMove(gesture, ctx, point, event),
        onRelease: (gesture, ctx) => {
            /*
             * 【判据是"擦掉了几个"，不是"有没有移动"】Alt+**单击**一枚音符同样是擦除：
             * 按下那一刻它已经被移出草稿（见 eraseMove 的起点处理）。按 dragging 判
             * 会把这次点击当成"普通单击"，直接丢掉草稿 —— Alt+单击永远不会删除任何
             * 音符，只有 Alt+拖动才会。两个动作语义相同，不该有两套收尾。
             */
            if (!gesture.dragging && gesture.erased.size === 0) {
                releaseAsNoteClick(gesture, ctx);
                return;
            }
            const indices = [...gesture.erased].sort((a, b) => a - b);
            const token =
                indices.length > 0
                    ? ctx.beginCommit([{ type: "remove_notes", indices }], new Set())
                    : null;
            ctx.draftRef.current = null;
            ctx.repaint();
            if (token) void ctx.flushCommit(token);
        },
    },
    menu: {
        onDragStart: (gesture, ctx) => beginRightDrag(gesture, ctx),
        onMove: (gesture, ctx, point) => marqueeMove(gesture, ctx, point),
        onRelease: (gesture, ctx, event) => {
            if (!gesture.dragging) {
                ctx.openMenuAt(event?.clientX ?? 0, event?.clientY ?? 0, gesture.lastPoint);
            } else {
                // 右键**拖动** = 框选：松手才提交选区（手势期间只更新预览）。
                // 命中集合**只读**：矩形由收口清（见 midiInteractionScope）。
                const hits = ctx.readMarqueeHits();
                if (hits) ctx.commitMarqueeSelection(gesture, hits);
            }
            ctx.repaint();
        },
    },
} satisfies { readonly [K in MidiGesture["kind"]]: MidiGestureHandler<MidiGestureOf<K>> };
