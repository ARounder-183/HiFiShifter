/**
 * MIDI 音符编辑器的**交互接线**：指针落在哪、于是开哪一种手势、松手怎么收尾。
 *
 * # 它只是接线
 *
 * 三块画布（卷帘 / 力度行 / 控制器行）各有自己的状态机，各有自己的文件与头注。
 * 这里做的是**把它们接起来**：一次交互的唯一收口（`useMidiInteractionScope`）、
 * 画布坐标、以及"命中什么 → 开哪种手势"的入口。
 *
 * # 为什么手势状态机与画布入口要分开建
 *
 * 画布入口读 `beginGesture` / `applyCursor`（手势层的出口），而手势层读
 * `createNoteAtPoint` / `insertNotesAt`（命令层的入口）。两者都只依赖**已 memo 的
 * 回调**，因此顺序固定之后就没有环。
 *
 * # 一条不变量
 *
 * 三块画布共用**同一个** `gestureRef`：同一时刻只允许一个手势。力度手势与卷帘手势
 * 的收尾路径也因此是同一条（`finishGesture` 按 `gesture.kind` 分派）。
 */

import React from "react";

import {
    selectKeybinding,
    selectMergedKeybindings,
} from "../../../features/keybindings/keybindingsSlice";
import type { MidiExpressionEvent } from "../../../features/midiEditor/types";
import type { MidiGesture } from "./midiGestureState";
import type { GestureEndReason } from "../pianoRoll/gestures/pointerGesture";
import { useMidiTransport } from "./useMidiTransport";
import type { MidiLaneSpec } from "../../../features/midiEditor/lanes";
import { useMidiCommands } from "./useMidiCommands";
import { useMidiAudition } from "./useMidiAudition";
import { useMidiEditorHover } from "./useMidiEditorHover";
import { useMidiEditorMenu } from "./useMidiEditorMenu";
import { useMidiEditorGestures } from "./useMidiEditorGestures";
import { useMidiInteractionScope } from "./midiInteractionScope";
import { useMidiEditorCanvasHandlers } from "./useMidiEditorCanvasHandlers";
import { useMidiEditorLaneGestures } from "./useMidiEditorLaneGestures";
import { midiBarSec } from "./midiItemTarget";
import { MIDI_TIME_MAX_SEC } from "../../../features/midiEditor/takeLength";
import type { MidiEditorSettings } from "../../../features/midiEditor/settings";
import type { MessageKey } from "../../../i18n/messages";
import type { MidiEditorContent } from "./useMidiEditorContent";
import type { MidiEditorSelection } from "./useMidiEditorSelection";
import type { MidiTakeSession } from "./useMidiTakeSession";
import type { MidiEditorDerived } from "./useMidiEditorDerived";
import type { MidiEditorViewportApi } from "./useMidiViewportState";
import type { MidiEditorViewportWiringResult } from "./useMidiEditorViewportWiring";

/** `useMidiEditorInteraction` 的输入。 */
export interface MidiEditorInteractionArgs {
    readonly bindingKey: string;
    readonly canWrite: boolean;
    readonly content: MidiEditorContent;
    readonly editorSelection: MidiEditorSelection;
    readonly session: MidiTakeSession;
    readonly derived: MidiEditorDerived;
    readonly viewport: MidiEditorViewportApi;
    /** 读数层（`useMidiReadout` 的返回，见 `useMidiEditorViewportWiring`）。 */
    readonly readout: MidiEditorViewportWiringResult["readout"];
    readonly viewportRef: { current: MidiEditorViewportApi };
    readonly commands: ReturnType<typeof useMidiCommands>;
    readonly menuApi: ReturnType<typeof useMidiEditorMenu>;
    /** 双击力度柱：带着**这一次**的值打开（见 `openVelocityFixedDialog`）。 */
    readonly openVelocityFixedDialog: (value: number) => void;
    readonly startAudition: ReturnType<typeof useMidiAudition>["startAudition"];
    readonly stopAudition: ReturnType<typeof useMidiAudition>["stopAudition"];
    readonly auditionDrawNote: ReturnType<typeof useMidiAudition>["auditionDrawNote"];
    readonly auditionDragNote: ReturnType<typeof useMidiAudition>["auditionDragNote"];
    readonly midiSettings: MidiEditorSettings;
    readonly keybindings: ReturnType<typeof selectMergedKeybindings>;
    readonly kbMultiSelect: ReturnType<typeof selectKeybinding>;
    readonly kbRangeSelect: ReturnType<typeof selectKeybinding>;
    readonly kbCopyDrag: ReturnType<typeof selectKeybinding>;
    readonly kbNoSnap: ReturnType<typeof selectKeybinding>;
    readonly kbErase: ReturnType<typeof selectKeybinding>;
    readonly kbValueOnly: ReturnType<typeof selectKeybinding>;
    readonly kbVelocityRamp: ReturnType<typeof selectKeybinding>;
    readonly kbFineAdjust: ReturnType<typeof selectKeybinding>;
    readonly laneReadonlyFor: (spec: MidiLaneSpec) => boolean;
    readonly expressionEditChannelFor: (spec: MidiLaneSpec) => number;
    readonly expressionEventsRef: { current: readonly MidiExpressionEvent[] };
    /** 缩放锚点用的源域读取器（见 `useMidiEditorViewportWiring`）。 */
    readonly readPlayheadSourceSecForZoom: () => number | null;
    readonly editorBpm: number;
    readonly editorBeatsPerBar: number;
    readonly repaint: () => void;
    readonly requestFrame: () => void;
    readonly seekToSource: ReturnType<typeof useMidiTransport>["seekToSource"];
    readonly clearHover: () => void;
    readonly showNoteHoverAt: ReturnType<typeof useMidiEditorHover>["showNoteHoverAt"];
    readonly clearHoverKeepPointer: ReturnType<typeof useMidiEditorHover>["clearHoverKeepPointer"];
    readonly gestureRef: { current: MidiGesture | null };
    readonly gestureEndRef: { current: ((reason?: GestureEndReason) => void) | null };
    readonly longPressTimerRef: { current: number | null };
    readonly snapPitchRef: { current: (pitch: number) => number };
    readonly t: (key: MessageKey) => string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
}
function useMidiEditorInteraction(args: MidiEditorInteractionArgs) {
    const {
        bindingKey,
        canWrite,
        readout,
        openVelocityFixedDialog,
        startAudition,
        stopAudition,
        auditionDrawNote,
        auditionDragNote,
        midiSettings,
        keybindings,
        kbMultiSelect,
        kbRangeSelect,
        kbCopyDrag,
        kbNoSnap,
        kbErase,
        kbValueOnly,
        kbVelocityRamp,
        kbFineAdjust,
        laneReadonlyFor,
        expressionEditChannelFor,
        expressionEventsRef,
        readPlayheadSourceSecForZoom,
        editorBpm,
        editorBeatsPerBar,
        repaint,
        requestFrame,
        seekToSource,
        clearHover,
        showNoteHoverAt,
        clearHoverKeepPointer,
        gestureRef,
        gestureEndRef,
        longPressTimerRef,
        snapPitchRef,
        t,
        tVars,
    } = args;
    const { baseNotes, liveNotes, draftRef, marqueeRef, snapGuideRef } = args.content;
    const {
        selectionRef,
        selectionIntentionalRef,
        selectionAnchorRef,
        selectAgainst,
        applySelection,
        readSelectionPreview,
        updateMarqueePreview,
        commitMarqueeSelection,
    } = args.editorSelection;
    const { snapshotRef, loading, beginCommit, flushCommit, commitOps, showNotice } = args.session;
    const {
        musicalGrid,
        snapEnabled,
        noteLengthGrid,
        minLengthSec,
        takeLengthSec,
        readoutPosition,
        readoutDuration,
    } = args.derived;
    const { readViewport, scrollerRef } = args.viewport;
    const { viewportRef } = args;
    const { insertNotesAt, createNoteAt } = args.commands;
    const { openMenuAt, laneMenuRef, setLaneMenu } = args.menuApi;

    /** 画布坐标（视口坐标：0 = 卷帘左缘）。 */
    const canvasPoint = React.useCallback(
        (event: { clientX: number; clientY: number }) => {
            const rect = scrollerRef.current?.getBoundingClientRect();
            if (!rect) return { x: 0, y: 0 };
            return { x: event.clientX - rect.left, y: event.clientY - rect.top };
        },
        [scrollerRef],
    );

    // ── 瞬态收口 ────────────────────────────────────────────────────
    /*
     * 一次交互的**唯一**收口（I13）：草稿 / 框选 / 命中预览 / 吸附线 / 读数 /
     * 光标 / 拖动试听，七样都由 `begin` / `end` 一对管理。
     *
     * 【为什么在 gestures 之前】两个手势机都只是它的调用方；它自己只依赖内容层
     * 的 ref 与读数层，没有任何环。
     */
    const interactionScope = useMidiInteractionScope({
        draftRef,
        marqueeRef,
        snapGuideRef,
        canWrite,
        readout,
        clearHover,
        stopAudition,
        auditionDragNote,
        repaint,
    });

    // ── 手势状态机 ──────────────────────────────────────────────────
    /*
     * 一个 `gestureRef`、window 级的 move / up / cancel、边缘滚屏、光标
     * （见 `useMidiEditorGestures` 头注）。
     */
    const gestures = useMidiEditorGestures({
        interactionScope,
        canWrite,
        marqueeRef,
        snapGuideRef,
        draftRef,
        snapshotRef,
        selectionRef,
        selectionIntentionalRef,
        selectionAnchorRef,
        repaint,
        canvasPoint,
        readViewport,
        viewportRef,
        readout,
        readoutPosition,
        readoutDuration,
        t,
        tVars,
        clearHover,
        showNoteHoverAt,
        // 命中集合就是框选对象自己带的预览（没有第二个 ref）。
        readMarqueeHits: readSelectionPreview,
        commitMarqueeSelection,
        updateMarqueePreview,
        selectAgainst,
        applySelection,
        openMenuAt,
        beginCommit,
        commitOps,
        flushCommit,
        insertNotesAt,
        createNoteAt,
        seekToSource,
        stopAudition,
        auditionDrawNote,
        auditionDragNote,
        snapPitchRef,
        kbNoSnap,
        kbFineAdjust,
        keybindings,
        grid: musicalGrid,
        snapEnabled,
        barSec: midiBarSec(editorBpm, editorBeatsPerBar),
        noteLengthGrid,
        minLengthSec,
        midiSettings,
        takeLengthSec,
        /*
         * 吸附到播放头要用**同一个**读取器。它就是视口层那份延迟绑定的实现
         * （`latePlayheadSourceRef` 在传输层就绪后指向真正的读取器），因此两者
         * 在调用时刻逐字相同 —— 不存在"吸附用的播放头"和"画出来的播放头"。
         */
        readPlayheadSourceSec: readPlayheadSourceSecForZoom,
        showNotice,
        longPressTimerRef,
        gestureRef,
        gestureEndRef,
    });
    const { beginGesture, applyCursor, toolDefaultCursor } = gestures;

    // ── 画布指针 ────────────────────────────────────────────────────
    /*
     * 命中什么、按了什么修饰键、于是开哪一种手势（见
     * `useMidiEditorCanvasHandlers` 头注）。
     */
    const canvasHandlers = useMidiEditorCanvasHandlers({
        // 载入中不可交互（骨架屏正在画）；其余状态一律可交互 —— 空编辑器也有草稿。
        interactive: !loading,
        canWrite,
        gestureRef,
        gestureEndRef,
        beginGesture,
        canvasPoint,
        readViewport,
        applyCursor,
        toolDefaultCursor,
        clearHover,
        showNoteHoverAt,
        clearHoverKeepPointer,
        openMenuAt,
        repaint,
        baseNotes,
        liveNotes,
        draftRef,
        selectionRef,
        selectionIntentionalRef,
        selectionAnchorRef,
        applySelection,
        selectAgainst,
        commitOps,
        /*
         * 空白双击 = 在指针处新建一枚音符。
         *
         * 【为什么在这里包一层】"新建一枚"要读默认力度 / 通道 / 长度与吸附格，
         * 再走唯一的写路径（`insertNotesAt`）。画布处理器只回答"点在哪"。
         */
        createNoteAtPoint: React.useCallback(
            (sec: number, pitch: number) => {
                void insertNotesAt([createNoteAt(sec, pitch)]);
            },
            [createNoteAt, insertNotesAt],
        ),
        startAudition,
        longPressTimerRef,
        kbMultiSelect,
        kbRangeSelect,
        kbCopyDrag,
        kbNoSnap,
        kbErase,
        grid: musicalGrid,
        snapEnabled,
        visibleChannels: midiSettings.visibleChannels,
    });
    const {
        onCanvasPointerDown,
        onCanvasPointerMove,
        onCanvasPointerLeave,
        onCanvasDoubleClick,
        onCanvasContextMenu,
    } = canvasHandlers;

    // ── 控制器行手势 ─────────────────────────────────────────────────
    /*
     * 力度柱与控制器点的指针语义（见 `useMidiEditorLaneGestures` 头注）。
     *
     * 【为什么在 `beginGesture` 之后】力度手势与卷帘手势共用同一条收尾路径：
     * 松手时 `finishGesture` 按 `gesture.kind` 分派提交。两者共享"一次只允许一个
     * 手势"这条不变量，因此必须由同一份 `gestureRef` 把关。
     */
    const laneGestures = useMidiEditorLaneGestures({
        interactionScope,
        canWrite,
        grid: musicalGrid,
        snapEnabled,
        maxTimeSec: MIDI_TIME_MAX_SEC,
        barSec: midiBarSec(editorBpm, editorBeatsPerBar),
        viewportRef,
        kbNoSnap,
        kbValueOnly,
        kbErase,
        kbVelocityRamp,
        kbFineAdjust,
        kbMultiSelect,
        kbRangeSelect,
        baseNotes,
        selectionRef,
        selectAgainst,
        gestureRef,
        gestureEndRef,
        draftRef,
        laneMenuRef,
        setLaneMenu,
        beginCommit,
        flushCommit,
        commitOps,
        readout,
        readoutPosition,
        t,
        tVars,
        applyCursor,
        requestFrame,
        repaint,
        readViewport,
        expressionEventsRef,
        laneReadonlyFor,
        expressionEditChannelFor,
        openVelocityFixedDialog,
        seekToSource,
        readPlayheadSourceSec: readPlayheadSourceSecForZoom,
        resetKey: bindingKey,
    });
    const {
        onLanePointerDown,
        onLanePointerMove,
        onLanePointerLeave,
        onLaneDoubleClick,
        onLaneContextMenu,
        onLaneKeyDown,
        readExpressionEvents,
        readSelectedPointIndex,
        readHoverPointIndex,
    } = laneGestures;

    return {
        onCanvasPointerDown,
        onCanvasPointerMove,
        onCanvasPointerLeave,
        onCanvasDoubleClick,
        onCanvasContextMenu,
        onLanePointerDown,
        onLanePointerMove,
        onLanePointerLeave,
        onLaneDoubleClick,
        onLaneContextMenu,
        onLaneKeyDown,
        readExpressionEvents,
        readSelectedPointIndex,
        readHoverPointIndex,
    };
}

/** `useMidiEditorInteraction` 的返回类型（扁平模型的输入之一）。 */
export type MidiEditorInteractionResult = ReturnType<typeof useMidiEditorInteraction>;

export { useMidiEditorInteraction };
