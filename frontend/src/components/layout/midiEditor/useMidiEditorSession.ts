/**
 * MIDI 音符编辑器的**三层内容与会话**：`confirmed / pending / draft` + 选区 + 读写 + 试听。
 *
 * # 它做什么
 *
 * 只做**装配**：内容层（`useMidiEditorContent`）、选区层（`useMidiEditorSelection`）、
 * 会话层（`useMidiTakeSession`）按依赖顺序建立，再把它们的口子接起来。三层各自有
 * 自己的文件与头注，读那一层只需读那一个文件。
 *
 * # 两个环必须显式断开
 *
 * 1. **视口 → 会话**：会话首次打开时要中置音高，而中置是视口命令；视口又要等内容长度。
 *    于是 `earlyViewportRef` 提供两个稳定命令，视口就绪后由 `useMidiEditorViewportWiring`
 *    填进去。
 * 2. **会话 → 目标**：物化要读"作用于哪一段"，而目标要读会话给出的快照。于是
 *    `draftCreationRef` / `draftTargetRef` 是两个同步镜像：目标解析出来后写进去，
 *    物化在**调用那一刻**读它。
 *
 * # 为什么表达式三层住在这里
 *
 * 控制器行画的是**显示层**（`draft ?? pending ?? confirmed`），而显示层只有内容层
 * 知道。把"快照的表达式 → 内容层"这条写入与"显示层 → 画布"这条读取放在同一处，
 * 那一帧里音符与 CC 点就不会各读各的（旧实现里它们差一帧，用户看到点先消失再出现）。
 *
 * # 试听也在这里
 *
 * 试听读的是"草稿优先的试听设置"，而草稿就是会话层的 `previewDraft`；把它与内容
 * 放在同一处，"刚关掉试听、下一次点击就该静音"这件事不必等一次 IPC 回读。
 */

import React from "react";

import { setMidiEditorBinding } from "../../../features/session/sessionSlice";
import type {
    MidiExpressionEvent,
    MidiNote,
    MidiPreviewSettings,
} from "../../../features/midiEditor/types";
import type { MidiEditorSessionViewport } from "./midiEditorSessionCache";
import { useMidiTakeSession, type MidiDraftCreation } from "./useMidiTakeSession";
import { useMidiEditorContent } from "./useMidiEditorContent";
import { useMidiEditorSelection } from "./useMidiEditorSelection";
import { useMidiAudition } from "./useMidiAudition";
import { isSourceBypassed } from "../../../features/midiEditor/sourceBypass";
import type { AppDispatch } from "../../../app/store";
import type { MidiEditorSettings } from "../../../features/midiEditor/settings";
import type { MessageKey } from "../../../i18n/messages";

/** `useMidiEditorSession` 的输入。 */
export interface MidiEditorSessionWiringArgs {
    readonly clipId: string | null;
    readonly takeId: string;
    readonly isMidiClip: boolean;
    /** 绑定键（`clipId + takeId`，见 `midiEditorSessionCache`）。 */
    readonly bindingKey: string;
    readonly dispatch: AppDispatch;
    readonly t: (key: MessageKey) => string;
    /** 面板设置（只读通道过滤与三个试听开关）。 */
    readonly midiSettings: MidiEditorSettings;
}
function useMidiEditorSession(args: MidiEditorSessionWiringArgs) {
    const { clipId, takeId, isMidiClip, bindingKey, dispatch, t, midiSettings } = args;
    const { visibleChannels, auditionEnabled, auditionWhileDrawing, auditionWhileDragging } =
        midiSettings;

    /*
     * 内容三层（confirmed / pending / draft）与画布的瞬态层。
     *
     * 【为什么放在最前】选区、会话、视口、手势全部以它为输入；它自己只依赖 React。
     */
    const content = useMidiEditorContent();
    const {
        notes,
        pending,
        displayNotes,
        baseNotes,
        notesRef,
        pendingRef,
        marqueeRef,
        commitConfirmed,
        setPendingEdit,
        clearTransient,
        setHold,
        readHold,
        setHoldExpression,
        readDisplayExpression,
        setConfirmedExpression,
        expressionEpoch,
    } = content;

    /*
     * 视口的**间接层**（"请求一帧"与"中置音高"）。
     *
     * 【为什么不能直接传 `viewportRef`】视口要等内容长度（内容 + 快照），而快照由
     * 会话提供、会话又要等选区（`applySnapshot` 要保留选区）。把这两个命令做成稳定
     * 回调、在视口就绪后填进 ref，这条环就断开了 —— 而且选区每帧请求的帧仍然落到
     * 同一个内核。
     */
    const earlyViewportRef = React.useRef<{
        requestFrame: () => void;
        centerOnPitch: (pitch: number) => void;
    } | null>(null);
    const requestFrame = React.useCallback(() => earlyViewportRef.current?.requestFrame(), []);
    const centerOnPitch = React.useCallback(
        (pitch: number) => earlyViewportRef.current?.centerOnPitch(pitch),
        [],
    );

    /** 选区（handle 集合 + 锚点 + 框选预览）。 */
    const editorSelection = useMidiEditorSelection({
        notes,
        displayNotes,
        baseNotes,
        requestFrame,
        marqueeRef,
        visibleChannels,
    });

    const { selectionRef, selectionIntentionalRef, applySelection } = editorSelection;

    /*
     * 会话层（读 / 写 / 乐观事务 / 错误与提示）。见 `useMidiTakeSession` 头注。
     *
     * 【为什么在视口之前】`refreshTake` 首次打开时要把音高中置，而中置是视口命令；
     * 视口又要等内容长度（内容 + 快照）。会话只拿到一个"中置"的稳定回调，
     * 真正的视口在下面就绪后填进 `earlyViewportRef`。
     */
    /**
     * 草稿物化的创建参数（同步镜像）。
     *
     * 【为什么是 ref】会话层在 `itemTarget` 之前建立（它要先提供快照，而目标要读
     * 快照的角色），而物化要读目标。目标解析出来之后把答案写进这里，`materialize`
     * 在**调用那一刻**读它 —— 与 `earlyViewportRef` 同一条做法。
     */
    /**
     * 视口捕获器（延迟绑定）。
     *
     * 【为什么要一个 ref】物化发生在手势里，而视口 API 在它之后才建立（它要读
     * 画布长度，画布长度要读目标）。与 earlyViewportRef 同一条做法：先给一个
     * 恒定读取器，视口就绪后把实现填进去。
     */
    const captureViewportForDraftRef = React.useRef<(() => MidiEditorSessionViewport) | null>(null);

    const draftCreationRef = React.useRef<MidiDraftCreation | null>(null);
    const readDraftCreation = React.useCallback(() => draftCreationRef.current, []);
    /**
     * "现在是不是草稿态"的同步镜像（同一条延迟绑定）。
     */
    const draftTargetRef = React.useRef(false);

    const session = useMidiTakeSession({
        clipId,
        takeId,
        isMidiClip,
        bindingKey,
        dispatch,
        t,
        readDraftCreation,
        bindCreated: (next) => {
            dispatch(setMidiEditorBinding({ clipId: next.clipId, takeId: next.takeId }));
        },
        captureViewport: () => captureViewportForDraftRef.current?.() ?? null,
        notesRef,
        pendingRef,
        commitConfirmed,
        setPendingEdit,
        clearTransient,
        setHold,
        readHold,
        setHoldExpression,
        readDisplayExpression,
        isDraftTarget: () => draftTargetRef.current,
        selectionRef,
        selectionIntentionalRef,
        applySelection,
        centerOnPitch,
    });
    const { snapshot, previewDraft } = session;

    /** 宿主确认的控制器事件（快照）。 */
    const confirmedExpression = React.useMemo<readonly MidiExpressionEvent[]>(
        () => snapshot?.data.expression ?? [],
        [snapshot],
    );
    /*
     * 把确认层交给内容层。
     *
     * 【为什么在渲染期调】快照到达时 `commitConfirmed` 已经 repaint 过一次；
     * 这一次写入让**同一帧**的下一笔重绘读到新事件表。放进 effect 会晚一帧 ——
     * 那一帧里音符是新的、CC 点还是旧的。
     */
    setConfirmedExpression(confirmedExpression);

    /**
     * 控制器行画的就是这一份（弯音 / 某一个 CC 号的事件表）。
     *
     * 【为什么读的是**显示层**而不是快照】松手到回包之间 confirmed 还是旧表，
     * pending 才带着新表。读快照会让 CC 点先消失再出现。
     *
     * 【为什么必须 memo】它进了 `onExpressionPointerMove` 的依赖数组。裸表达式
     * 每次渲染都产生一个新数组，那个 useCallback 会跟着每次渲染重建 ——
     * 悬停监听的 identity 也就跟着变。
     */
    const expressionEvents = React.useMemo<readonly MidiExpressionEvent[]>(
        () => readDisplayExpression(),
        // eslint-disable-next-line react-hooks/exhaustive-deps -- 显示层在 ref 里，靠这三个信号通知
        [confirmedExpression, expressionEpoch, pending, readDisplayExpression],
    );

    /*
     * 试听设置**草稿优先**：用户刚在对话框里关掉试听，下一次点击就该是静音，
     * 而不是等一次 IPC 回读。工具条的试听按钮读的也是这一份。
     */
    const preview: MidiPreviewSettings | null = previewDraft ?? snapshot?.data.preview ?? null;
    /** 试听（界面反馈，见 `useMidiAudition` 头注）。 */
    const { audition, startAudition, stopAudition, auditionDrawNote, auditionDragNote } =
        useMidiAudition({
            preview,
            enabled: auditionEnabled,
            auditionWhileDrawing,
            auditionWhileDragging,
            /*
             * 来源片段：点音符听到的是**派生行**在这一刻的音高，而不是音符的名义音高。
             * 派生行由内核给出（snapshot.pitchSourceNotes），这里只做时间查表 ——
             * 前端不再自己压平一遍（I20）。
             */
            resolvePitch: React.useCallback(
                (note: MidiNote) => {
                    const state = snapshot?.pitchSource;
                    if (state == null || !state.enabled) return note.note;
                    // 旁通时试听原始音高（M-18）：A/B 对比必须同时包括耳朵。
                    if (isSourceBypassed()) return note.note;
                    const row = snapshot?.pitchSourceNotes ?? [];
                    for (const segment of row) {
                        if (
                            note.startSec >= segment.startSec - 1e-6 &&
                            note.startSec < segment.endSec + 1e-6
                        ) {
                            return segment.note;
                        }
                    }
                    return note.note;
                },
                [snapshot],
            ),
        });
    return {
        content,
        selection: editorSelection,
        session,
        earlyViewportRef,
        requestFrame,
        centerOnPitch,
        captureViewportForDraftRef,
        draftCreationRef,
        readDraftCreation,
        draftTargetRef,
        confirmedExpression,
        expressionEvents,
        preview,
        audition,
        startAudition,
        stopAudition,
        auditionDrawNote,
        auditionDragNote,
    };
}

/** `useMidiEditorSession` 的返回类型（三层内容 + 选区 + 会话 + 试听）。 */
export type MidiEditorSessionLayers = ReturnType<typeof useMidiEditorSession>;

export { useMidiEditorSession };
