/**
 * MIDI 音符编辑器的**面板模型**：装配 + 派生视图字段。
 *
 * # 它现在只做两件事
 *
 * 1. **装配**：按依赖顺序建立各层，并把它们的读写口子接起来；
 * 2. **派生**：从各层算出视图直接读的那几个值（长度、网格、时间上下文、
 *    工程音窗、播放头是否在片段内…）。
 *
 * 它不实现任何一层。每一层都有自己的文件与头注，读那一层只需读那一个文件：
 *
 * | 层 | 文件 | 一句话 |
 * |---|---|---|
 * | 内容三层 + 瞬态层 | `useMidiEditorContent` | confirmed / pending / draft，唯一写入口 |
 * | 选区 | `useMidiEditorSelection` | handle 集合 + 锚点 + 框选预览 |
 * | 会话 | `useMidiTakeSession` | 读 / 写 / 乐观事务 / 错误与提示 |
 * | 视口 | `useMidiViewportState` | `MidiViewportKernel` 的唯一活真值 |
 * | 传输 | `useMidiTransport` | 播放头镜像、定位、标尺拖动 |
 * | 读数 | `useMidiReadout` | 五类读数、一个开关、一套定位 |
 * | 悬停 | `useMidiEditorHover` | 一个下标、一个读数、一条重算路径 |
 * | 试听 | `useMidiAudition` | WebAudio 试听（永不进导出） |
 * | 菜单 | `useMidiEditorMenu` | 两套落点、一条打开路径 |
 * | 命令 | `useMidiCommands` | 菜单 / 快捷键 / 菜单栏的唯一入口 |
 * | 手势状态机 | `useMidiEditorGestures` | 按下 → 移动 → 收尾 |
 * | 画布入口 | `useMidiEditorCanvasHandlers` | 命中什么 → 开哪种手势 |
 * | 控制器行 | `useMidiEditorLaneGestures` | 力度柱 + 控制器点 |
 *
 * # 装配顺序为什么是这个顺序
 *
 * 内容 → 选区 → 会话 → 视口 → 传输 → 读数 → 菜单 → 命令 → 手势 → 控制器行。
 *
 * 两个环必须显式断开，否则会变成"谁先声明谁赢"：
 * - 视口要等内容长度（内容 + 快照），而会话首次打开时又要中置音高 ——
 *   于是 `earlyViewportRef` 提供两个稳定命令，视口就绪后填进去；
 * - 命令层要读菜单的 ref，手势层要读命令的动作 —— 于是菜单与命令先建、
 *   手势后建，而"当前手势"这个 ref 由模型持有，悬停层因此也能读它。
 *
 * # 五条硬约束（全仓有效，不属于某一层）
 *
 * 1. **一个外壳**：绑定为空不是"换一个页面"，只是"没有内容"。模型接受
 *    `clipId: string | null`，并在空绑定下仍然提供全部只读能力。
 * 2. **一次手势 = 一次 IPC**。手势期间只改 `draftRef`（内存），松手才提交。
 * 3. **手势期间不触发 React 重渲染**。draft、框选、吸附线、读数全部走 ref。
 * 4. **三层状态**：`confirmed / pending / draft`，画布永远画
 *    `draft ?? pending.after ?? confirmed`。手势结束到 ack 之间**不清草稿**
 *    （旧实现在发 IPC 前就清，用户看到音符先闪回原位再跳到新位置）。
 * 5. **命令只有一个入口**：菜单、快捷键（`hifi:midiEditOp`）全部落到 `runCommand`。
 *
 * 指针表（REAPER 出厂默认）在 `useMidiEditorCanvasHandlers` 的头注里。
 */

import React from "react";

import { useAppDispatch, useAppSelector, useAppStore } from "../../../app/hooks";
import { useI18n } from "../../../i18n/I18nProvider";
import {
    setMidiEditorBinding,
    setScaleHighlightMode,
} from "../../../features/session/sessionSlice";
import type { ClipInfo } from "../../../features/session/sessionTypes";
import {
    isModifierActive,
    selectKeybinding,
    selectMergedKeybindings,
} from "../../../features/keybindings/keybindingsSlice";
import { resolveClipContentKind } from "../../../utils/clipContentKind";
import {
    canImportMidiAsClip,
    canReadHostMidi,
    canWriteHostMidi,
    isPluginMode,
} from "../../../services/hostCapabilities";
import { useAppTheme } from "../../../theme/AppThemeProvider";
import {
    legatoNotesLocal,
    projectToSource,
    quantizeNotesLocal,
    transposeNotesLocal,
} from "../../../features/midiEditor/midiEditorModel";
import { selectionChannelsOf } from "../../../features/midiEditor/channels";
import {
    type MidiExpressionEvent,
    type MidiNote,
    type MidiPreviewSettings,
} from "../../../features/midiEditor/types";
import type { MidiGesture } from "./midiGestureState";
import type { GestureEndReason } from "../pianoRoll/gestures/pointerGesture";
import { useMidiViewportState } from "./useMidiViewportState";
import { useMidiReadout } from "./useMidiReadout";
import { useMidiTransport } from "./useMidiTransport";
import { isActiveMidiEditorRoot, subscribeActiveMidiEditorRoot } from "./midiEditorActiveRoot";
import { indicesOfHandles } from "./midiNoteIdentity";
import { isMidiEditCommand, type MidiEditCommand, type MidiMenuCaps } from "./midiMenuModel";
import { resolveItemEndResizeBlock } from "./midiItemTarget";
import type { MidiLaneSpec } from "../../../features/midiEditor/lanes";
import { useMidiCommands } from "./useMidiCommands";
import type { MidiWheelBindings } from "./midiWheelMatrix";
import { midiSessionBindingKey, readMidiSession, writeMidiSession } from "./midiEditorSessionCache";
import { useMidiTakeSession } from "./useMidiTakeSession";
import { useMidiEditorContent } from "./useMidiEditorContent";
import { useMidiEditorSelection } from "./useMidiEditorSelection";
import { useMidiAudition } from "./useMidiAudition";
import { useMidiEditorHover } from "./useMidiEditorHover";
import { useMidiEditorMenu } from "./useMidiEditorMenu";
import { useMidiEditorGestures } from "./useMidiEditorGestures";
import { useMidiInteractionScope } from "./midiInteractionScope";
import { useMidiEditorCanvasHandlers } from "./useMidiEditorCanvasHandlers";
import { useMidiEditorLaneGestures } from "./useMidiEditorLaneGestures";
import { useMidiEditorDerived } from "./useMidiEditorDerived";
import { useMidiDraftItem } from "./useMidiDraftItem";
import { midiBarSec, midiDraftLengthSec, resolveMidiItemTarget } from "./midiItemTarget";
import { clampMidiItemLength } from "../../../features/midiEditor/settings";
import { lengthForRepeats, sourceEndForCycle } from "../../../features/midiEditor/loopCycle";
import { planQuantizePreview } from "../../../features/midiEditor/quantizePreview";
import { useMidiLoopAudition } from "./useMidiLoopAudition";
import { midiLoopCycleSec } from "../../../features/midiEditor/itemWindow";
import { resolveLoopRegion } from "../../../features/midiEditor/loopRegion";
import { itemBoundsOf } from "./midiItemBounds";
import { fetchTimeline } from "../../../features/session/sessionSlice";
import { paramsApi } from "../../../services/api/params";
import type { MidiBakeRequestPayload } from "../../../features/midiEditor/pitchSourceBake";
import { MIDI_PITCH_SOURCE_CHANNEL_COUNT } from "../../../features/midiEditor/pitchSource";
import {
    isSourceBypassed,
    setSourceBypassed,
    subscribeSourceBypass,
} from "../../../features/midiEditor/sourceBypass";
import {
    claimMidiEscape,
    readActiveMidiEditorRoot,
    setActiveMidiEditorRoot,
} from "./midiEditorActiveRoot";
import { setClipStateRemote } from "../../../features/session/thunks/timelineThunks";
import { useMidiGhostNotes } from "./useMidiGhostNotes";
import { diffTakeNotes } from "../../../features/midiEditor/takeDiff";
import { useMidiEditorTimeRange } from "./useMidiEditorTimeRange";
import { useMidiDialogs } from "./useMidiDialogs";
import {
    readNoteClipboardNotes,
    subscribeNoteClipboard,
} from "../../../features/midiEditor/noteClipboard";
import { clearMidiLayers, popTopMidiLayer } from "./midiLayerStack";
import { useMidiTakeRefresh } from "./useMidiTakeRefresh";
import type {
    MidiEditorFacades,
    MidiLanesModel,
    MidiRollModel,
    MidiShellModel,
    MidiToolbarModel,
} from "./midiModelFacades";

export { isActiveMidiEditorRoot, setActiveMidiEditorRoot } from "./midiEditorActiveRoot";

export type { MidiAnyGesture, MidiContentPoint, MidiGesture } from "./midiGestureState";

export interface MidiEditorModelArgs {
    readonly clipId: string | null;
    readonly takeId: string;
    readonly rootRef: React.RefObject<HTMLDivElement | null>;
}

export type { MidiDialog, MidiDialogKind, MidiDialogsApi } from "./midiDialogs";
export type { MidiPendingEdit } from "./midiEditorTransaction";

/** 会话阶段（只影响工具条状态片，不遮挡画布）。 */
export type MidiSessionPhase = "idle" | "opening" | "ready" | "refreshing";

function useMidiEditorModelFlat(args: MidiEditorModelArgs) {
    const { clipId, takeId, rootRef } = args;
    const dispatch = useAppDispatch();
    const store = useAppStore();
    const { t, tVars } = useI18n();
    const { mode: themeMode, fontFamily } = useAppTheme();
    const isDark = themeMode === "dark";

    const clips = useAppSelector((state) => state.session.clips);
    const tracks = useAppSelector((state) => state.session.tracks);
    /** 空编辑器落在哪条轨道（"选中轨道 → 第一条"）。 */
    const selectedTrackId = useAppSelector((state) => state.session.selectedTrackId);
    const bpm = useAppSelector((state) => state.session.bpm);
    const beatsPerBar = useAppSelector((state) => state.session.project.beatsPerBar);
    const midiSettings = useAppSelector((state) => state.session.midiEditor);
    const timelineSnap = useAppSelector((state) => state.session.timelineSnap);
    const primaryTimeUnit = useAppSelector((state) => state.session.primaryTimeUnit);
    const secondaryTimeUnit = useAppSelector((state) => state.session.secondaryTimeUnit);
    const rulerLabelSpacingPx = useAppSelector((state) => state.session.rulerLabelSpacingPx);
    const tempoMap = useAppSelector((state) => state.session.tempoMap);
    const scaleHighlightMode = useAppSelector((state) => state.session.scaleHighlightMode);
    const project = useAppSelector((state) => state.session.project);
    const isPlaying = useAppSelector((state) => state.session.runtime.isPlaying);
    /** 「弹出展示参数」：四类读数（琴键 / 手势 / 力度 / 控制器）的唯一开关。 */
    const showParamValuePopup = useAppSelector((state) => state.session.showParamValuePopup);
    /** 「基于播放光标缩放」：与时间轴 / 参数编辑器**同一个**开关。 */
    const playheadZoomEnabled = useAppSelector((state) => state.session.playheadZoomEnabled);
    const historyRevision = useAppSelector((state) => state.session.historyRevision);
    const keybindings = useAppSelector(selectMergedKeybindings);

    /*
     * 滚轮语义的八个修饰键绑定（与时间轴/参数编辑器同一套 ActionId）。
     * 只有这一处读取，六个表面共用同一份 —— 写死 Ctrl/Alt/Shift 会让
     * “用户改了键位但只有时间轴生效”这种缺陷无法被察觉。
     */
    const kbWheelHorizontalZoom = useAppSelector((s) =>
        selectKeybinding(s, "modifier.horizontalZoom"),
    );
    const kbWheelVerticalZoom = useAppSelector((s) =>
        selectKeybinding(s, "modifier.pianoRollVerticalZoom"),
    );
    const kbWheelScrollHorizontal = useAppSelector((s) =>
        selectKeybinding(s, "modifier.scrollHorizontal"),
    );
    const kbWheelScrollVertical = useAppSelector((s) =>
        selectKeybinding(s, "modifier.scrollVertical"),
    );
    const kbKeysVerticalScroll = useAppSelector((s) =>
        selectKeybinding(s, "modifier.pianoKeysVerticalScroll"),
    );
    const kbKeysVerticalZoom = useAppSelector((s) =>
        selectKeybinding(s, "modifier.pianoKeysVerticalZoom"),
    );
    const kbKeysHorizontalZoom = useAppSelector((s) =>
        selectKeybinding(s, "modifier.pianoKeysHorizontalZoom"),
    );
    const kbScrollbarZoom = useAppSelector((s) => selectKeybinding(s, "modifier.scrollbarZoom"));
    const wheelBindings = React.useMemo<MidiWheelBindings>(
        () => ({
            horizontalZoom: kbWheelHorizontalZoom,
            verticalZoom: kbWheelVerticalZoom,
            scrollHorizontal: kbWheelScrollHorizontal,
            scrollVertical: kbWheelScrollVertical,
            keysVerticalScroll: kbKeysVerticalScroll,
            keysVerticalZoom: kbKeysVerticalZoom,
            keysHorizontalZoom: kbKeysHorizontalZoom,
            scrollbarZoom: kbScrollbarZoom,
        }),
        [
            kbKeysHorizontalZoom,
            kbKeysVerticalScroll,
            kbKeysVerticalZoom,
            kbScrollbarZoom,
            kbWheelHorizontalZoom,
            kbWheelScrollHorizontal,
            kbWheelScrollVertical,
            kbWheelVerticalZoom,
        ],
    );

    const kbMultiSelect = useAppSelector((s) => selectKeybinding(s, "modifier.noteMultiSelect"));
    const kbRangeSelect = useAppSelector((s) => selectKeybinding(s, "modifier.noteRangeSelect"));
    const kbCopyDrag = useAppSelector((s) => selectKeybinding(s, "modifier.noteCopyDrag"));
    const kbNoSnap = useAppSelector((s) => selectKeybinding(s, "modifier.noteNoSnap"));
    /** 来源 A/B 旁通（M-18）：按住 = 临时按"没有来源"观察。 */
    const kbSourceBypass = useAppSelector((s) => selectKeybinding(s, "modifier.sourceBypass"));
    const kbFineAdjust = useAppSelector((s) => selectKeybinding(s, "modifier.noteFineAdjust"));
    const kbValueOnly = useAppSelector((s) => selectKeybinding(s, "modifier.noteValueOnly"));
    const kbTransportSeek = useAppSelector((s) => selectKeybinding(s, "modifier.transportSeek"));
    const kbErase = useAppSelector((s) => selectKeybinding(s, "modifier.noteErase"));
    const kbVelocityRamp = useAppSelector((s) => selectKeybinding(s, "modifier.noteVelocityRamp"));

    /**
     * 事件是否按住「免吸附」修饰键。
     *
     * 【为什么由模型回答】绑定（`modifier.noteNoSnap`）只在这里读得到。任何
     * 组件自己写 `event.shiftKey` 都会在用户改绑之后失效 —— 那是可发现性最差
     * 的一类缺陷（"设置里明明改了，只有这个手柄不听话"）。
     */
    const isNoSnapEvent = React.useCallback(
        (event: {
            readonly altKey: boolean;
            readonly ctrlKey: boolean;
            readonly shiftKey: boolean;
            readonly metaKey?: boolean;
        }) => isModifierActive(kbNoSnap, event),
        [kbNoSnap],
    );

    /**
     * 事件是否按住「Home/End 移动播放头」修饰键。
     *
     * 【为什么不再写 `event.ctrlKey || event.metaKey`】卷帘滚动容器的 Home/End
     * 默认是"滚到内容首尾"；按住修饰键才移动播放头。写死之后这条按键在键位设置里
     * 没有任何对应项，用户改不了、也发现不了（I8）。
     */
    const isTransportSeekEvent = React.useCallback(
        (event: {
            readonly altKey: boolean;
            readonly ctrlKey: boolean;
            readonly shiftKey: boolean;
            readonly metaKey?: boolean;
        }) => isModifierActive(kbTransportSeek, event),
        [kbTransportSeek],
    );

    const clip = React.useMemo<ClipInfo | null>(
        () => (clipId ? (clips.find((entry) => entry.id === clipId) ?? null) : null),
        [clipId, clips],
    );
    const isMidiClip = clip != null && resolveClipContentKind(clip) !== "audio";
    const bindingKey = midiSessionBindingKey(clipId, takeId || null);

    // ── 能力位 ──────────────────────────────────────────────────────
    /*
     * 插件里**只有活动 take 可写**：宿主的 `MIDI_SetAllEvts` 只对活动 take 开放，对其它
     * take 的写请求会被回成一句英文错误（"MIDI editing is limited to the active take
     * of a host item"）。与其让用户点一下再看到那句英文，不如在这里就把"不可写"算出来：
     * 工具条显示「只读：宿主只允许编辑活动 Take」，写入口全部消失。
     *
     * 独立 App 不受此限（后端本来就允许写任意 take）。
     */
    const takeReadonly =
        isPluginMode() && clip?.activeTakeId != null && takeId !== clip.activeTakeId;
    /** 宿主是否允许写入（与 take 无关的那一半）。 */
    const hostWritable = !isPluginMode() || canWriteHostMidi();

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
        notesRef,
        pendingRef,
        draftRef,
        marqueeRef,
        snapGuideRef,
        commitConfirmed,
        setPendingEdit,
        clearTransient,
        baseNotes,
        liveNotes,
        readDisplayNotes,
        readHoverIndex,
        applyHoverIndex,
        repaint,
        subscribePaint,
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
        visibleChannels: midiSettings.visibleChannels,
    });
    const {
        selection,
        selectionRef,
        selectionIntentionalRef,
        selectionAnchorRef,
        selectedNotes,
        applySelection,
        selectedIndices,
        applySelectionIndices,
        selectAgainst,
        readSelected,
        readSelectionPreview,
        updateMarqueePreview,
        commitMarqueeSelection,
    } = editorSelection;

    /*
     * 会话层（读 / 写 / 乐观事务 / 错误与提示）。见 `useMidiTakeSession` 头注。
     *
     * 【为什么在视口之前】`refreshTake` 首次打开时要把音高中置，而中置是视口命令；
     * 视口又要等内容长度（内容 + 快照）。会话只拿到一个"中置"的稳定回调，
     * 真正的视口在下面就绪后填进 `earlyViewportRef`。
     */
    /**
     * 提交前的"保证有片段"（空编辑器的草稿物化）。
     *
     * 【为什么是延迟绑定】会话层在 `itemTarget` 之前建立（它要提供快照，而目标要读
     * 快照的角色），而物化要读目标。与 `earlyViewportRef` 同一条做法：先给一个恒定
     * 的回调，目标就绪后把实现填进去。
     */
    const lateEnsureItemRef = React.useRef<(() => Promise<string | null>) | null>(null);
    const ensureItemForCommit = React.useCallback(
        () => lateEnsureItemRef.current?.() ?? Promise.resolve(null),
        [],
    );

    const session = useMidiTakeSession({
        clipId,
        takeId,
        isMidiClip,
        bindingKey,
        dispatch,
        t,
        ensureItem: ensureItemForCommit,
        notesRef,
        pendingRef,
        commitConfirmed,
        setPendingEdit,
        clearTransient,
        selectionRef,
        selectionIntentionalRef,
        applySelection,
        centerOnPitch,
    });
    const {
        snapshot,
        snapshotRef,
        phase,
        loading,
        previewDraft,
        setPreviewDraft,
        busy,
        error,
        errorDetail,
        notice,
        setError,
        showError,
        reportFailure,
        showNotice,
        refreshTake,
        beginCommit,
        flushCommit,
        commitOps,
        invalidateWrites,
    } = session;

    /*
     * 试听设置**草稿优先**：用户刚在对话框里关掉试听，下一次点击就该是静音，
     * 而不是等一次 IPC 回读。工具条的试听按钮读的也是这一份。
     */
    const preview: MidiPreviewSettings | null = previewDraft ?? snapshot?.data.preview ?? null;
    /** 试听（界面反馈，见 `useMidiAudition` 头注）。 */
    const { audition, startAudition, stopAudition, auditionDrawNote, auditionDragNote } =
        useMidiAudition({
            preview,
            enabled: midiSettings.auditionEnabled,
            auditionWhileDrawing: midiSettings.auditionWhileDrawing,
            auditionWhileDragging: midiSettings.auditionWhileDragging,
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

    // ── 状态 ────────────────────────────────────────────────────────
    /*
     * 音符剪贴板是**模块级单例**（见 `features/midiEditor/noteClipboard`）：
     * 两块面板共享，面板卸载不丢。这里只订阅"枚数"，用于工具条读数与菜单可用态。
     */
    const noteClipboard = React.useSyncExternalStore(
        subscribeNoteClipboard,
        readNoteClipboardNotes,
        readNoteClipboardNotes,
    );
    /*
     * 对话框：**一个联合**（见 `midiDialogs` 头注）。同一时刻至多一个，
     * 草稿按 kind 记忆；不再是 11 个布尔 + 14 个 useState。
     */
    const dialogs = useMidiDialogs(bindingKey);
    /** 稳定的「打开某一种对话框」句柄（见 `midiModelFacades` 的 toolbar 门面）。 */
    const openDialog = dialogs.open;
    /**
     * 双击力度柱要用的"带着**这一次**的值打开"（D-15）。
     *
     * 【为什么不是 `open`】`open("velocityFixed")` 会带回上一次的草稿值 —— 双击一根
     * 力度是 64 的柱子，对话框却预填 100，用户一按确定就把别的值写进去。`openWith`
     * 不读记忆，装的永远是这一根柱子的值。
     */
    const openDialogWith = dialogs.openWith;
    const openVelocityFixedDialog = React.useCallback(
        (value: number) => openDialogWith({ kind: "velocityFixed", value }),
        [openDialogWith],
    );
    /**
     * 音符检查器是**卷帘内的右轨**，不是对话框 —— 它必须与卷帘同时可见、同时可操作，
     * 因此不参与"一次只开一个"的联合。
     */
    const [inspectorOpen, setInspectorOpen] = React.useState(false);
    // ── refs（手势期间的可变状态）────────────────────────────────────
    /** 音阶吸附的**最新**实现（每渲染更新；手势里按 ref 读，避免闭包过期）。 */
    const snapPitchRef = React.useRef<(pitch: number) => number>((pitch) => pitch);
    /**
     * 同一时刻只允许一个手势。
     *
     * 【为什么由模型持有】悬停层要回答"现在有没有手势"，手势状态机要写它，
     * 画布入口要读它 —— 三处读的必须是**同一个** ref，否则"第二根手指按下"、
     * "收尾后重算悬停"这些路径就会各看各的。
     */
    const gestureRef = React.useRef<MidiGesture | null>(null);
    /** 取消当前手势（Escape / 历史跳转 / 宿主改了内容）。 */
    const gestureEndRef = React.useRef<((reason?: GestureEndReason) => void) | null>(null);
    const longPressTimerRef = React.useRef<number | null>(null);

    /**
     * 草稿片段的默认长度：**4 小节**（按工程 BPM 换算）。
     *
     * 【为什么是 4 小节而不是 4 秒】DAW 的默认新片段是"几个小节"——用户下一步
     * 一定是画音符，而音符按小节思考。4 秒在 60 BPM 下是 4 拍、在 180 BPM 下是 12 拍。
     */
    const draftLengthSec = React.useMemo(
        () => midiDraftLengthSec(midiBarSec(bpm, beatsPerBar)),
        [bpm, beatsPerBar],
    );

    /**
     * 草稿片段的长度**覆盖值**（`null` = 用默认 4 小节）。
     *
     * 【为什么草稿长度必须是可改的】空编辑器里末端手柄此前"线跟手走、松手弹回"
     * （F-07）：`setItemLength` 对 draft 直接返回，而手柄看起来是可拖的。草稿没有
     * clip，长度只能住在模型里；物化时它成为新片段的 `lengthSec`。
     */
    const [draftLengthOverride, setDraftLengthOverride] = React.useState<number | null>(null);
    const effectiveDraftLengthSec = draftLengthOverride ?? draftLengthSec;

    /**
     * 编辑器当前作用于哪一段（**片段边界的唯一真值**，见 `midiItemTarget`）。
     *
     * 【为什么在派生值之前】`lengthSec` 就是它给出的那条边界；派生值、视口内容宽、
     * 越界判定、末端命中带全部以它为输入（I14）。
     */
    const itemTarget = React.useMemo(
        () =>
            resolveMidiItemTarget({
                clip,
                isMidiClip,
                takeId: takeId || null,
                role: snapshot?.pitchSource ? "pitch_reference" : null,
                takeReadonly,
                hostWritable,
                fallbackTrackId: selectedTrackId ?? tracks[0]?.id ?? null,
                draftLengthSec: effectiveDraftLengthSec,
            }),
        [
            clip,
            effectiveDraftLengthSec,
            hostWritable,
            isMidiClip,
            selectedTrackId,
            snapshot?.pitchSource,
            takeId,
            takeReadonly,
            tracks,
        ],
    );

    /*
     * 循环试听（F-10）：把**一个周期**的内容按接缝反复播放，直到再按一次。
     *
     * 【为什么它必须与传输分开】传输播整个工程；想知道接缝对不对，得先摆好播放头、
     * 再确保别的轨道不吵。这条通道只服务"这一段的接缝"。
     *
     * 【为什么读的是已提交的窗口】它在每圈开始时重新规划（编辑中的改动半秒内可闻），
     * 而拖动期间草稿只活在 Area 的 ref 里 —— 为它再开一条读取器通路，等于让试听与
     * 画布各读一份窗口。
     */
    const loopAudition = useMidiLoopAudition({
        controller: audition,
        readNotes: readDisplayNotes,
        readRegion: () => {
            const region = resolveLoopRegion(itemTarget.itemWindow);
            return { startSec: region.startSec, endSec: region.endSec };
        },
        readCycleSec: () => midiLoopCycleSec(itemTarget.itemWindow),
        visibleChannels: midiSettings.visibleChannels,
        audibleChannels: preview?.channels ?? 0xffff,
        enabled: midiSettings.auditionEnabled,
        available: resolveLoopRegion(itemTarget.itemWindow).looped,
    });

    /**
     * 改片段长度（**唯一**提交入口）。
     *
     * 【为什么是 `set_clip_state` 而不是 MIDI 编辑操作】片段长度是**时间轴属性**：
     * 它决定矩形宽度、播放区间、宿主 item 的 `D_LENGTH`。MIDI 的 `set_length`
     * 改的是 take 的内容长度 —— 那是另一个数（I14）。时间轴拖右缘用的也是这一条。
     *
     * 一次拖动 / 一次按键 = 一个 `checkpoint` = 一个撤销单元。
     */
    const setItemLength = React.useCallback(
        (lengthSec: number) => {
            const next = clampMidiItemLength(lengthSec);
            if (itemTarget.kind === "item") {
                void dispatch(
                    setClipStateRemote({
                        clipId: itemTarget.clipId,
                        lengthSec: next,
                        checkpoint: true,
                    }),
                );
                return;
            }
            /*
             * 草稿：只改本地长度。没有 clip 可提交，也**不该**产生撤销步 ——
             * 用户的第一次撤销应该撤掉"画的第一枚音符"，而不是撤掉"调过的长度"。
             * 物化时这个长度随 `createMidiClip` 一起落盘（见 `useMidiDraftItem`）。
             */
            setDraftLengthOverride(next);
        },
        [dispatch, itemTarget],
    );

    /**
     * take 的**内容长度**（`length_sec`）—— 与片段长度是两个数（I14）。
     *
     * 【为什么它必须能被读到】"我把片段拖长了，右边为什么没有内容"是最高频的困惑，
     * 而它只有一个解释：**内容**在 12 s 结束，**片段**有 20 s。两个数此前只出现在
     * 信息对话框里，用户在做那件事的那一刻看不到。
     */
    const takeContentLengthSec = React.useMemo(
        () => Math.max(0, Number(snapshot?.data?.lengthSec ?? 0) || 0),
        [snapshot],
    );

    /**
     * 改**循环周期**（一份内容多长）—— 标尺括号右端的唯一写入口（F-01）。
     *
     * # 为什么写 `sourceEndSec`
     *
     * Loop 片段的 `[sourceStart, sourceEnd)` **就是**回绕窗口本身。后端
     * `clip_loop_period_sec` 与前端 `midiLoopCycleSec` 在没有宿主读数时都退回
     * 这个跨度 —— 再加一个可写字段就等于让"周期"有两个来源，而音频、音高曲线、
     * 参数块投影各按自己的时机读其中一个（"逐圈漂移"的配方）。
     *
     * # 为什么不改长度
     *
     * 两个数是正交的：周期是"一份内容多长"，长度是"播多久"。改周期而长度不动，
     * 圈数自动重算（`×K` 当场变），片段在时间轴上的右缘纹丝不动 —— 这正是
     * "我在改内容，不是在改播放范围"该有的反馈。
     */
    const setItemCycle = React.useCallback(
        (cycleSec: number) => {
            if (itemTarget.kind !== "item") return;
            const window = itemTarget.itemWindow;
            /*
             * 宿主读数优先且**不可写**：REAPER 的 take SOURCE SECTION 决定回绕，
             * 我们能改自己的投影，改不了宿主怎么播。见 `features/midiEditor/loopCycle`。
             */
            if (!window.loopEnabled || window.loopPeriodSec != null) return;
            const next = sourceEndForCycle(window, cycleSec);
            if (!Number.isFinite(next) || Math.abs(next - window.sourceEndSec) < 1e-6) return;
            void dispatch(
                setClipStateRemote({
                    clipId: itemTarget.clipId,
                    sourceEndSec: next,
                    checkpoint: true,
                }),
            );
        },
        [dispatch, itemTarget],
    );

    /**
     * 改**循环圈数**（播几次）—— `×K` 的唯一写入口。
     *
     * 圈数写的是**片段长度**（工程域），所以它最终落到 `setItemLength` 上；
     * 这里只做"圈数 → 长度"的换算（`lengthForRepeats`），让"哪个数写哪个字段"
     * 只有一处答案。
     */
    const setItemRepeats = React.useCallback(
        (repeatCount: number) => {
            if (itemTarget.kind !== "item") return;
            const window = itemTarget.itemWindow;
            if (!window.loopEnabled) return;
            setItemLength(lengthForRepeats(window, repeatCount));
        },
        [itemTarget, setItemLength],
    );

    /**
     * 收口：周期 = 内容末端（"一遍刚好播完"）。
     *
     * 【为什么不复用 `fitLengthToContent`】那个收口的是**长度**（Loop 上是"一圈"），
     * 本函数收口的是**周期**。两者在非 Loop 片段上恰好同值，在 Loop 片段上一个是
     * "播几次"、一个是"一份多长" —— 合成一个命令会让 Enter 键的含义随模式漂移。
     */
    const fitCycleToContent = React.useCallback(() => {
        if (itemTarget.kind !== "item") return;
        const window = itemTarget.itemWindow;
        if (!window.loopEnabled || window.loopPeriodSec != null) return;
        const maxEnd = readDisplayNotes().reduce(
            (max, note) => Math.max(max, note.endSec),
            window.sourceStartSec,
        );
        const cycle = maxEnd - window.sourceStartSec;
        if (!(cycle > 0)) return;
        setItemCycle(cycle);
    }, [itemTarget, readDisplayNotes, setItemCycle]);

    /*
     * 派生值（长度 / 网格 / 时间上下文 / 音阶 / 读数格式化 / 快捷键列）。
     * 见 `useMidiEditorDerived` 头注 —— 它们一个都不写状态，只回答"当前是什么"。
     */
    const derived = useMidiEditorDerived({
        itemTarget,
        snapshot,
        notes,
        pending,
        bpm,
        beatsPerBar,
        tempoMap,
        midiSettings,
        timelineSnap,
        project,
        scaleHighlightMode,
        primaryTimeUnit,
        secondaryTimeUnit,
        keybindings,
        isDark,
    });
    const {
        lengthSec,
        editorBpm,
        editorBeatsPerBar,
        editorTempoMap,
        contentLengthSec,
        grid,
        snapEnabled,
        showGhosts,
        musicalGrid,
        projectGrid,
        gridSec,
        gridSize,
        stepSecFor,
        minLengthSec,
        noteLengthGrid,
        scaleSegments,
        scalePitchClassesAt,
        snapPitchToScale,
        colors,
        timeContext,
        readoutPosition,
        readoutDuration,
        snapModifierKeybinding,
        shortcutLabels,
    } = derived;
    snapPitchRef.current = snapPitchToScale;

    /**
     * 量化对话框打开时的**落点预览**（F-02）。
     *
     * 【为什么预览住在模型里而不是对话框里】它要读"当前选中哪几枚 + 当前网格 +
     * 当前强度"，而对话框只持有一份草稿。模型是唯一同时看得见这三样东西的地方。
     *
     * 【为什么是`useMemo` 而不是每帧重算】它只在"选区 / 草稿参数 / 网格"变化时
     * 需要重算 —— 滚动与缩放不该重新规划一次量化。
     */
    const quantizePreview = React.useMemo(() => {
        const dialog = dialogs.current;
        if (dialog.kind !== "quantize") return null;
        const indices = indicesOfHandles(notes, selection);
        if (indices.length === 0) return null;
        const moves = planQuantizePreview({
            notes,
            indices,
            grid: musicalGrid,
            strength: Math.max(0, Math.min(1, dialog.strength / 100)),
            target: dialog.target,
        });
        return moves.length > 0 ? moves : null;
    }, [dialogs, musicalGrid, notes, selection]);

    /** 片段源域边界：所有 `plan*` / 夹取 / 越界的**唯一**入参（I15）。 */
    const itemBounds = React.useMemo(() => itemBoundsOf(itemTarget.itemWindow), [itemTarget]);
    /** 工程一小节秒数：草稿收口与 Page 步进用（片段末端走 `projectGrid`）。 */
    const barSec = React.useMemo(() => projectGrid.barSecAt(0), [projectGrid]);

    const cachedSession = React.useMemo(() => readMidiSession(bindingKey), [bindingKey]);

    /**
     * 缩放锚点要读"播放头此刻在源域的哪一秒"。
     *
     * 【为什么是一个延迟绑定的 ref】播放头位置来自传输层，而传输层依赖视口
     * （它要 `scrollToPx`）。同一个环已经用 `earlyViewportRef` 破过一次，
     * 这里用同一条做法：先给一个恒定的读取器，就绪后把实现填进去。
     */
    const latePlayheadSourceRef = React.useRef<() => number | null>(() => null);
    const readPlayheadSourceSecForZoom = React.useCallback(
        () => latePlayheadSourceRef.current(),
        [],
    );

    /**
     * 草稿片段（空编辑器）在**工程域**的起点。
     *
     * 【为什么必须冻结】空编辑器里卷帘的 0 秒不是工程的 0 秒，而是"开始编辑时
     * 新建的那个片段"的起点。若它跟着播放头走，就会形成反馈：点标尺 → 播放头动
     * → 原点跟着动 → 再点又动。因此只在**进入草稿态**那一刻取一次（见下面的 effect）。
     */
    const draftStartSecRef = React.useRef(0);
    const readDraftStartSec = React.useCallback(() => draftStartSecRef.current, []);

    /*
     * 换绑定（或换片段）时把草稿长度恢复成默认值：上一段被拖过的长度属于上一段，
     * 带过去会让"新建的空片段"莫名其妙地比 4 小节长。
     */
    React.useEffect(() => {
        setDraftLengthOverride(null);
    }, [bindingKey]);

    /** 新片段的默认名字（模板键 + 序号：五语言各自一份，不是硬编码 "MIDI 1"）。 */
    const nextDraftName = React.useCallback(
        () =>
            tVars("midi_default_clip_name", {
                n: clips.filter((entry) => resolveClipContentKind(entry) !== "audio").length + 1,
            }),
        [clips, tVars],
    );

    /**
     * 草稿的**物化**：空编辑器里的第一次写入先建一个真实片段。
     *
     * 【为什么在视口之后】它要读 `readDraftStartSec`（延迟绑定），而那个读取器与
     * 视口共用同一段装配顺序。
     */
    const draftItem = useMidiDraftItem({
        itemTarget,
        readDraftStartSec,
        draftLengthSec: effectiveDraftLengthSec,
        readSnapshot: () => snapshotRef.current,
        bind: (createdClipId) => {
            dispatch(setMidiEditorBinding({ clipId: createdClipId, takeId: null }));
        },
        nextName: nextDraftName,
        dispatch,
    });
    // 会话层的提交入口从此有了"保证有片段"的那一半（见 `ensureItemForCommit`）。
    lateEnsureItemRef.current = draftItem.ensureItem;

    const viewportApi = useMidiViewportState({
        playheadZoomEnabled,
        readPlayheadSourceSec: readPlayheadSourceSecForZoom,
        rootRef,
        lengthSec: contentLengthSec,
        primaryUnit: primaryTimeUnit,
        secondaryUnit: secondaryTimeUnit,
        bpm: editorBpm,
        beatsPerBar: editorBeatsPerBar,
        grid,
        minLabelSpacingPx: rulerLabelSpacingPx,
        minGridSpacingPx: timelineSnap.gridMinSpacingPx,
        swingPercent: midiSettings.swingEnabled ? midiSettings.swingPercent : 0,
        tempoMap: editorTempoMap,
        wheelBindings,
        initialViewport: cachedSession?.viewport ?? null,
        restoreKey: bindingKey,
    });
    const { readViewport, subscribe } = viewportApi;

    /**
     * 视口 API 的**最新值**（命令式访问用）。
     *
     * 【为什么不能把 `viewportApi` 放进 effect 的依赖】它每次渲染都返回一个新的
     * 对象字面量（成员都是稳定的 useCallback，但袋子本身每次都是新的）。写进依赖
     * 等于“每次渲染都变”，effect 会因此每渲染后重跑、各自 setState、再渲染 ——
     * 浏览器里报 Maximum update depth exceeded。
     */
    const viewportRef = React.useRef(viewportApi);
    viewportRef.current = viewportApi;
    /*
     * 填上"视口就绪之前就要能调用"的两个命令（见 `earlyViewportRef`）。
     *
     * 【为什么在渲染期赋值】与 `viewportRef.current = viewportApi` 同一条：这里写的是
     * 一个 ref，不触发渲染；而任何事件（选区请求帧 / 首次打开中置音高）都发生在
     * 本次提交之后，读到的必然是最新视口。
     */
    earlyViewportRef.current = {
        requestFrame: () => viewportApi.kernel.requestFrame(),
        centerOnPitch: viewportApi.centerOnPitch,
    };

    /*
     * 传输层（播放头镜像 / 定位 / 标尺拖动）单独成 hook，见 `useMidiTransport`。
     *
     * 【为什么在视口之后】定位会顺带滚动视口（`locateClipStart`），需要
     * `viewportRef`；而视口 API 在模型顶部就绪。
     */
    const transport = useMidiTransport({
        clip,
        readDraftStartSec,
        dispatch,
        store,
        readViewport,
        subscribeViewport: viewportApi.subscribe,
        viewportRef,
    });
    const { playheadSecRef, seekToSource, locateClipStart, seekClipEdge, onRulerPointerDown } =
        transport;
    /*
     * 读数层（四类读数、一个开关）。见 `useMidiReadout` 的头注。
     *
     * 容器 rect 取**面板根节点**：指针气泡与轴列气泡都在面板坐标系里定位，因此同一个
     * 节点既能服务卷帘、琴键，也能服务 lane（lane 在滚动容器之外）。
     */
    const readout = useMidiReadout({
        enabled: showParamValuePopup,
        getContainerRect: () => rootRef.current?.getBoundingClientRect() ?? null,
    });

    /*
     * 时间范围（M-02）：标尺顶部 6px 的拖动带。
     *
     * 【为什么在 transport 之后】范围拖动与 seek 共用同一份视口读数与同一个
     * "指针 → 内容秒"投影；放在 transport 之后就保证了这一点。
     */
    const { onTimeRangePointerDown } = useMidiEditorTimeRange({
        bindingKey,
        readViewport,
        baseNotes,
        selectionRef,
        selectAgainst,
        requestFrame,
        readout,
        // 读数只报「这一段是从哪到哪」：范围是时间概念，不是音高概念。
        describeRange: (startSec, endSec) => [
            tVars("midi_readout_range", {
                start: readoutPosition(startSec),
                end: readoutPosition(endSec),
            }),
        ],
    });
    /*
     * 进入草稿态：把原点冻结在**此刻**的播放头。
     *
     * 依赖里只有"是不是草稿"与绑定键 —— 播放头移动不会重新冻结（见
     * `draftStartSecRef` 的说明）。
     */
    React.useEffect(() => {
        if (itemTarget.kind !== "draft") return;
        draftStartSecRef.current = Math.max(0, playheadSecRef.current);
    }, [bindingKey, itemTarget.kind, playheadSecRef]);

    /**
     * 控制器行画的就是这一份（弯音 / 某一个 CC 号的事件表）。
     *
     * 【为什么必须 memo】它进了 `onExpressionPointerMove` 的依赖数组。裸表达式
     * （`snapshot?.data.expression ?? []`）每次渲染都产生一个新数组，那个 useCallback
     * 会跟着每次渲染重建 —— 悬停监听的 identity 也就跟着变。
     */
    const expressionEvents = React.useMemo<readonly MidiExpressionEvent[]>(
        () => snapshot?.data.expression ?? [],
        [snapshot],
    );
    /*
     * 控制器事件的**同步镜像**。
     *
     * 【为什么由模型持有】命令层（先建立）与控制器手势层（后建立）都要读它；
     * 让模型持有这份镜像，两层就都只依赖一个 ref，不必互相等待。
     */
    const expressionEventsRef = React.useRef<readonly MidiExpressionEvent[]>(expressionEvents);
    expressionEventsRef.current = expressionEvents;
    /*
     * ── 行栈 ────────────────────────────────────────────────────────
     *
     * 行栈是**一份数组**（`midiSettings.lanes`），每一条自带源 / 高度 / 通道过滤。
     * 下面这组派生值回答"某一行现在能不能写、写进哪个通道、画哪份事件"。
     *
     * 【为什么提前到命令层之前】lane 右键菜单与命令都要读它们（只读时写入项禁用）。
     * 放在 `useMidiCommands` 之后会形成"命令层引用尚未声明的变量"。
     */
    const laneSpecs = midiSettings.lanes;
    const expressionRoundTrip = snapshot?.expressionRoundTrip ?? "full";
    /**
     * 这一行是否只读。
     *
     * 力度行只受"能不能写音符"约束；控制器行还要看**往返能力位**（含 SysEx / Meta
     * 的 take 写回去会丢事件）。逐行判断而不是全局一个布尔：同一份 take 上，力度
     * 可写而 CC 不可写是常态。
     */
    const laneReadonlyFor = React.useCallback(
        (spec: MidiLaneSpec): boolean =>
            spec.source.kind !== "velocity" && expressionRoundTrip !== "full",
        [expressionRoundTrip],
    );
    const laneReadonlyReasonFor = React.useCallback(
        (spec: MidiLaneSpec): string | null =>
            laneReadonlyFor(spec) ? t("midi_lane_roundtrip_partial") : null,
        [laneReadonlyFor, t],
    );
    /**
     * 新点写进哪个通道。
     *
     * 【为什么不是这一行的显示通道】它可以是 null（"全部通道"只用于**显示**）。
     * 写事件必须有具体通道：优先用这一行选的通道，其次选区里唯一的通道，最后通道 1
     * —— 与 DAW 里"没选通道就写第一条"的默认一致。
     */
    const expressionEditChannelFor = React.useCallback(
        (spec: MidiLaneSpec): number => {
            if (spec.channel != null) return spec.channel;
            const channels = new Set(
                indicesOfHandles(notes, selection).map(
                    (index) => Math.round(notes[index]!.channel) & 15,
                ),
            );
            if (channels.size === 1) return [...channels][0]!;
            return 0;
        },
        [notes, selection],
    );

    /*
     * 视口变化（滚动 / 缩放 / 手势请求的帧）都要重绘画布。
     *
     * 【为什么注册成内核图层】滚动与框选都只改 ref 并 `requestFrame()`：内核把同一帧里
     * 的所有请求合并成一次 `paintNow`，这里再转成一次画布重绘。若仍然用
     * `subscribe(repaint)` + 每个 move 直接 `repaint()`，120Hz 指针就会画出 120 帧
     * 谁也看不到的中间态。
     */
    React.useEffect(
        () => viewportApi.kernel.subscribeFrame({ name: "midi-panel", paint: () => repaint() }),
        [repaint, viewportApi.kernel],
    );

    /*
     * 视口回写会话缓存（100ms 节流）。
     *
     * 【为什么不 setState】视口是“用户离开时停在哪”的意图，不是渲染输入；写缓存
     * 不触发任何渲染。节流让连续滚动只写最后一次。
     */
    React.useEffect(() => {
        if (!bindingKey) return;
        let handle: number | null = null;
        const flush = () => {
            handle = null;
            writeMidiSession(bindingKey, { viewport: viewportRef.current.captureViewport() });
        };
        const unsubscribe = subscribe(() => {
            if (handle != null) return;
            handle = window.setTimeout(flush, 100);
        });
        return () => {
            unsubscribe();
            if (handle != null) window.clearTimeout(handle);
            flush();
        };
    }, [bindingKey, subscribe]);

    // ── 能力位（`takeReadonly` / `hostWritable` 见文件上方）──────────
    const canWrite = hostWritable && !takeReadonly;
    /**
     * 释放力度能否**读回**。
     *
     * 【为什么插件里恒为假】REAPER 的 `MIDI_GetNote` 不返回 note-off velocity（见
     * `host/reaper/midi.rs`），写进去的值读回来永远是 0。因此该字段在插件里"只写不读"：
     * 编辑框仍可用（写是有效的），但界面要标注"宿主读回时不可用"，否则用户会以为
     * 自己刚填的 64 被吃掉了。
     */
    const releaseVelocityRoundTrip = !isPluginMode();
    const caps: MidiMenuCaps = React.useMemo(() => {
        /*
         * 草稿态（空编辑器 / 只绑了音频片段）没有 clip：复制 MIDI、导出、切角色、
         * 信息、宿主编辑器全部无处可去。I8：能力不可用 ⇒ **整项消失**，而不是
         * 让用户点了之后静默不动（F-06）。
         */
        const isItem = itemTarget.kind === "item";
        return {
            canWrite,
            canCopyMidi: isItem,
            canExportMidi: isItem,
            canOpenHostEditor: isItem && isPluginMode() && canReadHostMidi(),
            /*
             * 切角色是**写入**：它改 take 的角色、重建音高折线、进撤销栈。
             * 只读 take 上曾经照样显示「角色 ▸ 音高参考」，点下去静默不动 ——
             * 那是"能力关了但按钮还在"的典型形态（F-22）。
             */
            canChangePitchSource: isItem && canWrite,
            /*
             * "仅以选中音符为来源"是唯一会**改动音符**的音高来源命令：它把其余音符静音。
             * 插件形态下音符的权威在宿主，静音要写回宿主 chunk —— 那条路径没有接（见
             * `hifishifter-plugin` 的 `keep_indices: None`）。I8：能力不可用 ⇒ 整项消失，
             * 而不是点下去只写半套。
             */
            canMuteOthers: isItem && canWrite && !isPluginMode(),
            canShowInfo: isItem,
            // 烘焙要建新片段：草稿态无处可建，且派生行里至少要有一枚音符。
            canBakePitchSource: isItem && canWrite && (snapshot?.pitchSourceNotes.length ?? 0) > 0,
        };
    }, [canWrite, itemTarget.kind, snapshot]);

    // ── 悬停 ────────────────────────────────────────────────────────
    /*
     * 一个下标、一个读数、一条重算路径（见 `useMidiEditorHover` 头注）。
     *
     * 【为什么"手势进行中"是一个回调】手势状态住在下面（`gestureRef`），而悬停层
     * 只需要回答"现在有没有手势"。传回调而不是 ref，悬停层就不必知道手势的形状。
     */
    const isGestureActive = React.useCallback(() => gestureRef.current != null, [gestureRef]);
    const hover = useMidiEditorHover({
        liveNotes,
        applyHoverIndex,
        readHoverIndex,
        readout,
        scrollerRef: viewportApi.scrollerRef,
        readViewport,
        itemWindow: itemTarget.itemWindow,
        readoutPosition,
        readoutDuration,
        subscribePaint,
        isGestureActive,
        t,
        tVars,
        visibleChannels: midiSettings.visibleChannels,
    });
    const { clearHover, showNoteHoverAt, clearHoverKeepPointer } = hover;

    // ── 鬼影 ────────────────────────────────────────────────────────
    /*
     * 参考层：同片段其它 take + **同轨道其它 MIDI 片段**（最底下一层）。
     *
     * 【为什么邻居值得画】写和声、写对位、把副歌的鼓复制到主歌 —— 都要看着邻居。
     * 旧实现只有 take 对比，而 take 对比只解决"同一段内容的两个版本"。
     */
    const neighbourGhostClips = React.useMemo(
        () =>
            clip == null
                ? []
                : clips.filter(
                      (entry) =>
                          entry.id !== clip.id &&
                          entry.trackId === clip.trackId &&
                          resolveClipContentKind(entry) !== "audio",
                  ),
        [clip, clips],
    );
    /*
     * 鬼影：**显示**开关与**差异高亮**是两个开关，但共用一次读取。
     *
     * 【为什么共用】差异高亮需要"其他 take 的音符"，而读取那份数据正是鬼影做的事。
     * 开第二个 effect 等于把同一批 IPC 再打一遍 —— 而它们的缓存键完全相同。
     */
    const { notes: ghostNotes, otherTakeNotes } = useMidiGhostNotes({
        clipId,
        takeId,
        takes: clip?.takes ?? [],
        enabled: showGhosts || midiSettings.highlightTakeDiff,
        clip,
        neighbourClips: neighbourGhostClips,
        itemWindow: itemTarget.itemWindow,
    });

    /**
     * 与**其他 take** 的差异（F-07）：`null` = 没有开差异高亮（或没有可比的 take）。
     *
     * 【为什么只在开关打开时算】它是 O(n log n) 的配对，而绝大多数编辑不需要它。
     * 开关关掉时它就是 `null`，画布据此**不画**任何标记。
     */
    const takeDiff = React.useMemo(() => {
        if (!midiSettings.highlightTakeDiff) return null;
        if (otherTakeNotes.length === 0) return null;
        return diffTakeNotes({ active: notes, other: otherTakeNotes });
    }, [midiSettings.highlightTakeDiff, notes, otherTakeNotes]);

    // ── 菜单 ────────────────────────────────────────────────────────
    /*
     * 上下文菜单（音符 / 控制器行两套落点，一条打开路径）。
     *
     * 【为什么在命令层之前】命令层要读 `menuPointerRef` / `laneMenuRef`：
     * 菜单项的 `runCommand` 必须看到"打开菜单那一刻"的事实，而那时 React state
     * 可能还没提交到闭包里。
     */
    /*
     * 菜单命令的**间接层**：菜单在命令层之前建立（它要提供 `menuPointerRef` /
     * `laneMenuRef`），而菜单项一生成就自带 `onSelect`。这个 ref 把两者接起来 ——
     * 菜单因此不必知道"命令层是谁"，命令层也不必知道"菜单怎么画"。
     */
    const menuCommandRef = React.useRef<
        (command: MidiEditCommand, payload?: string | number, fromMenu?: boolean) => void
    >(() => undefined);
    /**
     * 菜单触发的命令一律带 `fromMenu`（I22：菜单锚定指针，快捷键锚定播放头）。
     *
     * 【为什么在菜单这一侧标记而不是在命令里判断】"我是被谁调用的"只有调用方知道；
     * 命令层看到的是一个函数指针，无从分辨。
     */
    const runMenuCommand = React.useCallback(
        (command: MidiEditCommand, payload?: string | number) => {
            menuCommandRef.current(command, payload, true);
        },
        [],
    );
    /** 当前这次命令调用是不是来自菜单（见 `MidiCommandContext.invokedFromMenuRef`）。 */
    const invokedFromMenuRef = React.useRef(false);

    /*
     * 选区出现的通道：`pitchSourceFromChannels` 的可用性、它的掩码、菜单栏的勾选态，
     * 以及"仅以选中音符为来源"写下去的掩码 —— **全都是这一个数组**（I25）。
     *
     * 【为什么从 `selectedNotes` 派生】上一版依赖 `baseNotes()` 与 `selectedIndices()`：
     * 两者都是"读 ref 的稳定回调"，身份恒定 —— 拿它们当 `useMemo` 的依赖，等于宣布
     * "选区永远不会变"。于是选中三枚通道 2 的音符，菜单里的"仅以选中通道为来源"
     * 仍然是灰的；而快捷键走的是另一条路径，真的动手了。
     *
     * `selectedNotes` 的 memo 依赖 `[notes, selection]`：选区一变它必变。
     */
    const selectionChannels = React.useMemo(
        () => selectionChannelsOf(selectedNotes),
        [selectedNotes],
    );

    const menuApi = useMidiEditorMenu({
        bindingKey,
        baseNotes,
        readViewport,
        scrollerRef: viewportApi.scrollerRef,
        selectionRef,
        selectAgainst,
        selectedNotes,
        clip,
        playheadSecRef,
        canWrite,
        caps,
        showGhosts,
        showMidiLayer: timelineSnap.showMidiNotesInParamEditor,
        pitchSource: snapshot?.pitchSource != null,
        // 菜单勾选态只认"启用的规则"：关闭时规则仍在，但菜单要显示未勾选。
        pitchSourceOptions: snapshot?.pitchSource.enabled ? snapshot.pitchSource.options : null,
        selectionChannels,
        visibleChannels: midiSettings.visibleChannels,
        clipboardCount: noteClipboard.length,
        noteCount: displayNotes.length,
        shortcuts: shortcutLabels,
        midiSnapEnabled: snapEnabled,
        midiGrid: grid,
        // 与末端手柄同一份判据：能不能改片段长度。
        itemResizable: resolveItemEndResizeBlock(itemTarget) === null,
        // 菜单只知道"哪一行的 id"（它不持有行栈）；这里把它翻成"这一行是否只读"。
        laneReadonlyFor: (laneId: string) => {
            const spec = laneSpecs.find((lane) => lane.id === laneId);
            return spec ? laneReadonlyFor(spec) : false;
        },
        runCommand: runMenuCommand,
        t,
        tVars,
    });
    const {
        menu,
        setMenu,
        menuEntries,
        pitchSourceMenuEntries,
        menuPointerRef,
        laneMenu,
        setLaneMenu,
        laneMenuEntries,
        laneMenuRef,
        closeLaneMenu,
        openMenuAt,
    } = menuApi;

    /*
     * 音高来源烘焙：对话框只负责收参数，**提交**在这里 —— 因为"建片段 + 建轨道 +
     * 写内容"是一次 IPC、一个撤销步，收尾还要刷新时间线与 take。
     *
     * 【为什么 context 在渲染期算一份】对话框是模态的：打开那一刻的派生行就是
     * 用户要物化的那些音符。让对话框每帧重算会引入"对话框开着、内容被快捷键改掉"
     * 的竞态，而那种竞态的结果是烘焙出旧内容。
     */
    const [bakeBusy, setBakeBusy] = React.useState(false);
    const submitPitchBake = React.useCallback(
        async (request: MidiBakeRequestPayload) => {
            setBakeBusy(true);
            try {
                const result = await paramsApi.bakeMidiPitchSource(request);
                if (!result?.ok) {
                    const code = String(result?.error ?? "");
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
                await dispatch(fetchTimeline()).unwrap();
                await refreshTake({ silent: true });
                dialogs.close();
            } finally {
                setBakeBusy(false);
            }
        },
        [dialogs, dispatch, refreshTake, showError, t],
    );
    const pitchBake = {
        context: {
            sourceName: clip?.name ?? "",
            derivedNotes: snapshot?.pitchSourceNotes.length ?? 0,
            isPitchSource: snapshot?.pitchSource != null,
        },
        clipId: itemTarget.kind === "item" ? itemTarget.clipId : null,
        takeId: snapshot?.takeId ?? (takeId || null),
        contentHash: snapshot?.contentHash ?? "",
        busy: bakeBusy,
        submit: submitPitchBake,
    };

    // ── 编辑命令 ────────────────────────────────────────────────────
    /*
     * 命令层：菜单 / 快捷键 / 菜单栏共用的一条入口（见 useMidiCommands 头注）。
     *
     * 【为什么是"上下文对象"而不是几十个位置参数】这里的依赖都是面板的**稳定**
     * 句柄（ref、state setter、已 memo 的回调）。对象字面量每次渲染重建一次，
     * 但字段本身的 identity 不变 —— 与直接闭包捕获的语义完全一致。
     */
    const commands = useMidiCommands({
        clip,
        itemTarget,
        setItemLength,
        takeId,
        snapshotRef,
        pendingRef,
        notesRef,
        previewDraft,
        setPreviewDraft,
        playheadSecRef,
        seekToSource,
        viewportRef,
        readViewport,
        menuPointerRef,
        invokedFromMenuRef,
        laneMenuRef,
        expressionEventsRef,
        lanes: laneSpecs,
        laneReadonlyFor,
        expressionEditChannelFor,
        selectionRef,
        midiSettings,
        timelineSnap,
        grid: musicalGrid,
        noteLengthGrid,
        lengthSec,
        itemWindow: itemTarget.itemWindow,
        itemBounds,
        barSec,
        scaleSegments,
        editorBpm,
        snapEnabled,
        showGhosts,
        snapPitch: snapPitchToScale,
        commitOps,
        baseNotes,
        selectedIndices,
        selectionChannels,
        applySelectionIndices,
        refreshTake,
        reportFailure,
        showError,
        showNotice,
        dialogs,
        openInspector: () => setInspectorOpen(true),
        dispatch,
        t,
    });
    /*
     * 命令层就绪：把菜单项的 `onSelect` 接到唯一的派发入口上。
     * 与 `viewportRef.current = …` 同一条做法 —— 写 ref 不触发渲染。
     */
    menuCommandRef.current = (command, payload) => commands.runCommand(command, payload, true);

    const {
        pasteAnchorSec,
        insertNotesAt,
        commitNotes,
        setVelocityFixed,
        setPitchSourceOptions,
        applyPreview,
        patchPreview,
        copyMidiToClipboard,
        zoomToFit,
        zoomToSelection,
        patchMidiSettings,
        addLane,
        removeLane,
        setLaneSource,
        setLaneChannel,
        setLaneHeight,
        setLaneVisible,
        toggleChannelFilter,
        createNoteAt,
        stretchSelection,
        fitLengthToContent,
        copySelectionAsSmf,
        pasteFromSmf,
        runCommand,
    } = commands;

    /*
     * 以下六个值是**视图层直接读**的派生值，不是命令：
     * - `preview`：工具条试听按钮的当前态（草稿优先）；
     * - `lane` / `laneVisible`：控制器行按钮的标签与激活态；
     * - `expressionRoundTrip` / `laneReadonly` / `laneReadonlyReason`：锁图标与原因。
     *
     * 【为什么留在本体】它们没有"动作"，只有"当前是什么"；放进命令 hook 会让那个
     * hook 同时承担读取与写入，正是拆分要消除的耦合。
     */
    /** 行栈是否展开（工具条按钮左键）。 */
    const laneVisible = midiSettings.laneVisible;
    const toggleScaleHighlight = React.useCallback(() => {
        dispatch(setScaleHighlightMode(scaleHighlightMode === "always" ? "off" : "always"));
    }, [dispatch, scaleHighlightMode]);

    /** 画布坐标（视口坐标：0 = 卷帘左缘）。 */
    const canvasPoint = React.useCallback(
        (event: { clientX: number; clientY: number }) => {
            const rect = viewportApi.scrollerRef.current?.getBoundingClientRect();
            if (!rect) return { x: 0, y: 0 };
            return { x: event.clientX - rect.left, y: event.clientY - rect.top };
        },
        [viewportApi.scrollerRef],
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
        grid: musicalGrid,
        snapEnabled,
        itemBounds,
        noteLengthGrid,
        minLengthSec,
        midiSettings,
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
        snapshotRef,
        canWrite,
        grid: musicalGrid,
        snapEnabled,
        lengthSec,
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
    });
    const {
        onLanePointerDown,
        onLanePointerMove,
        onLanePointerLeave,
        onLaneDoubleClick,
        onLaneContextMenu,
        readExpressionEvents,
    } = laneGestures;

    /*
     * 来源 A/B 旁通（M-18）的键盘通道。
     *
     * 【为什么挂在 window 捕获阶段】Shift 可能按在画布上、也可能按在工具条上；
     * 捕获阶段能保证"按下那一刻"就切到旁通态，而不是等焦点所在元素先处理完。
     * 失焦时强制复位：切窗后 keyup 收不到，否则旁通会永久卡住。
     */
    React.useEffect(() => {
        const sync = (event: KeyboardEvent) =>
            setSourceBypassed(isModifierActive(kbSourceBypass, event));
        const clear = () => setSourceBypassed(false);
        window.addEventListener("keydown", sync, true);
        window.addEventListener("keyup", sync, true);
        window.addEventListener("blur", clear);
        return () => {
            window.removeEventListener("keydown", sync, true);
            window.removeEventListener("keyup", sync, true);
            window.removeEventListener("blur", clear);
            clear();
        };
    }, [kbSourceBypass]);
    // 旁通态一变就重画：画布读的是模块原子，不经过 React。
    React.useEffect(() => subscribeSourceBypass(requestFrame), [requestFrame]);

    // ── 快捷键通道 ──────────────────────────────────────────────────
    React.useEffect(() => {
        const onMidiEditOp = (event: Event) => {
            const op = (event as CustomEvent<{ op?: string }>).detail?.op;
            if (typeof op !== "string") return;
            if (!isMidiEditCommand(op)) return;
            if (!isActiveMidiEditorRoot(rootRef.current)) return;
            runCommand(op);
        };
        window.addEventListener("hifi:midiEditOp", onMidiEditOp);
        return () => window.removeEventListener("hifi:midiEditOp", onMidiEditOp);
    }, [rootRef, runCommand]);

    /*
     * Escape：**手势优先，其次层栈，最后选区**。
     *
     * 拖到一半按 Esc 应当取消这一次拖动（回到 confirmed），而不是清空选区 ——
     * 后者会让用户以为"拖坏了"。检查器右轨是非模态的，用户完全可能一边开着它一边
     * 拖动，所以手势排在层栈之前。没有手势、层栈也空了，才清空选择。
     *
     * 【为什么只剩这一个 Esc 监听】检查器曾经自己注册一个 window 捕获监听，与这里
     * 并列 —— 同一 target 上的两个监听按注册顺序执行，`stopPropagation` 拦不住
     * 同 target 的另一个，于是"关检查器"与"清空选区"同时发生。现在所有层都进
     * `midiLayerStack`，只有一个出口。
     */
    /*
     * 声明 Esc 归本面板所有（见 `midiEditorActiveRoot.claimMidiEscape`）。
     *
     * 与下面的监听是**同一件事的两半**：声明让全局分发器让路，监听接手优先级链。
     * 缺了声明，拖到一半按 Esc 会先被全局的 `midiEditor.deselect` 清空选区。
     */
    React.useEffect(() => claimMidiEscape(), []);

    /*
     * 挂载即**自我认领**活跃实例（D-19）。
     *
     * 【为什么】`isActiveMidiEditorRoot` 在"没人认领"时对**所有**实例返回 true ——
     * 那是为"面板刚挂载、还没人点过"准备的兜底。但两个面板都开着、都没点过时，
     * 同一条快捷键会在两个面板里各执行一次（用户按一次 `[`，两个面板都跳）。
     * 第一个挂载的实例先认领，后来者要靠用户真的点它才抢走 —— 与"谁最后被点谁活跃"
     * 完全一致。
     */
    React.useEffect(() => {
        const root = rootRef.current;
        if (!root) return;
        if (readActiveMidiEditorRoot() == null) setActiveMidiEditorRoot(root);
    }, [rootRef]);

    React.useEffect(() => {
        const onKeyDown = (event: KeyboardEvent) => {
            if (event.key !== "Escape") return;
            if (!isActiveMidiEditorRoot(rootRef.current)) return;
            if (gestureRef.current) {
                event.preventDefault();
                event.stopPropagation();
                gestureEndRef.current?.("cancel");
                return;
            }
            if (popTopMidiLayer()) {
                event.preventDefault();
                event.stopPropagation();
                return;
            }
            if (selectionRef.current.size > 0) {
                event.preventDefault();
                applySelection(new Set(), false);
            }
        };
        window.addEventListener("keydown", onKeyDown, true);
        return () => {
            window.removeEventListener("keydown", onKeyDown, true);
            /*
             * 【卸载必须清空】层栈是模块级的：一个已销毁的面板实例若把层留在栈上，
             * 另一个面板按 Esc 会去关一个不存在的右轨（用户看到"Esc 没反应"）。
             */
            clearMidiLayers();
        };
    }, [applySelection, gestureEndRef, gestureRef, rootRef, selectionRef]);

    /*
     * 历史跳转（undo / redo / 操作记录）后**无条件**重读。
     *
     * 【为什么不是看 hash】宿主 undo 的载荷是时间线快照，它不保证推进 MIDI take 的
     * content hash（宿主 MIDI take 要等下一次清单枚举才更新）。旧实现只依赖 hash，
     * 于是“撤销之后画布继续画旧音符，直到用户再点一下”。historyRevision 是
     * 一个不看内容的重读信号：发生过一次历史跳转，就读一次。
     *
     * 【为什么要先取消手势】还挂着的手势草稿会盖住撤销结果 —— 用户会看到
     * “撤销了但音符还是在拖到的位置”。
     */
    /*
     * 什么时候该重读 take（历史跳转 / 宿主自己改了内容）。
     * 见 `useMidiTakeRefresh` 头注。
     */
    const cancelGesture = React.useCallback(
        () => gestureEndRef.current?.("cancel"),
        [gestureEndRef],
    );
    useMidiTakeRefresh({
        historyRevision,
        takes: clip?.takes ?? [],
        takeId,
        invalidateWrites,
        cancelGesture,
        refreshTake: () => {
            void refreshTake({ silent: true });
        },
    });

    // ── 派生 ────────────────────────────────────────────────────────
    const visibleNotes = displayNotes;
    /*
     * 【可编辑区不在这里】它是**草稿敏感**的（拖末端手柄时跟着动），而模型只认识
     * 已提交的 `itemTarget.itemWindow`。作为值从这里传出去，遮罩会停在松手前的那一刻，
     * 而边界线已经在动 —— 两层不一致。因此它由 `MidiEditorArea` 以**读取器**的形式
     * 提供（见那里的 `readRegion`），与边界线、末端手柄读同一个 `readItemWindow()`。
     */
    /*
     * 本实例是否"活跃"（决定菜单栏里有没有 MIDI 段、以及 window 级命令由谁执行）。
     *
     * 【为什么读 store 而不是 state】活跃实例是模块级单值：它由 pointerdown 写入，
     * 由另一个面板的 pointerdown 抢走。`useSyncExternalStore` 是唯一能把它变成
     * 可渲染事实的方式，而且不会漏掉"另一个实例抢走"这个方向。
     */
    const isActive = React.useSyncExternalStore(
        subscribeActiveMidiEditorRoot,
        () => isActiveMidiEditorRoot(rootRef.current),
        () => false,
    );
    /**
     * 播放头是否落在当前片段内（决定「在播放头处分割」是否可用）。
     *
     * 【为什么不再 `useMemo([clip, playheadSecRef])`】ref 的 identity 永远不变，
     * 那个 memo 因此只在换片段时算一次，之后**永远**返回换片段那一刻的答案。
     * 现在它每次渲染现算（两个浮点比较，比 memo 更便宜），并把**读取函数**交给
     * 菜单栏 —— 菜单栏要的是"打开菜单那一刻"的事实，不是上一次渲染的快照。
     */
    const readPlayheadInClip = React.useCallback(
        () => clip != null && projectToSource(clip, playheadSecRef.current) != null,
        [clip, playheadSecRef],
    );
    const playheadInClip = readPlayheadInClip();
    const readPlayheadSourceSec = React.useCallback(
        () => (clip ? projectToSource(clip, playheadSecRef.current) : null),
        [clip, playheadSecRef],
    );
    // 缩放锚点（见 `readPlayheadSourceSecForZoom`）：此刻起读到的就是真实播放头。
    latePlayheadSourceRef.current = readPlayheadSourceSec;

    return {
        // 数据
        clip,
        isMidiClip,
        takeId,
        snapshot,
        notes: visibleNotes,
        selection,
        selectedNotes,
        readSelected,
        noteCount: visibleNotes.length,
        selectedCount: selectedNotes.length,
        expressionEvents,
        ghostNotes,
        /**
         * 派生行（音高来源压平后的单声部音符）。空数组 = 这条 take 不是来源。
         *
         * 【为什么直接给快照里的那一份】内核已经压平过一次；画布只需要几何。
         */
        pitchSourceNotes: snapshot?.pitchSourceNotes ?? EMPTY_MIDI_NOTES,
        /**
         * 派生线的**实时输入**（规则 + 弯音烘焙所需的表达式）；`null` = 不是来源。
         *
         * 【为什么给规则而不是压平结果】见 `MidiNotesCanvasData.readPitchSource`：
         * 派生线必须跟手势草稿走，而草稿在画布的 `readNotes()` 里。规则与音频侧
         * 同一套（`derivePitchRow` ↔ 内核 `flatten_with`，共享夹具钉住）。
         */
        readPitchSource: React.useCallback(() => {
            // 画布要的是**规则**（参与状态与派生线都用它）；关闭时没有派生线。
            const state = snapshot?.pitchSource;
            if (state == null || !state.enabled) return null;
            /*
             * 按住 Shift = 临时旁通（M-18）：按"没有来源"渲染，松手恢复。
             * 不改 snapshot、不发 IPC、不进撤销 —— 它只是一次观察。
             */
            if (isSourceBypassed()) return null;
            return {
                options: state.options,
                expression: snapshot?.data.expression ?? EMPTY_EXPRESSION_EVENTS,
                pitchBendRanges: snapshot?.data.pitchBendRanges ?? DEFAULT_PITCH_BEND_RANGES,
            };
        }, [snapshot]),
        /** 片段边界（I14）：长度、起点、角色、能不能写都从这里来。 */
        itemTarget,
        /** 改片段长度（与时间轴拖右缘同一个提交入口）。 */
        setItemLength,
        /** 改循环周期（标尺括号右端；写 `sourceEndSec`）。 */
        setItemCycle,
        /** 改循环圈数（`×K`；写 `lengthSec`）。 */
        setItemRepeats,
        /** 收口：周期 = 内容末端。 */
        fitCycleToContent,
        /** 音高参考提取：上下文快照 + 提交入口（对话框只收参数）。 */
        pitchBake,
        selectionChannels,
        lengthSec,
        /** take 的内容长度（读数用；与 `lengthSec` 是两个数，见 I14）。 */
        takeContentLengthSec,
        /** 量化落点预览（F-02）：`null` = 没有在量化。 */
        quantizePreview,
        /** 命令 → 当前生效的键位文本（快捷键参考表与菜单的快捷键列同源）。 */
        shortcutLabels,
        /** 循环试听（F-10）：开关与状态。 */
        loopAudition,
        /** 与其他 take 的差异（F-07）：`null` = 没有开差异高亮。 */
        takeDiff,
        /**
         * 选中**指定下标**的那一枚（事件列表用，F-04）。
         *
         * 【为什么是下标】事件列表本来就是按 `notes` 的下标建行的；转成身份键再转
         * 回来，中间那次转换只会在"表格打开期间内容变了"时出错。
         */
        selectNoteIndex: React.useCallback(
            (index: number) => {
                if (index < 0 || index >= notes.length) return;
                applySelectionIndices([index], true);
            },
            [applySelectionIndices, notes.length],
        ),
        itemWindow: itemTarget.itemWindow,
        gridSec,
        gridSize,
        stepSecFor,
        grid,
        musicalGrid,
        projectGrid,
        followArrangeGrid: midiSettings.followArrangeGrid,
        snapEnabled,
        snapModifierKeybinding,
        isNoSnapEvent,
        isTransportSeekEvent,
        midiSettings,
        patchMidiSettings,
        colors,
        isDark,
        fontFamily,
        scaleSegments,
        scalePitchClassesAt,
        timeContext,
        primaryTimeUnit,
        editorTempoMap,
        isActive,
        playheadInClip,
        readPlayheadInClip,
        readPlayheadSourceSec,
        // 能力
        canWrite,
        takeReadonly,
        releaseVelocityRoundTrip,
        caps,
        // 状态
        phase,
        loading,
        busy,
        error,
        errorDetail,
        notice,
        setError,
        // 试听（草稿优先，见 previewDraft）
        preview,
        audition,
        patchPreview,
        toggleChannelFilter,
        // 传输
        isPlaying,
        locateClipStart,
        // 行栈 / 视图
        laneSpecs,
        laneVisible,
        laneReadonlyFor,
        laneReadonlyReasonFor,
        expressionEditChannelFor,
        expressionRoundTrip,
        addLane,
        removeLane,
        setLaneSource,
        setLaneChannel,
        setLaneHeight,
        setLaneVisible,
        scaleHighlightMode,
        toggleScaleHighlight,
        // 视口
        viewportApi,
        subscribePaint,
        readViewport,
        /**
         * 画布 / 力度 lane / 检查器**唯一**允许读的音符表
         * （`draft ?? pending.after ?? confirmed`）。见 `readDisplayNotes` 的说明。
         */
        readDisplayNotes,
        readExpressionEvents,
        readSelectionPreview,
        readHoverIndex,
        // refs
        marqueeRef,
        snapGuideRef,
        readout,
        readoutPosition,
        readoutDuration,
        // 交互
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
        onRulerPointerDown,
        onTimeRangePointerDown,
        seekClipEdge,
        // 菜单
        menu,
        setMenu,
        menuEntries,
        pitchSourceMenuEntries,
        laneMenu,
        setLaneMenu,
        laneMenuEntries,
        closeLaneMenu,
        runCommand,
        // 对话框：一个联合（同一时刻至多一个）
        dialogs,
        /** 打开某一种对话框（= `dialogs.open` 的稳定别名，见 `midiModelFacades`）。 */
        openDialog,
        /** 音符检查器右轨（不是对话框，见 `inspectorOpen` 的说明）。 */
        inspectorOpen,
        setInspectorOpen,
        // 命令（对话框提交用）
        commitNotes,
        commitOps,
        applyPreview,
        setPitchSourceOptions,
        copyMidiToClipboard,
        zoomToFit,
        zoomToSelection,
        setVelocityFixed,
        stretchSelection,
        fitLengthToContent,
        copySelectionAsSmf,
        pasteFromSmf,
        quantizeNotesLocal,
        transposeNotesLocal,
        legatoNotesLocal,
        canImportMidiAsClip,
        noteClipboard,
        insertNotesAt,
        pasteAnchorSec,
        // i18n
        t,
        tVars,
    };
}

/**
 * 扁平模型的类型（= 钩子返回的全部字段）。
 *
 * 【为什么它必须存在】门面是 `Pick<MidiEditorModelFlat, …>`：字段归属表
 * （`MIDI_FACADE_FIELDS`）要在**类型层面**核对"每个字段都有门面"，
 * 而 `ReturnType` 递归引用 `MidiEditorModel` 会形成循环。
 */
export type MidiEditorModelFlat = ReturnType<typeof useMidiEditorModelFlat>;

/**
 * 面板模型 = **六个有类型的窗口**，不是一百多个字段的袋子。
 *
 * 见 `midiModelFacades` 头注：门面是同一个活对象的受限视图，不复制字段。
 */
export type MidiEditorModel = MidiEditorFacades;

/** 空的派生行（稳定引用：画布据此判断"这条 take 不是来源"）。 */
const EMPTY_MIDI_NOTES: readonly MidiNote[] = [];

/**
 * 烘焙弯音用的两个稳定空值。
 *
 * 【为什么必须是**稳定引用**】`bakePitchBends` 与 `derivePitchRow` 的缓存按数组
 * 引用命中。每次绘制都新建一个 `[]` 会让缓存永远不命中，而派生线是**每帧**画的。
 */
const EMPTY_EXPRESSION_EVENTS: readonly MidiExpressionEvent[] = [];
const DEFAULT_PITCH_BEND_RANGES: readonly number[] = Array.from(
    { length: MIDI_PITCH_SOURCE_CHANNEL_COUNT },
    () => 2,
);

export function useMidiEditorModel(args: MidiEditorModelArgs): MidiEditorModel {
    const flat = useMidiEditorModelFlat(args);
    /*
     * 【为什么用"赋值给窄类型"而不是 `as`】赋值由编译器逐字段核对：门面表里
     * 写了模型没返回的字段会直接报错。`as` 会把这条检查变成一句谎话。
     */
    const shell: MidiShellModel = flat;
    const toolbar: MidiToolbarModel = flat;
    const roll: MidiRollModel = flat;
    const lanes: MidiLanesModel = flat;
    return { shell, toolbar, roll, lanes, dialogs: flat.dialogs, readout: flat.readout };
}
