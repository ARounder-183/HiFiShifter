/**
 * MIDI 音符编辑器的**面板模型**：装配 + 门面。
 *
 * # 它现在只做两件事
 *
 * 1. **装配**：按依赖顺序建立各层，并把它们的读写口子接起来；
 * 2. **门面**：把扁平模型收成六个有类型的窗口（见 `midiModelFacades`）。
 *
 * 字段表本身在 `midiEditorFlatModel`：一百多个字段各带"为什么在这里"的说明，
 * 留在装配文件里会把"谁依赖谁"的阅读顺序淹掉。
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
 * | 命令 | `useMidiCommands` | 菜单 / 快捷键的唯一入口 |
 * | 手势状态机 | `useMidiEditorGestures` | 按下 → 移动 → 收尾 |
 * | 画布入口 | `useMidiEditorCanvasHandlers` | 命中什么 → 开哪种手势 |
 * | 控制器行 | `useMidiEditorLaneGestures` | 力度柱 + 控制器点 |
 *
 * 装配本身按职责分成五份，本文件只按顺序调用它们：
 *
 * | 装配 | 文件 | 一句话 |
 * |---|---|---|
 * | 能力位 | `useMidiEditorCapabilities` | 谁能写、哪一行只读、菜单显示什么、作用于哪一段 |
 * | 三层 + 会话 | `useMidiEditorSession` | 内容 / 选区 / 会话 / 试听的装配，两个环在这里断开 |
 * | 视口接线 | `useMidiEditorViewportWiring` | 视口 / 传输 / 读数 / 重绘信号 / 源域读取器 |
 * | 接线 | `useMidiEditorWiring` | 对话框 / 菜单 / 命令 / 快捷键 / Esc / 重读 |
 * | 交互 | `useMidiEditorInteraction` | 三块画布的指针入口 |
 *
 * # 装配顺序为什么是这个顺序
 *
 * 内容 → 选区 → 会话 → 目标 → 派生 → 视口 → 悬停 → 接线 → 交互。
 *
 * 三个环必须显式断开，否则会变成"谁先声明谁赢"：
 * - 视口要等内容长度（内容 + 快照），而会话首次打开时又要中置音高 ——
 *   于是 `earlyViewportRef` 提供两个稳定命令，视口就绪后填进去；
 * - 会话要先提供快照，而"作用于哪一段"要读快照 —— 于是 `draftCreationRef` /
 *   `draftTargetRef` 是两个同步镜像，目标解析出来后写进去；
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
import type { ClipInfo } from "../../../features/session/sessionTypes";
import { selectMergedKeybindings } from "../../../features/keybindings/keybindingsSlice";
import { clipHasMidiTake } from "../../../utils/takeContentKind";
import { clampMidiItemLength } from "../../../features/midiEditor/settings";
import { useAppTheme } from "../../../theme/AppThemeProvider";
import { projectToSourceInClip } from "../../../features/timeline/clipConsumption";
import type { MidiGesture } from "./midiGestureState";
import type { GestureEndReason } from "../pianoRoll/gestures/pointerGesture";
import { isActiveMidiEditorRoot, subscribeActiveMidiEditorRoot } from "./midiEditorActiveRoot";
import { midiSessionBindingKey, readMidiSession } from "./midiEditorSessionCache";
import { resolveMidiEditorTarget, resolveMidiTargetTake } from "./midiEditorTarget";
import { useMidiEditorHover } from "./useMidiEditorHover";
import { useMidiEditorDerived } from "./useMidiEditorDerived";
import { useMidiGhostNotes } from "./useMidiGhostNotes";
import { diffTakeNotes } from "../../../features/midiEditor/takeDiff";
import type {
    MidiEditorFacades,
    MidiLanesModel,
    MidiRollModel,
    MidiShellModel,
    MidiToolbarModel,
} from "./midiModelFacades";
import { useMidiEditorFlatFields } from "./midiEditorFlatModel";
import {
    useMidiEditorCaps,
    useMidiEditorHostAccess,
    useMidiEditorItemTarget,
    useMidiEditorLaneAccess,
    useMidiEditorModifiers,
} from "./useMidiEditorCapabilities";
import { useMidiEditorSession } from "./useMidiEditorSession";
import { useMidiEditorViewportWiring } from "./useMidiEditorViewportWiring";
import { useMidiEditorWiring } from "./useMidiEditorWiring";
import { useMidiEditorInteraction } from "./useMidiEditorInteraction";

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
    const { clipId, rootRef } = args;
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
     * 修饰键与滚轮语义：八个滚轮绑定 + 十一个手势修饰键。
     *
     * 【为什么只在这一处读】绑定只在这里读得到；任何组件自己写 `event.shiftKey`
     * 都会在用户改绑之后失效 —— 那是可发现性最差的一类缺陷。
     */
    const modifiers = useMidiEditorModifiers();

    const clip = React.useMemo<ClipInfo | null>(
        () => (clipId ? (clips.find((entry) => entry.id === clipId) ?? null) : null),
        [clipId, clips],
    );
    /*
     * 【绑定解析是**唯一**的 Take 身份判据】`args.takeId` 是绑定的原始值（可能为空
     * = 跟随 active，也可能指向一条音频 Take —— 混合 Clip 的 active 常常就是音频）。
     * 这里先把它解析成"真正要编辑的那条 MIDI Take"，之后整棵子树（读取 / 写入 /
     * 视口缓存 / 鬼影 / 补水）都只认这个 id。
     */
    const takeId = React.useMemo(
        () => resolveMidiTargetTake(clip, args.takeId || null)?.id ?? args.takeId ?? "",
        [clip, args.takeId],
    );
    /** 这个绑定到底有没有 MIDI 可编辑（音频片段 / 空绑定为 false）。 */
    const isMidiTarget = clip != null && clipHasMidiTake(clip);
    const bindingKey = midiSessionBindingKey(clipId, takeId || null);

    /* 宿主允不允许写这一条 take（插件里只有活动 take 可写）。 */
    const { takeReadonly, hostWritable, canWrite, releaseVelocityRoundTrip } =
        useMidiEditorHostAccess({ clip, takeId });

    /**
     * 编辑器目标的**唯一解析**：绑定 Take 的窗口 / 速率 / Loop / 可写性。
     *
     * 从这里往下，任何"这条 take 多长、从哪开始、播多快"的问题都读 `midiTarget`，
     * 不再读 Clip 的扁平字段 —— 那些是 **active Take** 的投影。
     */
    const midiTarget = React.useMemo(
        () =>
            resolveMidiEditorTarget({
                clip,
                takeId: takeId || null,
                hostWritable,
                takeReadonly,
            }),
        [clip, hostWritable, takeId, takeReadonly],
    );

    /*
     * 三层内容 + 选区 + 会话 + 试听（见 `useMidiEditorSession` 头注）。
     *
     * 【为什么在最前】选区、会话、视口、手势全部以内容为输入；内容自己只依赖 React。
     */
    const layers = useMidiEditorSession({
        clipId,
        takeId,
        isMidiTarget,
        bindingKey,
        dispatch,
        t,
        midiSettings,
    });
    const {
        content,
        session,
        expressionEvents,
        requestFrame,
        earlyViewportRef,
        captureViewportForDraftRef,
        draftCreationRef,
        draftTargetRef,
    } = layers;
    const { notes, pending, liveNotes, applyHoverIndex, readHoverIndex, subscribePaint, repaint } =
        content;
    const { snapshot } = session;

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
     * 草稿片段（空编辑器）在**工程域**的起点。
     *
     * 【为什么必须冻结】空编辑器里卷帘的 0 秒不是工程的 0 秒，而是"开始编辑时
     * 新建的那个片段"的起点。若它跟着播放头走，就会形成反馈：点标尺 → 播放头动
     * → 原点跟着动 → 再点又动。因此只在**进入草稿态**那一刻取一次（见下面的 effect）。
     */
    const draftStartSecRef = React.useRef(0);
    const readDraftStartSec = React.useCallback(() => draftStartSecRef.current, []);

    /*
     * 编辑器现在作用于**哪一段**（`useMidiEditorCapabilities` 里的
     * `useMidiEditorItemTarget`）：片段边界、草稿长度、草稿物化的创建参数。
     */
    const { itemTarget, draftLengthSec, setDraftTakeLength, nextDraftName } =
        useMidiEditorItemTarget({
            boundary: midiTarget?.boundary ?? null,
            boundClipTrackId: clip?.trackId ?? null,
            takeId,
            snapshot,
            takeReadonly,
            hostWritable,
            selectedTrackId,
            tracks,
            bpm,
            beatsPerBar,
            clips,
            tVars,
            readDraftStartSec,
            draftTargetRef,
        });

    /** 上一次离开这条绑定时停在哪个视口（见 `midiEditorSessionCache`）。 */
    const cachedSession = React.useMemo(() => readMidiSession(bindingKey), [bindingKey]);

    /*
     * 派生值（长度 / 网格 / 时间上下文 / 音阶 / 读数格式化 / 快捷键列）。
     * 见 `useMidiEditorDerived` 头注 —— 它们一个都不写状态，只回答"当前是什么"。
     */
    const derived = useMidiEditorDerived({
        snapshot,
        notes,
        pending,
        expression: expressionEvents,
        // 草稿态的长度是**本地**事实（还没有 take），其余情况读快照 / pending。
        draftTakeLengthSec: itemTarget.kind === "draft" ? draftLengthSec : null,
        takeLengthUnitSuffix: t("midi_take_length_unit_suffix"),
        bpm,
        beatsPerBar,
        tempoMap,
        midiSettings,
        timelineSnap,
        project,
        scaleHighlightMode,
        secondaryTimeUnit,
        keybindings,
        isDark,
    });
    const { showGhosts, readoutPosition, readoutDuration, snapPitchToScale } = derived;
    snapPitchRef.current = snapPitchToScale;

    /*
     * 草稿物化的创建参数：填进 `draftCreationRef`，供会话层的 `materialize` 现读。
     *
     * 【为什么必须在这里（派生之后）写】长度是 `max(草稿长度, 内容末端)`：
     * 用户在空编辑器里画到第 5 小节时，建出来的片段必须长到第 5 小节，否则
     * 后面那些音符**画得出来、听不到**。而"内容末端"只有派生层知道
     * （`derived.takeLengthSec` 还包含 pending，拖动中就已经正确）。
     *
     * 【为什么在渲染期写】与 `viewportRef.current = viewportApi` 同一条：写的是一个
     * ref，不触发渲染；而 `materialize` 只在用户落笔时读它，那时本次提交早已完成。
     * 非草稿态写 `null` —— "不是草稿"这件事只有一个表达。
     */
    draftCreationRef.current =
        itemTarget.kind === "draft"
            ? {
                  trackId: itemTarget.trackId,
                  startSec: itemTarget.startSec,
                  lengthSec: clampMidiItemLength(Math.max(draftLengthSec, derived.takeLengthSec)),
                  name: nextDraftName(),
              }
            : null;

    /*
     * 行栈与菜单的判据：某一行能不能写、新点写进哪个通道、菜单哪些项该出现。
     * 见 `useMidiEditorCapabilities` 头注 —— 判据只在那里定义。
     */
    const lanes = useMidiEditorLaneAccess({ midiSettings, itemTarget, snapshot, t });
    const caps = useMidiEditorCaps({ canWrite, itemTarget, snapshot });

    /*
     * 视口 / 传输 / 读数 / 重绘信号（见 `useMidiEditorViewportWiring` 头注）。
     * 三条延迟绑定（`earlyViewportRef` / `captureViewportForDraftRef` /
     * `latePlayheadSourceRef`）都在那一份文件里落地。
     */
    const viewportWiring = useMidiEditorViewportWiring({
        clip,
        consumption: itemTarget.consumption,
        rootRef,
        bindingKey,
        derived,
        primaryTimeUnit,
        secondaryTimeUnit,
        rulerLabelSpacingPx,
        timelineSnap,
        midiSettings,
        wheelBindings: modifiers.wheelBindings,
        cachedSession,
        playheadZoomEnabled,
        dispatch,
        store,
        repaint,
        requestFrame,
        showParamValuePopup,
        expressionEvents,
        kbSourceBypass: modifiers.kbSourceBypass,
        earlyViewportRef,
        captureViewportForDraftRef,
    });
    const {
        viewportApi,
        viewportRef,
        readViewport,
        playheadSecRef,
        seekToSource,
        readout,
        readPlayheadSourceSecForZoom,
        expressionEventsRef,
    } = viewportWiring;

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
                          clipHasMidiTake(entry),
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
        consumption: itemTarget.consumption,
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

    /*
     * 接线：对话框 / 菜单 / 命令 / 快捷键 / Esc / 历史跳转后的重读
     * （见 `useMidiEditorWiring` 头注）。菜单与快捷键都只落到 `runCommand`。
     */
    const wiring = useMidiEditorWiring({
        bindingKey,
        clip,
        takeId,
        itemTarget,
        snapshot,
        content,
        editorSelection: layers.selection,
        session,
        derived,
        viewport: viewportApi,
        caps,
        canWrite,
        laneSpecs: lanes.laneSpecs,
        laneReadonlyFor: lanes.laneReadonlyFor,
        expressionEditChannelFor: lanes.expressionEditChannelFor,
        expressionEventsRef,
        playheadSecRef,
        viewportRef,
        seekToSource,
        gestureRef,
        gestureEndRef,
        rootRef,
        midiSettings,
        timelineSnap,
        scaleHighlightMode,
        historyRevision,
        draftLengthSec,
        setDraftTakeLength,
        dispatch,
        t,
        tVars,
    });

    /*
     * 三块画布的指针入口（见 `useMidiEditorInteraction` 头注）。
     *
     * 【为什么在命令层之后】画布入口要读命令的动作（`insertNotesAt` /
     * `createNoteAt`），手势层要读菜单的 ref，而"当前手势"这个 ref 由模型持有 ——
     * 悬停层因此也能读它。
     */
    const interaction = useMidiEditorInteraction({
        bindingKey,
        canWrite,
        content,
        editorSelection: layers.selection,
        session,
        derived,
        viewport: viewportApi,
        readout,
        viewportRef,
        commands: wiring.commands,
        menuApi: wiring.menuApi,
        openVelocityDialog: wiring.openVelocityDialog,
        startAudition: layers.startAudition,
        stopAudition: layers.stopAudition,
        auditionDrawNote: layers.auditionDrawNote,
        auditionDragNote: layers.auditionDragNote,
        midiSettings,
        keybindings,
        kbMultiSelect: modifiers.kbMultiSelect,
        kbRangeSelect: modifiers.kbRangeSelect,
        kbCopyDrag: modifiers.kbCopyDrag,
        kbNoSnap: modifiers.kbNoSnap,
        kbErase: modifiers.kbErase,
        kbValueOnly: modifiers.kbValueOnly,
        kbVelocityRamp: modifiers.kbVelocityRamp,
        kbFineAdjust: modifiers.kbFineAdjust,
        laneReadonlyFor: lanes.laneReadonlyFor,
        expressionEditChannelFor: lanes.expressionEditChannelFor,
        expressionEventsRef,
        readPlayheadSourceSecForZoom,
        editorBpm: derived.editorBpm,
        editorBeatsPerBar: derived.editorBeatsPerBar,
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
    });

    // ── 派生 ────────────────────────────────────────────────────────
    /*
     * 【取用窗口的**读数**不从这里出去】边界线要跟着末端拖动草稿逐帧移动，而模型
     * 只认识已提交的 `itemTarget.consumption` —— 作为值传出去，线会停在松手前的
     * 那一刻。因此 `MidiEditorArea` 用**读取器**把它交给边界线与取用窗口带
     * （`readViewport`），三者读同一个函数。
     *
    /*
     * 本实例是否"活跃"（决定 window 级命令由谁执行、以及谁的播放头算"当前"）。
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
     * 播放头是否落在**这条片段的播放窗口**里（决定「在播放头处分割」是否可用）。
     *
     * 【为什么不再 `useMemo([clip, playheadSecRef])`】ref 的 identity 永远不变，
     * 那个 memo 因此只在换片段时算一次，之后**永远**返回换片段那一刻的答案。
     * 现在它每次渲染现算（两个浮点比较，比 memo 更便宜），并把**读取函数**交给
     * 菜单 —— 菜单要的是"打开那一刻"的事实，不是上一次渲染的快照。
     *
     * 【为什么是 `projectToSourceInClip`】旧判据 `projectToSource(...) != null`
     * 只在零跨度时为 null，于是"只要绑定了片段就恒为真"：播放头在片段之外时
     * 「在播放头处分割」仍然可点，点下去静默不动。
     */
    const readPlayheadInClip = React.useCallback(
        () => projectToSourceInClip(itemTarget.consumption, playheadSecRef.current) != null,
        [itemTarget.consumption, playheadSecRef],
    );
    const playheadInClip = readPlayheadInClip();

    return useMidiEditorFlatFields({
        clip,
        isMidiTarget,
        takeId,
        itemTarget,
        layers,
        derived,
        viewport: viewportWiring,
        wiring,
        interaction,
        modifiers,
        lanes,
        caps,
        canWrite,
        takeReadonly,
        releaseVelocityRoundTrip,
        ghostNotes,
        takeDiff,
        isActive,
        playheadInClip,
        readPlayheadInClip,
        readPlayheadSourceSec: viewportWiring.readPlayheadSourceSec,
        readPlayheadPlacement: viewportWiring.readPlayheadPlacement,
        isDark,
        fontFamily,
        isPlaying,
        midiSettings,
        primaryTimeUnit,
        scaleHighlightMode,
        t,
        tVars,
    });
}

/**
 * 扁平模型的类型（= 字段表本身，见 `midiEditorFlatModel`）。
 *
 * 【为什么它必须存在】门面是 `Pick<MidiEditorModelFlat, …>`：字段归属表
 * （`MIDI_FACADE_FIELDS`）要在**类型层面**核对"每个字段都有门面"，
 * 而 `ReturnType` 递归引用 `MidiEditorModel` 会形成循环。
 */
export type { MidiEditorModelFlat } from "./midiEditorFlatModel";

/**
 * 面板模型 = **六个有类型的窗口**，不是一百多个字段的袋子。
 *
 * 见 `midiModelFacades` 头注：门面是同一个活对象的受限视图，不复制字段。
 */
export type MidiEditorModel = MidiEditorFacades;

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
