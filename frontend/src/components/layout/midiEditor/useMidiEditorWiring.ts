/**
 * MIDI 音符编辑器的**接线层**：对话框、菜单、命令、快捷键、Esc、历史跳转后的重读。
 *
 * # 为什么这一份单独成文件
 *
 * 这一层是**通道**，不是判据也不是数据：它把"用户做了什么"翻译成"哪一层该动"。
 * 通道的缺陷形态与别处不同 —— 它们几乎都是"事件走错了出口"：
 *
 * - 菜单内联渲染 → 继承 `pointer-events: none`，点不到（`pushMidiLayer` 才有自己的层）；
 * - Esc 只 `preventDefault` → 下游菜单以为"别人处理了"，于是选区被清空而菜单还在；
 * - 快捷键与菜单各有一条派发 → 同一件事两个实现，改一处漏一处。
 *
 * 三条都只在**同一个地方定义**时才能被守住，因此它们都住在这里。
 *
 * # 唯一入口
 *
 * `hifi:midiEditOp`（快捷键）与菜单项的 `onSelect` 都落到 `commands.runCommand`。
 * `runMenuCommand` 只多做一件事：把 `fromMenu = true` 带上（I22：菜单锚定指针，
 * 快捷键锚定播放头）。
 *
 * # Esc 的三条分支
 *
 * 手势 → 层栈 → 选区，顺序与"消费按键"的定义都在 `midiEscape` 里。这里只提供事实。
 */

import React from "react";

import { setScaleHighlightMode } from "../../../features/session/sessionSlice";
import type { ClipInfo } from "../../../features/session/sessionTypes";
import { selectionChannelsOf } from "../../../features/midiEditor/channels";
import type { MidiExpressionEvent } from "../../../features/midiEditor/types";
import type { MidiGesture } from "./midiGestureState";
import type { GestureEndReason } from "../pianoRoll/gestures/pointerGesture";
import { useMidiTransport } from "./useMidiTransport";
import { isEditableTarget } from "../../../features/keybindings";
import { isActiveMidiEditorRoot } from "./midiEditorActiveRoot";
import { indicesOfHandles } from "./midiNoteIdentity";
import { isMidiEditCommand, type MidiEditCommand, type MidiMenuCaps } from "./midiMenuModel";
import type { MidiLaneSpec } from "../../../features/midiEditor/lanes";
import { useMidiCommands } from "./useMidiCommands";
import { attachPitchReference as attachPitchReferenceImpl } from "./midiCommandActions";
import type { MidiCommandContext } from "./midiCommandActions";
import { handleMidiEscape } from "./midiEscape";
import { clipLoopEnabled } from "../../../features/session/clipLoop";
import { useMidiEditorMenu } from "./useMidiEditorMenu";
import { planQuantizePreview } from "../../../features/midiEditor/quantizePreview";
import { fetchTimeline } from "../../../features/session/sessionSlice";
import { paramsApi } from "../../../services/api/params";
import type { MidiBakeRequestPayload } from "../../../features/midiEditor/pitchSourceBake";
import { pitchSourceSignature } from "../../../features/midiEditor/pitchSource";
import {
    claimMidiEscape,
    readActiveMidiEditorRoot,
    setActiveMidiEditorRoot,
} from "./midiEditorActiveRoot";
import { useMidiDialogs } from "./useMidiDialogs";
import {
    readNoteClipboardNotes,
    subscribeNoteClipboard,
} from "../../../features/midiEditor/noteClipboard";
import { clearMidiLayers, popTopMidiLayer } from "./midiLayerStack";
import { useMidiTakeRefresh } from "./useMidiTakeRefresh";
import type { AppDispatch } from "../../../app/store";
import type { MidiEditorSettings } from "../../../features/midiEditor/settings";
import {
    EMPTY_TAKE_LENGTH_DISPLAY,
    type TakeLengthDisplay,
} from "../../../features/midiEditor/takeLengthDisplay";
import type { TimelineSnapSettings } from "../../../features/session/sessionTypes";
import type { ScaleHighlightMode } from "../../../features/session/sessionTypes";
import type { MessageKey } from "../../../i18n/messages";
import type { MidiTakeSnapshot } from "../../../features/midiEditor/types";
import type { MidiTakeTarget } from "./midiItemTarget";
import type { MidiEditorContent } from "./useMidiEditorContent";
import type { MidiEditorSelection } from "./useMidiEditorSelection";
import type { MidiTakeSession } from "./useMidiTakeSession";
import type { MidiEditorDerived } from "./useMidiEditorDerived";
import type { MidiEditorViewportApi } from "./useMidiViewportState";
/** `useMidiEditorWiring` 的输入。 */
export interface MidiEditorWiringArgs {
    readonly bindingKey: string;
    readonly clip: ClipInfo | null;
    readonly takeId: string;
    readonly itemTarget: MidiTakeTarget;
    readonly snapshot: MidiTakeSnapshot | null;
    readonly content: MidiEditorContent;
    readonly editorSelection: MidiEditorSelection;
    readonly session: MidiTakeSession;
    readonly derived: MidiEditorDerived;
    readonly viewport: MidiEditorViewportApi;
    readonly caps: MidiMenuCaps;
    readonly canWrite: boolean;
    readonly laneSpecs: readonly MidiLaneSpec[];
    readonly laneReadonlyFor: (spec: MidiLaneSpec) => boolean;
    readonly expressionEditChannelFor: (spec: MidiLaneSpec) => number;
    /** 控制器事件的同步镜像（命令层与控制器手势层共用）。 */
    readonly expressionEventsRef: { current: readonly MidiExpressionEvent[] };
    readonly playheadSecRef: { current: number };
    readonly viewportRef: { current: MidiEditorViewportApi };
    readonly seekToSource: ReturnType<typeof useMidiTransport>["seekToSource"];
    readonly gestureRef: { current: MidiGesture | null };
    readonly gestureEndRef: { current: ((reason?: GestureEndReason) => void) | null };
    readonly rootRef: React.RefObject<HTMLDivElement | null>;
    readonly midiSettings: MidiEditorSettings;
    readonly timelineSnap: TimelineSnapSettings;
    readonly scaleHighlightMode: ScaleHighlightMode;
    /** 历史跳转信号（不看内容的重读信号，见 `useMidiTakeRefresh`）。 */
    readonly historyRevision: number;
    /** 草稿态的长度（命令层的"内容长度"写路径要它）。 */
    readonly draftLengthSec: number;
    readonly setDraftTakeLength: (sec: number) => void;
    readonly dispatch: AppDispatch;
    readonly t: (key: MessageKey) => string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
}
function useMidiEditorWiring(args: MidiEditorWiringArgs) {
    const {
        bindingKey,
        clip,
        takeId,
        itemTarget,
        snapshot,
        caps,
        canWrite,
        laneSpecs,
        laneReadonlyFor,
        expressionEditChannelFor,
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
    } = args;
    const { notes, baseNotes, displayNotes, notesRef, pendingRef } = args.content;
    const {
        selection,
        selectionRef,
        selectedNotes,
        selectAgainst,
        applySelection,
        selectedIndices,
        applySelectionIndices,
    } = args.editorSelection;
    const {
        snapshotRef,
        previewDraft,
        setPreviewDraft,
        refreshTake,
        reportFailure,
        showError,
        showNotice,
        commitOps,
        invalidateWrites,
    } = args.session;
    const {
        grid,
        musicalGrid,
        noteLengthGrid,
        takeLengthSec,
        scaleSegments,
        editorBpm,
        snapPitchToScale,
        snapEnabled,
        showGhosts,
        shortcutLabels,
    } = args.derived;
    const { readViewport, scrollerRef } = args.viewport;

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
    /** 稳定的「打开某一种对话框」句柄（见 `midiModelTypes` 的 toolbar 门面）。 */
    const openDialog = dialogs.open;
    /**
     * 双击力度柱要用的"带着**这一次**的值打开"（D-15）。
     *
     * 【为什么带 preset】双击一根力度是 64 的柱子，对话框必须预填 64，否则用户一按
     * 确定就把记忆里的 100 写进去。`open(kind, preset)` 的 preset 覆盖**这一次**
     * 的那几个字段，其余仍取记忆 —— 于是"这一根的值"与"上次用的百分比"互不干扰。
     */
    const openDialogWith = dialogs.openWith;
    const openVelocityDialog = React.useCallback(
        (value: number) => openDialog("velocity", { mode: "set", value }),
        [openDialog],
    );
    /*
     * 【这里曾经是检查器的三个状态】`inspectorOpen`（默认可见性由面板宽度推出的
     * ResizeObserver 决定）、`inspectorTouchedRef`（用户碰过就不再自动改）与
     * `inspectorTab`（四条命令的落点）。整套东西在 D1 之后不存在：面板的用户可见
     * 表面只有画布、菜单与对话框，而"面板够宽就常驻一列字段"正是那个第四层。
     */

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
        /*
         * 预览只对**网格**量化有意义：音阶量化改的是音高，不是落点。目标不是网格时
         * 没有可画的东西 —— 返回 null，而不是画一条与提交结果不一致的影子。
         */
        if (dialog.target !== "grid") return null;
        const indices = indicesOfHandles(notes, selection);
        if (indices.length === 0) return null;
        const moves = planQuantizePreview({
            notes,
            indices,
            grid: musicalGrid,
            strength: Math.max(0, Math.min(1, dialog.strength / 100)),
            target: dialog.edge,
        });
        return moves.length > 0 ? moves : null;
    }, [dialogs, musicalGrid, notes, selection]);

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
     * 内容长度的**显示层**（拖动 → 待回执 → 事实，见 `takeLengthDisplay`）。
     *
     * 【为什么它住在模型里而不是标尺手柄里】这条线的三层里，第二层（"我刚放下的
     * 那个值"）必须由**写路径**立起：回执要等一次 IPC，而屏幕不能等（E-01）。
     * 写路径是 `commitTakeLength`，它住在命令层；手柄只是读它的一个渲染器。
     * 放在手柄里的话，菜单里的「贴合内容」就绕过了这一层 —— 那条线会先停在旧值上，
     * 等回执到了再跳过去，正是这条缺陷原本的样子。
     */
    const takeLengthDisplayRef = React.useRef<TakeLengthDisplay>(EMPTY_TAKE_LENGTH_DISPLAY);

    /*
     * 选区出现的通道：`pitchSourceFromChannels` 的可用性、它的掩码、菜单的勾选态，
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
        scrollerRef: scrollerRef,
        selectionRef,
        selectAgainst,
        selectedNotes,
        consumption: itemTarget.consumption,
        playheadSecRef,
        canWrite,
        caps,
        showGhosts,
        showMidiLayer: timelineSnap.showMidiNotesInParamEditor,
        pitchSource: snapshot?.pitchSource.enabled === true,
        // 菜单勾选态只认"启用的规则"：关闭时规则仍在，但菜单要显示未勾选。
        pitchSourceOptions: snapshot?.pitchSource.enabled ? snapshot.pitchSource.options : null,
        // 循环（I307）：**片段自己的** `loopEnabled`，编辑器不持有第二份状态。
        loopEnabled: clipLoopEnabled(clip),
        selectionChannels,
        visibleChannels: midiSettings.visibleChannels,
        clipboardCount: noteClipboard.length,
        noteCount: displayNotes.length,
        shortcuts: shortcutLabels,
        midiSnapEnabled: snapEnabled,
        midiGrid: grid,
        // 与末端手柄同一份判据：能不能改片段长度。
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
        midiKeysMenu,
        commandState,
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
            isPitchSource: snapshot?.pitchSource.enabled === true,
        },
        clipId: itemTarget.kind === "take" ? itemTarget.clipId : null,
        takeId: snapshot?.takeId ?? (takeId || null),
        contentHash: snapshot?.contentHash ?? "",
        busy: bakeBusy,
        submit: submitPitchBake,
    };

    // ── 编辑命令 ────────────────────────────────────────────────────
    /*
     * 命令层：菜单 / 快捷键共用的一条入口（见 useMidiCommands 头注）。
     *
     * 【为什么是"上下文对象"而不是几十个位置参数】这里的依赖都是面板的**稳定**
     * 句柄（ref、state setter、已 memo 的回调）。对象字面量每次渲染重建一次，
     * 但字段本身的 identity 不变 —— 与直接闭包捕获的语义完全一致。
     */
    /*
     * 【为什么先取一个名字再交出去】命令层拿到的是一份**显式对象**；把它绑到一个
     * const 之后，同一个对象还能被接线层自己复用一次 —— 例如「取自 MIDI 片段」的
     * 写入路径（它需要 `clip` / `dispatch` / `refreshTake` 等同一批句柄）。
     * 写成内联字面量就只能有命令层一个读者。
     */
    const commandContext: MidiCommandContext = {
        clip,
        itemTarget,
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
        consumption: itemTarget.consumption,
        takeLengthSec,
        takeLengthDisplayRef,
        draftTakeLengthSec: itemTarget.kind === "draft" ? draftLengthSec : null,
        setDraftTakeLength,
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
        /*
         * 取自 MIDI 片段：命令层只交出"哪一条源片段"，写入路径在这里。
         *
         * 【为什么不把 API 直接给命令】命令层的职责是"读上下文、算出要做什么"；
         * 一次跨片段写入要带着错误分类、时间线刷新与 take 重读，那是接线层的事。
         */
        attachPitchReference: (sourceClipId) =>
            attachPitchReferenceImpl(commandContext, sourceClipId),
        dispatch,
        t,
        tVars,
    };
    const commands = useMidiCommands(commandContext);
    /*
     * 命令层就绪：把菜单项的 `onSelect` 接到唯一的派发入口上。
     * 与 `viewportRef.current = …` 同一条做法 —— 写 ref 不触发渲染。
     */
    menuCommandRef.current = (command, payload) => commands.runCommand(command, payload, true);
    const { runCommand } = commands;

    /** 行栈是否展开（工具条按钮左键）。 */
    const laneVisible = midiSettings.laneVisible;
    const toggleScaleHighlight = React.useCallback(() => {
        dispatch(setScaleHighlightMode(scaleHighlightMode === "always" ? "off" : "always"));
    }, [dispatch, scaleHighlightMode]);

    // ── 快捷键通道 ──────────────────────────────────────────────────
    React.useEffect(() => {
        const onMidiEditOp = (event: Event) => {
            const detail = (event as CustomEvent<{ op?: string; payload?: string | number }>)
                .detail;
            const op = detail?.op;
            if (typeof op !== "string") return;
            if (!isMidiEditCommand(op)) return;
            if (!isActiveMidiEditorRoot(rootRef.current)) return;
            runCommand(op, detail?.payload);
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
            /*
             * 【焦点在输入框里时 Esc 不属于面板】全局分发器早就为可编辑元素让路
             * （`isEditableTarget`），但这一条是**面板自己**挂的监听器，绕过它就会
             * 出现"用户在工具条的数值字段里按 Esc，选区被清空"。同一个判据两处都要用。
             */
            if (isEditableTarget(event.target) || isEditableTarget(document.activeElement)) return;
            /*
             * 三条分支的顺序与"消费按键"的定义都在 `midiEscape` 里。
             *
             * 【为什么必须走那一个函数】旧实现里选区那一支只 `preventDefault()`、
             * 不 `stopPropagation()`：`AppContextMenu` 的 Esc 监听第一条就是
             * `if (event.defaultPrevented) return;`（为子面板让路），于是事件继续
             * 冒泡到 document、被菜单当成"别人已经处理了"跳过 —— 用户看到的是
             * "选区被清空，菜单还在"。消费必须是 preventDefault **加** stopPropagation，
             * 而这件事只在一个地方定义（`midiEscape`）。
             */
            handleMidiEscape(event, {
                hasGesture: gestureRef.current != null,
                endGesture: () => gestureEndRef.current?.("cancel"),
                popLayer: popTopMidiLayer,
                selectionSize: selectionRef.current.size,
                clearSelection: () => applySelection(new Set(), false),
            });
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
    /** 屏幕上这一份内容的哈希（"自己写的那一份到达了"的判据）。 */
    const readSnapshotHashForRefresh = React.useCallback(
        () => snapshotRef.current?.contentHash ?? null,
        [snapshotRef],
    );
    /**
     * 屏幕这一份的派生状态签名（开关 + 规则 + 出处）。
     *
     * 快照的出处只有 id；显示名在 Clip 投影里。id 对上时把 store 的显示名补进来，
     * 于是「改了通道掩码」「关闭参考」「换了一条取自」都会与 store 的签名不同。
     */
    const readSnapshotPitchSourceSignatureForRefresh = React.useCallback(() => {
        const snapshot = snapshotRef.current;
        if (!snapshot) return null;
        const reference = snapshot.pitchReference ?? null;
        const storeReference =
            clip?.takes?.find((take) => take.id === snapshot.takeId)?.midiPitchReference ?? null;
        const referenceWithName =
            reference == null
                ? null
                : {
                      ...reference,
                      sourceName:
                          storeReference != null &&
                          storeReference.clipId === reference.clipId &&
                          (storeReference.takeId ?? null) === (reference.takeId ?? null)
                              ? storeReference.sourceName
                              : null,
                  };
        return pitchSourceSignature(snapshot.pitchSource, referenceWithName);
    }, [clip, snapshotRef]);
    useMidiTakeRefresh({
        historyRevision,
        takes: clip?.takes ?? [],
        takeId,
        invalidateWrites,
        cancelGesture,
        refreshTake: () => {
            void refreshTake({ silent: true });
        },
        // 自己写出去的那一份到达时不重读（见 useMidiTakeRefresh 的 I117）。
        readSnapshotHash: readSnapshotHashForRefresh,
        readSnapshotPitchSourceSignature: readSnapshotPitchSourceSignatureForRefresh,
    });

    return {
        noteClipboard,
        dialogs,
        openDialog,
        openDialogWith,
        openVelocityDialog,
        selectionChannels,
        menu,
        setMenu,
        menuEntries,
        pitchSourceMenuEntries,
        menuApi,
        laneMenu,
        setLaneMenu,
        laneMenuEntries,
        closeLaneMenu,
        midiKeysMenu,
        commandState,
        pitchBake,
        commands,
        runCommand,
        runMenuCommand,
        takeLengthDisplayRef,
        laneVisible,
        toggleScaleHighlight,
        quantizePreview,
    };
}

/** `useMidiEditorWiring` 的返回类型（扁平模型的输入之一）。 */
export type MidiEditorWiringResult = ReturnType<typeof useMidiEditorWiring>;

export { useMidiEditorWiring };
