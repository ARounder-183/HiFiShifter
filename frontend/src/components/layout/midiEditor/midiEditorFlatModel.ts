/**
 * MIDI 音符编辑器的**扁平模型**：面板对视图暴露的那一份字段表。
 *
 * # 为什么它单独成文件
 *
 * 这一份是**契约**，不是逻辑：门面（`midiModelTypes`）从它 `Pick` 出六个窗口，
 * 视图只从窗口读。它有一百多个字段、每一个都带"为什么在这里"的说明，因此它
 * 自己就占两百多行 —— 留在装配文件里会把"谁依赖谁"的阅读顺序淹掉。
 *
 * # 它只做一件事
 *
 * 从**已经建好**的各层里取出字段，拼成一个对象。它不建层、不算派生、不写状态。
 * 参数是一组**已完成的层**（`MidiEditorFlatParts`），因此这个函数是纯的：
 * 同一个 parts 永远得到同一份形状。
 *
 * # 三条约定
 *
 * 1. **稳定引用**：`pitchSourceNotes` / `readPitchSource` 的空值必须是模块级常量。
 *    每次新建一个 `[]` 会让派生线的缓存永远不命中，而那是**每帧**画的。
 * 2. **读 ref 的回调**：`readDisplayNotes` / `readPitchSource` 交给画布的是**读取器**，
 *    不是值 —— 手势期间画布按 ref 读，不经过 React。
 * 3. **门面由赋值核对**：`useMidiEditorModel` 把返回值赋给六个窄类型，编译器逐字段
 *    核对。因此这张表里多一个字段会红，少一个也会红。
 */

import React from "react";

import type { ClipInfo } from "../../../features/session/sessionTypes";
import type { SourceAtProject } from "../../../features/timeline/clipConsumption";
import { canImportMidiAsClip } from "../../../services/hostCapabilities";
import {
    legatoNotesLocal,
    quantizeNotesLocal,
    transposeNotesLocal,
} from "../../../features/midiEditor/midiEditorModel";
import type { MidiExpressionEvent, MidiNote } from "../../../features/midiEditor/types";
import type { MidiMenuCaps } from "./midiMenuModel";
import { MIDI_PITCH_SOURCE_CHANNEL_COUNT } from "../../../features/midiEditor/pitchSource";
import { isSourceBypassed } from "../../../features/midiEditor/sourceBypass";
import { diffTakeNotes } from "../../../features/midiEditor/takeDiff";
import type { TimeUnit } from "../../../features/session/sessionTypes";
import type { ScaleHighlightMode } from "../../../features/session/sessionTypes";
import type { MidiEditorSettings } from "../../../features/midiEditor/settings";
import type { MessageKey } from "../../../i18n/messages";
import type { MidiTakeTarget } from "./midiItemTarget";
import type { MidiEditorDerived } from "./useMidiEditorDerived";
import type { MidiEditorSessionLayers } from "./useMidiEditorSession";
import type { MidiEditorWiringResult } from "./useMidiEditorWiring";
import type { MidiEditorInteractionResult } from "./useMidiEditorInteraction";
import type { MidiEditorModifiers, MidiEditorLanes } from "./useMidiEditorCapabilities";
import type { MidiEditorViewportWiringResult } from "./useMidiEditorViewportWiring";

/** `useMidiEditorFlatFields` 的输入：一组**已完成**的层。 */
export interface MidiEditorFlatParts {
    readonly clip: ClipInfo | null;
    readonly isMidiTarget: boolean;
    readonly takeId: string;
    readonly itemTarget: MidiTakeTarget;
    /** 三层内容 + 选区 + 会话 + 试听（`useMidiEditorSession` 的返回）。 */
    readonly layers: MidiEditorSessionLayers;
    readonly derived: MidiEditorDerived;
    /** 视口 / 传输 / 读数（`useMidiEditorViewportWiring` 的返回）。 */
    readonly viewport: MidiEditorViewportWiringResult;
    readonly wiring: MidiEditorWiringResult;
    readonly interaction: MidiEditorInteractionResult;
    /** 修饰键谓词（`useMidiEditorModifiers` 的返回）。 */
    readonly modifiers: MidiEditorModifiers;
    /** 行栈与菜单判据（`useMidiEditorLaneAccess` 的返回）。 */
    readonly lanes: MidiEditorLanes;
    readonly caps: MidiMenuCaps;
    readonly canWrite: boolean;
    readonly takeReadonly: boolean;
    readonly releaseVelocityRoundTrip: boolean;
    /** 鬼影层（同片段其它 take + 同轨道其它片段）。 */
    readonly ghostNotes: readonly MidiNote[];
    /** 与其他 take 的差异（`null` = 没有开差异高亮）。 */
    readonly takeDiff: ReturnType<typeof diffTakeNotes> | null;
    readonly isActive: boolean;
    readonly playheadInClip: boolean;
    readonly readPlayheadInClip: () => boolean;
    readonly readPlayheadSourceSec: (projectSec?: number) => number | null;
    /** 工程域秒 → 源域**位置**（窗口之外 = `null`）。见 `useMidiEditorViewportWiring`。 */
    readonly readPlayheadPlacement: (projectSec?: number) => SourceAtProject | null;
    readonly isDark: boolean;
    readonly fontFamily: string;
    readonly isPlaying: boolean;
    readonly midiSettings: MidiEditorSettings;
    readonly primaryTimeUnit: TimeUnit;
    readonly scaleHighlightMode: ScaleHighlightMode;
    readonly t: (key: MessageKey) => string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
}
function useMidiEditorFlatFields(parts: MidiEditorFlatParts) {
    const {
        clip,
        isMidiTarget,
        takeId,
        itemTarget,
        derived,
        viewport,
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
        readPlayheadSourceSec,
        readPlayheadPlacement,
        isDark,
        fontFamily,
        isPlaying,
        midiSettings,
        primaryTimeUnit,
        scaleHighlightMode,
        t,
        tVars,
    } = parts;
    const { content, session, expressionEvents, preview, audition } = parts.layers;
    const { snapshot, phase, loading, busy, showError, commitOps } = session;
    const {
        notes,
        displayNotes,
        readDisplayNotes,
        readHoverIndex,
        marqueeRef,
        snapGuideRef,
        subscribePaint,
    } = content;
    const selectionApi = parts.layers.selection;
    const {
        selection,
        selectedNotes,
        selectedIndexSet,
        readSelected,
        applySelectionIndices,
        readSelectionPreview,
    } = selectionApi;
    const {
        canvasLengthSec,
        takeLengthSec,
        grid,
        gridSize,
        stepSecFor,
        musicalGrid,
        snapEnabled,
        scaleSegments,
        scaleBands,
        scalePitchClassesAt,
        colors,
        timeContext,
        readoutPosition,
        readoutDuration,
        readoutTakeLength,
        snapModifierKeybinding,
        shortcutLabels,
        editorTempoMap,
    } = derived;
    const {
        viewportApi,
        readViewport,
        readout,
        locateClipStart,
        onRulerPointerDown,
        seekClipEdge,
    } = viewport;
    const { isNoSnapEvent, isTransportSeekEvent, isFineAdjustEvent } = modifiers;
    const {
        laneSpecs,
        laneReadonlyFor,
        laneReadonlyReasonFor,
        expressionEditChannelFor,
        expressionRoundTrip,
    } = lanes;
    const {
        noteClipboard,
        dialogs,
        openDialog,
        selectionChannels,
        menu,
        setMenu,
        menuEntries,
        menuApi,
        pitchSourceMenuEntries,
        laneMenu,
        setLaneMenu,
        laneMenuEntries,
        closeLaneMenu,
        midiKeysMenu,
        commandState,
        pitchBake,
        runCommand,
        runMenuCommand,
        takeLengthDisplayRef,
        laneVisible,
        toggleScaleHighlight,
        quantizePreview,
        commands,
    } = wiring;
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
        stretchSelection,
        copySelectionAsSmf,
        pasteFromSmf,
        commitTakeLength,
    } = commands;
    const {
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
    } = interaction;
    const visibleNotes = displayNotes;

    return {
        // 数据
        clip,
        isMidiTarget,
        takeId,
        snapshot,
        notes: visibleNotes,
        selection,
        selectedNotes,
        selectedIndexSet,
        applySelectionIndices,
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
        /** 音高参考提取：上下文快照 + 提交入口（对话框只收参数）。 */
        pitchBake,
        selectionChannels,
        canvasLengthSec,
        takeLengthSec,
        /** 量化落点预览（F-02）：`null` = 没有在量化。 */
        quantizePreview,
        /** 命令 → 当前生效的键位文本（快捷键参考表与菜单的快捷键列同源）。 */
        shortcutLabels,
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
        /**
         * 把视口滚到某一枚音符，并把它放到画面中间（事件列表的"带我去那儿"）。
         *
         * 【为什么"居中"而不是"滚到左缘"】事件列表回答的是"它在哪儿"：左缘意味着
         * 用户还要再往右找；居中之后，前后邻居同时在画面上 —— 那才是"看懂了"。
         * 纵向用 `centerOnPitch`，与琴键列的双击是同一个动作。
         */
        /*
         * 【为什么它不是 `useCallback`】视口 API 每次渲染都是新对象，把它写进依赖
         * 会让这个 memo 永不命中（正是 G-VIEWPORT-API-DEPS 那条门禁拦下的形状）。
         * 它只被一个点击处理器读，不值得为它维持身份 —— 与 `selectNoteIndex`
         * 不同，它不在任何 `useMemo` 的依赖里。
         */
        centerOnNote: (index: number) => {
            const note = notes[index];
            if (!note) return;
            const view = readViewport();
            viewportApi.scrollToPx(
                Math.max(0, note.startSec * view.pxPerSec - view.viewportWidthPx / 2),
                view.scrollTopPx,
            );
            viewportApi.centerOnPitch(note.note);
        },
        consumption: itemTarget.consumption,
        gridSize,
        stepSecFor,
        grid,
        musicalGrid,
        followArrangeGrid: midiSettings.followArrangeGrid,
        snapEnabled,
        snapModifierKeybinding,
        isNoSnapEvent,
        isTransportSeekEvent,
        isFineAdjustEvent,
        midiSettings,
        patchMidiSettings,
        colors,
        isDark,
        fontFamily,
        scaleSegments,
        scaleBands,
        scalePitchClassesAt,
        timeContext,
        primaryTimeUnit,
        editorTempoMap,
        isActive,
        playheadInClip,
        readPlayheadInClip,
        readPlayheadSourceSec,
        readPlayheadPlacement,
        // 能力
        canWrite,
        takeReadonly,
        releaseVelocityRoundTrip,
        caps,
        // 状态
        phase,
        loading,
        busy,
        // 错误只走应用底部状态栏（见 `utils/appNoticeBus`）
        showError,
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
        readSelectedPointIndex,
        readHoverPointIndex,
        readSelectionPreview,
        readHoverIndex,
        // refs
        marqueeRef,
        snapGuideRef,
        readout,
        readoutPosition,
        readoutDuration,
        readoutTakeLength,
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
        onLaneKeyDown,
        onRulerPointerDown,
        seekClipEdge,
        // 菜单
        menu,
        setMenu,
        menuEntries,
        openMenuAt: menuApi.openMenuAt,
        pitchSourceMenuEntries,
        laneMenu,
        setLaneMenu,
        laneMenuEntries,
        closeLaneMenu,
        /** 琴键列右键菜单（第九个表面，成员来自注册表）。 */
        midiKeysMenu,
        /**
         * 命令的情境状态（菜单与命令带**同一份**，I303）。
         *
         * 【为什么它出现在模型里】命令带要在打开的那一刻算一次"哪些行禁用"，
         * 而那份判断只有 `MidiCommandState` 说得清；让命令带自己拼一份就是第二套判据。
         */
        commandState,
        runCommand,
        /**
         * 菜单里的命令入口（`fromMenu = true`，锚点按指针语义，见 I22）。
         *
         * 【为什么与 `runCommand` 并存】手写菜单（源 / 行栈 / 通道 / 设置 / 内容长度）
         * 现在也只摆命令；它们必须走**同一个**锚点语义，而不是各自传 `fromMenu`。
         */
        runMenuCommand,
        /** 内容长度的显示层（标尺手柄读它画线，见 `takeLengthDisplay`）。 */
        takeLengthDisplayRef,
        // 对话框：一个联合（同一时刻至多一个）
        dialogs,
        /** 打开某一种对话框（= `dialogs.open` 的稳定别名，见 `midiModelTypes`）。 */
        openDialog,
        /*
         * 【这里曾经是检查器的四个字段】`inspectorOpen` / `setInspectorOpen` /
         * `inspectorTab` / `setInspectorTab`。面板的用户可见表面只有画布、菜单与
         * 对话框三层（D1 / I701），右轨不再存在，因此这四个字段没有读者。
         */
        // 命令（对话框提交用）
        commitNotes,
        commitOps,
        /**
         * 内容长度的**唯一写路径**（工具条字段 / 标尺手柄 / 信息对话框共用）。
         *
         * 【为什么不是 `setLength` 之类的 setter】它不是一次状态写入，而是一次
         * 内容编辑：走 `commitOps([{type:"set_length"}])`，因此有撤销步、有 CAS、
         * 有乐观层。名字里的 commit 就是在说这件事。
         */
        commitTakeLength,
        applyPreview,
        setPitchSourceOptions,
        copyMidiToClipboard,
        zoomToFit,
        zoomToSelection,
        setVelocityFixed,
        stretchSelection,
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
 * 扁平模型的类型（= 字段表本身）。
 *
 * 【为什么它必须存在】门面是 `Pick<MidiEditorModelFlat, …>`：字段归属表
 * （`MIDI_FACADE_FIELDS`）要在**类型层面**核对"每个字段都有门面"。
 */
export type MidiEditorModelFlat = ReturnType<typeof useMidiEditorFlatFields>;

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

export { useMidiEditorFlatFields };
