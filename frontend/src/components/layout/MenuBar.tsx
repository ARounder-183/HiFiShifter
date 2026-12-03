import React, { lazy, Suspense, useCallback, useEffect, useMemo, useState } from "react";
import {
    isPluginMode,
    canImportHostAudio,
    canCreateHostTracks,
    canImportAsTakes,
    canImportMidiAsClip,
} from "../../services/hostCapabilities";
import { Flex } from "@radix-ui/themes";
import { useI18n } from "../../i18n/I18nProvider";
import type { Locale } from "../../i18n/messages";
import { useAppDispatch, useAppSelector } from "../../app/hooks";
import { shallowEqual } from "react-redux";
import { store, type RootState } from "../../app/store";
import {
    openReaperFromDialog,
    openVocalShifterFromDialog,
    addTrackRemote,
    createHostTrackRemote,
    removeTrackRemote,
    duplicateTrackRemote,
    refreshRuntime,
    clearWaveformCacheRemote,
    persistUiSettings,
    undoRemote,
    redoRemote,
    saveProjectRemote,
    setDefaultHifiganMelStretch,
    setDefaultStretchAlgorithm,
    setOrtEp,
    setOrtDeviceKey,
    setPrimaryTimeUnit,
    setSecondaryTimeUnit,
    setSearchSettingsDialogOpen,
    toggleAutoBackgroundRender,
    toggleShowAllTakes,
    toggleSyncEditsAcrossTakes,
    toggleClipboardPreview,
    toggleParamValuePopup,
    toggleClipPitchOverlay,
    toggleTempoMapVisible,
    setProjectStretchSettingsRemote,
} from "../../features/session/sessionSlice";
import type { TimeUnit } from "../../features/session/sessionTypes";
import { TIME_UNITS, TIME_UNIT_CHOICES } from "./timeline/timeFormat";
import { TimelineDisplaySettingsDialog } from "./TimelineDisplaySettingsDialog";
import { SnapGridSettingsDialog } from "./SnapGridSettingsDialog";
import { SplitTransitionSettingsDialog } from "./SplitTransitionSettingsDialog";
import { DockLayoutDialogs } from "../dock/DockLayoutMenu";
import { useDockLayoutMenuItems } from "../dock/useDockLayoutMenuItems";
import { scaleChangesInRange, scaleLikeEquals } from "../../utils/tempoMap";
import type { ScaleLike } from "../../utils/musicalScales";
import { selectPianoRollSelection } from "../../features/session/interactionSlice";
import { computeInsertBelowPlacement } from "../../features/session/trackUtils";
import { saveProjectAsFormat } from "../../features/session/thunks/projectThunks";
import { SAVE_PROJECT_AS_FORMATS } from "../../features/session/saveProjectAsMenu";

import {
    importAudioAtPosition,
    importAudioFromDialog,
    importMultipleAudioAtPosition,
} from "../../features/session/thunks/importThunks";
import type { MediaAudioStream } from "../../services/api/fileBrowser";
import { useAppTheme } from "../../theme/AppThemeProvider";
import { GlobeIcon } from "@radix-ui/react-icons";
import {
    selectMergedKeybindings,
    formatKeybindingList,
} from "../../features/keybindings/keybindingsSlice";
import type { ActionId } from "../../features/keybindings/types";
import {
    resolveCopyCutRoute,
    resolveEditOpRoute,
    resolvePasteRoute,
} from "../../features/keybindings/focusRouting";
import { IS_WINDOWS } from "../../utils/platform";
import { isPanParam } from "./pianoRoll/paramPan";
import { getActiveSurface } from "../../features/uiFocus/focusSurface";
import { webApi } from "../../services/webviewApi";
import { emitWindowEvent } from "../../features/dock/windowEventBridge";
const KeybindingsDialog = lazy(() =>
    import("./KeybindingsDialog").then((module) => ({ default: module.KeybindingsDialog })),
);
import {
    TransposeCentsDialog,
    TransposeDegreesDialog,
    SetPitchDialog,
    PanSetValueDialog,
    AverageDialog,
    SmoothDialog,
    QuantizeDialog,
    MeanQuantizeDialog,
} from "../editDialogs/EditDialogs";
import { SCALE_LABELS } from "../../utils/musicalScales";
const ExportAudioDialog = lazy(() =>
    import("./ExportAudioDialog").then((module) => ({ default: module.ExportAudioDialog })),
);
import { AutoBackupDialog } from "./AutoBackupDialog";
const RenderCacheDialog = lazy(() =>
    import("./RenderCacheDialog").then((module) => ({ default: module.RenderCacheDialog })),
);
const VibratoDialog = lazy(() =>
    import("./VibratoDialog").then((module) => ({ default: module.VibratoDialog })),
);
import { ChannelImportDialog } from "./ChannelImportDialog";
import { PenInputDialog } from "./PenInputDialog";
import { SearchSettingsDialog } from "./SearchSettingsDialog";
import { ParamBlockSettingsDialog } from "./ParamBlockSettingsDialog";
import { RecordingSettingsDialog } from "./RecordingSettingsDialog";
const BenchmarkDialog = lazy(() =>
    import("./BenchmarkDialog").then((module) => ({ default: module.BenchmarkDialog })),
);
import { AboutDialog } from "./AboutDialog";
import { useLogVerbosityMenu } from "./useLogVerbosityMenu";
import { isMobileForm } from "../../services/hostDetect";

import {
    isChildPitchOffsetCentsParam,
    isChildPitchOffsetDegreesParam,
} from "./pianoRoll/childPitchOffsetParams";
import { isDynParam } from "./pianoRoll/paramRanges";
import type { AutoBackupSettings } from "../../services/api/project";
import { AppDialog } from "../../ui/Dialog";
import { AppChoiceList } from "../../ui/ChoiceList";
import { togglePanelVisible } from "../../features/dock/dockApi";
import {
    PANEL_APPEARANCE,
    PANEL_HOST_LINK,
    PANEL_MIDI_EDITOR,
} from "../dock/registerBuiltinPanels";
import { openPanelById } from "../../features/dock/dockApi";
import { openCaptureSettings } from "../../features/capture/captureSettingsBus";
import {
    AppBusy,
    AppConfirmDialog,
    AppMenuBarItem,
    AppNoticeDialog,
    type AppMenuItemSpec,
} from "../../ui";
import { copyTextToClipboard } from "../../utils/copyText";
import { MIDI_COMMAND_ACTION_IDS, type MidiMenuShortcuts } from "./midiEditor/midiMenuModel";
import { midiMenuBarEntries, type MidiMenuBarEntry } from "./midiEditor/midiMenuBarSection";
import { readActiveMidiPlayheadInClip } from "./midiEditor/midiEditorCommandState";
import { logFolderNotice } from "./logFolderNotice";
// import type { VibratoParams } from "../editDialogs/EditDialogs"; // 已移除无效导入

interface MenuBarProps {
    onNewProject: () => void;
    onOpenProject: () => void;
    onOpenRecentProject: (projectPath: string) => void;
    onRecaptureMissingMedia: () => void;
    onExit: () => void;
    onImportMidiFromMenu: () => void;
    /** 打开"导入 MIDI（选择轨道）…"轨道选择器。 */
    onImportMidiTracksFromMenu: () => void;
    /** 从 MIDI 导入**速度映射**（工程级，不建片段）。 */
    onImportMidiTempoMapFromMenu: () => void;
    onImportProject: () => void;
    autoBackupSettings: AutoBackupSettings;
    onAutoBackupSettingsSaved: (settings: AutoBackupSettings) => void;
    autoReloadModifiedMedia: boolean;
    onAutoReloadModifiedMediaChange: (value: boolean) => void;
    /** 为新的音频块启用循环（Loop / 循环源，默认开启）。 */
    loopNewClips: boolean;
    onLoopNewClipsChange: (value: boolean) => void;
}

function timeUnitLabelKey(unit: TimeUnit): string {
    switch (unit) {
        case "barBeats":
            return "time_unit_bar_beats";
        case "barDivisions":
            return "time_unit_bar_divisions";
        case "seconds":
            return "time_unit_seconds";
        case "clock":
            return "time_unit_clock";
    }
}

/** MenuBar 实际消费的 session 字段子集（配合 shallowEqual 阻断播放轮询的重渲染）。
 *  新增消费字段时必须同步补充到这里。 */
const selectMenuBarSession = (state: RootState) => {
    const session = state.session;
    return {
        autoBackgroundRender: session.autoBackgroundRender,
        defaultHifiganMelStretch: session.defaultHifiganMelStretch,
        defaultStretchAlgorithm: session.defaultStretchAlgorithm,
        edgeSmoothnessPercent: session.edgeSmoothnessPercent,
        editParam: session.editParam,
        historyRedoDepth: session.historyRedoDepth,
        historyUndoDepth: session.historyUndoDepth,
        midiEditorUi: session.midiEditorUi,
        multiSelectedClipIds: session.multiSelectedClipIds,
        ortDeviceKey: session.ortDeviceKey,
        ortEp: session.ortEp,
        paramSelectionActive: session.paramSelectionActive,
        pitchSnapToleranceCents: session.pitchSnapToleranceCents,
        primaryTimeUnit: session.primaryTimeUnit,
        project: session.project,
        projectSec: session.projectSec,
        searchSettingsDialogOpen: session.searchSettingsDialogOpen,
        secondaryTimeUnit: session.secondaryTimeUnit,
        selectedClipId: session.selectedClipId,
        selectedTrackId: session.selectedTrackId,
        selectionContext: session.selectionContext,
        showAllTakes: session.showAllTakes,
        showClipboardPreview: session.showClipboardPreview,
        showParamValuePopup: session.showParamValuePopup,
        showClipPitchOverlay: session.showClipPitchOverlay,
        syncEditsAcrossTakes: session.syncEditsAcrossTakes,
        tempoMap: session.tempoMap,
        tempoMapVisible: session.tempoMapVisible,
        toolMode: session.toolMode,
        tracks: session.tracks,
    };
};

export const MenuBar: React.FC<MenuBarProps> = ({
    onNewProject,
    onOpenProject,
    onOpenRecentProject,
    onRecaptureMissingMedia,
    onExit,
    onImportMidiFromMenu,
    onImportMidiTracksFromMenu,
    onImportMidiTempoMapFromMenu,
    onImportProject,
    autoBackupSettings,
    onAutoBackupSettingsSaved,
    autoReloadModifiedMedia,
    onAutoReloadModifiedMediaChange,
    loopNewClips,
    onLoopNewClipsChange,
}) => {
    const { t, tf, tVars, setLocale, plural, locale } = useI18n();
    const dispatch = useAppDispatch();
    // 只选取本组件实际消费的字段子集并以 shallowEqual 比较：播放期间
    // runtime.playbackPositionSec 每 ~33ms 变一次，整片 session 的对象引用
    // 随之失效，若直接订阅 state.session，全部菜单定义会以 ≥30Hz 重建。
    const s = useAppSelector(selectMenuBarSession, shallowEqual);
    const gpuBackend = useAppSelector((state: RootState) => state.session.runtime.gpuBackend);
    const theme = useAppTheme();
    const keybindings = useAppSelector(selectMergedKeybindings);
    const [kbDialogOpen, setKbDialogOpen] = useState(false);
    const [timeDisplaySettingsOpen, setTimeDisplaySettingsOpen] = useState(false);
    const [snapSettingsOpen, setSnapSettingsOpen] = useState(false);
    const [paramBlockSettingsOpen, setParamBlockSettingsOpen] = useState(false);
    const [splitTransitionSettingsOpen, setSplitTransitionSettingsOpen] = useState(false);
    const [exportDialogOpen, setExportDialogOpen] = useState(false);
    const [autoBackupDialogOpen, setAutoBackupDialogOpen] = useState(false);
    const [recordingDialogOpen, setRecordingDialogOpen] = useState(false);
    const [benchmarkDialogOpen, setBenchmarkDialogOpen] = useState(false);
    // 导出诊断信息（含基准测试，耗时较长）进行中：菜单项禁用 + 模态提示，
    // 避免用户以为点击没生效而反复触发。
    const [diagnosticsExporting, setDiagnosticsExporting] = useState(false);
    const [aboutDialogOpen, setAboutDialogOpen] = useState(false);
    // 纯通知对话框（取代此前的 window.alert）：错误报告用标题 + 正文两段。
    const [notice, setNotice] = useState<{
        title: React.ReactNode;
        message: React.ReactNode;
        /**
         * 设置后对话框多出一个「复制」动作。
         *
         * 【为什么正文是 ReactNode 而不是 string】插件里"打开日志文件夹"失败时
         * 要展示的是一段路径，它必须**可选中**（`data-hs-selectable`）—— 全站默认
         * `user-select: none`，纯字符串传不进去这个属性。
         */
        copyText?: string;
    } | null>(null);
    const [renderCacheDialogOpen, setRenderCacheDialogOpen] = useState(false);
    /** 清空波形缓存确认框。缓存重建代价高，且下拉菜单关闭即卸载，故由常驻菜单栏托管。 */
    const [waveformCacheConfirmOpen, setWaveformCacheConfirmOpen] = useState(false);
    const [channelImportDialogOpen, setChannelImportDialogOpen] = useState(false);
    const [penInputDialogOpen, setPenInputDialogOpen] = useState(false);
    // `vendorId` / `deviceIdPci` 是持久化用的稳定标识（`vendor:device`）；
    // `deviceId` 只用于显示与本次进程内的对照，**不能**存盘（见 `UiSettings::ort_device_key`）。
    const [dmlAdapters, setDmlAdapters] = useState<
        {
            deviceId: number;
            name: string;
            memoryMb: number;
            vendorId: number;
            deviceIdPci: number;
        }[]
    >([]);

    // Fetch DML adapters on mount for GPU device selector.
    //
    // 【为什么插件里也要取】插件的推理设备子菜单现在可用（插件与独立 App 共用同一份
    // 设置与同一个内核，见 `editor/commands.rs` 的 `get_dml_adapters`）。此前这里
    // 直接早退，插件里 GPU 设备清单恒空 —— 子菜单即使打开也选不到具体显卡。
    useEffect(() => {
        import("../../services/api/core")
            .then(({ coreApi }) => coreApi.getDmlAdapters())
            .then((result) => {
                if (result.adapters && result.adapters.length > 0) {
                    setDmlAdapters(
                        result.adapters.map((a) => ({
                            deviceId: a.deviceId,
                            name: a.name,
                            memoryMb: a.dedicatedVideoMemoryMb,
                            vendorId: a.vendorId,
                            deviceIdPci: a.deviceIdPci,
                        })),
                    );
                }
            })
            .catch(() => {
                // DML adapters unavailable — device selector won't show
            });
    }, []);

    // Edit dialog states
    const [transposeCentsOpen, setTransposeCentsOpen] = useState(false);
    const [transposeDegreesOpen, setTransposeDegreesOpen] = useState(false);
    const [setPitchOpen, setSetPitchOpen] = useState(false);
    const [averageOpen, setAverageOpen] = useState(false);
    const [smoothOpen, setSmoothOpen] = useState(false);
    const [vibratoDialogOpen, setVibratoDialogOpen] = useState(false);
    const [quantizeOpen, setQuantizeOpen] = useState(false);
    const [meanQuantizeOpen, setMeanQuantizeOpen] = useState(false);
    const [menuImportMode, setMenuImportMode] = useState<{
        audioPaths: string[];
        trackId: string | null;
        startSec: number;
    } | null>(null);
    const [mediaStreamImport, setMediaStreamImport] = useState<{
        path: string;
        streams: MediaAudioStream[];
        trackId: string | null;
        startSec: number;
    } | null>(null);

    const isPitchParam = s.editParam === "pitch";
    const isPanParamActive = isPanParam(s.editParam);
    const isChildCentsParam = isChildPitchOffsetCentsParam(s.editParam);
    const isChildDegreesParam = isChildPitchOffsetDegreesParam(s.editParam);
    const setToDefaultValue =
        s.editParam === "pitch"
            ? 60
            : isChildCentsParam || isChildDegreesParam
              ? 0
              : s.editParam === "volume" || isDynParam(s.editParam)
                ? 1
                : 0;
    const setToValueLabel = s.editParam === "pitch" ? tf("dlg_midi_note") : tf("dlg_value");
    const quantizeDefaultUnit = (() => {
        if (isChildCentsParam) return 100;
        if (isChildDegreesParam) return 1;
        switch (s.editParam) {
            case "volume":
            case "dyn":
            case "dyn_edit":
                return 0.05;
            case "formant_shift_cents":
                return 100;
            case "breath_gain":
            case "hifigan_tension":
            case "hifigan_growl":
                return 0.05;
            case "pan":
                return 0.1;
            case "breathiness":
                return 250;
            default:
                return 1;
        }
    })();
    const projectScaleLabel =
        s.project.useCustomScale && s.project.customScale
            ? `${tf("project_scale_prefix")} (${tf("custom_scale_short")})`
            : `${tf("project_scale_prefix")} (${SCALE_LABELS[s.project.baseScale]})`;

    // ── “工程音阶”选项受 Tempo Map 影响的提示 ─────────────────────────
    // 读取参数编辑器当前选区（帧范围）判断是否跨过音阶变化点；
    // 无选区时按整个工程判断（存在音阶变化点即提示）。选区住在 interaction
    // 切片：独立窗口面板发布后，主窗口的 MenuBar 也能读到。
    const pianoRollSelection = useAppSelector(selectPianoRollSelection);
    const tempoMapScaleHint = useMemo(() => {
        if (!s.tempoMap) return null;
        const sel = pianoRollSelection;
        const startSec = sel ? (sel.startFrame * sel.framePeriodMs) / 1000 : 0;
        const endSec = sel
            ? ((sel.startFrame + Math.max(0, sel.frameCount)) * sel.framePeriodMs) / 1000
            : Math.max(1, s.projectSec);
        const projectScale: ScaleLike | null =
            s.project.useCustomScale && s.project.customScale
                ? s.project.customScale.notes
                : s.project.baseScale;
        // 仅当范围内存在“与工程音阶不同”的音阶变化（或管辖范围起点的
        // 变化与工程音阶不同）时才提示 —— 变化点音阶等于工程音阶时
        // 选区并未真正受到影响。
        const changes = scaleChangesInRange(s.tempoMap, startSec, endSec);
        if (changes.length === 0) return null;
        if (changes.every((c) => scaleLikeEquals(c.scale, projectScale))) {
            return null;
        }
        return tf("project_scale_tempo_map_hint");
    }, [s.tempoMap, s.projectSec, s.project, tf, pianoRollSelection]);
    // 标签与括号提示的拼接（含空格/全角括号的语系差异）交给词典模板。
    const projectScaleLabelWithHint = tempoMapScaleHint
        ? tVars("project_scale_label_with_tempo_hint", {
              label: projectScaleLabel,
              hint: tempoMapScaleHint,
          })
        : projectScaleLabel;
    const effectiveProjectStretchAlgorithm =
        s.project.stretchAlgorithmOverride ?? s.defaultStretchAlgorithm;
    const effectiveProjectHifiganMelStretch =
        s.project.hifiganMelStretchOverride ?? s.defaultHifiganMelStretch;

    const stretchAlgorithmLabel = (value: "linear" | "signalsmith" | "soundtouch") => {
        switch (value) {
            case "linear":
                return tf("stretch_option_linear");
            case "signalsmith":
                return tf("stretch_option_signalsmith");
            case "soundtouch":
            default:
                return tf("stretch_option_soundtouch");
        }
    };

    const withCheck = (active: boolean, label: string) => `${active ? "●" : "○"} ${label}`;

    /** 当前展开的菜单栏下拉。同一时刻只有一个 —— 见 `ui/AppMenuBarItem` 的说明。 */
    const [openMenu, setOpenMenu] = useState<string | null>(null);

    /** 「视图」里的两个停靠二级菜单（停靠状态的订阅收在 DockLayoutMenu 模块内部）。 */
    const dockLayoutItems = useDockLayoutMenuItems({ withCheck });

    /** 「帮助」里的日志详细程度子菜单（含它自己的一份设置订阅）。 */
    const logVerbosity = useLogVerbosityMenu({
        onSaveFailed: (message) => setNotice({ title: tf("status_error_prefix"), message }),
    });

    const resolveScaleToken = (scaleValue: string) =>
        scaleValue === "__project__" ? "__project__" : scaleValue;

    // Listen for context menu → open dialog requests
    useEffect(() => {
        const handler = (e: Event) => {
            const dialog = (e as CustomEvent).detail?.dialog as string;
            switch (dialog) {
                case "transposeCents":
                    setTransposeCentsOpen(true);
                    break;
                case "transposeDegrees":
                    setTransposeDegreesOpen(true);
                    break;
                case "setPitch":
                    setSetPitchOpen(true);
                    break;
                case "average":
                    setAverageOpen(true);
                    break;
                case "smooth":
                    setSmoothOpen(true);
                    break;
                case "quantize":
                    setQuantizeOpen(true);
                    break;
                case "meanQuantize":
                    setMeanQuantizeOpen(true);
                    break;
                case "exportAudio":
                    setExportDialogOpen(true);
                    break;
            }
        };
        window.addEventListener("hifi:openEditDialog", handler);
        return () => window.removeEventListener("hifi:openEditDialog", handler);
    }, []);

    /**
     * 获取某个操作的快捷键显示文本（未绑定 / 无绑定时返回空字符串，不显示）。
     *
     * 【绑了多个键就显示多个】用户既然绑了 `Ctrl+Shift+Z` 与 `Ctrl+Y` 两个，
     * 菜单里就必须让他看见两个 —— 只显示主绑定会让他以为备用键没生效。
     * 多个文本用 `;` 连接（与右键菜单、tooltip 走同一个 `formatKeybindingList`）。
     */
    function shortcutLabel(actionId: ActionId): string {
        return formatKeybindingList(keybindings[actionId], "");
    }

    /**
     * 派发编辑操作事件：与键盘快捷键共用同一裁决（focusRouting）。
     * copy/cut 按"当前选中了什么"路由（resolveCopyCutRoute，双选区并存时
     * 按 selectionContext 仲裁）；paste 按剪贴板载荷类型路由
     * （last-copy-wins，resolvePasteRoute），槽位为空/外来数据时才退回活动
     * 表面兜底。未收录的操作（参数编辑器专有：对话框确认、pasteVocalShifter
     * 等）落回参数编辑器通道，与既有行为一致。
     */
    const dispatchEditOp = useCallback(
        (op: string, data?: Record<string, unknown>) => {
            if (op === "copy" || op === "cut") {
                const channel = resolveCopyCutRoute({
                    surface: getActiveSurface(),
                    clipSelectionActive: s.multiSelectedClipIds.length > 0 || !!s.selectedClipId,
                    paramSelectionActive: s.paramSelectionActive,
                    selectionContext: s.selectionContext,
                });
                if (channel) {
                    emitWindowEvent(
                        channel === "hifi:timelineEditOp" ? "main" : "activeEditor",
                        channel,
                        { op, ...data },
                    );
                }
                return;
            }
            if (op === "paste") {
                void (async () => {
                    let kind: string | null = null;
                    try {
                        kind = (await webApi.clipboardKind()).kind ?? null;
                    } catch {
                        // 探测失败不阻塞粘贴。
                    }
                    const channel = resolvePasteRoute(kind, getActiveSurface());
                    if (channel) {
                        emitWindowEvent(
                            channel === "hifi:timelineEditOp" ? "main" : "activeEditor",
                            channel,
                            { op, ...data },
                        );
                    }
                })();
                return;
            }
            const channel = resolveEditOpRoute(getActiveSurface(), op, s.toolMode) ?? "hifi:editOp";
            emitWindowEvent(channel === "hifi:timelineEditOp" ? "main" : "activeEditor", channel, {
                op,
                ...data,
            });
        },
        [s],
    );

    const handleImportAudioFromMenu = useCallback(async () => {
        try {
            const res = (await dispatch(importAudioFromDialog()).unwrap()) as {
                canceled?: boolean;
                requiresModeChoice?: boolean;
                requiresStreamChoice?: boolean;
                audioPaths?: string[];
                mediaAudioStreams?: MediaAudioStream[];
                path?: string;
                trackId?: string | null;
                startSec?: number;
            };
            if (res?.canceled) {
                return;
            }
            if (res?.requiresStreamChoice && res.path) {
                setMediaStreamImport({
                    path: res.path,
                    streams: res.mediaAudioStreams ?? [],
                    trackId: res.trackId ?? s.selectedTrackId ?? null,
                    startSec:
                        typeof res.startSec === "number"
                            ? res.startSec
                            : (store.getState().session.playheadSec ?? 0),
                });
                return;
            }
            if (!res?.requiresModeChoice) {
                return;
            }
            if (!Array.isArray(res.audioPaths) || res.audioPaths.length <= 1) {
                return;
            }
            setMenuImportMode({
                audioPaths: res.audioPaths,
                trackId: res.trackId ?? s.selectedTrackId ?? null,
                startSec:
                    typeof res.startSec === "number"
                        ? res.startSec
                        : (store.getState().session.playheadSec ?? 0),
            });
        } catch {
            // Error state is already handled by session thunk reducers.
        }
    }, [dispatch, s.selectedTrackId]);

    const handleImportMidiFromMenu = useCallback(() => {
        onImportMidiFromMenu();
    }, [onImportMidiFromMenu]);

    const handleImportMidiTempoMap = useCallback(() => {
        onImportMidiTempoMapFromMenu();
    }, [onImportMidiTempoMapFromMenu]);

    /**
     * 导出诊断信息：先弹原生保存对话框选路径，再在后台打包并跑基准测试（较慢，
     * 约 20–60 秒）。期间用模态提示「仍在进行」并禁用菜单项，避免用户误以为点击
     * 没有反应而反复触发。
     */
    const handleExportDiagnostics = useCallback(async () => {
        const { pickDiagnosticsOutputPath, exportDiagnostics } =
            await import("../../services/api/diagnostics");
        try {
            // 对话框标题按当前语言传入：原生保存对话框的标题栏是用户可见 UI，
            // 不能在后端硬编码英文。
            const pick = await pickDiagnosticsOutputPath(tf("export_diagnostics_dialog_title"));
            if (!pick?.ok || !pick.path) return; // 用户取消
            setDiagnosticsExporting(true);
            const res = await exportDiagnostics(pick.path);
            if (!res.ok) {
                setNotice({
                    title: tf("status_error_prefix"),
                    message: res.error || tf("menu_export_diagnostics_failed"),
                });
                return;
            }
            /*
             * 移动端：把落点**直接说出来**。
             *
             * 桌面导出成功后由后端在资源管理器里定位文件，用户看得见；移动端没有
             * 这个动作（见 `platform::share`），而导出物落在
             * `Android/media/<pkg>/HiFiShifter` —— 那是文件管理器与 USB 都可见的
             * 位置，但用户不会知道。只报"成功"等于让他自己去找。
             */
            if (isMobileForm() && res.path) {
                setNotice({
                    title: tf("menu_export_diagnostics"),
                    message: <span data-hs-selectable="true">{res.path}</span>,
                    copyText: res.path,
                });
            }
        } catch (e) {
            setNotice({ title: tf("status_error_prefix"), message: String(e) });
        } finally {
            setDiagnosticsExporting(false);
        }
    }, [tf]);

    // 快捷键「导入媒体文件」→ 复用文件菜单的导入流程（多文件/多音轨选择）。
    useEffect(() => {
        const handler = () => {
            void handleImportAudioFromMenu();
        };
        window.addEventListener("hifi:importMediaFromMenu", handler);
        return () => window.removeEventListener("hifi:importMediaFromMenu", handler);
    }, [handleImportAudioFromMenu]);

    /*
     * ── 菜单条目（数据） ────────────────────────────────────────────────────
     *
     * 【为什么是数组而不是 JSX】全仓只有一套菜单表面（hs-menu）与一条条目渲染
     * 路径。写成 <DropdownMenu.Item> 时「视图」这张菜单里会混着两种条目来源，
     * 于是键盘、滚动、勾选、禁用态都要各写一遍 —— 而这正是本次要消除的分叉。
     *
     * 【条件项怎么表达】一律用条件展开（...(cond ? [x] : [])）。**分隔线必须跟着
     * 条件走**：写成「下一条带 separatorBefore」时，条件一旦为假就会留下一条孤立的
     * 分隔线（本仓在「粘贴 VocalShifter 剪贴板」那里踩过这个坑）。
     *
     * 【快捷键列】shortcutLabel() 与快捷键设置面板同源：绑了多个键就显示多个。
     */

    /* ── 文件 ── */
    const fileMenuItems: AppMenuItemSpec[] = isPluginMode()
        ? [
              /*
               * 【为什么不按「能否导入音频」禁用整个菜单】导出处理结果不需要任何宿主
               * 写接口 —— 授权 PCM 与编码器都在插件内（见 editor/commands.rs 的
               * export_audio_advanced）。此前整个菜单跟着 canImportHostAudio() 一起
               * 禁用，于是 ARA-only 宿主上连「导出」都点不开，而它本来是可用的。
               *
               * 【为什么禁用项不附一行原因】那一行会把菜单项撑成两行，而菜单的行高
               * 与对齐是按单行排的 —— 混进去之后整块菜单的节奏就乱了。「为什么点不了」
               * 由**位置**回答：它就在插件形态的文件菜单里，旁边就是能点的「导出音频」。
               */
              {
                  key: "import-media",
                  label: t("menu_import_media"),
                  shortcut: shortcutLabel("project.importMedia"),
                  disabled: !canImportHostAudio(),
                  onSelect: () => void handleImportAudioFromMenu(),
              },
              /*
               * 【MIDI 导入在插件里必须有入口】此前插件形态的文件菜单只留了「导入媒体 /
               * 导出音频」，MIDI 导入只能从参数编辑器或文件浏览器进入 —— 而用户在
               * 时间轴上工作时根本看不到那些入口，于是「插件里没法导入 MIDI」。它与
               * 音频导入不是同一件事：音频导入要宿主写接口（禁用是对的），MIDI 导入的
               * 落点可以是插件自己的音高曲线，也可能是宿主 MIDI item（REAPER 原生），
               * 两者都与「能不能导入音频」无关，因此**不禁用**。
               */
              {
                  key: "import-midi",
                  label: t("menu_import_midi"),
                  shortcut: shortcutLabel("project.importMidi"),
                  onSelect: () => void handleImportMidiFromMenu(),
              },
              /*
               * 速度映射是**工程级**数据，不是片段属性：它属于文件菜单，与"导入
               * 一个片段"是两件事。旧实现把它藏在"导入为音高参考块"的一个复选框里，
               * 于是用户以为只有音高参考块才需要速度。
               */
              {
                  key: "import-midi-tempo-map",
                  label: t("menu_import_midi_tempo_map"),
                  onSelect: () => handleImportMidiTempoMap(),
              },
              {
                  key: "new-midi-clip",
                  label: t("menu_new_midi_clip"),
                  disabled: !canImportMidiAsClip(),
                  onSelect: () => window.dispatchEvent(new CustomEvent("hifi:newMidiClip")),
              },
              {
                  key: "export-audio",
                  label: t("menu_export_audio"),
                  shortcut: shortcutLabel("project.export"),
                  onSelect: () => setExportDialogOpen(true),
              },
              // 保存工程由宿主负责：插件没有「工程文件」这个概念（工程就是宿主的那个文件）。
              {
                  key: "save-project",
                  label: t("menu_save_project"),
                  disabled: true,
                  separatorBefore: true,
              },
          ]
        : [
              {
                  key: "new",
                  label: t("menu_new_project"),
                  shortcut: shortcutLabel("project.new"),
                  onSelect: onNewProject,
              },
              {
                  key: "open",
                  label: t("menu_open_project"),
                  shortcut: shortcutLabel("project.open"),
                  onSelect: onOpenProject,
              },
              {
                  key: "recent",
                  label: t("menu_recent_projects"),
                  items: s.project.recent.length
                      ? s.project.recent.slice(0, 12).map((path) => ({
                            key: path,
                            label: path,
                            onSelect: () => onOpenRecentProject(path),
                        }))
                      : [{ key: "recent-empty", label: t("menu_recent_empty"), disabled: true }],
              },
              {
                  key: "recapture",
                  label: t("menu_recapture_missing_media"),
                  onSelect: onRecaptureMissingMedia,
              },
              {
                  key: "save",
                  label: t("menu_save_project"),
                  shortcut: shortcutLabel("project.save"),
                  separatorBefore: true,
                  onSelect: () => void dispatch(saveProjectRemote()),
              },
              // 「另存为」：按上次格式**直接**存（选路径 → 写文件），不再先弹一层应用内格式选择。
              {
                  key: "save-as",
                  label: t("menu_save_project_as"),
                  shortcut: shortcutLabel("project.saveAs"),
                  onSelect: () => {
                      void dispatch(saveProjectAsFormat(s.project.lastSaveFormat ?? "hshp"));
                  },
              },
              /*
               * 指定格式另存：格式在菜单项里一次选定，原生对话框只带该格式的单一
               * 过滤器（macOS 的 NSSavePanel 没有「文件类型」下拉框，把格式留在对话框里
               * 等于让用户猜扩展名）。格式说明（尤其「zip 需解压后打开」）不能丢 ——
               * 因此逐项带上 tooltip。
               */
              {
                  key: "save-as-format",
                  label: tf("menu_save_project_as_submenu"),
                  items: SAVE_PROJECT_AS_FORMATS.map((entry) => ({
                      key: entry.format,
                      label: tf(entry.labelKey),
                      shortcut: shortcutLabel(entry.actionId),
                      tooltip: tf(entry.descKey),
                      onSelect: () => {
                          void dispatch(saveProjectAsFormat(entry.format));
                      },
                  })),
              },
              {
                  key: "import-media",
                  label: t("menu_import_media"),
                  shortcut: shortcutLabel("project.importMedia"),
                  separatorBefore: true,
                  onSelect: () => void handleImportAudioFromMenu(),
              },
              /*
               * MIDI 导入在插件里**可用**：音符写进插件自己的音高曲线（与参数编辑器
               * 同一份数据）。只有「建成片段」那一档做不到（片段归宿主），而那是对话框
               * 内部按能力摆好的选项 —— 见 MidiTrackSelectDialog 的 canImportMidiAsClip。
               */
              {
                  key: "import-midi",
                  label: t("menu_import_midi"),
                  shortcut: shortcutLabel("project.importMidi"),
                  onSelect: () => void handleImportMidiFromMenu(),
              },
              /*
               * 【为什么还留一个"选择轨道"入口】默认路径（拖放 / 导入 MIDI…）
               * 不等用户回答任何问题；但"这个文件里我只想要第 3 条轨道"是真实
               * 需求。轨道选择器只做这一件事 —— 不再问导入目标 / 角色 / tempo map。
               */
              {
                  key: "import-midi-tracks",
                  label: t("menu_import_midi_tracks"),
                  onSelect: () => void onImportMidiTracksFromMenu(),
              },
              /*
               * 速度映射是**工程级**数据，不是片段属性：它属于文件菜单，与"导入
               * 一个片段"是两件事。旧实现把它藏在"导入为音高参考块"的一个复选框里，
               * 于是用户以为只有音高参考块才需要速度。
               */
              {
                  key: "import-midi-tempo-map",
                  label: t("menu_import_midi_tempo_map"),
                  onSelect: () => handleImportMidiTempoMap(),
              },
              {
                  key: "new-midi-clip",
                  label: t("menu_new_midi_clip"),
                  disabled: !canImportMidiAsClip(),
                  onSelect: () => window.dispatchEvent(new CustomEvent("hifi:newMidiClip")),
              },
              // 导入外部工程（HiFiShifter / Reaper / VocalShifter）
              {
                  key: "import-external",
                  label: tf("menu_import_external_project"),
                  items: [
                      {
                          key: "import-hifishifter",
                          label: t("menu_import_hifishifter"),
                          shortcut: shortcutLabel("project.importHifishifter"),
                          onSelect: onImportProject,
                      },
                      {
                          key: "import-reaper",
                          label: t("menu_import_reaper"),
                          shortcut: shortcutLabel("project.importReaper"),
                          onSelect: () => void dispatch(openReaperFromDialog()),
                      },
                      {
                          key: "import-vocalshifter",
                          label: t("menu_import_vocalshifter"),
                          shortcut: shortcutLabel("project.importVocalShifter"),
                          onSelect: () => void dispatch(openVocalShifterFromDialog()),
                      },
                  ],
              },
              {
                  key: "export-audio",
                  label: t("menu_export_audio"),
                  shortcut: shortcutLabel("project.export"),
                  onSelect: () => setExportDialogOpen(true),
              },
              {
                  key: "auto-backup",
                  label: tf("menu_auto_backup"),
                  separatorBefore: true,
                  onSelect: () => setAutoBackupDialogOpen(true),
              },
              {
                  key: "recording",
                  label: tf("menu_recording_settings"),
                  onSelect: () => setRecordingDialogOpen(true),
              },
              {
                  key: "exit",
                  label: t("menu_exit"),
                  danger: true,
                  separatorBefore: true,
                  onSelect: onExit,
              },
          ];

    /*
     * 「编辑 ▸ MIDI 音符」段的快捷键列。
     *
     * 【为什么从 MIDI_COMMAND_ACTION_IDS 反查】菜单显示的快捷键必须与**真正绑定的**那份
     * 映射同源。手写一遍字符串就会在改键位之后显示旧键 —— 而用户会照着它去按。
     */
    const midiShortcuts: MidiMenuShortcuts = {};
    for (const [command, actionId] of Object.entries(MIDI_COMMAND_ACTION_IDS)) {
        if (actionId == null) continue;
        midiShortcuts[command as keyof MidiMenuShortcuts] = shortcutLabel(actionId as ActionId);
    }

    /*
     * 【MIDI 段为什么在「编辑」里、且只在焦点在 MIDI 面板时出现】
     *
     * 与「轨道」「视图」同一条信息架构：命令按**作用对象**归组，MIDI 音符是编辑对象
     * 的一种。焦点条件则是必需的 —— 面板没打开时这些命令无处可去（runCommand 只认
     * 领焦点的那个实例），常驻会让一半菜单项永远是灰的。
     */
    /*
     * 菜单栏条目 → 菜单项（递归）：与右键菜单同一棵树，因此子菜单也照搬。
     * 命令通过 `hifi:midiEditOp` 事件派发给**领焦点**的那个 MIDI 面板 —— 菜单栏
     * 不在面板的 React 树里，直接调 `runCommand` 会绑到错误的实例。
     */
    const toMidiMenuItems = (entries: readonly MidiMenuBarEntry[]): AppMenuItemSpec[] =>
        entries.map((entry, index) => ({
            key: "midi-" + entry.key,
            label: entry.label,
            shortcut: entry.shortcut,
            disabled: entry.disabled,
            checked: entry.checked,
            radio: entry.radio,
            items: entry.items ? toMidiMenuItems(entry.items) : undefined,
            heading: entry.heading,
            separatorBefore: index === 0 ? true : entry.separatorBefore,
            onSelect: entry.command
                ? () =>
                      window.dispatchEvent(
                          new CustomEvent("hifi:midiEditOp", {
                              detail: { op: entry.command },
                          }),
                      )
                : undefined,
        }));

    const midiSectionEntries: readonly MidiMenuBarEntry[] = midiMenuBarEntries({
        /*
         * 「播放头在片段内」**现问**活跃面板，不读发布到 session 里的那份快照。
         *
         * 【为什么】播放头由传输层 33Hz 推进；为它订阅一条重渲染通路是不可接受的，
         * 因此发布出去的那个布尔只在别的字段变化时顺带更新 —— 用户选好音符再把
         * 播放头移进片段，「在播放头处分割」会一直是灰的（D-14）。
         */
        ui: {
            ...s.midiEditorUi,
            playheadInClip: readActiveMidiPlayheadInClip(s.midiEditorUi.playheadInClip),
        },
        shortcuts: midiShortcuts,
        t,
        tVars,
    });
    const midiSectionItems: AppMenuItemSpec[] = toMidiMenuItems(midiSectionEntries);

    /* ── 编辑 ── */
    const editMenuItems: AppMenuItemSpec[] = [
        // 无可撤销/可重做状态时置灰（不发请求、不刷新界面）：深度镜像由后端
        // history_state 广播实时维护。
        {
            key: "undo",
            label: t("menu_undo"),
            shortcut: shortcutLabel("edit.undo"),
            disabled: s.historyUndoDepth <= 0,
            onSelect: () => void dispatch(undoRemote()),
        },
        {
            key: "redo",
            label: t("menu_redo"),
            shortcut: shortcutLabel("edit.redo"),
            disabled: s.historyRedoDepth <= 0,
            onSelect: () => void dispatch(redoRemote()),
        },
        {
            key: "cut",
            label: tf("menu_cut"),
            shortcut: shortcutLabel("clip.cut"),
            separatorBefore: true,
            onSelect: () => dispatchEditOp("cut"),
        },
        {
            key: "copy",
            label: tf("menu_copy"),
            shortcut: shortcutLabel("pianoRoll.copy"),
            onSelect: () => dispatchEditOp("copy"),
        },
        {
            key: "paste",
            label: tf("menu_paste"),
            shortcut: shortcutLabel("pianoRoll.paste"),
            onSelect: () => dispatchEditOp("paste"),
        },
        {
            key: "paste-tracks",
            label: t("menu_paste_new_tracks"),
            shortcut: shortcutLabel("edit.pasteTracks"),
            onSelect: () => dispatchEditOp("pasteTracks"),
        },
        /*
         * 外部剪贴板交换：VocalShifter 只在 Windows 上写 %TEMP%/vocalshifter_tmp，
         * 其它平台点了必然 clipboard_not_found。分隔线收进条件块内部 —— 否则隐藏后
         * 会留下一条孤立的分隔线（与下方推理设备里的写法同一约定）。
         * 快捷键绑定保持不变：隐藏菜单项 ≠ 移除功能。
         */
        ...(IS_WINDOWS
            ? [
                  {
                      key: "paste-vocalshifter",
                      label: t("menu_paste_vocalshifter_clipboard"),
                      shortcut: shortcutLabel("edit.pasteVocalShifter"),
                      separatorBefore: true,
                      onSelect: () => dispatchEditOp("pasteVocalShifter"),
                  },
              ]
            : []),
        {
            key: "select-all",
            label: tf("menu_select_all"),
            shortcut: shortcutLabel("edit.selectAll"),
            separatorBefore: true,
            onSelect: () => dispatchEditOp("selectAll"),
        },
        {
            key: "deselect",
            label: tf("menu_deselect"),
            shortcut: shortcutLabel("edit.deselect"),
            onSelect: () => dispatchEditOp("deselect"),
        },
        // 音频块范围 → 参数编辑器选区（批量入口）。标签直接复用快捷键设置里的动作名：
        // 菜单与设置面板共用同一份文案，避免两处翻译漂移。
        {
            key: "add-clips-to-param-selection",
            label: tf("kb_edit_add_clips_to_param_selection"),
            shortcut: shortcutLabel("edit.addClipsToParamSelection"),
            separatorBefore: true,
            onSelect: () => dispatchEditOp("addClipsToParamSelection"),
        },
        {
            key: "remove-clips-from-param-selection",
            label: tf("kb_edit_remove_clips_from_param_selection"),
            shortcut: shortcutLabel("edit.removeClipsFromParamSelection"),
            onSelect: () => dispatchEditOp("removeClipsFromParamSelection"),
        },
        ...midiSectionItems,
    ];

    /*
     * ── 轨道 ──
     *
     * 插件里其余轨道操作都会写宿主工程，但「新建一条宿主轨道」是明确实现过的
     * （create_host_track）。所以菜单不再整体禁用：能建轨就打开，打开后只放这一项
     * —— 点得到的都是真能做的。不能建轨时也只留一条禁用项（理由常驻可见，
     * 不需要用户猜到要悬停）。
     */
    const trackMenuItems: AppMenuItemSpec[] = isPluginMode()
        ? [
              {
                  key: "add-host-track",
                  label: t("track_add_host"),
                  disabled: !canCreateHostTracks(),
                  onSelect: () => void dispatch(createHostTrackRemote()),
              },
          ]
        : [
              {
                  key: "add-track",
                  label: t("track_add"),
                  shortcut: shortcutLabel("track.add"),
                  onSelect: () => {
                      // 新建轨道继承选中轨道的层级，并紧跟在选中轨道下方插入。
                      const placement = computeInsertBelowPlacement(s.tracks, s.selectedTrackId);
                      dispatch(
                          addTrackRemote({
                              parentTrackId: placement.parentTrackId,
                              index: placement.index,
                          }),
                      );
                  },
              },
              {
                  key: "clone-track",
                  label: tf("menu_clone_selected_track"),
                  shortcut: shortcutLabel("track.clone"),
                  disabled: !s.selectedTrackId,
                  onSelect: () =>
                      s.selectedTrackId && dispatch(duplicateTrackRemote(s.selectedTrackId)),
              },
              {
                  key: "remove-track",
                  label: t("track_remove_selected"),
                  shortcut: shortcutLabel("track.delete"),
                  disabled:
                      !s.selectedTrackId ||
                      // 只剩最后一个根轨道时，禁止删除根轨道
                      (s.tracks.filter((track) => !track.parentId).length <= 1 &&
                          !s.tracks.find((track) => track.id === s.selectedTrackId)?.parentId),
                  onSelect: () =>
                      s.selectedTrackId && dispatch(removeTrackRemote(s.selectedTrackId)),
              },
          ];

    /* ── 视图 ── */
    const viewMenuItems: AppMenuItemSpec[] = [
        // 窗口 / 布局：原顶层「布局」选项卡并入视图。窗体显隐收进「窗口」，其余布局级
        // 操作收进「布局」二级菜单 —— 两个子菜单的停靠订阅都在 DockLayoutMenu 模块内部。
        ...dockLayoutItems,
        {
            key: "view-midi-editor",
            label: t("menu_view_midi_editor"),
            onSelect: () => openPanelById(dispatch, store.getState, PANEL_MIDI_EDITOR),
        },
        {
            key: "view-tempo-map",
            label: withCheck(s.tempoMapVisible, tf("menu_view_tempo_map")),
            separatorBefore: true,
            onSelect: () => {
                dispatch(toggleTempoMapVisible());
                void dispatch(persistUiSettings());
            },
        },
        {
            key: "view-all-takes",
            label: withCheck(s.showAllTakes, tf("options_show_all_takes")),
            onSelect: () => {
                dispatch(toggleShowAllTakes());
                void dispatch(persistUiSettings());
            },
        },
        {
            key: "view-clipboard-preview",
            label: withCheck(s.showClipboardPreview, t("clipboard_preview")),
            onSelect: () => {
                dispatch(toggleClipboardPreview());
                void dispatch(persistUiSettings());
            },
        },
        {
            key: "view-param-value-popup",
            label: withCheck(s.showParamValuePopup, t("param_value_popup")),
            onSelect: () => {
                dispatch(toggleParamValuePopup());
                void dispatch(persistUiSettings());
            },
        },
        {
            key: "view-clip-pitch",
            label: withCheck(s.showClipPitchOverlay, t("menu_view_clip_pitch")),
            onSelect: () => {
                dispatch(toggleClipPitchOverlay());
                void dispatch(persistUiSettings());
            },
        },
        {
            key: "time-display",
            label: tf("time_display"),
            separatorBefore: true,
            items: [
                {
                    key: "time-unit-primary",
                    label: tf("time_unit_primary") + ": " + tf(timeUnitLabelKey(s.primaryTimeUnit)),
                    items: TIME_UNITS.map((unit) => ({
                        key: unit,
                        label: withCheck(s.primaryTimeUnit === unit, tf(timeUnitLabelKey(unit))),
                        onSelect: () => {
                            dispatch(setPrimaryTimeUnit(unit));
                            void dispatch(persistUiSettings());
                        },
                    })),
                },
                {
                    key: "time-unit-secondary",
                    label:
                        tf("time_unit_secondary") +
                        ": " +
                        (s.secondaryTimeUnit === "none"
                            ? tf("time_unit_none")
                            : tf(timeUnitLabelKey(s.secondaryTimeUnit as TimeUnit))),
                    items: TIME_UNIT_CHOICES.map((unit) => ({
                        key: unit,
                        label: withCheck(
                            s.secondaryTimeUnit === unit,
                            unit === "none"
                                ? tf("time_unit_none")
                                : tf(timeUnitLabelKey(unit as TimeUnit)),
                        ),
                        onSelect: () => {
                            dispatch(setSecondaryTimeUnit(unit));
                            void dispatch(persistUiSettings());
                        },
                    })),
                },
                {
                    key: "time-display-settings",
                    label: tf("timeline_display_settings"),
                    separatorBefore: true,
                    onSelect: () => setTimeDisplaySettingsOpen(true),
                },
            ],
        },
        {
            key: "theme",
            label: t("common_theme") + ": " + tf("theme_" + theme.modeSetting),
            items: (["auto", "dark", "light"] as const).map((mode) => ({
                key: mode,
                label: withCheck(theme.modeSetting === mode, tf("theme_" + mode)),
                onSelect: () => {
                    theme.applySettings({
                        mode,
                        accentColor: theme.accentColor,
                        grayColor: theme.grayColor,
                        radius: theme.radius,
                        fontFamily: theme.fontFamily,
                        activeCustomThemeId: theme.activeCustomThemeId,
                    });
                },
            })),
        },
        /*
         * 外观设置现在是停靠面板（居中浮出、不可停靠、不进「窗口」菜单）。
         * togglePanelVisible 让它与「窗口」菜单里的其它面板行为一致：已打开则关闭、
         * 关闭则打开 —— 比「每次新建一个」更符合用户预期，而且它声明了
         * singleton: true，重复打开本来就只会聚焦同一个窗体。
         */
        {
            key: "appearance-settings",
            label: tf("menu_appearance_settings"),
            onSelect: () => togglePanelVisible(dispatch, store.getState, PANEL_APPEARANCE),
        },
        /*
         * 宿主链接**只在独立 App** 里出现：插件模式下工作区由插件自己导出，
         * 「打开哪个工作区」这一步属于接收侧。
         */
        ...(isPluginMode()
            ? []
            : [
                  {
                      key: "host-link",
                      label: tf("menu_host_link"),
                      onSelect: () => togglePanelVisible(dispatch, store.getState, PANEL_HOST_LINK),
                  },
              ]),
        /*
         * 捕获设置**只在插件形态**里出现。判据刻意**不**看「宿主给不给 ARA」：
         * 那要等 5 秒宽限期才落定，拿它当可见性判据会让入口在窗口开得早的会话里
         * 彻底消失（用户实测）。宿主正在走 ARA 时，设置窗口自己会说清「不需要捕获」。
         */
        ...(isPluginMode()
            ? [
                  {
                      key: "capture-settings",
                      label: tf("menu_capture"),
                      onSelect: openCaptureSettings,
                  },
              ]
            : []),
        // 刷新与缓存清理是维护性操作，沉底。
        {
            key: "refresh",
            label: t("action_refresh"),
            separatorBefore: true,
            onSelect: () => dispatch(refreshRuntime()),
        },
        /*
         * 【为什么插件里**整项不渲染**】clear_waveform_cache 只存在于独立 App。
         * 摆一个永远点不动的灰项只会让用户困惑「为什么有这一项却不能用」——
         * 它在本形态下是**结构性不存在**的能力，不是「暂时禁用」。
         */
        ...(isPluginMode()
            ? []
            : [
                  {
                      key: "clear-waveform-cache",
                      label: t("menu_clear_waveform_cache"),
                      onSelect: () => setWaveformCacheConfirmOpen(true),
                  },
              ]),
    ];

    /*
     * ── 选项 ──
     *
     * 工程拉伸设置：**工程自带**渲染口径。之前这里是「工程覆盖 / 继承全局」两级，
     * 且「继承全局」让工程文件根本不携带这个决定 —— 工程换台机器就换个声音。现在保存
     * 时会把当时生效的值固化进工程，菜单因此只呈现「当前值 + 三个算法」。
     */
    const STRETCH_ALGORITHMS = ["linear", "signalsmith", "soundtouch"] as const;
    const optionsMenuItems: AppMenuItemSpec[] = [
        {
            key: "project-stretch",
            label: tf("stretch_project_override"),
            items: [
                {
                    key: "project-stretch-algorithm",
                    label:
                        tf("stretch_algorithm") +
                        ": " +
                        stretchAlgorithmLabel(effectiveProjectStretchAlgorithm),
                    items: STRETCH_ALGORITHMS.map((algorithm) => ({
                        key: algorithm,
                        label: withCheck(
                            effectiveProjectStretchAlgorithm === algorithm,
                            stretchAlgorithmLabel(algorithm),
                        ),
                        onSelect: () =>
                            void dispatch(
                                setProjectStretchSettingsRemote({
                                    stretchAlgorithmOverride: algorithm,
                                    hifiganMelStretchOverride: effectiveProjectHifiganMelStretch,
                                }),
                            ),
                    })),
                },
                {
                    key: "project-stretch-hifigan",
                    label:
                        tf("stretch_hifigan_mel") +
                        ": " +
                        (effectiveProjectHifiganMelStretch
                            ? tf("stretch_toggle_on")
                            : tf("stretch_toggle_off")),
                    items: [
                        {
                            key: "on",
                            label: withCheck(
                                effectiveProjectHifiganMelStretch,
                                tf("stretch_toggle_on"),
                            ),
                            onSelect: () =>
                                void dispatch(
                                    setProjectStretchSettingsRemote({
                                        stretchAlgorithmOverride: effectiveProjectStretchAlgorithm,
                                        hifiganMelStretchOverride: true,
                                    }),
                                ),
                        },
                        {
                            key: "off",
                            label: withCheck(
                                !effectiveProjectHifiganMelStretch,
                                tf("stretch_toggle_off"),
                            ),
                            onSelect: () =>
                                void dispatch(
                                    setProjectStretchSettingsRemote({
                                        stretchAlgorithmOverride: effectiveProjectStretchAlgorithm,
                                        hifiganMelStretchOverride: false,
                                    }),
                                ),
                        },
                    ],
                },
            ],
        },
        /*
         * 全局默认 = **只影响新建工程**的初值。已有工程在保存时固化了自己的值
         * （见后端 build_project_file_snapshot），这里改它不会动到任何已存在的工程
         * —— 标题因此写明「新建工程」。
         */
        {
            key: "global-stretch",
            label: tf("stretch_global_default"),
            separatorBefore: true,
            items: [
                {
                    key: "global-stretch-algorithm",
                    label:
                        tf("stretch_algorithm") +
                        ": " +
                        stretchAlgorithmLabel(s.defaultStretchAlgorithm),
                    items: STRETCH_ALGORITHMS.map((algorithm) => ({
                        key: algorithm,
                        label: withCheck(
                            s.defaultStretchAlgorithm === algorithm,
                            stretchAlgorithmLabel(algorithm),
                        ),
                        onSelect: () => {
                            dispatch(setDefaultStretchAlgorithm(algorithm));
                            void dispatch(persistUiSettings());
                        },
                    })),
                },
                {
                    key: "global-stretch-hifigan",
                    label:
                        tf("stretch_hifigan_mel") +
                        ": " +
                        (s.defaultHifiganMelStretch
                            ? tf("stretch_toggle_on")
                            : tf("stretch_toggle_off")),
                    items: [
                        {
                            key: "on",
                            label: withCheck(s.defaultHifiganMelStretch, tf("stretch_toggle_on")),
                            onSelect: () => {
                                dispatch(setDefaultHifiganMelStretch(true));
                                void dispatch(persistUiSettings());
                            },
                        },
                        {
                            key: "off",
                            label: withCheck(!s.defaultHifiganMelStretch, tf("stretch_toggle_off")),
                            onSelect: () => {
                                dispatch(setDefaultHifiganMelStretch(false));
                                void dispatch(persistUiSettings());
                            },
                        },
                    ],
                },
            ],
        },
        /*
         * 推理设备。
         *
         * 【为什么插件里可用】插件与独立 App 共用同一份设置与同一个内核：
         * ui_settings_apply::apply 会把 ort_ep / ort_device_key 下发给会话，
         * 渲染管线按它选 EP。设备清单由内核的 DXGI 枚举提供（get_dml_adapters），
         * 不初始化 ORT。
         */
        {
            key: "inference-device",
            label:
                t("menu_inference_device") +
                ": " +
                (s.ortEp === "auto"
                    ? t("menu_inference_auto") + (gpuBackend ? " (" + gpuBackend + ")" : "")
                    : s.ortEp === "cpu"
                      ? t("menu_inference_cpu")
                      : t("menu_inference_gpu") + " (" + (gpuBackend || "GPU") + ")"),
            separatorBefore: true,
            items: [
                ...(["auto", "cpu", "gpu"] as const).map((ep) => ({
                    key: ep,
                    label: withCheck(
                        s.ortEp === ep,
                        ep === "auto"
                            ? t("menu_inference_auto")
                            : ep === "cpu"
                              ? t("menu_inference_cpu")
                              : t("menu_inference_gpu"),
                    ),
                    onSelect: () => {
                        dispatch(setOrtEp(ep));
                        void dispatch(persistUiSettings());
                    },
                })),
                /*
                 * GPU 设备选择 —— 只要 EP 可能用到 GPU 就显示（auto 也算）。
                 * 【为什么不是只在 gpu 下显示】设备选择与 EP 选择是两件事，auto
                 * 也会走 DirectML。此前只在 gpu 下渲染，于是「上次选过某块卡、后来
                 * 切回 auto」成了一个看不见也改不掉的状态（实测日志：choice=auto
                 * 却 DirectML device_id=1）。
                 * 【为什么按 vendorId:deviceIdPci 记】DXGI 序号是**本进程**的，同一
                 * 分钟内独立 App 与 VEGAS 插件可以互换。PCI 标识与枚举顺序无关。
                 */
                ...(s.ortEp !== "cpu" && dmlAdapters.length > 0
                    ? [
                          {
                              key: "gpu-device-heading",
                              label: tf("menu_gpu_device"),
                              heading: true,
                              separatorBefore: true,
                          },
                          {
                              key: "gpu-device-auto",
                              label: withCheck(s.ortDeviceKey == null, tf("menu_gpu_auto_select")),
                              onSelect: () => {
                                  dispatch(setOrtDeviceKey(null));
                                  void dispatch(persistUiSettings());
                              },
                          },
                          ...dmlAdapters.map((adapter) => {
                              const key = adapter.vendorId + ":" + adapter.deviceIdPci;
                              return {
                                  key: "gpu-device-" + key,
                                  label: withCheck(
                                      s.ortDeviceKey === key,
                                      adapter.name + " (" + adapter.memoryMb + " MB)",
                                  ),
                                  onSelect: () => {
                                      dispatch(setOrtDeviceKey(key));
                                      void dispatch(persistUiSettings());
                                  },
                              };
                          }),
                      ]
                    : []),
                /*
                 * 【为什么插件里也能跑】内核的 run_benchmark 自带全局单飞锁租约、
                 * 烟测超时与 EP 禁用收敛，「可能在 DAW 进程里硬崩」这个前提已不成立。
                 * 而它是用户排查「推理设备选哪个」的唯一手段，在插件里同样需要。
                 */
                {
                    key: "run-benchmark",
                    label: t("menu_run_benchmark"),
                    separatorBefore: true,
                    onSelect: () => setBenchmarkDialogOpen(true),
                },
            ],
        },
        /*
         * 后台预渲染 —— 与推理设备同级、无分隔线。
         * 【为什么插件里**整项不渲染**】插件的渲染由宿主按需驱动（editor/session.rs
         * 的 schedule_analysis），从不读这个开关 —— 勾选它只会写下一个没人读的值，
         * 看起来像生效了。
         */
        ...(isPluginMode()
            ? []
            : [
                  {
                      key: "background-prerender",
                      label: withCheck(s.autoBackgroundRender, tf("menu_background_prerender")),
                      onSelect: async () => {
                          dispatch(toggleAutoBackgroundRender());
                          await dispatch(persistUiSettings());
                      },
                  },
              ]),
        {
            key: "sync-edits-across-takes",
            label: withCheck(s.syncEditsAcrossTakes, tf("sync_edits_across_takes")),
            onSelect: () => {
                dispatch(toggleSyncEditsAcrossTakes());
                void dispatch(persistUiSettings());
            },
        },
        {
            key: "auto-reload-media",
            label: withCheck(autoReloadModifiedMedia, tf("options_auto_reload_modified_media")),
            onSelect: () => onAutoReloadModifiedMediaChange(!autoReloadModifiedMedia),
        },
        {
            key: "loop-new-clips",
            label: withCheck(loopNewClips, tf("options_loop_new_clips")),
            onSelect: () => onLoopNewClipsChange(!loopNewClips),
        },
        {
            key: "snap-grid-settings",
            label: tf("snap_grid_settings_title"),
            separatorBefore: true,
            onSelect: () => setSnapSettingsOpen(true),
        },
        {
            key: "param-block-settings",
            label: tf("param_block_settings_title"),
            onSelect: () => setParamBlockSettingsOpen(true),
        },
        // 分割过渡设置：与工具栏按钮的右键同一个对话框。放在「参数块设置」旁边是因为
        // 二者都是「编辑行为」类设置 —— 用户在找「分割之后发生什么」时不会先去工具栏右键猜。
        {
            key: "split-transition-settings",
            label: tf("split_transition_settings_title"),
            onSelect: () => setSplitTransitionSettingsOpen(true),
        },
        // 搜索匹配设置：作用于全部搜索面，因此与吸附/网格同级，而不是塞进某个面板自己的设置页。
        {
            key: "search-settings",
            label: tf("search_settings_title"),
            onSelect: () => dispatch(setSearchSettingsDialogOpen(true)),
        },
        /*
         * 【为什么插件里**整项不渲染**】插件没有渲染缓存（get_render_cache_stats /
         * clear_render_cache / open_render_cache_dir 都不存在），对话框里每个动作
         * 都会报错。
         */
        ...(isPluginMode()
            ? []
            : [
                  {
                      key: "render-cache",
                      label: tf("menu_render_cache_manager"),
                      separatorBefore: true,
                      onSelect: () => setRenderCacheDialogOpen(true),
                  },
              ]),
        // 颤音预设库。与上下文菜单用**不同**的文案：选项菜单这一层没有「颤音」语境，
        // 只写「管理预设」没人知道管的是哪一种。
        {
            key: "vibrato-presets",
            label: tf("menu_vibrato_presets"),
            // 插件里上一项被整项隐藏，这里要自己补回分隔线。
            separatorBefore: isPluginMode(),
            onSelect: () => setVibratoDialogOpen(true),
        },
        {
            key: "channel-import-settings",
            label: tf("menu_channel_import_settings"),
            onSelect: () => setChannelImportDialogOpen(true),
        },
        {
            key: "pen-input-settings",
            label: tf("menu_pen_input_settings"),
            onSelect: () => setPenInputDialogOpen(true),
        },
        {
            key: "keybindings",
            label: t("menu_keybindings"),
            separatorBefore: true,
            onSelect: () => setKbDialogOpen(true),
        },
    ];

    /* ── 帮助 ── */
    const helpMenuItems: AppMenuItemSpec[] = [
        // 日志详细程度的唯一入口：一级菜单只占一行，四档在子菜单里。
        {
            key: "log-verbosity",
            label: logVerbosity.triggerLabel,
            disabled: logVerbosity.disabled,
            items: logVerbosity.items,
        },
        {
            key: "open-log-folder",
            label: tf("menu_open_log_folder"),
            onSelect: async () => {
                const { openLogFolder } = await import("../../services/api/diagnostics");
                try {
                    const res = await openLogFolder();
                    // 判定收在纯函数里（logFolderNotice）—— 这段逻辑恰恰是用户抱怨过
                    // 的地方，抽出来才有回归测试。
                    const outcome = logFolderNotice(res, isPluginMode());
                    if (outcome.kind === "none") return;
                    if (outcome.kind === "error") {
                        setNotice({
                            title: tf("status_error_prefix"),
                            message: outcome.detail || tf("menu_open_log_folder_failed"),
                        });
                        return;
                    }
                    /*
                     * 日志没在写：**先说原因，再给路径**。用户点这个菜单时默认假设
                     * 「那里有我刚才那次崩溃的记录」。档位是「无」时目录是空的 ——
                     * 只显示路径等于让他去找一个永远不会出现的文件。
                     */
                    if (outcome.kind === "disabled") {
                        setNotice({
                            title: tf("menu_open_log_folder"),
                            message: (
                                <>
                                    <div>{tf("log_file_disabled_hint")}</div>
                                    <span data-hs-selectable="true">{outcome.path}</span>
                                </>
                            ),
                            copyText: outcome.path,
                        });
                        return;
                    }
                    // 打不开时把路径摆出来，并且**必须能复制**：路径最容易手抄错，
                    // 而「打不开」正是用户最需要把它交给我们的时候。
                    setNotice({
                        title: tf("menu_open_log_folder"),
                        message: <span data-hs-selectable="true">{outcome.path}</span>,
                        copyText: outcome.path,
                    });
                } catch (e) {
                    setNotice({
                        title: tf("status_error_prefix"),
                        message: String(e),
                    });
                }
            },
        },
        {
            key: "export-diagnostics",
            label: tf("menu_export_diagnostics"),
            // 插件里**也能导出** —— 走的是精简版（日志 + 构建身份 + 运行时 + 宿主版本），
            // 不含推理设备基准测试：那条路径在 DAW 进程里崩掉会带走用户整个会话。
            // 详见 editor/plugin_diagnostics.rs。
            disabled: diagnosticsExporting,
            onSelect: () => void handleExportDiagnostics(),
        },
        {
            key: "about",
            label: t("menu_about"),
            separatorBefore: true,
            onSelect: () => setAboutDialogOpen(true),
        },
    ];

    /* ── 语言（菜单栏右端） ── */
    const languageMenuItems: AppMenuItemSpec[] = (
        [
            ["en-US", "lang_en"],
            ["zh-CN", "lang_zh"],
            ["zh-TW", "lang_zh_tw"],
            ["ja-JP", "lang_ja"],
            ["ko-KR", "lang_ko"],
        ] as const
    ).map(([value, labelKey]) => ({
        key: value,
        label: t(labelKey),
        // 语言是单选项：menuitemradio + aria-checked，否则读屏与键盘用户
        // 无从得知当前语言。
        radio: true,
        checked: locale === value,
        onSelect: () => setLocale(value as Locale),
    }));

    return (
        <Flex
            align="center"
            /* 【为什么也换行】菜单栏此前是 flex-nowrap + overflow-x-auto，与主工具栏
               同一形态：窄窗口下出现横向滚动条，而 ui/Toolbar 已经把「滚动条吃高度、
               并把容器变成裁剪上下文」写成已知问题。菜单项都是唯一入口，不能像参数
               工具栏那样分级隐藏，因此同样按「行」降级：min-h- 让条形自然长高。
               下拉弹层由原语 portal 到 body，不受 overflow-hidden 影响。 */
            className="min-h-qt-bar-main bg-qt-panel border-b border-qt-border px-1 py-1 select-none z-50 flex-wrap items-center gap-x-1 gap-y-0.5 overflow-hidden min-w-0"
        >
            {/* 文件 */}
            <AppMenuBarItem
                open={openMenu === "file"}
                onOpenChange={(open) => setOpenMenu(open ? "file" : null)}
                items={fileMenuItems}
                ariaLabel={t("menu_file")}
            >
                <span>{t("menu_file")}</span>
            </AppMenuBarItem>

            {/* 编辑 */}
            <AppMenuBarItem
                open={openMenu === "edit"}
                onOpenChange={(open) => setOpenMenu(open ? "edit" : null)}
                items={editMenuItems}
                ariaLabel={t("menu_edit")}
            >
                <span>{t("menu_edit")}</span>
            </AppMenuBarItem>

            {/* 轨道 */}
            <AppMenuBarItem
                open={openMenu === "track"}
                onOpenChange={(open) => setOpenMenu(open ? "track" : null)}
                items={trackMenuItems}
                ariaLabel={t("menu_track")}
            >
                <span>{t("menu_track")}</span>
            </AppMenuBarItem>

            {/* 视图 */}
            <AppMenuBarItem
                open={openMenu === "view"}
                onOpenChange={(open) => setOpenMenu(open ? "view" : null)}
                items={viewMenuItems}
                ariaLabel={t("menu_view")}
            >
                <span>{t("menu_view")}</span>
            </AppMenuBarItem>

            {/* 选项 */}
            <AppMenuBarItem
                open={openMenu === "options"}
                onOpenChange={(open) => setOpenMenu(open ? "options" : null)}
                items={optionsMenuItems}
                ariaLabel={t("menu_options")}
            >
                <span>{t("menu_options")}</span>
            </AppMenuBarItem>

            {/* 帮助 */}
            <AppMenuBarItem
                open={openMenu === "help"}
                onOpenChange={(open) => setOpenMenu(open ? "help" : null)}
                items={helpMenuItems}
                ariaLabel={t("menu_help")}
            >
                <span>{t("menu_help")}</span>
            </AppMenuBarItem>

            <Flex ml="auto" gap="2" align="center" className="shrink-0">
                <AppMenuBarItem
                    open={openMenu === "language"}
                    onOpenChange={(open) => setOpenMenu(open ? "language" : null)}
                    items={languageMenuItems}
                    ariaLabel={t("common_language")}
                    // 菜单栏最右端：右对齐展开才不会横跨整条菜单栏。
                    align="end"
                >
                    <Flex align="center" gap="1">
                        <GlobeIcon width={14} height={14} />
                        <span>{t("common_language")}</span>
                    </Flex>
                </AppMenuBarItem>
            </Flex>

            {/* 快捷键设置对话框：只在打开时加载，避免把整块编辑器塞进首屏。 */}
            {kbDialogOpen ? (
                <Suspense fallback={null}>
                    <KeybindingsDialog open onOpenChange={setKbDialogOpen} />
                </Suspense>
            ) : null}

            {/* 停靠窗体的「窗口 / 布局」二级菜单所触发的对话框（常驻，
                不能放进视图菜单的 Content —— 菜单关闭时那里会卸载）。 */}
            <DockLayoutDialogs />

            <TimelineDisplaySettingsDialog
                open={timeDisplaySettingsOpen}
                onOpenChange={setTimeDisplaySettingsOpen}
            />

            <SnapGridSettingsDialog open={snapSettingsOpen} onOpenChange={setSnapSettingsOpen} />
            <SplitTransitionSettingsDialog
                open={splitTransitionSettingsOpen}
                onOpenChange={setSplitTransitionSettingsOpen}
            />
            <ParamBlockSettingsDialog
                open={paramBlockSettingsOpen}
                onOpenChange={setParamBlockSettingsOpen}
            />

            {exportDialogOpen ? (
                <Suspense fallback={null}>
                    <ExportAudioDialog open onOpenChange={setExportDialogOpen} />
                </Suspense>
            ) : null}

            <AutoBackupDialog
                open={autoBackupDialogOpen}
                settings={autoBackupSettings}
                onOpenChange={setAutoBackupDialogOpen}
                onSettingsSaved={onAutoBackupSettingsSaved}
            />

            <SearchSettingsDialog
                open={s.searchSettingsDialogOpen}
                onOpenChange={(open) => dispatch(setSearchSettingsDialogOpen(open))}
            />

            <ChannelImportDialog
                open={channelImportDialogOpen}
                onOpenChange={setChannelImportDialogOpen}
            />
            <PenInputDialog open={penInputDialogOpen} onOpenChange={setPenInputDialogOpen} />
            {renderCacheDialogOpen ? (
                <Suspense fallback={null}>
                    <RenderCacheDialog open onOpenChange={setRenderCacheDialogOpen} />
                </Suspense>
            ) : null}

            {/* 颤音预设库：与右键菜单的「管理预设…」共用同一个对话框 */}
            {vibratoDialogOpen ? (
                <Suspense fallback={null}>
                    <VibratoDialog
                        open
                        onOpenChange={setVibratoDialogOpen}
                        editParam={s.editParam}
                    />
                </Suspense>
            ) : null}

            <RecordingSettingsDialog
                open={recordingDialogOpen}
                onOpenChange={setRecordingDialogOpen}
            />

            {/* Inference device benchmark */}
            {benchmarkDialogOpen ? (
                <Suspense fallback={null}>
                    <BenchmarkDialog open onOpenChange={setBenchmarkDialogOpen} />
                </Suspense>
            ) : null}

            {/* 导出诊断信息进行中：含基准测试（约 20–60 秒），给出明确的进行中提示。
                不可中断（后端没有取消通道），因此屏蔽 Esc / 点击遮罩关闭
                —— 这一条现在由 `dismissible={false}` 表达，不再靠
                `onOpenChange={() => {}}` 把回调整个废掉。 */}
            <AppDialog
                open={diagnosticsExporting}
                onOpenChange={setDiagnosticsExporting}
                title={tf("menu_export_diagnostics")}
                size="sm"
                dismissible={false}
            >
                <Flex align="center" gap="3">
                    <AppBusy size="md" label={tf("menu_export_diagnostics_running")} />
                </Flex>
            </AppDialog>

            {/* 清空波形缓存：代价高的破坏性维护操作，先确认再执行。 */}
            <AppConfirmDialog
                open={waveformCacheConfirmOpen}
                onOpenChange={setWaveformCacheConfirmOpen}
                title={tf("menu_clear_waveform_cache")}
                message={tf("menu_clear_waveform_cache_confirm")}
                confirmLabel={tf("menu_clear_waveform_cache")}
                cancelLabel={tf("cancel")}
                intent="danger"
                onConfirm={() => {
                    void dispatch(clearWaveformCacheRemote());
                }}
            />

            {/* 关于对话框：简介 + 版本 + Commit（可点击跳转源码快照）+ 仓库链接 */}
            <AboutDialog open={aboutDialogOpen} onOpenChange={setAboutDialogOpen} />

            {/* 错误报告：取代此前的 window.alert（原生弹窗在 Tauri 里不可主题化、
                按钮不可本地化）。标题与正文分开，便于放系统错误原文。 */}
            <AppNoticeDialog
                open={notice !== null}
                onOpenChange={(open) => {
                    if (!open) setNotice(null);
                }}
                title={notice?.title ?? ""}
                message={notice?.message ?? ""}
                closeLabel={t("ok")}
                extraActions={
                    notice?.copyText
                        ? [
                              {
                                  id: "copy",
                                  label: tf("menu_open_log_folder_copy_path"),
                                  onClick: () => {
                                      void copyTextToClipboard(notice.copyText ?? "").then((ok) => {
                                          if (ok) {
                                              setNotice((current) =>
                                                  current
                                                      ? {
                                                            ...current,
                                                            title: tf(
                                                                "menu_open_log_folder_copied",
                                                            ),
                                                        }
                                                      : current,
                                              );
                                          }
                                      });
                                  },
                              },
                          ]
                        : undefined
                }
            />

            {/*
              菜单导入模式选择（多文件）。

              此前是手写模态：缺 Esc、无焦点管理、不抑制全局快捷键（框内按空格会触发
              播放）、无 Enter 默认动作，标题 13px（其余对话框是 20px），宽度写死
              380px（四档是 400/520/640/800）。改走 `AppDialog` 后这些一次对齐。
             */}
            <AppDialog
                open={menuImportMode !== null}
                onOpenChange={(open) => {
                    if (!open) setMenuImportMode(null);
                }}
                title={tf("import_dialog_title")}
                message={
                    menuImportMode
                        ? plural("import_files_selected", menuImportMode.audioPaths.length)
                        : null
                }
                size="sm"
                actions={[
                    {
                        id: "cancel",
                        label: tf("cancel"),
                        onClick: () => setMenuImportMode(null),
                    },
                ]}
            >
                <AppChoiceList
                    options={[
                        { id: "across-time", label: t("import_across_time") },
                        { id: "across-tracks", label: t("import_across_tracks") },
                        // 【插件里为什么整项不出现】多 take 的**新建**没有宿主对应
                        // （ARA 侧只能读宿主已有的 take）。一项永远选不动的选项只会
                        // 让用户先选错再被打回，所以整项隐藏。
                        ...(canImportAsTakes()
                            ? [{ id: "as-takes", label: t("import_as_takes") }]
                            : []),
                    ]}
                    onSelect={(id) => {
                        const mode = menuImportMode;
                        if (!mode) return;
                        setMenuImportMode(null);
                        void dispatch(
                            importMultipleAudioAtPosition({
                                audioPaths: mode.audioPaths,
                                mode: id as "across-time" | "across-tracks" | "as-takes",
                                trackId: mode.trackId,
                                startSec: mode.startSec,
                            }),
                        );
                    }}
                />
            </AppDialog>

            {/* 多音轨媒体：选择要导入的音轨（同样从手写模态迁入 UI 系统） */}
            <AppDialog
                open={mediaStreamImport !== null}
                onOpenChange={(open) => {
                    if (!open) setMediaStreamImport(null);
                }}
                title={tf("media_stream_select_title")}
                message={tf("media_stream_select_hint")}
                description={
                    mediaStreamImport ? (
                        <span className="block truncate">{mediaStreamImport.path}</span>
                    ) : null
                }
                size="md"
                actions={[
                    {
                        id: "cancel",
                        label: tf("cancel"),
                        onClick: () => setMediaStreamImport(null),
                    },
                ]}
            >
                <AppChoiceList
                    options={(mediaStreamImport?.streams ?? []).map((stream) => {
                        const meta = [
                            stream.codec,
                            stream.channels > 0 ? `${stream.channels} ch` : null,
                            stream.sampleRate > 0 ? `${stream.sampleRate} Hz` : null,
                            stream.title || stream.language,
                            stream.durationSec > 0 ? `${stream.durationSec.toFixed(2)} s` : null,
                        ].filter(Boolean);
                        return {
                            id: String(stream.index),
                            label: `${tf("media_stream_track")} ${stream.index + 1}`,
                            description: meta.join(" · "),
                        };
                    })}
                    onSelect={(id) => {
                        const m = mediaStreamImport;
                        if (!m) return;
                        setMediaStreamImport(null);
                        void dispatch(
                            importAudioAtPosition({
                                audioPath: m.path,
                                trackId: m.trackId,
                                startSec: m.startSec,
                                mediaAudioStreamIndex: Number(id),
                            }),
                        );
                    }}
                />
            </AppDialog>

            {/* Edit operation dialogs */}
            <TransposeCentsDialog
                open={transposeCentsOpen}
                onOpenChange={setTransposeCentsOpen}
                defaultSmoothness={s.edgeSmoothnessPercent}
                onConfirm={(cents, edgeSmoothnessPercent) =>
                    dispatchEditOp("transposeCents", {
                        cents,
                        edgeSmoothnessPercent,
                    })
                }
            />
            <TransposeDegreesDialog
                open={transposeDegreesOpen}
                onOpenChange={setTransposeDegreesOpen}
                defaultScale={s.project.baseScale}
                defaultUseProjectScale={true}
                projectScaleLabel={projectScaleLabelWithHint}
                defaultSmoothness={s.edgeSmoothnessPercent}
                onConfirm={(degrees, scaleValue, edgeSmoothnessPercent) =>
                    dispatchEditOp("transposeDegrees", {
                        degrees,
                        scale: resolveScaleToken(scaleValue),
                        edgeSmoothnessPercent,
                    })
                }
            />
            {isPanParamActive ? (
                <PanSetValueDialog
                    open={setPitchOpen}
                    onOpenChange={setSetPitchOpen}
                    defaultValue={setToDefaultValue}
                    defaultSmoothness={s.edgeSmoothnessPercent}
                    onConfirm={(value, edgeSmoothnessPercent) =>
                        dispatchEditOp("setPitch", {
                            value,
                            edgeSmoothnessPercent,
                        })
                    }
                />
            ) : (
                <SetPitchDialog
                    open={setPitchOpen}
                    onOpenChange={setSetPitchOpen}
                    titleText={isPitchParam ? tf("menu_set_pitch") : tf("menu_set_value")}
                    valueLabelText={setToValueLabel}
                    defaultValue={setToDefaultValue}
                    defaultSmoothness={s.edgeSmoothnessPercent}
                    onConfirm={(value, edgeSmoothnessPercent) =>
                        dispatchEditOp("setPitch", {
                            value,
                            edgeSmoothnessPercent,
                        })
                    }
                />
            )}
            <AverageDialog
                open={averageOpen}
                onOpenChange={setAverageOpen}
                onConfirm={(strength) => {
                    dispatchEditOp("average", { strength });
                }}
            />
            <SmoothDialog
                open={smoothOpen}
                onOpenChange={setSmoothOpen}
                defaultSmoothness={s.edgeSmoothnessPercent}
                onConfirm={(strength) => dispatchEditOp("smooth", { strength })}
            />
            <QuantizeDialog
                open={quantizeOpen}
                onOpenChange={setQuantizeOpen}
                valueMode={!isPitchParam}
                defaultQuantizeUnit={quantizeDefaultUnit}
                defaultScale={s.project.baseScale}
                defaultUseProjectScale={true}
                projectScaleLabel={projectScaleLabelWithHint}
                defaultToleranceCents={s.pitchSnapToleranceCents}
                defaultSmoothness={s.edgeSmoothnessPercent}
                onConfirm={(
                    unit,
                    scaleValue,
                    toleranceCents,
                    quantizeUnit,
                    edgeSmoothnessPercent,
                ) =>
                    dispatchEditOp("quantize", {
                        unit,
                        scale: resolveScaleToken(scaleValue),
                        toleranceCents,
                        tolerance: toleranceCents,
                        quantizeUnit,
                        edgeSmoothnessPercent,
                    })
                }
            />
            <MeanQuantizeDialog
                open={meanQuantizeOpen}
                onOpenChange={setMeanQuantizeOpen}
                valueMode={!isPitchParam}
                defaultQuantizeUnit={quantizeDefaultUnit}
                defaultScale={s.project.baseScale}
                defaultUseProjectScale={true}
                projectScaleLabel={projectScaleLabelWithHint}
                defaultToleranceCents={s.pitchSnapToleranceCents}
                defaultSmoothness={s.edgeSmoothnessPercent}
                onConfirm={(
                    unit,
                    scaleValue,
                    toleranceCents,
                    quantizeUnit,
                    edgeSmoothnessPercent,
                ) =>
                    dispatchEditOp("meanQuantize", {
                        unit,
                        scale: resolveScaleToken(scaleValue),
                        toleranceCents,
                        tolerance: toleranceCents,
                        quantizeUnit,
                        edgeSmoothnessPercent,
                    })
                }
            />
        </Flex>
    );
};
