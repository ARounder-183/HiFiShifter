// Session 状态类型。拆自 sessionSlice，供 reducer / helper / thunk 共享。
import type { MidiEditorSettings } from "../../midiEditor/settings";
import type { DeferredSnapshot, GestureKind } from "../gestureSession";
import type { HistoryRecordSummary, HostAudioPayload } from "../../../types/api";
import type {
    ClipInfo,
    ClipFormantAnalysisState,
    ClipTemplate,
    DrawToolMode,
    DragDirection,
    DrawDragDirection,
    EditParam,
    GridSize,
    PitchSnapUnit,
    SelectToolMode,
    SplitTransitionCurveType,
    TimelineSnapSettings,
    TimeUnit,
    TimeUnitChoice,
    SilenceDetectSettings,
    TrackMeterInfo,
    ToolMode,
    TrackInfo,
} from "../sessionTypes";
import type { SearchSettings } from "../../search/searchSettings";
import type { PlayheadTimePlacement } from "../playheadTimePlacement";
import type { FileBrowserViewOptions } from "../../fileBrowser/fileBrowserViewOptions";
import type { FolderImportOptions } from "../../fileBrowser/folderImportOptions";
import type {
    ChannelImportPolicy,
    PenInputSettings,
    RenderCacheSettings,
} from "../../../services/api/settings";
import type { ParamAxisUnits } from "../../../components/layout/pianoRoll/paramAxisUnits";
import type { PanAxisDirections } from "../../../components/layout/pianoRoll/paramPan";
import type { ProjectSaveFormat } from "../../../services/api/project";
import type { CustomScalePreset } from "../../../utils/customScales";
import type { AutoScrollMode } from "../../../utils/autoFollowScroll";
import type { RippleScope } from "../rippleMode";
import type { BaselineMode, VibratoPreset } from "../../vibrato/vibratoTypes";
import type { ClipSelectionSnapshot } from "../../selection/clipSelectionModel";

export type { FadeCurveType } from "../sessionTypes";
export type {
    ClipInfo,
    ClipTemplate,
    DrawToolMode,
    DragDirection,
    DrawDragDirection,
    EditParam,
    GridSize,
    ToolMode,
    SelectToolMode,
    TrackInfo,
};

export type ClipColor = ClipInfo["color"];
export type StretchAlgorithmOption = "linear" | "signalsmith" | "soundtouch";
type ClipFormantToolWindowState = {
    open: boolean;
    clipId: string | null;
    x: number;
    y: number;
    hasMoved: boolean;
};

/**
 * 参数编辑器选区快照（**帧**单位：`[startFrame, frameCount]`）。
 *
 * 与选区的内部单位、后端 `get/set_param_frames` 的契约同形（见 `paramSelection.ts`）。
 * 帧栅格是工程级常量，因此这份快照与 BPM 无关。
 */
export type ParamSelectionSnapshot = Array<{ startFrame: number; frameCount: number }>;

/**
 * 一条「宿主已建好 item、ARA 还没认领」的导入。
 *
 * 【它回答什么】`item` 是回执与 `import_ready` 之间的唯一关联键（GUID 由宿主给出，
 * 与位置、名字都无关）；`normalizeAfterImport` 是用户勾了但**必须延后**执行的那一步。
 */
export interface PendingImportRecord {
    /** 宿主 item GUID。 */
    item: string;
    /** 回执里已经能解析出的 clip id（解析不出来时由 `import_ready` 补上）。 */
    clipId?: string;
    /** 导入时勾选的「导入后规格化」：要等到有源音频才做。 */
    normalizeAfterImport?: boolean;
    /** 导入的源路径（诊断与规格化都要用）。 */
    sourcePath?: string;
}

export interface SessionState {
    toolMode: ToolMode;
    /** 选择族的当前 / 上次子模式；block 只在选择族激活时参与派生。 */
    selectToolMode: SelectToolMode;
    drawToolMode: DrawToolMode;
    editParam: EditParam;
    bpm: number;
    beats: number;
    projectSec: number;
    grid: GridSize;
    primaryTimeUnit: TimeUnit;
    secondaryTimeUnit: TimeUnitChoice;
    rulerLabelSpacingPx: number;
    /**
     * 播放光标时间读数放在哪里。
     *
     * 【为什么是"放置"而不是一个布尔】旧字段只能表达"轨道头里显不显示"，而读数的
     * 主实例一直在工具栏 —— 用户既不能把它挪走，也不能关掉。放置策略是一个用户偏好，
     * 取值见 `playheadTimePlacement.ts`。
     */
    playheadTimePlacement: PlayheadTimePlacement;
    /** 旧字段：只作为**迁移来源**与写回兼容保留，不再是主判据。 */
    showPlayheadTimeInTrackHeader: boolean;
    paramEditorSyncTimeline: boolean;

    autoCrossfadeEnabled: boolean;
    /** 空间足够时显示 Clip 内全部 Take 波形。 */
    showAllTakes: boolean;
    /** 同步编辑所有 Take：内容级编辑同步到同一 Clip 的全部 Take。 */
    syncEditsAcrossTakes: boolean;
    /** 为新的音频块启用循环（Loop / 循环源，默认开启；仅影响新建 Clip）。 */
    loopNewClipsEnabled: boolean;
    /** 分割过渡 */
    splitTransitionEnabled: boolean;
    splitTransitionMode: "fade" | "overlap";
    splitTransitionDurationUnit: "seconds" | "percent";
    splitTransitionDurationSec: number;
    splitTransitionDurationPercent: number;
    /** 淡化曲线（新版 REAPER 预设；"keep" = 分割后保留原 Clip 曲线，默认）。 */
    splitTransitionCurve: SplitTransitionCurveType;
    splitTransitionOverlapCrossfade: "auto" | "always";
    /** 吸附总开关（兼容旧字段 gridSnapEnabled）。 */
    snapEnabled: boolean;
    /** 完整的时间轴吸附/网格设置（snapEnabled 仅作为旧字段镜像 enabled）。 */
    timelineSnap: TimelineSnapSettings;
    /**
     * MIDI 编辑器自己的网格 / 吸附 / 默认值设置片。
     *
     * 【为什么与 timelineSnap 并列而不是塞进它】两者服务不同的编辑对象：
     * 时间轴吸附对 clip 边界与光标，MIDI 吸附对音符起止。共用一份会让
     * “为把音符对到 1/16 而改整个工程网格”成为唯一路径（见 features/midiEditor/settings.ts）。
     */
    midiEditor: MidiEditorSettings;
    /**
     * MIDI 编辑器**当前绑定**到哪个片段 / take。
     *
     * 【为什么属于会话而不是停靠布局】窗口只描述"在哪、多大、和谁一组"；内容属于
     * 工程。旧实现把 `clipId`/`takeId` 写进 `dock.forms[id].props`，于是绑定跨工程、
     * 跨崩溃存活 —— 用户换一个工程后，那五个窗口仍然绑着上个工程的片段，双击新片段
     * 只会再追加第六个。这里与工程同寿：新建 / 打开 / 关闭工程一律清空。
     */
    midiEditorBinding: { clipId: string; takeId: string | null } | null;
    /**
     * Tempo Map 数据（null = 无 Tempo Map，使用工程全局 BPM/拍号/音阶）。
     * 变化点按秒锚定；0 位置点始终存在。
     */
    tempoMap: import("../../../utils/tempoMap").TempoMap | null;
    /** Tempo Map 标尺行可见性（视图菜单开关，默认开启）。 */
    tempoMapVisible: boolean;
    /** 音高吸附 */
    pitchSnapEnabled: boolean;
    pitchSnapUnit: PitchSnapUnit;
    /** 音高吸附容差（分）用于微调吸附强度 */
    pitchSnapToleranceCents: number;
    /** 基准音阶键名，如 "C" "Db" 等 */
    pitchSnapScale: import("../../../utils/musicalScales").ScaleKey;
    /** 新建块后把音高按原曲线形状归一化到音阶。 */
    paramBlockFollowPitch: boolean;
    /**
     * 参数块图层是否**始终**显示（功能设置，随 UiSettings 落盘，默认关）。
     *
     * 【为什么不是「当前是否可见」】可见性是 alwaysShowParamBlocks 与
     * isBlockSelectionActive(...) 的派生结果。把它存成状态就会出现三个写入者
     * （用户 / 进块模式 / 水合），并且必须靠「关图层就收回 range」来维持自洽 ——
     * 一个视图开关反向改工具状态。见 isParamBlockLayerVisible。
     */
    alwaysShowParamBlocks: boolean;
    /** 音阶高亮模式：始终 / 关闭 */
    scaleHighlightMode: "always" | "off";
    /** 播放头缩放 */
    playheadZoomEnabled: boolean;
    /** 自动滚动（播放时跟随播放头） */
    autoScrollEnabled: boolean;
    /**
     * 自动滚屏模式：
     * - `scroll`：滚动式（实时跟随，默认）；
     * - `page`：翻页式（光标越出可见范围才整页翻一次）。
     *
     * 与 `autoScrollEnabled` 是**两根正交的轴**：开关决定"要不要滚"，模式决定"怎么滚"。
     * 取值语义与几何都在 `utils/autoFollowScroll`，这里只存一个枚举。
     */
    autoScrollMode: AutoScrollMode;
    /** 忽略编组（启用后编组同步编辑操作不生效） */
    ignoreGrouping: boolean;
    /**
     * 波纹编辑（自动跟进）总开关。
     *
     * 与 `rippleScope` 是**两根正交的轴**（与相邻的"自动滚屏"同构）：开关决定
     * "要不要跟进"，方向决定"跟进谁"。旧版把两者压成三值的 `rippleMode`，于是
     * 左键只能在三档之间循环 —— 从"全部轨道"关掉要先绕到"按轨道"。
     */
    rippleEnabled: boolean;
    /**
     * 波纹编辑方向（开关打开时才有意义）：
     * - `"track"`：仅被编辑的轨道上的后续剪辑一起跟进（默认）。
     * - `"all"`：所有轨道上位于编辑点之后的剪辑一起跟进。
     *
     * 关闭时仍然保留 —— 用户下次打开开关应当回到他上次选的方向，而不是被重置。
     */
    rippleScope: RippleScope;
    /** 被禁用的编组 ID 列表（禁用后该编组内同步编辑不生效） */
    disabledGroupIds: string[];
    /** 允许参数编辑器点击时调整播放头 */
    paramEditorSeekPlayheadEnabled: boolean;
    /** 允许时间轴上的点击操作自动切换当前轨道 */
    paramEditorTimelineClickSelectTrackEnabled: boolean;
    /** 剪贴板预览（在参数编辑器选区内显示剪贴板曲线预览） */
    showClipboardPreview: boolean;
    /** 参数线附近显示参数值浮窗 */
    showParamValuePopup: boolean;
    /**
     * 音高模式下是否绘制各 Clip 自己的源音高参考线。
     *
     * 与 `pv.orig`（根轨道组的单值合成基线）互补：Clip 重合、音高参考块覆盖时，
     * 只有它还能表达「每个 Clip 原本的音高」。纯展示开关，不进工程、不进 undo。
     */
    showClipPitchOverlay: boolean;
    /**
     * 「自动写入 Take 音高」：插件里每一次音高参数的编辑是否自动写成 REAPER 的 take
     * 音高包络（入口在参数编辑器的「Take 音高互转」按钮右键菜单里）。
     *
     * 【为什么它是会话状态而不是纯设置】菜单要画勾选态，而菜单拿不到「设置」——
     * 仓库里所有用户可见的开关都走这条（读取时由设置水合，切换时落盘）。
     *
     * 【默认关】它会在用户没点任何东西的时候改写宿主工程；判据在插件侧（会话 actor
     * 读的是进程级设置副本），前端这份只负责显示与切换。
     */
    reaperAutoTakePitchWrite: boolean;
    /**
     * 纵轴标尺的展示单位（参数 id → `"ratio"` | `"db"`）。
     *
     * 只对音量 / 动态这类**线性幅值倍率**参数有意义（`1× = 0 dB`）：同一个值既能
     * 读成倍率也能读成 dB，用户需要按习惯切换读法。缺项 = 倍率（默认）。
     * 换算与解析见 `components/layout/pianoRoll/paramAxisUnits`。
     */
    paramAxisUnits: ParamAxisUnits;
    /**
     * 参数编辑器纵轴方向（参数 id → `"left-bottom"` | `"left-top"`）。
     *
     * 目前只有 pan 使用；缺项 = left-bottom。与 paramAxisUnits 同构，
     * 合法性由 normalizePanAxisDirections 收口。
     */
    paramAxisDirections: PanAxisDirections;
    /** 参数编辑器（选择工具）拖动方向限制 */
    selectDragDirection: DragDirection;
    /** 参数编辑器（绘制工具）拖动方向限制 */
    drawDragDirection: DrawDragDirection;
    /** 参数编辑器（直线工具与颤音工具共用）拖动方向限制 */
    lineVibratoDragDirection: DrawDragDirection;

    /** 参数编辑器选区拖拽时的边缘平滑度（0-100%） */
    edgeSmoothnessPercent: number;

    /** 在粘贴/创建时是否锁定参数线以应用 linked params */
    lockParamLinesEnabled: boolean;

    /** 节拍器：是否启用（跟随网格标尺发出节拍器声音） */
    metronomeEnabled: boolean;
    /** 节拍器音量 0..1 */
    metronomeGain: number;
    /** 节拍器细分模式：grid（跟随网格标尺）/ beat（仅每拍）/ bar（仅小节首） */
    metronomeMode: "grid" | "beat" | "bar";
    /** 节拍器音色（程序化合成预设） */
    metronomeSound: "click" | "woodblock" | "beep";
    /** 节拍器是否强调小节首（重音音色） */
    metronomeAccent: boolean;

    /** 静音检测预览：clipId → 检测到的静音区间（时间线秒），由设置对话框管理生命周期 */
    silencePreviewSegments: Record<string, Array<[number, number]>> | null;
    /** 最近一次静音预览请求 id（乱序守卫） */
    _silencePreviewRequestId: string | null;
    /** 静音检测对话框的上次使用参数（持久化到 UiSettings） */
    silenceDetectOptions: SilenceDetectSettings;
    /** 搜索匹配设置（转写 / 宽严 / 各语言子开关，持久化到 UiSettings.search） */
    searchSettings: SearchSettings;
    /** 应用级命令带的最近使用 command id (跨工程, 属于偏好而非工程)。 */
    commandPaletteRecent: string[];
    /**
     * 文件浏览器视图选项（排序 / 密度 / 隐藏文件 / 详情列 …，持久化到
     * UiSettings.fileBrowser）。
     *
     * 【为什么在 session 而不在 fileBrowser 切片】它随 `app_config.json` 一起备份
     * 与迁移，与 `searchSettings` 同类；放进 fileBrowser 切片会与
     * `persistUiSettings` 的大 payload 分家，保存路径变成两条。
     */
    fileBrowserView: FileBrowserViewOptions;
    /**
     * 目录导入的选项（排布方式 / 递归 / 建轨道组）。
     *
     * 【为什么放在这里而不是 fileBrowser 切片】与 `fileBrowserView` 同一条理由：
     * 它随 `app_config.json` 一起备份与迁移，保存路径也只有一条。
     *
     * 【为什么"记住上次的选择"是必要的】它是**对话框的预填**：目录导入一律弹窗
     * （见 `FolderImportHost`），每次都从上次的选择起手，用户多数时候只需按回车。
     */
    folderImportOptions: FolderImportOptions;
    /**
     * 文件浏览器的常用位置（用户固定的目录）。
     *
     * 【为什么与视图选项分开存】前者是"视图怎么画"（受白名单约束的枚举），
     * 这是"常去哪里"（任意路径）。变更原因与校验规则都不同，混在一个对象里会让
     * `normalizeFileBrowserViewOptions` 同时管两件不相干的事。
     */
    fileBrowserFavorites: string[];
    /**
     * 「搜索与匹配设置」对话框是否打开。
     *
     * 【为什么放在切片里】三个地方都要能把它打开：选项菜单、文件浏览器与快速搜索
     * 各自的「文A」右键菜单。各自持一份 `useState` 就会出现三个窗口实例 ——
     * 对话框是单例，开关状态也只能有一份。
     */
    searchSettingsDialogOpen: boolean;
    /** 快速搜索放置音频时自动规格化 */
    quickSearchAutoNormalizeEnabled: boolean;
    /**
     * **新建工程**默认是否保存 UNDO 操作记录数据（全局设置的初值，默认关闭）。
     *
     * 保存时是否写出 UNDO 由工程级开关（`project.saveUndoHistory`）决定；
     * 打开工程时后端总是尝试读取伴生文件（静默失败即无历史）。
     */
    saveUndoHistoryByDefault: boolean;
    /** PianoRoll 中显示的其他 root track 参考线 */
    visibleReferenceRootTrackIds: string[];
    /** 全局默认外部拉伸算法 */
    defaultStretchAlgorithm: StretchAlgorithmOption;
    /** 全局默认 HiFiGAN mel stretch 开关 */
    defaultHifiganMelStretch: boolean;
    ortEp: string;
    ortDeviceKey: string | null;
    /**
     * vslib 是否可用（启动时经 `get_vslib_status` 探测）。
     *
     * `null` = 尚未取到后端状态 —— 算法列表按"不可用"处理（隐藏 vslib），
     * 详见 `features/tracks/pitchAlgoOptions.ts` 的说明。
     */
    vslibAvailable: boolean | null;
    /** 后台预渲染：编辑后立即在后台渲染，无需等待播放触发 */
    autoBackgroundRender: boolean;
    /** 渲染缓存设置：把合成结果落盘，重新打开工程时直接复用。 */
    renderCache: RenderCacheSettings;
    /** 导入媒体时的声道处理策略（假立体声 → 单声道）。 */
    channelImportPolicy: ChannelImportPolicy;
    /** 指针设备（触控板 / 数位板 / 触控笔 / 触摸）的输入偏好。 */
    penInput: PenInputSettings;
    /**
     * 在途的导入任务数（>0 = 正在导入）。
     *
     * 只用于状态栏的**延迟**等待提示：导入变快之后绝大多数情况都不会亮起，
     * 它存在的意义是慢盘 / 网络盘 / 超大文件时不至于让界面看起来毫无反应。
     * 因此这里只记"有没有"，不记进度 —— 导入本身没有可汇报的粒度。
     */
    importInFlight: number;
    /**
     * 后端"播放/预渲染"状态镜像（`playback_rendering_state` 事件）——只镜像
     * 播放轮询 reducer 需要的 active/target 两个原始值字段（变化低频，且
     * 订阅全量 session 的组件以 shallowEqual 比较，原始值不会因高频 progress
     * 事件破坏相等性）；进度百分比由 App 本地状态展示。
     *
     * target="original"（阻塞式前台预渲染）active 期间，引擎尚未真正进入
     * playing，`get_playback_state` 返回的是上一场播放/seek 的陈旧传输态 ——
     * 播放轮询 reducer 据此拒采（见 syncPlaybackState.fulfilled），否则渲染
     * 完成后迟到的"未播放"采样会把光标拽回播放起点并掐灭轮询。
     */
    playbackRenderingActive: boolean;
    playbackRenderingTarget: string | null;
    /**
     * 阻塞式前台预渲染（target="original"）的独立活跃镜像。
     *
     * 与 playbackRenderingActive（任意渲染，驱动状态栏）分离的原因：前台与
     * 后台渲染线程会并发发射 playback_rendering_state 事件，单一镜像会被
     * 互相覆盖 —— 后台渲染的 active=false 完成事件会提前关闭前台预渲染的
     * 拒采窗口，让渲染期间派发的陈旧轮询响应溜进 reducer（光标跳变）。
     * 由 App.tsx 的事件监听按 target 分 ref 跟踪后一并派发。
     */
    playbackBlockingRenderActive: boolean;

    // Monotonic bump token for invalidating parameter curve caches.
    // - Not included in undo/redo snapshots.
    // - Should be bumped on any timeline/undo/redo operation that may affect param rendering.
    paramsEpoch: number;
    /**
     * 上一次看到的时间线载荷里的参数模型版本（缺省 = 旧后端 / 还没收到过）。
     *
     * 用来区分「参数真的变了」与「只是一次与参数无关的时间线刷新」；后者不再
     * 推进 paramsEpoch，参数编辑器因此不会为没变的窗口反复取数。
     */
    lastParamsRevision?: number;
    /** 单调递增，任何 clip 的 playbackRate 变更时 +1，强制 UI 刷新 */
    playbackRateVersion: number;

    playheadSec: number;
    /**
     * playheadSec 最近一次由**本地写入**（拖拽 / seek / 粘贴）设置时的
     * 墙钟读数（`Date.now()`，毫秒）；`-Infinity` 表示从未。
     *
     * 【为什么需要它】拖拽播放头时前端连续写 playheadSec，而 4~5 Hz 的
     * `get_playback_state` 轮询同时在读**宿主**的编辑光标 —— 那个光标要等
     * `set_transport` 回写之后才会跟上。于是拖拽期间每一个轮询都会把光标
     * 拽回旧位置，下一帧拖拽又把它拉回鼠标处：用户看到的就是"跳回去再跳回来"。
     * 本地写入之后的一小段窗口内，停止态的轮询不再覆盖光标。
     *
     * 【为什么是墙钟并随动作携带】比较对象是轮询采样的"到达时刻"（墙钟，随
     * 动作携带，见 TransportSample.receivedAtMs），两者必须同一时间基；reducer
     * 读时钟会让卫星窗口为同一条广播动作算出不同的避让窗口（重放确定性）。
     */
    playheadLocalAtMs: number;
    /**
     * playheadSec 最近一次由**播放轮询**写入时的 performance.now()（毫秒，
     * 与 RAF/视觉插值同一时钟源；0 表示从未由轮询写入）。
     *
     * 轮询载荷的 base+position 是"后端执行命令那一刻"的引擎位置；reducer
     * 会把它按"派发→处理"的往返时延外推到处理时刻（真实可听位置）再写入，
     * 并同时记录该时刻。useVisualPlayhead 据此把视觉插值锚定在采样时刻：
     * 采样值与锚定时刻严格配对，IPC 往返时延及其抖动不再造成视觉光标的
     * 系统性滞后与回跳（后台预渲染负载下时延可达数十～数百毫秒）。
     * seek/stop/粘贴等非轮询写入不更新该时间戳 —— 陈旧的时间戳让
     * useVisualPlayhead 走硬复位分支，不会被外推放大。
     */
    playheadSampledAtMs: number;
    /**
     * 待执行的“聚焦播放光标”请求（粘贴后跳转光标时设置）。
     *
     * 粘贴可能显著扩充工程全长（水平可滚动范围随之扩大）。若在 fulfilled
     * reducer 提交之前就尝试滚动，dynamicProjectSec / DOM 内容宽度都还是
     * 旧值，滚动会被旧上限钳制，导致光标无法进入画面。因此这里只记录
     * 目标位置，由 TimelinePanel 的 useLayoutEffect 在新状态与 DOM 均提交
     * 后再执行滚动并回写 null。
     */
    pendingPlayheadRevealSec: number | null;
    tracks: TrackInfo[];
    trackMeters: Record<string, TrackMeterInfo>;
    clips: ClipInfo[];
    /**
     * 还在等宿主交付音频的导入（item 已建成，ARA 还没认领）。
     *
     * 【为什么放在会话状态里】它跨越多条命令的生命周期：回执只活几十毫秒，而宿主
     * 发布 ARA 图要几百毫秒（现场实测 212~299 ms）。这份账本让「导入后规格化」这类
     * 需要源音频的后续动作等到真正就绪的那一刻再做，而不是在回执里静默跳过。
     */
    pendingImports: PendingImportRecord[];
    selectedTrackId: string | null;
    /**
     * Clip 选择的**唯一真值**。
     *
     * 【为什么是一个快照而不是三个字段】`selectedClipId` + `multiSelectedClipIds` +
     * `multiSelectionIntentional` 可以组合出五种互相矛盾的状态，渲染层只能靠
     * "或"去兜底 —— 于是 Ctrl 框选把 multi 清空后，最后点击的那条 clip 仍然留着
     * 描边。快照里 `ids` 是全部被选中的对象，`primaryId` 只是焦点，空集合是合法
     * 状态（此时 primary 必须为 null）。见 `features/selection/clipSelectionModel`。
     */
    clipSelection: ClipSelectionSnapshot;
    /**
     * **投影**：主目标（= `clipSelection.primaryId`）。
     *
     * 【为什么还留着】尚未迁移的消费者仍在读它。它由同一个 reducer 与快照一起
     * 写入，因此不可能与 `ids` 打架 —— 但它**不是**真值，新代码请用
     * `selectPrimaryClipId` / `clipSelection`。
     */
    selectedClipId: string | null;
    /** **投影**：= `clipSelection.ids`（框选 / 主修饰键 + 点击）。 */
    multiSelectedClipIds: string[];
    /**
     * 多选集合是否来自**用户显式选择**。
     *
     * 【为什么需要它】集合有两种来源，用户意图完全不同：
     * - `true`（框选 / 主修饰键点击 / Shift 范围选择 / 全选）="我要操作这几个"，
     *   拖动其中任一成员时**整组一起移动**是正确行为；
     * - `false`（多文件导入 / 打开工程 / 粘贴 / 分割 / 复制拖拽）=只是"把新产生的
     *   东西设为当前选中"，**不表示**想整组拖动。
     *
     * 时间轴内核据此决定拖拽起手是否收敛选区：不区分来源时，导入后同轨相邻的
     * 多个 clip 都在集合里，用户随手抓一个拖，右邻就跟着走——这正是
     * 「拖一个 clip，右边的 clip 也跟着动」的根因（多选描边仅 2px，看不出来）。
     */
    /** **投影**：= `clipSelection.intentional`（见上）。 */
    multiSelectionIntentional: boolean;
    /** 参数编辑器当前是否存在参数线选区（PianoRollPanel selectionUi 同步；
     *  复制/剪切路由依据之一，见 focusRouting.resolveCopyCutRoute） */
    paramSelectionActive: boolean;
    /** 最近被触碰的选区上下文：轨道选中变化（换轨 = 参数编辑器重定向）与
     *  参数线选区变化记 "param"，Clip 选中变化记 "clips"。两者并存时由它
     *  仲裁复制/剪切的归属。 */
    selectionContext: "param" | "clips" | null;
    clipPitchRanges: Record<string, { min: number; max: number }>;

    /**
     * 后端推送的 per-clip 音高检测结果（MIDI 曲线）。
     *
     * 同时服务两条只读链路：
     * - 时间轴 MIDI 参考块在 midiNoteData 缺失时的回退；
     * - 参数编辑器的 Clip 源音高参考线（重合 / 音高参考块覆盖时仍保留每个
     *   Clip 自己的曲线，与根轨道合成的 pv.orig 不同）。
     *
     * key: clip_id
     * value: { curveStartSec, sourceWindowSec, midiCurve, framePeriodMs }
     */
    clipPitchCurves: Record<
        string,
        {
            /** MIDI 曲线第 0 帧对应的 timeline 绝对时间（秒） */
            curveStartSec: number;
            /**
             * 这条曲线描述的是**哪一段源**（源域秒，含两端）。
             *
             * 【为什么它是有效性的唯一判据】参考线是"某一段源内容"的采样，而它画在
             * 哪由 clip 的**工程位置**决定。移动 clip 不换源窗口 —— 曲线仍然有效，
             * 只是要画在别处；裁剪 / 拉伸换源窗口 —— 曲线必须重取。此前判据只有
             * `curveStartSec`（= 工程位置），于是"移动"被误判成"失效"，参考线消失
             * 且永不回来（补取只补"完全没有曲线"的 clip）。
             *
             * 旧后端没有这个字段：那时只能退回按位置判断（见 `clipPitchOverlay`）。
             */
            sourceWindowSec?: [number, number];
            midiCurve: number[];
            framePeriodMs: number;
            /**
             * 生成这条曲线时的几何指纹（与后端 `clip_pitch_emit_key` 同一算法）。
             *
             * 【为什么需要它】推送通道与补取通道是两条独立链路，晚到的旧回包会覆盖
             * 新曲线。窗口比对只能判断"这份描述的是不是当前几何"，判断不了"这份比
             * 手上的旧" —— 两条通道各发一份**同一个**窗口、但内容更旧的曲线时，
             * 窗口比对会同时接受两者。
             */
            geometryKey?: number;
            /** 推送序号（会话内单调）。旧后端没有该字段。 */
            emitSeq?: number;
        }
    >;
    clipFormantStatus: Record<string, "ready" | "rebuilding" | "failed">;
    /** Clip 源共振峰分析结果（共振峰工具窗口可视化用） */
    clipFormantAnalysis: Record<string, ClipFormantAnalysisState>;
    clipFormantToolWindow: ClipFormantToolWindowState;
    modelDir: string;
    audioPath: string;
    outputPath: string;
    pitchShift: number;
    playbackClipId: string | null;
    playbackAnchorSec: number;

    runtime: {
        device: string;
        modelLoaded: boolean;
        audioLoaded: boolean;
        hasSynthesized: boolean;
        isPlaying: boolean;
        /** "传输层原地等待渲染"：isPlaying=true 但引擎位置冻结（后台渲染
         * 进行中遇到未渲染窗口——起播位置落在其中，或播放途中推进到其
         * 开头——保持播放态静音等待，就绪后自动开始/继续播放）。轮询据此
         * 跳过外推、冻结播放光标；视觉层的 isTransportAdvancing 代理经由
         * 播放启动时的 positionSec 归零自然为 false，无需额外接线。 */
        playbackWaitingForRender: boolean;
        playbackTarget: string | null;
        playbackPositionSec: number;
        /**
         * 宿主说在播、且位置真的在前进（由两次连续采样算出）。
         *
         * 【为什么与 `isPlaying` 并存】`isPlaying` 是"宿主说在播"的镜像，起播第一条
         * 采样到达之前它是假的；而视觉推进不能等它 —— 那正是"跳到位之后卡一会儿"。
         */
        positionAdvancing: boolean;
        playbackDurationSec: number;
        /**
         * 最近一次播放采样是不是**宿主在回答**（后端 `host_authoritative`）。
         *
         * 【为什么它必须进状态】轮询节奏此前只看 `isPlaying` —— 而那是前端镜像，
         * 起播那一瞬还是 false。于是采样停在 400 ms，光标只能一格一格地挪
         * （"跳到位之后卡一会儿"）。`host_authoritative` 一旦为真，采样节奏就必须
         * 跟上宿主，与"谁认为在播"无关。
         */
        hostAuthoritative: boolean;
        /**
         * 最近一条采样的年龄（毫秒，后端 `position_age_ms`）；`null` = 后端没给。
         *
         * 【为什么它必须进状态】后端的 `isPlaying` 曾经是一个**永不过期的闩锁**：
         * VEGAS 停播时直接停止调用 `process()`、不发 `kPlaying=0` 的块，于是它永远
         * 为真，前端按 1x 外推 —— 用户看到的是"停止后光标还要往前多走一小段"。
         * 后端现在给了播放位寿命（`block_playing_ttl_ms`），前端仍要用年龄兜一层：
         * **两个独立的地方都错**才会出错。
         */
        positionAgeMs: number | null;
        /** 最近一条采样的来源：host / block / seek / capture / offline / stale。 */
        transportSource: string;
        /**
         * 最近一条被采纳采样的单调序号（后端 `sample_seq`）。
         *
         * 【为什么需要它】推送与轮询是同一份语义的两个来源；只按纪元去重拦不住
         * "同一场播放里两条通道的先后"，晚到的旧读数会把光标拽回去。
         */
        lastTransportSeq: number;
        gpuBackend: string;
    };

    selectedTrackSummary: {
        trackId: string | null;
        clipCount: number;
        waveformPreview: number[];
        pitchRange: { min: number; max: number };
    };

    customScalePresets: CustomScalePreset[];

    /**
     * 用户自定义颤音预设。系统预设在代码里（`features/vibrato/systemPresets.ts`），
     * 不在这份列表里 —— 两者合成"可用预设列表"的逻辑见
     * `features/vibrato/vibratoPresetList.ts`。
     */
    vibratoPresets: VibratoPreset[];
    /** 当前活动颤音预设的 id（系统预设的 `builtin.*` 也合法）。 */
    activeVibratoPresetId: string;
    /**
     * 被停用的颤音预设 id（系统与用户预设共用一份名单）。
     *
     * 【为什么单独存一份名单，而不是给预设加 `enabled` 字段】系统预设在代码里、
     * 用户预设在设置里，两者都要能被停用；而预设对象还会被导出成预设文件，往里塞
     * 一个"本地是否启用"的字段会让文件携带与它无关的本地状态。停用只影响本地的
     * 工具栏列表与循环切换，因此单独记一份 id 名单最干净。
     */
    disabledVibratoPresetIds: string[];
    /**
     * 「摆放方式」：添加颤音时，颤音围绕哪条曲线摆。
     *
     * 【为什么在设置里，而不是预设字段】它回答的是"这一次把颤音挂到哪条线上"，
     * 与"颤音长什么样"无关：用户先定摆放方式、再挑预设，换预设不该把它换掉；
     * 预设库、拖拽工具、预设文件也都用不到它（见 `BaselineMode` 的说明）。
     * 于是它作为**本地记忆**存在设置里，下次打开「添加颤音」还是上次选的那个。
     */
    vibratoBaseline: BaselineMode;
    /**
     * 系统预设的自定义顺序（id 列表）。
     *
     * 【为什么单独存】系统预设在代码里（`systemPresets.ts` 的出厂顺序），要允许用户
     * 排序就只能把顺序记在设置里。空数组 = 用出厂顺序；缺项（新版本新增的出厂预设）
     * 与无效项（旧版本删过的）由 `effectiveBuiltinPresetOrder` 兜底，因此不需要迁移。
     */
    builtinVibratoPresetOrder: string[];

    project: {
        name: string;
        path: string | null;
        dirty: boolean;
        recent: string[];
        notesMarkdown: string;
        baseScale: import("../../../utils/musicalScales").ScaleKey;
        useCustomScale: boolean;
        customScale: CustomScalePreset | null;
        beatsPerBar: number;
        /** 工程基准拍号分母（1/2/4/8/16/32）。 */
        timeSignatureDenominator: number;
        gridSize: GridSize;
        stretchAlgorithmOverride: StretchAlgorithmOption | null;
        hifiganMelStretchOverride: boolean | null;
        /**
         * 保存本工程时是否一并写出 UNDO 操作记录数据（工程级开关，随工程
         * 文件持久化）。打开工程时总是尝试读取 UNDO 数据，与本开关无关。
         */
        saveUndoHistory: boolean;
    };

    busy: boolean;
    status: string;
    /**
     * 状态行的**补充说明**（后端原文），渲染为状态文字的 ToolTip。
     *
     * 【为什么需要它】"音频块编辑被拒绝"这句话本身零信息：到底是宿主还没追上、
     * 是宿主拒绝了某个字段，还是校验失败？用户报障时只能截一句无信息的话，
     * 开发者只能靠日志猜。原文放进 ToolTip 之后，截图本身就能定位。
     * 只在下一条状态覆盖 `status` 时一起清掉，避免旧原因挂在新的状态上。
     */
    statusDetail: string | null;
    error?: string;
    lastResult?: unknown;
    vocalShifterSkippedFilesDialog: string[] | null;
    reaperSkippedFilesDialog: string[] | null;

    /**
     * 保存/另存为目标位置已存在版本不一致的工程文件时，弹出的覆盖确认对话框。
     * 为 null 表示没有待确认的覆盖。
     */
    saveVersionConflictDialog: {
        path: string;
        format: ProjectSaveFormat;
        existingVersion: number;
        currentVersion: number;
        existingIsNewer: boolean;
    } | null;

    /**
     * 交互锁计数器：当用户正在进行连续操作（拖动、滑动等）时 > 0。
     * 在锁定期间，连续操作类 thunk 的 fulfilled handler 将跳过 applyTimelineState()，
     * 避免后端返回的过期快照覆盖前端乐观更新导致的闪烁。
     */
    _interactionLockCount: number;
    /** 插件自动刷新只接纳同一交互代次的响应，不能覆盖在途宿主写入。 */
    _pluginTimelineEpoch: number;
    _pluginTimelineFetchEpochs: Record<string, number>;
    _pluginClipEditRequests: Record<string, boolean>;

    /**
     * 最近一次 undo/redo 请求的 requestId。快速连续撤销/重做会产生多个
     * in-flight thunk；fulfilled/rejected 到达时与该字段比对，丢弃过期
     * 响应，防止旧快照以 force 覆盖新状态（与 seekPlayhead 的乱序防护同理）。
     */
    _latestHistoryOpRequestId: string | null;

    /**
     * 撤销栈深度镜像（后端权威：`history_state` 事件 / 撤销·重做响应同步）。
     * 0 = 无可撤销 —— 菜单项置灰、快捷键静默失败都以此为准。
     */
    historyUndoDepth: number;

    /** 重做栈深度镜像。0 = 无可重做。 */
    historyRedoDepth: number;

    /**
     * 历史跳转版本号：每次 undo / redo / 操作记录跳转成功后 +1。
     *
     * 【为什么需要它】MIDI 编辑器此前只订阅 `clip.midiTakeContentHash`，而宿主
     * undo 的载荷是时间线快照 —— 它**不保证**推进 MIDI take 的 hash（尤其宿主 MIDI
     * take 要等下一次清单枚举才更新）。于是“撤销之后画布继续画旧音符，直到用户
     * 再点一下”。版本号是一个**无条件**的重读信号：不看 hash，只看“发生过一次
     * 历史跳转”。
     */
    historyRevision: number;

    /**
     * 「操作记录」条目（后端权威：`history_state` 事件同步）。
     *
     * 下标即历史位置：`records[historyUndoDepth]` 是当前状态；其后的条目是
     * 可重做的部分；`records[0]` 是初始状态行。
     */
    historyRecords: HistoryRecordSummary[];

    /**
     * 待参数编辑器消费的选区恢复请求（撤销/重做命中拉伸步骤时登记）。
     * requestId 单调递增，消费方按 id 幂等应用一次即可（无需回写清除）。
     */
    pendingParamSelectionRestore: {
        requestId: number;
        selection: ParamSelectionSnapshot | null;
    } | null;

    /** 选区恢复请求序号（单调递增）。 */
    _paramSelectionRestoreSeq: number;

    /**
     * 宿主音频读数（插件模式；`null` = 未知或不适用）。
     *
     * 【为什么必须进 Redux 而不是就地轮询】它是**时间线内容**的解释：同一批片段
     * 有没有音频，取决于宿主有没有把 region 交给插件。放在会话状态里，`HostAudioNotice`
     * 与片段渲染都读同一份读数，不会出现"提示条说有音频、片段却没有"的错位。
     *
     * 独立 App 从不产生该字段，因此缺省 `null` 即"不显示任何宿主音频提示"。
     */
    hostAudio: HostAudioPayload | null;

    /**
     * 最近一次**已落地**的时间线载荷版本号（后端 `TimelineStatePayload.revision`）。
     *
     * 【为什么需要它】后端给每份时间线载荷盖一个单调版本号（见
     * `AppState::timeline_payload`）。前端据此判断「这份快照比我手上那份新吗」，
     * 而不是判断「这份快照是不是我最近一次请求的回包」。旧做法（单槽
     * `_latestEditRequestId`）把**请求身份**当成**状态新旧**，代价是不同动作
     * 互相作废：分割的回包会被随后一个改音量的回包挤掉，用户看到「切了但没切」。
     *
     * `-1` = 还没落地过任何带版本号的载荷（旧后端 / 插件宿主快照），此时
     * 仲裁回落到单槽 requestId 的兼容分支。
     */
    timelineRevision: number;

    /**
     * 手势会话深度（可嵌套）。> 0 时到达的时间线快照**不落地**，只保留最新一份
     * 到 `_deferredSnapshot`，等深度归零时落地一次。见 `features/session/gestureSession.ts`。
     */
    _gestureDepth: number;

    /** 当前手势的种类（诊断用；深度为 0 时为 null）。 */
    _gestureKind: GestureKind | null;

    /** 手势开始时的 `timelineRevision`（诊断用）。 */
    _gestureBaseRevision: number;

    /** 手势期间被推迟的最新一份快照（深度归零时落地一次后清空）。 */
    _deferredSnapshot: DeferredSnapshot | null;

    /**
     * 当前手势会话开启的墙钟时刻（ms）；0 = 没有会话。
     *
     * 【为什么它必须进 store】会话深度只能靠一次**成功执行完**的 reducer 递减。
     * 任何一次抛异常都会把深度永久留在 1，而"永远为 1"= 所有后端快照被无限推迟、
     * 时间轴冻死。有了这个时间戳，下一份载荷到达时就能判定"这个会话已经死了"
     * 并强制收尾（见 `expireStaleGesture`）。
     */
    _gestureOpenedAtMs: number;

    /** 上一次手势会话是被谁中止的（`null` = 正常结束 / 从未中止）。诊断用。 */
    _gestureAbortReason: string | null;

    /**
     * 最近一次**编辑类**请求的 requestId（setClipState / bulk / move 族）。
     * 编辑 thunk 的 fulfilled 会 force-apply 后端全量快照；多选批量等场景
     * 若旧请求的响应迟到（或后端返回中间状态），会覆盖更新的乐观状态、
     * 造成"闪回原状 / 部分 Clip 还原"。pending 记录、fulfilled 比对，
     * 过期响应直接丢弃 —— 最新一次编辑的响应（含此前所有已提交变更）
     * 总是最后一个生效，撤/重做等权威操作不受影响。
     */
    _latestEditRequestId: string | null;

    /**
     * 传输层纪元（单调递增）。播放头所有权在 播放/暂停/停止/seek 之间
     * 交接的瞬间递增；30Hz 播放轮询在派发时携带当时的纪元，fulfilled 时
     * 与当前纪元比对，不一致的响应（跨传输操作的迟到/乱序快照）直接丢弃。
     *
     * 背景：后端预渲染（ONNX 推理）会令 IPC 往返延迟至数十～数百毫秒，
     * 停止→播放的间隙采样（引擎已归零 base/position）或停止前的播放采样
     * 迟到后按旧语义应用，会把 isPlaying 复活/掐灭并把光标改写成 0 或旧
     * 播放位置 —— 即反复播放/暂停/停止时播放光标跳变的主要根源。与
     * `_latestHistoryOpRequestId` / seekPlayhead 的乱序防护同理。
     */
    _transportEpoch: number;

    /**
     * 最近一次 stop/pause 命令**开始瞬间**的真实播放状态（由
     * `stopAudioPlayback.pending` 在乐观置 false 之前捕获）。
     * `stopAudioPlayback` thunk 据此判定 wasPlaying（Stop 是否恢复锚点），
     * 避免任何基于 playhead/anchor 差值的误判恢复（跳变）。
     */
    _stopInterruptedPlayback: boolean;
}
