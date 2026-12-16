/**
 * useTimelineDragDrop — Tauri 原生拖放 + 文件浏览器面板自定义拖拽
 *
 * 从 TimelinePanel.tsx 拆分而来，负责：
 * - Tauri onDragDropEvent（enter / over / leave / drop）
 * - hifi-file-drag 自定义事件（文件浏览器面板）
 * - tauriDraggedPathRef / tauriLastDropPathRef / tauriDropHandledAtRef 管理
 *
 * 【视口来源必须模式无关】
 * 落点换算需要「容器矩形 + 横向滚动量」。旧实现直接读原生 scroller，但渲染内核
 * 模式下旧容器不挂载（`scrollRef.current === null`），会让**所有**拖入路径静默
 * 失效（落点回退到播放头、预览消失）。因此本 hook 只接受
 * `TimelineViewportAccess`，由它内部区分「原生 scroller / 内核自绘滚动」。
 */
import { createDebugLogger } from "../../../../utils/debugLog";
import { isHostControlledError, loadStandaloneWindowApi } from "../../../../services/hostWindow";
import { tauriDragPositionToClient } from "../../../../utils/tauriDragPosition";
import { useEffect, useLayoutEffect, useRef } from "react";
import type { AppDispatch } from "../../../../app/store";
import type { RootState } from "../../../../app/store";
import {
    importAudioAtPosition,
    importMultipleAudioAtPosition,
} from "../../../../features/session/sessionSlice";
import { emitExternalFileAction } from "../../../../features/session/projectOpenEvents";
import { emitFolderImportRequest } from "../../../../features/fileBrowser/folderImportEvents";
import { rootIndexAtDrop } from "../../../../features/session/trackUtils";
import { fileBrowserApi } from "../../../../services/api";
import { detectExternalPathAction, isAcceptedDropPath, partitionDroppedPaths } from "../";
import {
    resolveDropRegion,
    resolveDropTarget,
    type DropRect,
    type DropTarget,
} from "../../../../features/timeline/dropRegion";
import {
    MIDI_DROP_PREVIEW_FALLBACK_SEC,
    readDropPreviewDuration,
    type DropPreviewDurationKind,
} from "../../../../features/timeline/dropPreviewDuration";
import { SNAP_HIGHLIGHT_GROUP, clearSnapHighlights } from "../../../../utils/snapHighlight";
import type { SnapTimelineFn } from "./useTimelineState";
import type { TimelineViewportAccess } from "./timelineViewportAccess";

/**
 * 末轨行内「进入新建轨道」的纵向阈值。
 *
 * 1.0 = 只有越过末轨底边才进入幽灵行。此前取 0.75 会在末轨下部留出一条
 * "看起来还在末轨、实际不落到任何轨道"的无效带——用户松手后被新建了空轨。
 */
const LAST_ROW_NEW_TRACK_FRACTION = 1;

/** 时间轴拖入伪影（ghost）的会话状态。 */
export type TimelineDropPreview = {
    path: string;
    fileName: string;
    trackId: string | null;
    startSec: number;
    durationSec: number;
};

export interface UseTimelineDragDropArgs {
    dispatch: AppDispatch;
    /**
     * 模式无关的视口访问器（原生 scroller 或渲染内核）。
     *
     * 必须**引用稳定**（面板用 ref / useMemo 构造）：本 hook 的事件监听只在挂载
     * 时注册一次，监听回调内现读 ref，不依赖该对象的身份变化。
     */
    viewport: TimelineViewportAccess;
    sessionRef: React.MutableRefObject<RootState["session"]>;
    pxPerSecRef: React.MutableRefObject<number>;
    rowHeightRef: React.MutableRefObject<number>;
    dropPreviewRef: React.MutableRefObject<HTMLDivElement | null>;
    pendingDropDurationPathRef: React.MutableRefObject<string | null>;
    beatFromClientX: (clientX: number, bounds: DOMRect, xScroll: number) => number;
    /** 吸附引擎入口（媒体项目对象）。 */
    snapTimeline?: SnapTimelineFn;
    trackIdFromClientY: (clientY: number) => string | null;
    /** 拖放专用：轨道下方返回 null（新建轨道），不会混同「第一轨」。 */
    dropTrackIdFromClientY?: (clientY: number) => string | null;
    /** 拖放专用：轨道下标；`tracks.length` 表示新建轨道哨兵行。 */
    dropTrackIndexFromClientY?: (clientY: number) => number;
    /** 拖放专用：目标行内纵向比例（末行下半行判新轨用）。 */
    dropRowFractionFromClientY?: (clientY: number) => number;
    rowTopForTrackId: (trackId: string | null) => number;
    setDropPreview: React.Dispatch<React.SetStateAction<TimelineDropPreview | null>>;
    /**
     * 当前拖入伪影状态（与 `setDropPreview` 同源）。
     *
     * 事件处理器需要读取"上一份"伪影来决定是否新建对象；而在
     * `setDropPreview` 的 updater 里做 DOM 写入 / 启动探测都是副作用
     * （StrictMode 会执行两次，且 updater 必须是纯函数）。这里把状态作为
     * 输入传入，hook 内部用 ref 同步镜像（见 `writeDropPreview`），事件
     * 处理器就能在 updater 之外完成全部副作用。
     */
    dropPreview?: TimelineDropPreview | null;
    /** 探测伪影宽度（音频走媒体探针，MIDI 走摘要命令）。 */
    ensureDropPreviewDuration: (path: string, kind?: DropPreviewDurationKind) => void;
    getDropPreviewWidthPx: (durationSec: number) => number;
    setImportModeMenu: React.Dispatch<
        React.SetStateAction<{
            x: number;
            y: number;
            audioPaths: string[];
            trackId: string | null;
            startSec: number;
        } | null>
    >;
    /**
     * 工程文件（hshp/hsp）拖放时的「打开工程 / 导入工程」操作菜单。
     */
    setProjectActionMenu?: React.Dispatch<
        React.SetStateAction<{ x: number; y: number; path: string } | null>
    >;
    pxPerSec: number;
    rowHeight: number;
    /**
     * 轨道头列的宽度（CSS px）。
     *
     * 【为什么需要它】轨道头是**拖放接收者之一**（落点 = 播放头，见
     * `features/timeline/dropRegion`）。原生通道只给一个指针位置，而视口矩形
     * 从轨道头右缘开始 —— 少了这个宽度，落在轨道头上的文件会被判成"谁的都不是"，
     * 于是拖到轨道头什么都不发生（S-10）。
     */
    dropHeaderWidthPx?: number;
    /** MIDI 文件拖放回调（用于创建 MIDI clip） */
    onMidiDrop?: (payload: { midiPath: string; trackId: string | null; startSec: number }) => void;
}

export interface UseTimelineDragDropResult {
    tauriDraggedPathRef: React.MutableRefObject<string | null>;
    tauriLastDropPathRef: React.MutableRefObject<string | null>;
    tauriDropHandledAtRef: React.MutableRefObject<number>;
}

export function useTimelineDragDrop(args: UseTimelineDragDropArgs): UseTimelineDragDropResult {
    const {
        dispatch,
        viewport,
        sessionRef,
        pxPerSecRef,
        dropPreviewRef,
        beatFromClientX,
        snapTimeline,
        trackIdFromClientY,
        dropTrackIdFromClientY,
        dropTrackIndexFromClientY,
        dropRowFractionFromClientY,
        rowTopForTrackId,
        setDropPreview,
        dropPreview,
        ensureDropPreviewDuration,
        getDropPreviewWidthPx,
        setImportModeMenu,
        setProjectActionMenu,
        // `pxPerSec` 在 args 里保留供调用方传参；本 hook 的缩放一律读
        // `pxPerSecRef`（见下方两个监听的 ref 镜像），避免监听随缩放重注册。
        rowHeight,
        dropHeaderWidthPx = 0,
        onMidiDrop,
    } = args;

    const tauriDraggedPathRef = useRef<string | null>(null);
    const tauriLastDropPathRef = useRef<string | null>(null);
    const tauriDropHandledAtRef = useRef<number>(0);
    const previewPositionRef = useRef<{
        path: string;
        trackId: string | null;
        startSec: number;
    } | null>(null);

    /**
     * 拖入伪影状态的同步镜像。
     *
     * 【为什么需要】事件监听只注册一次，且高频 move 事件之间 React 尚未
     * 提交；若直接读 props 会看到旧值，而把 DOM 写入 / 时长探测塞进
     * `setDropPreview(prev => …)` 的 updater 又违反纯函数约束（StrictMode
     * 下会重复执行）。本 ref 在每次写入时**同步**更新，渲染后再与 props
     * 对齐，事件处理器因此总能拿到最新一份且无需副作用 updater。
     */
    const dropPreviewStateRef = useRef<TimelineDropPreview | null>(dropPreview ?? null);
    useEffect(() => {
        dropPreviewStateRef.current = dropPreview ?? null;
    }, [dropPreview]);

    const writeDropPreview = (next: TimelineDropPreview | null) => {
        dropPreviewStateRef.current = next;
        setDropPreview(next);
    };

    /*
     * 原生拖放监听只在挂载时注册一次（它订阅的是异步 IPC 事件源）。
     *
     * 【为什么这里必须多一层 ref】`trackIdFromClientY` / `rowTopForTrackId` /
     * `beatFromClientX` 都是面板在 render 期重建的闭包，捕获了当时的行高与缩放。
     * 把它们放进 effect 依赖会让监听反复重注册；不放进依赖则监听永远用**首次
     * 挂载时**的几何——用户调整行高 / 缩放后，拖入预览停在 A 轨，松手却按旧
     * 行高算到 B 轨（常见表现是"文件跑到最上面那条轨道"）。
     *
     * 事件回调只经这组 ref 读最新函数；ref 的写发生在每次 render 期，成本为常数。
     */
    const geometryRef = useRef({
        beatFromClientX,
        rowHeight,
        rowTopForTrackId,
        trackIdFromClientY,
        dropTrackIdFromClientY,
        dropTrackIndexFromClientY,
        dropRowFractionFromClientY,
        dropHeaderWidthPx,
    });
    geometryRef.current = {
        beatFromClientX,
        rowHeight,
        rowTopForTrackId,
        trackIdFromClientY,
        dropTrackIdFromClientY,
        dropTrackIndexFromClientY,
        dropRowFractionFromClientY,
        dropHeaderWidthPx,
    };

    const applyPreviewPosition = () => {
        const position = previewPositionRef.current;
        const element = dropPreviewRef.current;
        if (!position || !element) return;
        element.style.left = `${Math.max(0, position.startSec * pxPerSecRef.current)}px`;
        element.style.top = `${geometryRef.current.rowTopForTrackId(position.trackId) + 8}px`;
    };
    // Moves remain outside React's state queue. A batched cross-track update or
    // duration response can commit an older startSec; restore the latest pointer
    // position after that commit, before paint, without rendering per pointermove.
    useLayoutEffect(applyPreviewPosition);

    /**
     * 一次拖放的**接收者**与**落点**（I26）。
     *
     * 【为什么两条通道都调它】原生通道与文件浏览器面板的拖拽各有一份"是不是落在
     * 时间轴上"的判据，而它们与参数编辑器的那一份互不相干 —— 同一个 .mid 会被两个
     * 监听各接一次。判据收敛到 `resolveDropRegion` 之后，接收者由位置唯一决定。
     *
     * 【为什么轨道头的矩形是"视口左边那一条"】轨道头紧贴视口左缘、与视口同高，
     * 而原生通道只给一个指针位置。宽度由面板注入（`dropHeaderWidthPx`）。
     */
    function dropTargetAt(args: {
        readonly clientX: number;
        readonly clientY: number;
        readonly bounds: DOMRect | null;
        readonly headerWidthPx: number;
        readonly trackIdAt: (clientY: number) => string | null;
        readonly snap: (sec: number, trackId: string | null) => number;
    }): {
        readonly region: ReturnType<typeof resolveDropRegion>;
        readonly target: DropTarget | null;
    } {
        const view = args.bounds;
        if (!view) return { region: null, target: null };
        const header: DropRect | null =
            args.headerWidthPx > 0
                ? {
                      left: view.left - args.headerWidthPx,
                      right: view.left,
                      top: view.top,
                      bottom: view.bottom,
                  }
                : null;
        const region = resolveDropRegion({
            point: { x: args.clientX, y: args.clientY },
            timelineView: view,
            timelineHeader: header,
            paramEditor: null,
        });
        const target = resolveDropTarget({
            region,
            clientX: args.clientX,
            clientY: args.clientY,
            viewRect: view,
            scrollLeftPx: viewport.getScrollLeft(),
            pxPerSec: pxPerSecRef.current,
            playheadSec: sessionRef.current.playheadSec ?? 0,
            trackIdAt: args.trackIdAt,
            snap: args.snap,
        });
        return { region, target };
    }

    /*
     * 与 geometryRef 同一取舍，覆盖**回调**面：Tauri 拖放监听只在挂载时注册一次，
     * 而 `onMidiDrop` / `setProjectActionMenu` / `setImportModeMenu` 是面板在
     * render 期重建的内联闭包。直接捕获会让 drop 永远调用首次挂载时的那一份；
     * 一旦这些回调将来读 React 状态，用户就会看到过期行为。事件只经 ref 读最新值。
     */
    const callbacksRef = useRef({
        onMidiDrop,
        setProjectActionMenu,
        setImportModeMenu,
    });
    // 写在 effect 里（与 useNonPassiveWheel 的 handlerRef 同款）：渲染期直接写 ref
    // 会被 react-hooks/refs 判为违规，而这里不需要"本次提交的最新值"那种
    // 渲染期同步语义 —— 监听在下方 effect 里注册，两者同一次 commit 内按声明
    // 顺序执行，注册时 ref 已是最新值。
    useEffect(() => {
        callbacksRef.current = {
            onMidiDrop,
            setProjectActionMenu,
            setImportModeMenu,
        };
    });

    // ── Tauri 原生拖放 ───────────────────────────────────────
    useEffect(() => {
        let disposed = false;
        let unlisten: null | (() => void) = null;

        const dndLog = createDebugLogger("dnd");

        async function setup() {
            try {
                const mod = await loadStandaloneWindowApi();
                const win = mod.getCurrentWindow();

                dndLog.log("[dnd] attaching tauri drag-drop listener");

                type TauriDragDropPayload = {
                    type?: string;
                    event?: string;
                    paths?: string[];
                    position?: { x?: number; y?: number };
                    pos?: { x?: number; y?: number };
                    cursorPosition?: { x?: number; y?: number };
                };

                type TauriDragDropEvent = { payload?: TauriDragDropPayload } | TauriDragDropPayload;

                unlisten = await win.onDragDropEvent(async (event: TauriDragDropEvent) => {
                    if (disposed) return;
                    const {
                        dropTrackIdFromClientY: dropTrackAt,
                        dropTrackIndexFromClientY: dropTrackIndex,
                        dropRowFractionFromClientY: dropRowFraction,
                        rowTopForTrackId: rowTopFor,
                        trackIdFromClientY: trackAt,
                        dropHeaderWidthPx: dropHeaderWidth,
                    } = geometryRef.current;
                    const payload = ("payload" in event ? event.payload : event) as
                        TauriDragDropPayload | undefined;
                    const type = String(payload?.type ?? payload?.event ?? "");
                    const paths: string[] = Array.isArray(payload?.paths) ? payload.paths : [];

                    dndLog.log("[dnd] tauri event", {
                        type,
                        pathsCount: paths.length,
                        hasPosition: Boolean(
                            payload?.position ?? payload?.pos ?? payload?.cursorPosition,
                        ),
                    });

                    const bounds = viewport.getRect();
                    const pos = (payload?.position ?? payload?.pos ?? payload?.cursorPosition) as
                        { x?: number; y?: number } | undefined;
                    const { clientX, clientY } = tauriDragPositionToClient(pos);
                    const fallbackBeat = sessionRef.current.playheadSec ?? 0;
                    const rawDropTrackId =
                        clientY !== undefined ? (dropTrackAt ?? trackAt)(clientY) : null;
                    /*
                     * 拖放落点与「普通左键命中的轨道」用的是两套越界语义：
                     * 后者对轨道下方返回 null，前者需要 `tracks.length` 才能把
                     * 预览画在幽灵行、并让导入落到新轨。这里取不到专用解析器时
                     * （旧测试 / 旧调用方）才退回原函数。
                     */
                    const dropTrackIndexValue =
                        clientY !== undefined && dropTrackIndex !== undefined
                            ? dropTrackIndex(clientY)
                            : null;
                    const dropTrackId =
                        dropTrackIndexValue !== null &&
                        (dropTrackIndexValue > sessionRef.current.tracks.length ||
                            (dropTrackIndexValue === sessionRef.current.tracks.length &&
                                (dropRowFraction?.(clientY ?? 0) ?? 0) >=
                                    LAST_ROW_NEW_TRACK_FRACTION))
                            ? null
                            : rawDropTrackId;
                    const trackId = dropTrackId;
                    /* 落点吸附：与时间轴拖动同一条网格（预览左缘即被吸附边）。 */
                    const snapDropBeat = (sec: number, atTrackId: string | null) =>
                        snapTimeline && sessionRef.current.timelineSnap.enabled
                            ? snapTimeline(sec, "clip", {
                                  anchorTrackId: atTrackId,
                                  originSec: sec,
                                  highlight: { sources: [{ trackId: atTrackId }] },
                              })
                            : sec;
                    /*
                     * 接收者由位置决定（I26）。三条分支：
                     * - 位置未知（平台不报坐标）⇒ 沿用历史行为，落到时间轴；
                     * - 落在视口或轨道头上 ⇒ 用 `resolveDropTarget` 给出的落点；
                     * - 落在别处（参数编辑器 / 面板外）⇒ **不是我的**，预览清掉、drop 不处理。
                     */
                    const hasPosition = clientX !== undefined && clientY !== undefined;
                    const regionPlan =
                        hasPosition && bounds
                            ? dropTargetAt({
                                  clientX,
                                  clientY,
                                  bounds,
                                  headerWidthPx: dropHeaderWidth,
                                  trackIdAt: () => dropTrackId,
                                  snap: snapDropBeat,
                              })
                            : null;
                    const outsideTimeline = regionPlan !== null && regionPlan.target === null;
                    const beat = regionPlan?.target?.startSec ?? fallbackBeat;

                    const primaryPath = paths.length > 0 ? paths[0] : null;

                    // 改用 $O(1)$ 零内存分配的切片
                    function fileNameFromPath(p: string) {
                        const slashIdx = Math.max(p.lastIndexOf("/"), p.lastIndexOf("\\"));
                        return slashIdx >= 0 ? p.substring(slashIdx + 1) : p;
                    }

                    if (type === "enter" || type === "over") {
                        if (primaryPath) {
                            tauriDraggedPathRef.current = primaryPath;
                            /*
                             * MIDI 也要探：伪影的宽度就是素材跨度。旧实现给 MIDI 一个
                             * 字面量 2 秒（注释写的是"不需要预加载时长"）—— 那是把
                             * "不需要解码"当成了"不需要知道长度"。
                             */
                            const primaryAction = detectExternalPathAction(primaryPath);
                            if (primaryAction === "importAudio") {
                                ensureDropPreviewDuration(primaryPath, "importAudio");
                            } else if (primaryAction === "importMidi") {
                                ensureDropPreviewDuration(primaryPath, "importMidi");
                            }
                        }
                        /*
                         * 指针不在时间轴上（参数编辑器 / 面板外）⇒ 预览必须消失。
                         * 旧实现只看"有没有路径"，于是拖到参数编辑器上时时间轴仍然
                         * 画着一条落点预览 —— 用户以为文件会落在那里。
                         */
                        if (outsideTimeline) {
                            previewPositionRef.current = null;
                            writeDropPreview(null);
                            clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
                            return;
                        }
                        /*
                         * 副作用（DOM 直写、时长探测、文件名提取）全部放在
                         * updater 之外：updater 只允许做纯状态计算。`prev`
                         * 取自同步镜像 ref —— 高频 move 事件之间 React 可能
                         * 尚未提交，读 props 会过期。
                         */
                        const prev = dropPreviewStateRef.current;
                        const path =
                            primaryPath ?? tauriDraggedPathRef.current ?? prev?.path ?? null;
                        if (!path) return;
                        // 准入判据：只接受媒体 / 工程（含 -bak）/ 外部工程 / MIDI。
                        // 未知扩展名不再显示预览（此前它会一路穿透到音频导入分支）。
                        if (!isAcceptedDropPath(path)) {
                            previewPositionRef.current = null;
                            writeDropPreview(null);
                            return;
                        }
                        const action = detectExternalPathAction(path);
                        if (action !== "importAudio" && action !== "importMidi") {
                            previewPositionRef.current = null;
                            writeDropPreview(null);
                            return;
                        }

                        previewPositionRef.current = { path, trackId, startSec: beat };
                        applyPreviewPosition();
                        if (prev && dropPreviewRef.current) {
                            dropPreviewRef.current.style.left = `${Math.max(0, beat * pxPerSecRef.current)}px`;
                            dropPreviewRef.current.style.top = `${rowTopFor(trackId) + 8}px`;
                            dropPreviewRef.current.style.width = `${getDropPreviewWidthPx(prev.durationSec)}px`;
                        }

                        if (!prev || prev.trackId !== trackId || prev.path !== path) {
                            // 仅仅在真正需要更新对象时，才执行提取文件名的操作
                            writeDropPreview({
                                path,
                                fileName:
                                    prev?.path === path ? prev.fileName : fileNameFromPath(path),
                                trackId,
                                startSec: beat,
                                /*
                                 * 伪影宽度 = 素材的真实跨度。MIDI 走摘要命令
                                 * （`read_midi_file_summary`），探到之前先用占位宽度：
                                 * 写死 2 秒会让 8 秒的素材在松手时"突然变长"。
                                 */
                                durationSec:
                                    action === "importMidi"
                                        ? (readDropPreviewDuration(path) ??
                                          MIDI_DROP_PREVIEW_FALLBACK_SEC)
                                        : (prev?.durationSec ?? 0),
                            });
                        }
                        return;
                    }

                    if (type === "leave") {
                        previewPositionRef.current = null;
                        tauriDraggedPathRef.current = null;
                        writeDropPreview(null);
                        clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
                        return;
                    }

                    if (type === "drop") {
                        // Claim the native drop before statPaths yields. DOM drop can
                        // arrive during that await and must not import a second clip.
                        tauriDropHandledAtRef.current = Date.now();
                        previewPositionRef.current = null;
                        clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
                        /*
                         * 落在别人身上 ⇒ 什么都不做。这是 I26 的核心：参数编辑器的
                         * 监听与这里会收到**同一个**原生事件，两边都"尽力而为"的结果
                         * 是一个 .mid 被导入两次（一次成片段、一次成音高曲线）。
                         */
                        if (outsideTimeline) {
                            writeDropPreview(null);
                            return;
                        }
                        if (primaryPath) {
                            tauriDraggedPathRef.current = primaryPath;
                            tauriLastDropPathRef.current = primaryPath;
                        }
                        if (primaryPath) {
                            const dropAction = detectExternalPathAction(primaryPath);
                            if (dropAction === "importAudio") {
                                ensureDropPreviewDuration(primaryPath, "importAudio");
                            } else if (dropAction === "importMidi") {
                                ensureDropPreviewDuration(primaryPath, "importMidi");
                            }
                        }
                        writeDropPreview(null);

                        // ── 统一准入 + 分类（缺陷修复点）──────────────────────
                        // 此前：只对"已知的非音频种类"特殊处理，**未知扩展名穿透**到
                        // 音频导入默认分支；多文件更是把全部路径无差别转发，MIDI /
                        // 工程 / 无关文件都被当成 Clip 导入。
                        // 现在：先按 `partitionDroppedPaths` 分类，只放行白名单内的
                        // 类型（媒体 / 工程含 -bak / 外部工程 / MIDI / 目录），其余整体丢弃。
                        //
                        // 目录类型只能问文件系统：路径字符串看不出它是不是目录。一次
                        // 批量查询，拖入 20 项也只发一次 IPC。查询失败按"都不是目录"
                        // 处理 —— 与改动前的行为一致，不会凭空建轨道。
                        let directories: ReadonlySet<string> = new Set<string>();
                        try {
                            const stats = await fileBrowserApi.statPaths(paths);
                            directories = new Set(
                                stats.filter((stat) => stat.isDir).map((stat) => stat.path),
                            );
                        } catch {
                            /* 见上：降级为"没有目录" */
                        }
                        const partition = partitionDroppedPaths(paths, { directories });
                        if (partition.rejectedPaths.length > 0) {
                            dndLog.info(
                                "[dnd] rejected the drop (type not in the accepted allowlist):",
                                partition.rejectedPaths,
                            );
                        }

                        // 工程文件优先：一次拖放只打开一个（打开会替换当前会话）。
                        if (partition.projectPath !== null) {
                            tauriDropHandledAtRef.current = Date.now();
                            tauriDraggedPathRef.current = null;
                            tauriLastDropPathRef.current = null;
                            const kind = detectExternalPathAction(partition.projectPath);
                            if (
                                kind !== null &&
                                kind !== "importAudio" &&
                                kind !== "importMidi" &&
                                kind !== "importFolder"
                            ) {
                                emitExternalFileAction(kind, partition.projectPath);
                            }
                            return;
                        }

                        // 目录：展开成媒体文件后按所选模式导入。选项对话框与默认值的
                        // 决定权在 `FolderImportHost`（只有一个对话框状态）。
                        // 目录里的散文件（同时拖入的媒体文件）一并交给它，避免
                        // "目录进对话框、文件走另一条路"这种分叉。
                        if (partition.folderPaths.length > 0) {
                            tauriDropHandledAtRef.current = Date.now();
                            tauriDraggedPathRef.current = null;
                            tauriLastDropPathRef.current = null;
                            writeDropPreview(null);
                            emitFolderImportRequest({
                                dirs: [...partition.folderPaths],
                                looseFiles: [...partition.mediaPaths],
                                trackId,
                                startSec: beat,
                                insertIndex: rootIndexAtDrop(sessionRef.current.tracks, trackId),
                            });
                            clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
                            return;
                        }

                        const midiPath = partition.midiPaths[0] ?? null;
                        if (midiPath !== null) {
                            tauriDropHandledAtRef.current = Date.now();
                            tauriDraggedPathRef.current = null;
                            tauriLastDropPathRef.current = null;
                            writeDropPreview(null);
                            /*
                             * 落点在时间轴之外（参数编辑器 / 面板外）⇒ 留给对应的接收者。
                             * 这里曾经又写了一遍矩形包含判断（第五份），于是"拖到参数
                             * 编辑器"既开音高曲线导入、又建了一个 MIDI 片段。
                             */
                            if (!outsideTimeline) {
                                callbacksRef.current.onMidiDrop?.({
                                    midiPath,
                                    trackId,
                                    startSec: beat,
                                });
                            }
                            return;
                        }

                        // 媒体文件：多个时按 "across-time" 依次铺开，单个走单文件导入。
                        if (partition.mediaPaths.length > 1) {
                            tauriDropHandledAtRef.current = Date.now();
                            tauriDraggedPathRef.current = null;
                            tauriLastDropPathRef.current = null;

                            void dispatch(
                                importMultipleAudioAtPosition({
                                    audioPaths: [...partition.mediaPaths],
                                    mode: "across-time",
                                    trackId,
                                    startSec: beat,
                                }),
                            );

                            return;
                        }

                        // 单文件媒体：优先用准入判据通过的那一个（而不是无条件的
                        // `primaryPath`——它可能就是已被拒绝的文件）。
                        const resolvedPath = partition.mediaPaths[0] ?? null;
                        if (resolvedPath !== null) {
                            tauriDropHandledAtRef.current = Date.now();
                            tauriDraggedPathRef.current = null;
                            tauriLastDropPathRef.current = null;
                            void dispatch(
                                importAudioAtPosition({
                                    audioPath: resolvedPath,
                                    trackId,
                                    startSec: beat,
                                }),
                            );
                            return;
                        }

                        // 没有任何可接受的路径：明确吞掉本次 drop（不建 Clip），并
                        // 标记已处理以免外层 HTML5 兜底再试着导入同一个文件。
                        tauriDropHandledAtRef.current = Date.now();
                        tauriDraggedPathRef.current = null;
                        tauriLastDropPathRef.current = null;
                    }
                });

                if (disposed && unlisten) {
                    unlisten();
                }
            } catch (err) {
                // 插件形态下 `loadStandaloneWindowApi` 一定会拒绝（宿主拥有窗口），
                // 而那不是失败：静默返回，HTML5 拖放照常工作。判据是码，不是文案。
                if (isHostControlledError(err)) return;
                dndLog.warn("Failed to attach Tauri drag-drop listener", err);
            }
        }

        void setup();

        return () => {
            disposed = true;
            if (unlisten) unlisten();
        };
        // The helper functions intentionally read refs to avoid re-registering the
        // native drag-drop listener on every render.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [dispatch, snapTimeline]);

    // ── 文件浏览器面板的自定义拖拽事件 ───────────────────────
    const snapDropBeat = (rawBeat: number, trackId: string | null) => {
        if (snapTimeline && sessionRef.current.timelineSnap.enabled) {
            return snapTimeline(rawBeat, "clip", {
                anchorTrackId: trackId,
                originSec: rawBeat,
                // drop 预览左缘即被吸附边（无 clipId，行级高亮）。
                highlight: { sources: [{ trackId }] },
            });
        }
        clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
        return rawBeat;
    };

    useEffect(() => {
        function onHifiFileDrag(e: Event) {
            const detail = (e as CustomEvent).detail as {
                type: string;
                filePath: string;
                fileName: string;
                clientX: number;
                clientY: number;
                durationSec: number;
                filePaths: string[];
                isRightDrag: boolean;
                /**
                 * 本次拖拽里**是目录**的路径（面板拖拽时类型已知，无需再问文件系统）。
                 *
                 * 【为什么不在拖拽开始时 stat】面板手里就有 `FileEntry.isDir`，而
                 * 拖拽移动每几毫秒就发一次事件 —— 在这里 stat 等于把 I/O 放进热路径。
                 */
                dirPaths?: string[];
            };
            if (!detail) return;

            const {
                dropRowFractionFromClientY: dropRowFraction,
                dropTrackIdFromClientY: dropTrackAt,
                dropTrackIndexFromClientY: dropTrackIndex,
                rowTopForTrackId: rowTopFor,
                trackIdFromClientY: trackAt,
                dropHeaderWidthPx: dropHeaderWidth,
            } = geometryRef.current;
            const bounds = viewport.getRect();

            const resolveDropTrack = (clientY: number): string | null => {
                if (dropTrackAt === undefined || dropTrackIndex === undefined) {
                    return trackAt(clientY);
                }
                const index = dropTrackIndex(clientY);
                const inLastRowBelowNewTrackThreshold =
                    index === sessionRef.current.tracks.length &&
                    (dropRowFraction?.(clientY) ?? 0) < LAST_ROW_NEW_TRACK_FRACTION;
                if (index >= sessionRef.current.tracks.length && !inLastRowBelowNewTrackThreshold) {
                    return null;
                }
                return dropTrackAt(clientY);
            };

            /*
             * 接收者由位置决定（I26）：与原生通道**同一个**判据，因此两处不可能
             * 对"这一次拖放是谁的"给出不同答案。轨道头也在这里被接住（落点 =
             * 播放头）。
             */
            const regionPlan =
                bounds !== null
                    ? dropTargetAt({
                          clientX: detail.clientX,
                          clientY: detail.clientY,
                          bounds,
                          headerWidthPx: dropHeaderWidth,
                          trackIdAt: resolveDropTrack,
                          snap: snapDropBeat,
                      })
                    : null;
            const isOverTimeline = regionPlan?.target != null;

            // 异步获取到音频时长后仅更新 ghost 宽度
            if (detail.type === "duration") {
                const prev = dropPreviewStateRef.current;
                if (prev && prev.path === detail.filePath) {
                    const nextDuration = Number(detail.durationSec) || 0;
                    if (dropPreviewRef.current) {
                        dropPreviewRef.current.style.width = `${getDropPreviewWidthPx(nextDuration)}px`;
                    }
                    writeDropPreview({ ...prev, durationSec: detail.durationSec });
                }
                return;
            }

            // 移动时的 DOM 直通与重绘拦截
            if (detail.type === "move" || detail.type === "start") {
                if (isOverTimeline) {
                    // 落点与轨道都来自同一个判据（`dropTargetAt`），不再各算一遍。
                    const trackId = regionPlan!.target!.trackId;
                    const beat = regionPlan!.target!.startSec;
                    const path = detail.filePath;
                    const fileName = detail.fileName;

                    const moveAction = detectExternalPathAction(path);
                    if (moveAction !== "importAudio" && moveAction !== "importMidi") {
                        // 非媒体文件不产生 drop 预览：snapDropBeat 已发布过吸附
                        // 高亮，这里必须清除，否则悬停期间的高亮会残留。
                        previewPositionRef.current = null;
                        writeDropPreview(null);
                        clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
                        return;
                    }

                    previewPositionRef.current = { path, trackId, startSec: beat };
                    applyPreviewPosition();
                    const prev = dropPreviewStateRef.current;
                    if (prev && dropPreviewRef.current) {
                        dropPreviewRef.current.style.left = `${Math.max(0, beat * pxPerSecRef.current)}px`;
                        dropPreviewRef.current.style.top = `${rowTopFor(trackId) + 8}px`;
                        dropPreviewRef.current.style.width = `${getDropPreviewWidthPx(prev.durationSec)}px`;
                    }
                    if (!prev || prev.trackId !== trackId || prev.path !== path) {
                        const moveKind =
                            moveAction === "importMidi"
                                ? ("importMidi" as const)
                                : ("importAudio" as const);
                        ensureDropPreviewDuration(path, moveKind);
                        writeDropPreview({
                            path,
                            fileName,
                            trackId,
                            startSec: beat,
                            durationSec:
                                prev?.path === path
                                    ? prev.durationSec
                                    : moveKind === "importMidi"
                                      ? (readDropPreviewDuration(path) ??
                                        MIDI_DROP_PREVIEW_FALLBACK_SEC)
                                      : 0,
                        });
                    }
                } else {
                    previewPositionRef.current = null;
                    writeDropPreview(null);
                    clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
                }
                return;
            }

            // 用户中途放弃了这次拖拽（反向键点击打断 / 指针取消）：只做清理，
            // 不执行任何导入。与 `drop` 各走一条直路，不靠 `canceled` 标志在
            // 同一个分支里分叉。
            if (detail.type === "cancel") {
                previewPositionRef.current = null;
                writeDropPreview(null);
                clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
                return;
            }

            if (detail.type === "drop") {
                previewPositionRef.current = null;
                writeDropPreview(null);
                if (isOverTimeline) {
                    // 同上：落点由 `dropTargetAt` 一次算出。
                    const trackId = regionPlan!.target!.trackId;
                    const beat = regionPlan!.target!.startSec;
                    const filePaths: string[] = detail.filePaths;
                    const isMulti = Array.isArray(filePaths) && filePaths.length > 1;
                    const isRightDrag = !!detail.isRightDrag;
                    const filePath = detail.filePath;
                    const actionKind = detectExternalPathAction(filePath);

                    // 右键松开后浏览器会立即触发 contextmenu 事件；若不拦截，
                    // 该事件会被菜单 backdrop 的 onContextMenu 捕获，导致刚
                    // 弹出的菜单立刻被关闭。注册一次性 capturing 拦截器吞掉它。
                    //
                    // 【拦截器绝不能长生】若只靠 contextmenu 事件自我注销，一旦
                    // 本次右键释放没有产生该事件（窗口外释放 / 手势取消 / 平台
                    // 差异），它会滞留并吞掉用户**下一次**任意位置的右键。因此
                    // 额外挂 pointerdown / blur / 超时三条兜底，任一先到即注销
                    // （注销幂等）。
                    let suppressCtxTimer = 0;
                    const cleanupSuppressCtx = () => {
                        window.removeEventListener("contextmenu", suppressCtx, true);
                        window.removeEventListener("pointerdown", cleanupSuppressCtx, true);
                        window.removeEventListener("blur", cleanupSuppressCtx);
                        window.clearTimeout(suppressCtxTimer);
                    };
                    const suppressCtx = (ev: Event) => {
                        ev.preventDefault();
                        ev.stopImmediatePropagation();
                        cleanupSuppressCtx();
                    };
                    const armSuppressCtx = () => {
                        window.addEventListener("contextmenu", suppressCtx, true);
                        window.addEventListener("pointerdown", cleanupSuppressCtx, true);
                        window.addEventListener("blur", cleanupSuppressCtx);
                        suppressCtxTimer = window.setTimeout(cleanupSuppressCtx, 1000);
                    };

                    // 目录：面板拖拽时**类型是已知的**（`dirPaths` 由行的 `isDir` 得来），
                    // 不需要再去问文件系统 —— 这是与系统拖放的关键差别。
                    const dirPaths = new Set(detail.dirPaths ?? []);
                    const folderPaths = filePaths.filter((path) => dirPaths.has(path));
                    if (folderPaths.length > 0) {
                        if (isRightDrag) armSuppressCtx();
                        emitFolderImportRequest({
                            dirs: folderPaths,
                            // 同时拖入的媒体文件一并交给宿主，别让它们走另一条路。
                            looseFiles: filePaths.filter(
                                (path) =>
                                    !dirPaths.has(path) &&
                                    detectExternalPathAction(path) === "importAudio",
                            ),
                            trackId,
                            startSec: beat,
                            insertIndex: rootIndexAtDrop(sessionRef.current.tracks, trackId),
                            fromExplicitRequest: isRightDrag,
                        });
                        clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
                        return;
                    }

                    if (actionKind === "openProject") {
                        // 拖入 HiFiShifter 工程（hshp/hsp）：始终弹出
                        // 「打开工程 / 导入工程」操作菜单，不直接执行打开。
                        armSuppressCtx();
                        callbacksRef.current.setProjectActionMenu?.({
                            x: detail.clientX,
                            y: detail.clientY,
                            path: filePath,
                        });
                        clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
                        return;
                    }

                    if (
                        isRightDrag &&
                        (actionKind === "importAudio" || actionKind === "importMidi")
                    ) {
                        // 右键拖拽媒体文件 → 弹出导入模式菜单
                        // （跨时间添加 / 跨轨道添加 / 作为 Take 添加）。
                        armSuppressCtx();
                        callbacksRef.current.setImportModeMenu({
                            x: detail.clientX,
                            y: detail.clientY,
                            audioPaths: isMulti ? filePaths : [filePath],
                            trackId,
                            startSec: beat,
                        });
                        clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
                        return;
                    }

                    if (isMulti) {
                        callbacksRef.current.setImportModeMenu({
                            x: detail.clientX,
                            y: detail.clientY,
                            audioPaths: filePaths,
                            trackId,
                            startSec: beat,
                        });
                    } else {
                        if (actionKind === "importMidi") {
                            callbacksRef.current.onMidiDrop?.({
                                midiPath: filePath,
                                trackId,
                                startSec: beat,
                            });
                        } else if (
                            actionKind &&
                            actionKind !== "importAudio" &&
                            actionKind !== "importFolder"
                        ) {
                            // rpp / vshp / vsp 工程文件：直接视为对应格式的导入。
                            emitExternalFileAction(actionKind, filePath);
                        } else {
                            void dispatch(
                                importAudioAtPosition({
                                    audioPath: filePath,
                                    trackId,
                                    startSec: beat,
                                }),
                            );
                        }
                    }
                }
                // drop 手势结束：上面的 snapDropBeat 在“导入位置恰好吸附”时会
                // 再次发布吸附竖线高亮（先清除再计算会导致此结果），必须在手势
                // 出口统一清除，否则导入完成后高亮会残留在画面上。
                clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
                return;
            }
        }

        window.addEventListener("hifi-file-drag", onHifiFileDrag);
        return () => {
            window.removeEventListener("hifi-file-drag", onHifiFileDrag);
        };
        // 与上方 Tauri 监听同口径：几何与缩放都经 ref 读最新值，缩放 / 行高变化
        // 不该重注册 DOM 监听（重注册会打断 in-flight drag state）。
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [dispatch, snapTimeline]);

    return {
        tauriDraggedPathRef,
        tauriLastDropPathRef,
        tauriDropHandledAtRef,
    };
}
