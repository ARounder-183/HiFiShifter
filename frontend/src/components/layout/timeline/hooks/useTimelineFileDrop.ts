// 时间轴 DOM 拖入预览与落点导入。拆自 TimelinePanel。
import {
    isPluginMode,
    canImportHostAudio,
    timelineMode,
} from "../../../../services/hostCapabilities";
import { canResolveNativeFiles, getPluginHost } from "../../../../services/pluginHost";
import { notifyPanel } from "../../../../utils/appNoticeBus";
import { translateOutsideReact } from "../../../../i18n/I18nProvider";
import { SNAP_HIGHLIGHT_GROUP, clearSnapHighlights } from "../../../../utils/snapHighlight";
import { isTauriRuntime } from "../../../../services/hostDetect";
import {
    importAudioAtPosition,
    importAudioFileAtPosition,
    importMidiFileObject,
    importMultipleAudioAtPosition,
    importMultipleAudioFilesAtPosition,
} from "../../../../features/session/sessionSlice";
import { emitExternalFileAction } from "../../../../features/session/projectOpenEvents";
import {
    cachedNativeFilePath,
    clearNativeFileResolutionFailures,
    detectExternalPathAction,
    dropFileToken,
    extractLocalFilePath,
    hasFileDrag,
    isAcceptedDropFile,
    isAcceptedDropPath,
    resolveNativeFilePath,
} from "../../timeline";
import type { AppDispatch } from "../../../../app/store";
import React from "react";
import {
    resolveDropRegion,
    resolveDropTarget,
    type DropRect,
} from "../../../../features/timeline/dropRegion";
import { type DropPreviewDurationKind } from "../../../../features/timeline/dropPreviewDuration";

type DropPreview = {
    path: string;
    fileName: string;
    trackId: string | null;
    startSec: number;
    durationSec: number;
    token?: string;
};

type Deps = {
    tauriDraggedPathRef: React.MutableRefObject<string | null>;
    tauriLastDropPathRef: React.MutableRefObject<string | null>;
    tauriDropHandledAtRef: React.MutableRefObject<number>;
    /** 时间轴视口矩形（client 坐标）；没挂载时为 null。 */
    viewRect: () => DropRect | null;
    /** 轨道头列矩形；没挂载时为 null。 */
    headerRect: () => DropRect | null;
    /** 模式无关的水平滚动量（内核模式下 DOM 容器的 scrollLeft 恒为 0）。 */
    scrollLeftPx: () => number;
    pxPerSec: number;
    /**
     * 播放头（秒）—— **读的时候才取**，不是渲染期捕获的常数。
     *
     * 【为什么必须是 getter】面板的会话选集刻意忽略 `playheadSec`（播放时 30 Hz
     * 变化，见 `TIMELINE_VOLATILE_SESSION_KEYS`）：捕获成 prop 的话，这个值会冻结在
     * "上一次因为别的字段变化而重渲染"的那一刻。播放中拖一个 .mid 到轨道头，落点
     * 就成了几秒前的光标位置 —— 而"轨道头 = 在播放头处导入"正是这条通道的定义。
     */
    playheadSec: () => number;
    /** 落点吸附（与拖动同一条网格）。 */
    snapDropStartSec: (sec: number, trackId: string | null) => number;
    resolveTrackIdAtClientY: (clientY: number) => string | null;
    dropPreview: DropPreview | null;
    setDropPreview: React.Dispatch<React.SetStateAction<DropPreview | null>>;
    ensureDropPreviewDuration: (path: string, kind?: DropPreviewDurationKind) => void;
    initialDropPreviewDurationSec: (path: string, kind: DropPreviewDurationKind) => number;
    dispatch: AppDispatch;
    /**
     * 默认路径：**没有对话框**地导入一个 .mid。
     *
     * 【为什么不再先开对话框】旧流程要先选轨道、再选目标、再确认才肯落下一个片段。
     * 一次导入 = 一个撤销步，所以"做错了"有全局撤销；"想改主意"有片段右键菜单里的
     * 角色转换与拆分 —— 都是**事后**动作，不需要在导入前回答（见
     * `features/timeline/midiImport`）。
     */
    onDirectMidiImport: (path: string, trackId: string | null, startSec: number) => void;
};

export function useTimelineFileDrop({
    tauriDraggedPathRef,
    tauriLastDropPathRef,
    tauriDropHandledAtRef,
    viewRect,
    headerRect,
    scrollLeftPx,
    pxPerSec,
    playheadSec,
    snapDropStartSec,
    resolveTrackIdAtClientY,
    dropPreview,
    setDropPreview,
    ensureDropPreviewDuration,
    initialDropPreviewDurationSec,
    dispatch,
    onDirectMidiImport,
}: Deps) {
    /**
     * 这一次拖放的接收者与落点（I26）。
     *
     * 【为什么事件挂在面板根、x 却从视口算】拖到轨道头也是拖到时间轴上（S-10），
     * 而轨道头在视口左侧之外。事件挂在面板根才能同时收到两处；x 必须从**视口**
     * 矩形算，否则面板根的左缘（= 轨道头左缘）会让落点整体偏移一个轨道头宽度。
     */
    const dropTargetAt = (e: { clientX: number; clientY: number }) => {
        const view = viewRect();
        if (!view) return null;
        const region = resolveDropRegion({
            point: { x: e.clientX, y: e.clientY },
            timelineView: view,
            timelineHeader: headerRect(),
            paramEditor: null,
        });
        return resolveDropTarget({
            region,
            clientX: e.clientX,
            clientY: e.clientY,
            viewRect: view,
            scrollLeftPx: scrollLeftPx(),
            pxPerSec,
            playheadSec: playheadSec(),
            trackIdAt: resolveTrackIdAtClientY,
            snap: snapDropStartSec,
        });
    };

    const pluginResolveInvoke = (
        command: string,
        args: Record<string, unknown>,
        files: File[],
    ): Promise<unknown> => {
        const host = getPluginHost();
        if (!host) return Promise.reject(new Error("plugin host unavailable"));
        return host.invoke(command, args, files);
    };

    const notifyAudioImportBlocked = () => {
        notifyPanel(
            translateOutsideReact(
                timelineMode() === "capture"
                    ? "capture_audio_import_blocked"
                    : "plugin_media_import_unavailable",
            ),
            { tone: "danger", holdMs: 0 },
        );
    };

    const importResolvedPath = (
        path: string,
        actionKind: ReturnType<typeof detectExternalPathAction>,
        trackId: string | null,
        startSec: number,
        audioImportBlocked: boolean,
    ) => {
        if (actionKind === "importMidi") {
            onDirectMidiImport(path, trackId, startSec);
            return;
        }
        if (actionKind === "importAudio") {
            if (audioImportBlocked) {
                notifyAudioImportBlocked();
                return;
            }
            void dispatch(importAudioAtPosition({ audioPath: path, trackId, startSec }));
            return;
        }
        if (actionKind && actionKind !== "importFolder") {
            emitExternalFileAction(actionKind, path);
        }
    };

    const handleTimelineDragOver = (e: React.DragEvent<HTMLDivElement>) => {
        const dt = e.dataTransfer;
        const tauriPath = tauriDraggedPathRef.current;
        const files = Array.from(dt?.files ?? []);
        const hasDomFile = files.length > 0;
        const isTauri = isTauriRuntime();
        /*
         * 自定义 MIME 的本地路径：桌面 WebView 与浏览器验收的**同一条**入口。
         * 真实拖放由 Tauri 原生通道给出 `tauriPath`；在浏览器里没有那条通道，
         * 但 `DataTransfer` 可以携带这条路径（验收脚本据此走真实的 dragover/drop
         * 处理器，而不是绕过它直接调导入函数）。
         */
        const customPath = dt?.getData?.("application/x-hifishifter-path") ?? "";
        if (!isTauri && !hasFileDrag(dt) && !hasDomFile && !customPath && !tauriPath) return;
        // Native enter has claimed this drag; its normalized coordinates and
        // snapping are authoritative. DOM dragover must not overwrite them.
        if (isTauri && tauriPath) {
            e.preventDefault();
            return;
        }
        const info = extractLocalFilePath(dt);
        const target = dropTargetAt(e);
        // 不是我的落点（面板外 / 参数编辑器）⇒ 不认领这次拖放，预览清掉。
        // 吸附高亮也一起清：`dropTargetAt` 刚刚可能又点亮了它。
        if (!target) {
            if (dropPreview !== null) setDropPreview(null);
            clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
            return;
        }
        e.preventDefault();
        const beat = target.startSec;
        const trackId = target.trackId;
        const domFile = hasDomFile ? files[0] : null;
        let path = info?.path || customPath || tauriPath || "";
        const token = domFile ? dropFileToken(domFile) : path;
        // WebView2 的 DOM File 没有磁盘路径：按 token 缓存解析结果，未解析时
        // 用 `name:size:lastModified` 作预览身份，解析完成后回填 path 与真实时长。
        if (!path && domFile && isPluginMode() && canResolveNativeFiles()) {
            const cached = cachedNativeFilePath(token);
            if (cached) {
                path = cached;
            } else {
                const file = domFile;
                void resolveNativeFilePath(file, token, pluginResolveInvoke).then((resolved) => {
                    if (!resolved) return;
                    const kind =
                        detectExternalPathAction(resolved) === "importMidi"
                            ? "importMidi"
                            : "importAudio";
                    setDropPreview((prev) => {
                        if (!prev || (prev.token ?? prev.path) !== token) return prev;
                        if (prev.path === resolved) return prev;
                        return {
                            ...prev,
                            path: resolved,
                            token,
                            durationSec: initialDropPreviewDurationSec(resolved, kind),
                        };
                    });
                    ensureDropPreviewDuration(resolved, kind);
                });
            }
        }
        const fileName =
            info?.name ||
            (path
                ? String(path.split(/[\\/]/).pop() ?? path)
                : domFile
                  ? String(domFile.name ?? "Audio")
                  : "Audio");
        // DOM File 兜底（WebView2 的 File 没有磁盘 path）只能按文件名判类型。
        const dragAction = detectExternalPathAction(path || (hasDomFile ? fileName : ""));
        // 准入判据：未知扩展名**不再**显示落点预览。此前这里只挡"已知的非音频种类"，
        // 未知类型（`dragAction === null`）会一路穿透到音频导入分支并建出 Clip。
        if (path && !isAcceptedDropPath(path)) {
            if (dropPreview !== null) setDropPreview(null);
            clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
            return;
        }
        if (path && dragAction !== "importAudio" && dragAction !== "importMidi") {
            if (dropPreview !== null) setDropPreview(null);
            clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
            return;
        }
        // 只有 File、没有路径：未知类型同样拒绝（否则会穿透到音频分支）。
        if (!path && hasDomFile && dragAction === null) {
            if (dropPreview !== null) setDropPreview(null);
            clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
            return;
        }
        // Capture / 无媒体导入能力的宿主：音频没有落点（不画预览），drop 时给出
        // 结构化说明；MIDI 不受此限制。
        if (dragAction === "importAudio" && isPluginMode() && !canImportHostAudio()) {
            if (dropPreview !== null) setDropPreview(null);
            clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
            return;
        }
        // 插件模式也保留 MIDI 落点预览：松手会走 `midiTarget` 路由（宿主 item 或
        // 本地片段）。dragover 在文件悬停期间高频连发；落点各字段都没变时不 setState。
        /*
         * 伪影宽度：音频与 MIDI 走**同一条**探测（`probeDropPreviewDuration`）。
         * 旧实现给 MIDI 一个字面量 2 秒，于是 8 秒的素材在松手那一刻突然变长。
         */
        const kind = dragAction === "importMidi" ? "importMidi" : "importAudio";
        const previewToken = path || token;
        const samePreview =
            dropPreview !== null && (dropPreview.token ?? dropPreview.path) === previewToken;
        const nextDurationSec = samePreview
            ? dropPreview.durationSec
            : initialDropPreviewDurationSec(path, kind);
        if (
            dropPreview !== null &&
            samePreview &&
            dropPreview.path === path &&
            dropPreview.fileName === fileName &&
            dropPreview.trackId === trackId &&
            dropPreview.startSec === beat &&
            dropPreview.durationSec === nextDurationSec
        ) {
            return;
        }
        if (path) {
            ensureDropPreviewDuration(path, kind);
        }
        setDropPreview({
            path,
            token: previewToken,
            fileName,
            trackId,
            startSec: beat,
            durationSec: nextDurationSec,
        });
    };

    const handleTimelineDrop = (e: React.DragEvent<HTMLDivElement>) => {
        /*
         * 【只挡音频，不挡 MIDI】插件里"能不能导入音频"取决于宿主写接口，而 MIDI 导入
         * 的落点是插件自己的音高曲线（所有宿主）或宿主 MIDI item（REAPER 原生）—— 两者
         * 都与那条能力无关。此前整条 drop 被一起挡掉，于是插件里拖入 .mid **没有任何
         * 反应**：既不开对话框，也不报错（用户报障"MIDI 文件拖不进来"）。
         */
        const audioImportBlocked = isPluginMode() && !canImportHostAudio();
        const dt = e.dataTransfer;
        const tauriPath = tauriDraggedPathRef.current;
        const lastTauriDropPath = tauriLastDropPathRef.current;
        const hasDomFile = Boolean(dt?.files && dt.files.length > 0);
        const isTauri = isTauriRuntime();
        const customPath = dt?.getData?.("application/x-hifishifter-path") ?? "";
        if (!isTauri && !hasFileDrag(dt) && !hasDomFile && !customPath && !tauriPath) return;
        e.preventDefault();

        if (
            isTauri &&
            (tauriPath ||
                lastTauriDropPath ||
                Date.now() - (tauriDropHandledAtRef.current || 0) < 500)
        ) {
            // enter may precede the native drop, and native drop may be waiting
            // on path inspection. In either order only the native handler imports.
            return;
        }

        // 原生拖放通道已经处理过这次 drop（新 `native_file_drag` 或旧 `native_drop`）。
        if (Date.now() - (tauriDropHandledAtRef.current || 0) < 500) return;

        const info = extractLocalFilePath(dt);
        /*
         * 落点由位置决定（I26）：落在参数编辑器或面板外时**不处理**。
         * 旧实现挂在校滚容器上，于是拖到轨道头什么都不会发生（S-10）；
         * 而两条通道各自判断"是不是我的"，又会让同一个文件被导入两次。
         */
        const target = dropTargetAt(e);
        // 【时序】`dropTargetAt` 的吸附会**再次**发布高亮（`snapDropStartSec` 带
        // `highlight`），所以清理必须放在它之后 —— 放在函数开头会被这一帧重新点亮。
        clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
        const beat = target?.startSec ?? playheadSec();
        const trackId = target?.trackId ?? null;
        setDropPreview(null);
        if (!target) return;
        const resolvedPath = info?.path || customPath || lastTauriDropPath || tauriPath;
        if (resolvedPath) {
            tauriDraggedPathRef.current = null;
            tauriLastDropPathRef.current = null;
            clearNativeFileResolutionFailures();
            const actionKind = detectExternalPathAction(resolvedPath);
            // 准入判据（缺陷修复点）：未知扩展名不再落入下面的音频导入默认分支。
            if (actionKind === null) return;
            importResolvedPath(resolvedPath, actionKind, trackId, beat, audioImportBlocked);
            return;
        }

        if (isTauri) {
            window.setTimeout(() => {
                const p = tauriLastDropPathRef.current || tauriDraggedPathRef.current;
                if (!p) return;
                tauriDraggedPathRef.current = null;
                tauriLastDropPathRef.current = null;
                const actionKind = detectExternalPathAction(p);
                // 同上的准入判据：延迟分支也必须拒绝未知类型。
                if (actionKind === null) return;
                importResolvedPath(p, actionKind, trackId, beat, audioImportBlocked);
            }, 0);
        }

        const fallbackFile = dt.files?.[0] ?? null;
        if (isPluginMode() && hasDomFile && canResolveNativeFiles()) {
            // 插件（WebView2）：DOM File 没有磁盘路径，但平台桥能读
            // `ICoreWebView2File.Path`。等待解析后按真实路径走统一导入路由；
            // 解析失败给结构化说明，绝不把 File 当音频字节去解码。
            const files = Array.from(dt.files ?? []);
            void (async () => {
                const paths = await Promise.all(
                    files.map(async (file) => {
                        const token = dropFileToken(file);
                        return (
                            cachedNativeFilePath(token) ??
                            (await resolveNativeFilePath(file, token, pluginResolveInvoke))
                        );
                    }),
                );
                clearNativeFileResolutionFailures();
                const resolved = paths.filter(
                    (path): path is string => typeof path === "string" && path.length > 0,
                );
                if (resolved.length === 0) {
                    notifyPanel(translateOutsideReact("native_file_path_unavailable"), {
                        tone: "danger",
                        holdMs: 0,
                    });
                    return;
                }
                const midiPaths = resolved.filter(
                    (path) => detectExternalPathAction(path) === "importMidi",
                );
                const audioPaths = resolved.filter(
                    (path) => detectExternalPathAction(path) === "importAudio",
                );
                for (const midiPath of midiPaths) {
                    onDirectMidiImport(midiPath, trackId, beat);
                }
                if (audioPaths.length > 0) {
                    if (audioImportBlocked) {
                        notifyAudioImportBlocked();
                    } else if (audioPaths.length === 1) {
                        void dispatch(
                            importAudioAtPosition({
                                audioPath: audioPaths[0],
                                trackId,
                                startSec: beat,
                            }),
                        );
                    } else {
                        void dispatch(
                            importMultipleAudioAtPosition({
                                audioPaths,
                                mode: "across-time",
                                trackId,
                                startSec: beat,
                            }),
                        );
                    }
                }
                for (const path of resolved) {
                    const kind = detectExternalPathAction(path);
                    if (
                        kind &&
                        kind !== "importAudio" &&
                        kind !== "importMidi" &&
                        kind !== "importFolder"
                    ) {
                        emitExternalFileAction(kind, path);
                    }
                }
            })();
            return;
        }
        if (isPluginMode() && dt.files?.length > 1) {
            if (audioImportBlocked) {
                notifyAudioImportBlocked();
                return;
            }
            const files = Array.from(dt.files).filter(
                (file) =>
                    isAcceptedDropFile(file) &&
                    detectExternalPathAction(file.name) !== "importMidi",
            );
            if (files.length)
                void dispatch(
                    importMultipleAudioFilesAtPosition({
                        files,
                        mode: "across-time",
                        trackId,
                        startSec: beat,
                    }),
                );
            return;
        }
        // 无本地路径的兜底分支同样必须过准入判据：此前它**完全不做校验**就把任何
        // `File` 按音频导入（后端内容嗅探会放行，于是无关文件也变成 Clip）。
        if (fallbackFile && detectExternalPathAction(fallbackFile.name) === "importMidi") {
            // MIDI 不落音频分支：走平台桥的 `import_native_midi_file`（Windows 会把
            // File 换成磁盘路径；其它平台没有这条桥，会明确失败而不是当音频）。
            void dispatch(importMidiFileObject({ file: fallbackFile, trackId, startSec: beat }));
            return;
        }
        if (audioImportBlocked) {
            notifyAudioImportBlocked();
            return;
        }
        if (fallbackFile && isAcceptedDropFile(fallbackFile)) {
            void dispatch(
                importAudioFileAtPosition({
                    file: fallbackFile,
                    trackId,
                    startSec: beat,
                }),
            );
        }
    };

    return { handleTimelineDragOver, handleTimelineDrop };
}
