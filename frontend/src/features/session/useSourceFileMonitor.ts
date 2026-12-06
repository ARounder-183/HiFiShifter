/*
 * 源文件监控 hook：检测已导入的媒体源文件是否被外部修改或删除，
 * 并持有「重新捕获缺失媒体」对话框的全部状态与动作。
 *
 * 【为什么单独一个 hook】这套逻辑曾内联在 `App.tsx` 的 4.4k 行 `AppInner` 里
 * （5 个 ref + 3 个 state + 1 个焦点监听 + 15 个回调），是装配函数里最大的
 * 单一关注点。抽出后 `AppInner` 只留一行装配；对话框本体见
 * `components/layout/AppDialogs.tsx`，纯函数（合并/归一化/重置）见
 * `sourceFileChanges.ts`。
 *
 * 【触发时机】窗口重新获得焦点，以及工程/导入内容刚替换完成时（后者不依赖
 * focus——例如启动时通过命令行打开工程时窗口可能一直保持聚焦）。
 */
import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import { useAppDispatch } from "../../app/hooks";
import { useI18n } from "../../i18n/I18nProvider";
import { replaceClipSourceRemote } from "./sessionSlice";
import { webApi } from "../../services/webviewApi";
import { fileBrowserApi } from "../../services/api/fileBrowser";
import { coreApi } from "../../services/api/core";
import type { SourceFileChange } from "../../services/api/timeline";
import { waveformMipmapStore } from "../../utils/waveformMipmapStore";
import { isPluginMode } from "../../services/hostCapabilities";
import {
    SOURCE_FILE_CHECK_TRIGGER_STATUSES,
    defaultSelectedCandidatePath,
    markMissingSourceFilesUnavailable,
    mergeLatestSourceFileChanges,
    normalizeSourceFileChanges,
    resetSourceFileItemToPending,
    type SourceFileChangedItem,
} from "./sourceFileChanges";

export interface SourceFileChangedDialogState {
    open: boolean;
    changes: SourceFileChangedItem[];
}

export interface SourceFileMonitorOptions {
    /** 工程/导入状态文本（session 切片的 `status`），驱动"内容刚替换"触发式检测。 */
    status: string;
    /** 设置项：开启时后台静默重载「已修改」文件而不弹确认窗。 */
    autoReloadModifiedMedia: boolean;
    /**
     * 本会话已被用户忽略的源文件路径（跨关注点共享：除对话框动作外，
     * App 的波形分析进度监听也读它来过滤已忽略文件的事件）。
     */
    ignoredSourcePathsRef: RefObject<Set<string>>;
}

export interface SourceFileMonitor {
    sourceFileChangedDialog: SourceFileChangedDialogState;
    sourceFileSearchBusy: boolean;
    sourceFileSearchMode: "file_name" | "extension_hash";
    setSourceFileSearchMode: (mode: "file_name" | "extension_hash") => void;
    /** 文件菜单：重新捕获缺失媒体。 */
    handleRecaptureMissingMedia: () => Promise<void>;
    closeSourceFileChangedDialog: () => void;
    searchSourceFileReplacements: () => Promise<void>;
    reloadAllModifiedSourceFiles: () => Promise<void>;
    refreshSourceFileChanges: () => Promise<void>;
    resetAllSourceFileChanges: () => Promise<void>;
    ignoreAllSourceFileChanges: () => void;
    applyAllExactSourceFileMatches: () => Promise<void>;
    applyAllSelectedSourceFileMatches: () => Promise<void>;
    selectSourceFileMatchCandidate: (clipId: string, candidatePath: string) => void;
    applySelectedSourceFileMatch: (item: SourceFileChangedItem) => Promise<void>;
    ignoreSourceFileChangeItem: (item: SourceFileChangedItem) => void;
    replaceSourceFileChangeItem: (item: SourceFileChangedItem) => Promise<void>;
    reloadSourceFileChangeItem: (item: SourceFileChangedItem) => Promise<void>;
    resetSourceFileChangeItem: (clipId: string) => void;
}

export function useSourceFileMonitor(options: SourceFileMonitorOptions): SourceFileMonitor {
    const { status, autoReloadModifiedMedia, ignoredSourcePathsRef } = options;
    const dispatch = useAppDispatch();
    const { t } = useI18n();

    const sourceFileCheckBusyRef = useRef(false);
    const sourceFileChangeHandlingRef = useRef(false);
    const sourceFileDialogOpenRef = useRef(false);
    const sourceFileInitialChangesRef = useRef<SourceFileChangedItem[]>([]);
    // 重新捕获缺失媒体对话框（窗口重新获得焦点或工程内容变更后触发）
    const [sourceFileChangedDialog, setSourceFileChangedDialog] =
        useState<SourceFileChangedDialogState>({ open: false, changes: [] });
    const [sourceFileSearchBusy, setSourceFileSearchBusy] = useState(false);
    const [sourceFileSearchMode, setSourceFileSearchMode] = useState<
        "file_name" | "extension_hash"
    >("file_name");
    useEffect(() => {
        sourceFileDialogOpenRef.current = sourceFileChangedDialog.open;
    }, [sourceFileChangedDialog.open]);

    // 检测已导入的媒体源文件是否被外部修改或删除。
    // 触发时机：窗口重新获得焦点，以及工程/导入内容刚替换完成时。
    const checkSourceFileChanges = useCallback(async () => {
        if (isPluginMode()) return;
        if (
            sourceFileCheckBusyRef.current ||
            sourceFileChangeHandlingRef.current ||
            sourceFileDialogOpenRef.current
        ) {
            return;
        }
        sourceFileCheckBusyRef.current = true;
        try {
            const result = (await webApi.checkSourceFilesChanged()) as
                { changed?: SourceFileChange[] } | undefined;
            const ignored = ignoredSourcePathsRef.current;
            const changes = normalizeSourceFileChanges(result?.changed ?? []).filter(
                (change) => !ignored.has(change.source_path),
            );

            const modified = changes.filter((change) => change.change === "modified");

            // 设置开启时，后台自动重新加载“已修改”的文件，不弹出确认窗口。
            if (autoReloadModifiedMedia && modified.length > 0) {
                sourceFileChangeHandlingRef.current = true;
                try {
                    const uniqueByPath = new Map<string, SourceFileChange>();
                    for (const change of modified) {
                        if (!uniqueByPath.has(change.source_path)) {
                            uniqueByPath.set(change.source_path, change);
                        }
                    }
                    for (const item of uniqueByPath.values()) {
                        try {
                            await dispatch(
                                replaceClipSourceRemote({
                                    clipIds: item.clip_id ? [item.clip_id] : [],
                                    newSourcePath: item.source_path,
                                    replaceSameSource: true,
                                }),
                            ).unwrap();
                        } catch {
                            // 单个文件失败时继续处理其他文件；稍后统一复核。
                        }
                    }
                } finally {
                    sourceFileChangeHandlingRef.current = false;
                }

                const refreshed = (await webApi.checkSourceFilesChanged()) as
                    { changed?: SourceFileChange[] } | undefined;
                const remaining = normalizeSourceFileChanges(refreshed?.changed ?? []).filter(
                    (change) => !ignored.has(change.source_path),
                );

                if (remaining.length > 0) {
                    markMissingSourceFilesUnavailable(remaining);
                    const items = remaining.map((change) => ({
                        ...change,
                        action: "pending" as const,
                    }));
                    sourceFileInitialChangesRef.current = items;
                    sourceFileDialogOpenRef.current = true;
                    setSourceFileChangedDialog({ open: true, changes: items });
                }
                return;
            }

            if (changes.length > 0) {
                markMissingSourceFilesUnavailable(changes);
                const items = changes.map((change) => ({
                    ...change,
                    action: "pending" as const,
                }));
                sourceFileInitialChangesRef.current = items;
                sourceFileDialogOpenRef.current = true;
                setSourceFileChangedDialog({
                    open: true,
                    changes: items,
                });
            }
        } catch {
            // 静默失败；此检测为可选增强功能
        } finally {
            sourceFileCheckBusyRef.current = false;
        }
    }, [autoReloadModifiedMedia, dispatch, ignoredSourcePathsRef]);

    // 窗口已打开时执行“刷新”：按 clip_id / 路径匹配后端最新状态。
    // 现有条目永不删除；已替换文件失效时回退为原始文件的“已删除”状态。
    const refreshSourceFileChanges = useCallback(async () => {
        if (sourceFileCheckBusyRef.current || sourceFileChangeHandlingRef.current) {
            return;
        }
        sourceFileCheckBusyRef.current = true;
        try {
            const result = (await webApi.checkSourceFilesChanged()) as
                { changed?: SourceFileChange[] } | undefined;
            const rawChanges = normalizeSourceFileChanges(result?.changed ?? []);

            // 【为什么副作用不在 setState updater 里】React（StrictMode 下尤甚）
            // 可能对同一 update 双调 updater。初始变更集的登记是一次性副作用，
            // 查重以 ref 自身为事实源，放到 updater 外一次完成。
            const initialChanges = sourceFileInitialChangesRef.current;
            const additions = rawChanges.filter(
                (change) => !initialChanges.some((item) => item.clip_id === change.clip_id),
            );
            if (additions.length > 0) {
                sourceFileInitialChangesRef.current = [
                    ...initialChanges,
                    ...additions.map((change) => ({ ...change, action: "pending" as const })),
                ];
            }
            setSourceFileChangedDialog((prev) => ({
                ...prev,
                open: true,
                changes: mergeLatestSourceFileChanges(prev.changes, rawChanges),
            }));

            markMissingSourceFilesUnavailable(rawChanges);
        } catch {
            // 刷新失败时保持当前列表，避免误导用户。
        } finally {
            sourceFileCheckBusyRef.current = false;
        }
    }, []);

    useEffect(() => {
        function onFocus() {
            // 窗口仍然打开时执行刷新而不是重新弹窗；窗口未打开时才执行常规检测。
            if (sourceFileDialogOpenRef.current) {
                void refreshSourceFileChanges();
            } else {
                void checkSourceFileChanges();
            }
        }
        window.addEventListener("focus", onFocus);
        return () => {
            window.removeEventListener("focus", onFocus);
        };
    }, [checkSourceFileChanges, refreshSourceFileChanges]);

    useEffect(() => {
        if (SOURCE_FILE_CHECK_TRIGGER_STATUSES.has(status)) {
            void checkSourceFileChanges();
        }
    }, [status, checkSourceFileChanges]);

    // 文件菜单：重新捕获缺失媒体。
    // 清除本会话的忽略记录，重新拉取所有缺失/修改的媒体并始终打开窗口（列表可为空）。
    const handleRecaptureMissingMedia = useCallback(async () => {
        if (sourceFileCheckBusyRef.current || sourceFileChangeHandlingRef.current) return;
        ignoredSourcePathsRef.current.clear();
        sourceFileDialogOpenRef.current = false;
        sourceFileCheckBusyRef.current = true;
        try {
            const result = (await webApi.checkSourceFilesChanged()) as
                { changed?: SourceFileChange[] } | undefined;
            const changes = normalizeSourceFileChanges(result?.changed ?? []);
            markMissingSourceFilesUnavailable(changes);
            const items = changes.map((change) => ({ ...change, action: "pending" as const }));
            sourceFileInitialChangesRef.current = items;
            sourceFileDialogOpenRef.current = true;
            setSourceFileChangedDialog({ open: true, changes: items });
        } catch {
            // 读取失败时也打开空窗口，让用户可再次手动操作。
            sourceFileInitialChangesRef.current = [];
            sourceFileDialogOpenRef.current = true;
            setSourceFileChangedDialog({ open: true, changes: [] });
        } finally {
            sourceFileCheckBusyRef.current = false;
        }
    }, [ignoredSourcePathsRef]);

    const updateSourceFileChangeItem = useCallback(
        (
            clipId: string,
            patch: Partial<
                Pick<
                    SourceFileChangedItem,
                    | "action"
                    | "reloadedPath"
                    | "reloadAttempted"
                    | "change"
                    | "candidates"
                    | "selectedCandidatePath"
                >
            >,
        ) => {
            setSourceFileChangedDialog((prev) => ({
                ...prev,
                changes: prev.changes.map((item) =>
                    item.clip_id === clipId ? { ...item, ...patch } : item,
                ),
            }));
        },
        [],
    );

    const ignoreSourceFileChangeItem = useCallback(
        (item: SourceFileChangedItem) => {
            if (item.action === "processing") return;
            // 本次会话内不再重复提示该源文件路径。
            ignoredSourcePathsRef.current.add(item.source_path);
            // 被忽略的文件不再继续请求/展示波形分析；若已缓存的数据仍可正常显示。
            waveformMipmapStore.markUnavailable(item.source_path);
            updateSourceFileChangeItem(item.clip_id, { action: "ignored" });
        },
        [ignoredSourcePathsRef, updateSourceFileChangeItem],
    );

    const ignoreAllSourceFileChanges = useCallback(() => {
        if (sourceFileChangeHandlingRef.current) return;
        const targets = sourceFileChangedDialog.changes.filter(
            (item) =>
                item.action !== "ignored" &&
                item.action !== "reloaded" &&
                item.action !== "replaced" &&
                item.action !== "processing",
        );
        if (targets.length === 0) return;

        for (const item of targets) {
            ignoredSourcePathsRef.current.add(item.source_path);
            waveformMipmapStore.markUnavailable(item.source_path);
        }
        const ignoredClipIds = new Set(targets.map((item) => item.clip_id));
        setSourceFileChangedDialog((prev) => ({
            ...prev,
            changes: prev.changes.map((item) =>
                ignoredClipIds.has(item.clip_id) ? { ...item, action: "ignored" } : item,
            ),
        }));
    }, [ignoredSourcePathsRef, sourceFileChangedDialog.changes]);

    const applySourceFileReplacement = useCallback(
        async (
            item: SourceFileChangedItem,
            replacementPath: string,
            mode: "reload" | "replace",
        ) => {
            if (item.action === "processing" || sourceFileChangeHandlingRef.current) {
                return false;
            }

            updateSourceFileChangeItem(item.clip_id, { action: "processing" });
            sourceFileChangeHandlingRef.current = true;
            try {
                await dispatch(
                    replaceClipSourceRemote({
                        clipIds: item.clip_id ? [item.clip_id] : [],
                        newSourcePath: replacementPath,
                        replaceSameSource: true,
                    }),
                ).unwrap();
                updateSourceFileChangeItem(item.clip_id, {
                    action: mode === "reload" ? "reloaded" : "replaced",
                    reloadedPath: replacementPath,
                    selectedCandidatePath: undefined,
                });
                return true;
            } catch {
                // 已处理过的条目再次重选失败时保留原状态；未处理条目才显示失败。
                if (item.action === "reloaded" || item.action === "replaced") {
                    updateSourceFileChangeItem(item.clip_id, { action: item.action });
                } else if (item.action === "ignored") {
                    updateSourceFileChangeItem(item.clip_id, { action: "ignored" });
                } else {
                    updateSourceFileChangeItem(item.clip_id, { action: "failed" });
                }
                return false;
            } finally {
                sourceFileChangeHandlingRef.current = false;
            }
        },
        [dispatch, updateSourceFileChangeItem],
    );

    const replaceSourceFileChangeItem = useCallback(
        async (item: SourceFileChangedItem) => {
            if (item.action === "processing" || sourceFileChangeHandlingRef.current) {
                return;
            }

            const dialogTitle = t("recapture_missing_media_replace_dialog_title").replace(
                "{name}",
                item.clip_name || item.source_path,
            );
            // 对话框 IPC 失败时保持原状态：调用方是 `void`（点击 / 批量按钮），
            // 未捕获的 rejection 会进全局 unhandledrejection，被当作疑似崩溃
            // 刷进诊断日志。与 searchSourceFileReplacements 的对话框口径一致。
            let picked: { ok: boolean; canceled?: boolean; path?: string } | undefined;
            try {
                picked = await coreApi.openAudioDialogForSource(item.source_path, dialogTitle);
            } catch {
                return;
            }
            if (!picked?.ok || picked.canceled || !picked.path) {
                // 取消时保留原状态（含“已忽略 / 已重新加载 / 已替换”）。
                return;
            }
            await applySourceFileReplacement(item, picked.path, "replace");
        },
        [applySourceFileReplacement, t],
    );

    const reloadSourceFileChangeItem = useCallback(
        async (item: SourceFileChangedItem) => {
            if (
                item.action === "processing" ||
                item.change !== "modified" ||
                sourceFileChangeHandlingRef.current
            ) {
                return;
            }

            // 按下“重新加载”后，该按钮语义立即转为“替换”。
            updateSourceFileChangeItem(item.clip_id, {
                action: "processing",
                reloadAttempted: true,
            });
            sourceFileChangeHandlingRef.current = true;
            let becameMissing = false;
            try {
                const result = (await webApi.checkSourceFilesChanged()) as
                    { changed?: SourceFileChange[] } | undefined;
                const latest = normalizeSourceFileChanges(result?.changed ?? []).find(
                    (change) =>
                        change.clip_id === item.clip_id ||
                        change.source_path === item.source_path ||
                        (item.reloadedPath && change.source_path === item.reloadedPath),
                );
                if (latest?.change === "deleted") {
                    // 用户在点击后中途删除了文件：状态从“已修改”变为“已删除”，
                    // 按钮转成“替换”，无需额外弹窗。
                    updateSourceFileChangeItem(item.clip_id, {
                        action: "failed",
                        change: "deleted",
                    });
                    becameMissing = true;
                }
            } catch {
                // 检测失败时不中断，继续尝试按原路径重新加载。
            } finally {
                sourceFileChangeHandlingRef.current = false;
            }

            if (!becameMissing) {
                await applySourceFileReplacement(
                    item,
                    item.reloadedPath ?? item.source_path,
                    "reload",
                );
            }
        },
        [applySourceFileReplacement, updateSourceFileChangeItem],
    );

    const reloadAllModifiedSourceFiles = useCallback(async () => {
        const targets = sourceFileChangedDialog.changes.filter(
            (item) =>
                item.change === "modified" &&
                !item.reloadAttempted &&
                item.action !== "ignored" &&
                item.action !== "reloaded" &&
                item.action !== "replaced" &&
                item.action !== "processing",
        );
        for (const target of targets) {
            await reloadSourceFileChangeItem(target);
        }
    }, [reloadSourceFileChangeItem, sourceFileChangedDialog.changes]);

    const searchSourceFileReplacements = useCallback(async () => {
        const targets = sourceFileChangedDialog.changes.filter(
            (item) =>
                item.action !== "ignored" &&
                item.action !== "reloaded" &&
                item.action !== "replaced" &&
                item.action !== "processing",
        );
        if (targets.length === 0 || sourceFileSearchBusy || sourceFileChangeHandlingRef.current) {
            return;
        }

        let picked: { ok: boolean; canceled?: boolean; path?: string } | undefined;
        try {
            picked = await fileBrowserApi.pickDirectory();
        } catch {
            return;
        }
        if (!picked?.ok || picked.canceled || !picked.path) return;

        setSourceFileSearchBusy(true);
        try {
            const result = await webApi.searchSourceFileReplacements(
                picked.path,
                targets.map((item) => item.clip_id),
                sourceFileSearchMode,
            );
            const targetIds = new Set(targets.map((item) => item.clip_id));
            setSourceFileChangedDialog((prev) => ({
                ...prev,
                changes: prev.changes.map((item) => {
                    if (!targetIds.has(item.clip_id)) return item;
                    const candidates = result.matches?.[item.clip_id] ?? [];
                    return {
                        ...item,
                        candidates,
                        selectedCandidatePath: candidates[0]?.path,
                    };
                }),
            }));
        } catch {
            // 搜索失败保持现有状态；用户可以重新选择文件夹再试。
        } finally {
            setSourceFileSearchBusy(false);
        }
    }, [sourceFileChangedDialog.changes, sourceFileSearchBusy, sourceFileSearchMode]);

    const selectSourceFileMatchCandidate = useCallback(
        (clipId: string, candidatePath: string) => {
            updateSourceFileChangeItem(clipId, { selectedCandidatePath: candidatePath });
        },
        [updateSourceFileChangeItem],
    );

    const applySelectedSourceFileMatch = useCallback(
        async (item: SourceFileChangedItem) => {
            const candidatePath = item.selectedCandidatePath;
            if (!candidatePath) return;
            await applySourceFileReplacement(item, candidatePath, "replace");
        },
        [applySourceFileReplacement],
    );

    const applyAllExactSourceFileMatches = useCallback(async () => {
        const targets = sourceFileChangedDialog.changes.flatMap((item) => {
            if (
                item.action === "ignored" ||
                item.action === "reloaded" ||
                item.action === "replaced" ||
                item.action === "processing"
            ) {
                return [];
            }
            const candidates = item.candidates ?? [];
            const exactCandidates = candidates.filter((candidate) => candidate.exact_hash);
            if (exactCandidates.length === 0) return [];
            // 若用户当前选中的恰是哈希完全匹配项，优先尊重用户的选择；
            // 否则按候选顺序取第一个哈希完全匹配项。
            const selected = item.selectedCandidatePath
                ? candidates.find((candidate) => candidate.path === item.selectedCandidatePath)
                : undefined;
            const chosen = selected?.exact_hash ? selected : exactCandidates[0];
            return [{ item, path: chosen.path }];
        });
        for (const target of targets) {
            await applySourceFileReplacement(target.item, target.path, "replace");
        }
    }, [applySourceFileReplacement, sourceFileChangedDialog.changes]);

    const applyAllSelectedSourceFileMatches = useCallback(async () => {
        const targets = sourceFileChangedDialog.changes.flatMap((item) => {
            if (
                item.action === "ignored" ||
                item.action === "reloaded" ||
                item.action === "replaced" ||
                item.action === "processing"
            ) {
                return [];
            }
            const path = item.selectedCandidatePath;
            return path ? [{ item, path }] : [];
        });
        for (const target of targets) {
            await applySourceFileReplacement(target.item, target.path, "replace");
        }
    }, [applySourceFileReplacement, sourceFileChangedDialog.changes]);

    // 全部重置：先刷新最新状态，再恢复为窗口初始的“未处理”快照。
    // 重置时保留“搜索文件夹”已搜索到的候选列表与当前选择，方便用户继续操作。
    const resetAllSourceFileChanges = useCallback(async () => {
        if (sourceFileCheckBusyRef.current || sourceFileChangeHandlingRef.current) return;
        const searchResultsByClipId = new Map(
            sourceFileChangedDialog.changes.map((item) => [
                item.clip_id,
                {
                    candidates: item.candidates,
                    selectedCandidatePath: item.selectedCandidatePath,
                },
            ]),
        );
        const attachSearchResults = (item: SourceFileChangedItem): SourceFileChangedItem => {
            const saved = searchResultsByClipId.get(item.clip_id);
            if (!saved) return item;
            return { ...item, ...saved };
        };

        sourceFileCheckBusyRef.current = true;
        try {
            const result = (await webApi.checkSourceFilesChanged()) as
                { changed?: SourceFileChange[] } | undefined;
            const rawChanges = normalizeSourceFileChanges(result?.changed ?? []);
            const baseItems = sourceFileInitialChangesRef.current.map((item) => ({ ...item }));
            const changes = mergeLatestSourceFileChanges(baseItems, rawChanges)
                .map((item) => resetSourceFileItemToPending(item))
                .map(attachSearchResults)
                .map(defaultSelectedCandidatePath);
            for (const item of changes) {
                ignoredSourcePathsRef.current.delete(item.source_path);
            }
            sourceFileInitialChangesRef.current = changes.map((item) => ({ ...item }));
            setSourceFileChangedDialog((prev) => ({ ...prev, open: true, changes }));
        } catch {
            // 读取失败时仍恢复到初始快照，避免列表停留在错误状态。
            const changes = sourceFileInitialChangesRef.current
                .map((item) => ({
                    ...resetSourceFileItemToPending(item),
                }))
                .map(attachSearchResults)
                .map(defaultSelectedCandidatePath);
            for (const item of changes) {
                ignoredSourcePathsRef.current.delete(item.source_path);
            }
            setSourceFileChangedDialog((prev) => ({ ...prev, open: true, changes }));
        } finally {
            sourceFileCheckBusyRef.current = false;
        }
    }, [ignoredSourcePathsRef, sourceFileChangedDialog.changes]);

    // 单条重置：仅将该条目恢复为窗口打开时的初始状态。
    // 重置时保留该条目“搜索文件夹”搜索到的候选列表与当前选择。
    const resetSourceFileChangeItem = useCallback(
        (clipId: string) => {
            setSourceFileChangedDialog((prev) => ({
                ...prev,
                changes: prev.changes.map((item) => {
                    if (item.clip_id !== clipId) return item;
                    const initial = sourceFileInitialChangesRef.current.find(
                        (candidate) => candidate.clip_id === clipId,
                    );
                    const restored = initial
                        ? resetSourceFileItemToPending({ ...initial })
                        : resetSourceFileItemToPending(item);
                    const merged = defaultSelectedCandidatePath({
                        ...restored,
                        candidates: item.candidates,
                        selectedCandidatePath: item.selectedCandidatePath,
                    } as SourceFileChangedItem);
                    if (restored.source_path) {
                        ignoredSourcePathsRef.current.delete(restored.source_path);
                    }
                    return merged;
                }),
            }));
        },
        [ignoredSourcePathsRef],
    );

    const closeSourceFileChangedDialog = useCallback(() => {
        setSourceFileChangedDialog((prev) => ({ ...prev, open: false }));
    }, []);

    return {
        sourceFileChangedDialog,
        sourceFileSearchBusy,
        sourceFileSearchMode,
        setSourceFileSearchMode,
        handleRecaptureMissingMedia,
        closeSourceFileChangedDialog,
        searchSourceFileReplacements,
        reloadAllModifiedSourceFiles,
        refreshSourceFileChanges,
        resetAllSourceFileChanges,
        ignoreAllSourceFileChanges,
        applyAllExactSourceFileMatches,
        applyAllSelectedSourceFileMatches,
        selectSourceFileMatchCandidate,
        applySelectedSourceFileMatch,
        ignoreSourceFileChangeItem,
        replaceSourceFileChangeItem,
        reloadSourceFileChangeItem,
        resetSourceFileChangeItem,
    };
}
