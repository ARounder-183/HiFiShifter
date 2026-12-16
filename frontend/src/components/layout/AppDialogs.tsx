/*
 * App 级对话框族：六个 `AppDialog` 状态机的渲染层。
 *
 * 【为什么单独一个组件】它们曾内联在 `App.tsx` 的 4.4k 行 `AppInner` JSX 里
 * （约 620 行），是装配函数里最大的 JSX 块。抽出后 `AppInner` 只留一行装配；
 * 三个 redux 对话框的关闭动作在组件内自派发，「重新捕获缺失媒体」的状态与
 * 动作来自 `useSourceFileMonitor`（见 `features/session/useSourceFileMonitor.ts`），
 * 派生合计值（搜索命中数 / 可处理数等）只被本组件消费，因此也搬到这里。
 */
import { Flex, Button } from "@radix-ui/themes";
import { useAppDispatch } from "../../app/hooks";
import { useI18n } from "../../i18n/I18nProvider";
import { AppDialog } from "../../ui/Dialog";
import {
    closeReaperSkippedFilesDialog,
    closeSaveVersionConflictDialog,
    closeVocalShifterSkippedFilesDialog,
} from "../../features/session/sessionSlice";
import type { SourceFileMonitor } from "../../features/session/useSourceFileMonitor";
import { WheelSelect } from "./WheelSelect";
import type { Dispatch, SetStateAction } from "react";

/** 「未保存更改」确认框（退出 / 切换工程两种模式）。 */
export interface UnsavedDialogState {
    open: boolean;
    mode: "switch" | "exit";
}

/** 打开工程时发现文件版本高于当前程序：等待用户确认是否继续尝试加载。 */
export interface ProjectVersionDialogState {
    open: boolean;
    path: string;
    fileVersion: number;
    currentVersion: number;
}

export interface AppDialogsProps {
    vocalShifterSkippedFilesDialog: string[] | null;
    reaperSkippedFilesDialog: string[] | null;
    saveVersionConflictDialog: {
        path: string;
        existingVersion: number;
        currentVersion: number;
        existingIsNewer: boolean;
    } | null;
    unsavedDialog: UnsavedDialogState;
    cancelUnsavedAction: () => void;
    discardUnsavedAndContinue: () => void;
    saveUnsavedAndContinue: () => void;
    projectVersionDialog: ProjectVersionDialogState;
    setProjectVersionDialog: Dispatch<SetStateAction<ProjectVersionDialogState>>;
    cancelContinueLoadingNewerProject: () => void;
    confirmContinueLoadingNewerProject: () => void;
    /** 保存版本冲突三动作（见 `useSaveVersionConflictActions`）。 */
    cancelSaveVersionConflict: () => void;
    saveAsFromVersionConflict: () => void;
    continueForceSave: () => void;
    /** 「重新捕获缺失媒体」对话框的状态与动作（见 `useSourceFileMonitor`）。 */
    sourceFiles: SourceFileMonitor;
}

export function AppDialogs({
    vocalShifterSkippedFilesDialog,
    reaperSkippedFilesDialog,
    saveVersionConflictDialog,
    unsavedDialog,
    cancelUnsavedAction,
    discardUnsavedAndContinue,
    saveUnsavedAndContinue,
    projectVersionDialog,
    setProjectVersionDialog,
    cancelContinueLoadingNewerProject,
    confirmContinueLoadingNewerProject,
    cancelSaveVersionConflict,
    saveAsFromVersionConflict,
    continueForceSave,
    sourceFiles,
}: AppDialogsProps) {
    const { t, tVars } = useI18n();
    const dispatch = useAppDispatch();
    const {
        sourceFileChangedDialog,
        sourceFileSearchBusy,
        sourceFileSearchMode,
        setSourceFileSearchMode,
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
    } = sourceFiles;

    // ── 对话框用的派生合计值（自 AppInner 随对话框一起搬来）──────────────
    const sourceFileSearchMatchTotal = sourceFileChangedDialog.changes.reduce(
        (total, item) =>
            item.action === "pending" || item.action === "failed"
                ? total + (item.candidates?.length ?? 0)
                : total,
        0,
    );
    const sourceFileSearchExactTotal = sourceFileChangedDialog.changes.reduce(
        (total, item) =>
            item.action === "pending" || item.action === "failed"
                ? total + (item.candidates?.filter((candidate) => candidate.exact_hash).length ?? 0)
                : total,
        0,
    );
    const sourceFileExactApplyTotal = sourceFileChangedDialog.changes.reduce((total, item) => {
        if (item.action !== "pending" && item.action !== "failed") {
            return total;
        }
        return total + (item.candidates?.some((candidate) => candidate.exact_hash) ? 1 : 0);
    }, 0);
    const sourceFileSelectedApplyTotal = sourceFileChangedDialog.changes.reduce((total, item) => {
        if (
            (item.action !== "pending" && item.action !== "failed") ||
            !item.selectedCandidatePath
        ) {
            return total;
        }
        return total + 1;
    }, 0);
    const sourceFileReloadAllTotal = sourceFileChangedDialog.changes.reduce((total, item) => {
        if (
            item.change === "modified" &&
            !item.reloadAttempted &&
            (item.action === "pending" || item.action === "failed")
        ) {
            return total + 1;
        }
        return total;
    }, 0);
    const sourceFileAnyProcessing = sourceFileChangedDialog.changes.some(
        (item) => item.action === "processing",
    );

    return (
        <>
            <AppDialog
                open={Boolean(vocalShifterSkippedFilesDialog?.length)}
                onOpenChange={(open) => {
                    if (!open) {
                        dispatch(closeVocalShifterSkippedFilesDialog());
                    }
                }}
                title={t("status_error_prefix")}
                description={t("vs_import_skipped_header")}
                size="lg"
                actions={[
                    {
                        id: "ok",
                        label: t("ok"),
                        intent: "primary",
                        onClick: () => {
                            dispatch(closeVocalShifterSkippedFilesDialog());
                        },
                    },
                ]}
            >
                {/*
                 * 外层不滚、内层滚。
                 *
                 * 对话框的 body 本身就是 `overflow-y-auto`（见 AppDialog）。这里再放
                 * 一个带 `max-h-[240px]` 的滚动盒，当"描述 + 列表"超过 body 高度时就会
                 * 出现**两条竖直滚动条**，而里面那条滚下去什么也看不到 —— 用户只会以为
                 * 下面还有内容。
                 *
                 * 改法：列表参与 body 的 flex 布局（`flex-1 min-h-0`），body 因此永不
                 * 溢出，只剩一条滚动条。间距用 `pt-2` 而不是 `mt-2`：外边距会把总高撑过
                 * 容器的 100%，又造出溢出。
                 */}
                <div className="flex h-full min-h-0 flex-col pt-2">
                    <div className="hs-scroll-gutter-flush min-h-0 flex-1 overflow-auto rounded border border-qt-border bg-qt-base p-2 text-qt-xs">
                        {(vocalShifterSkippedFilesDialog ?? []).map((file) => (
                            <div key={file} className="truncate" data-tooltip={file}>
                                • {file}
                            </div>
                        ))}
                    </div>
                </div>
            </AppDialog>

            <AppDialog
                open={Boolean(reaperSkippedFilesDialog?.length)}
                onOpenChange={(open) => {
                    if (!open) {
                        dispatch(closeReaperSkippedFilesDialog());
                    }
                }}
                title={t("status_error_prefix")}
                description={t("reaper_import_skipped_header")}
                size="lg"
                actions={[
                    {
                        id: "ok",
                        label: t("ok"),
                        intent: "primary",
                        onClick: () => {
                            dispatch(closeReaperSkippedFilesDialog());
                        },
                    },
                ]}
            >
                {/*
                 * 外层不滚、内层滚。
                 *
                 * 对话框的 body 本身就是 `overflow-y-auto`（见 AppDialog）。这里再放
                 * 一个带 `max-h-[240px]` 的滚动盒，当"描述 + 列表"超过 body 高度时就会
                 * 出现**两条竖直滚动条**，而里面那条滚下去什么也看不到 —— 用户只会以为
                 * 下面还有内容。
                 *
                 * 改法：列表参与 body 的 flex 布局（`flex-1 min-h-0`），body 因此永不
                 * 溢出，只剩一条滚动条。间距用 `pt-2` 而不是 `mt-2`：外边距会把总高撑过
                 * 容器的 100%，又造出溢出。
                 */}
                <div className="flex h-full min-h-0 flex-col pt-2">
                    <div className="hs-scroll-gutter-flush min-h-0 flex-1 overflow-auto rounded border border-qt-border bg-qt-base p-2 text-qt-xs">
                        {(reaperSkippedFilesDialog ?? []).map((file) => (
                            <div key={file} className="truncate" data-tooltip={file}>
                                • {file}
                            </div>
                        ))}
                    </div>
                </div>
            </AppDialog>

            <AppDialog
                open={unsavedDialog.open}
                onOpenChange={(open) => {
                    if (!open) {
                        cancelUnsavedAction();
                    }
                }}
                title={t("unsaved_changes_title")}
                /*
                 * 主消息走 `message`（13px 正文色），不再借用副标题槽位
                 * （11px 弱化色）—— 这是全应用最需要被读到的一句话之一。
                 */
                message={t(
                    unsavedDialog.mode === "exit"
                        ? "unsaved_changes_exit_desc"
                        : "unsaved_changes_switch_desc",
                )}
                tone="danger"
                size="sm"
                actions={[
                    {
                        id: "cancel",
                        label: t("progress_cancel"),
                        onClick: cancelUnsavedAction,
                    },
                    {
                        id: "discard",
                        label: t("unsaved_changes_discard"),
                        // 丢弃是本对话框里唯一不可逆的选择：严重度落在后果上。
                        intent: "danger",
                        onClick: discardUnsavedAndContinue,
                    },
                    {
                        id: "save",
                        label: t("menu_save_project"),
                        intent: "primary",
                        // 保存取消/失败/命中版本冲突时对话框须保持打开以便重试，
                        // 关闭由 saveUnsavedAndContinue 内部决定，故不自动关闭。
                        autoClose: false,
                        onClick: saveUnsavedAndContinue,
                    },
                ]}
            />

            {/* Project file version newer than this build — ask before attempting load */}
            <AppDialog
                open={projectVersionDialog.open}
                onOpenChange={(open) => {
                    if (!open) {
                        setProjectVersionDialog((current) => ({ ...current, open: false }));
                    }
                }}
                title={t("project_version_too_new_title")}
                message={t("project_version_too_new_desc")
                    .replace("{fileVersion}", String(projectVersionDialog.fileVersion || "?"))
                    .replace(
                        "{currentVersion}",
                        String(projectVersionDialog.currentVersion || "?"),
                    )}
                tone="warning"
                size="sm"
                actions={[
                    {
                        id: "cancel",
                        label: t("progress_cancel"),
                        onClick: cancelContinueLoadingNewerProject,
                    },
                    {
                        id: "continue",
                        label: t("project_version_too_new_continue"),
                        intent: "primary",
                        onClick: confirmContinueLoadingNewerProject,
                    },
                ]}
            />

            {/* 保存/另存为目标已存在版本不一致的工程文件 — 覆盖前询问用户 */}
            <AppDialog
                open={Boolean(saveVersionConflictDialog)}
                onOpenChange={(open) => {
                    if (!open) {
                        dispatch(closeSaveVersionConflictDialog());
                    }
                }}
                title={t("save_version_conflict_title")}
                /*
                 * 这是全应用最长的单条提示（343 字符），而它讲的是"覆盖会降级、
                 * 可能丢参数"。此前它以 11px 弱化色渲染在 400px 列里 —— 约 7 行
                 * 全应用最小最淡的字。改走 `message` 并标为 danger。
                 */
                message={
                    saveVersionConflictDialog?.existingIsNewer
                        ? t("save_version_conflict_desc_higher")
                              .replace(
                                  "{existingVersion}",
                                  String(saveVersionConflictDialog.existingVersion),
                              )
                              .replace(
                                  "{currentVersion}",
                                  String(saveVersionConflictDialog.currentVersion),
                              )
                        : t("save_version_conflict_desc_lower")
                              .replace(
                                  "{existingVersion}",
                                  String(saveVersionConflictDialog?.existingVersion ?? "?"),
                              )
                              .replace(
                                  "{currentVersion}",
                                  String(saveVersionConflictDialog?.currentVersion ?? "?"),
                              )
                }
                tone="danger"
                size="md"
                actions={[
                    {
                        id: "cancel",
                        label: t("progress_cancel"),
                        onClick: cancelSaveVersionConflict,
                    },
                    {
                        id: "save-as",
                        label: t("save_version_conflict_save_as"),
                        onClick: saveAsFromVersionConflict,
                    },
                    {
                        id: "continue",
                        label: t("save_version_conflict_continue"),
                        intent: "danger",
                        onClick: continueForceSave,
                    },
                ]}
            />

            {/* Recapture missing media dialog — grid: file status / file / processing status / ignore / action */}
            <AppDialog
                open={sourceFileChangedDialog.open}
                onOpenChange={(open) => {
                    if (!open) {
                        closeSourceFileChangedDialog();
                    }
                }}
                title={t("recapture_missing_media_title")}
                description={t("recapture_missing_media_desc")}
                size="xl"
                actions={[
                    {
                        id: "ok",
                        label: t("ok"),
                        intent: "primary",
                        disabled:
                            sourceFileAnyProcessing ||
                            sourceFileChangedDialog.changes.some(
                                (item) => item.action === "pending",
                            ),
                        onClick: closeSourceFileChangedDialog,
                    },
                ]}
            >
                {/*
                 * 外层不滚、内层滚（见下面列表上的注释）：这一层只是把 body 变成
                 * flex 列，好让列表用 `flex-1 min-h-0` 吃掉剩余高度。
                 */}
                <div className="flex h-full min-h-0 flex-col">
                    <Flex justify="between" align="center" gap="2" mt="2" wrap="wrap">
                        <Flex gap="1" align="center" className="shrink-0">
                            <span className="shrink-0 text-qt-micro text-qt-text-muted">
                                {t("recapture_missing_media_search_mode_label")}
                            </span>
                            <WheelSelect
                                className="h-6 shrink-0 rounded border border-qt-border bg-qt-base px-1 py-0.5 text-qt-micro text-qt-text focus:outline-hidden focus:ring-1 focus:ring-qt-highlight/30"
                                value={sourceFileSearchMode}
                                disabled={
                                    sourceFileSearchBusy ||
                                    sourceFileAnyProcessing ||
                                    !sourceFileChangedDialog.changes.some(
                                        (item) =>
                                            item.action === "pending" || item.action === "failed",
                                    )
                                }
                                onValueChange={(value) =>
                                    setSourceFileSearchMode(value as "file_name" | "extension_hash")
                                }
                            >
                                <option value="file_name">
                                    {t("recapture_missing_media_search_mode_file_name")}
                                </option>
                                <option value="extension_hash">
                                    {t("recapture_missing_media_search_mode_extension_hash")}
                                </option>
                            </WheelSelect>
                            <Button
                                size="1"
                                variant="soft"
                                disabled={
                                    sourceFileSearchBusy ||
                                    sourceFileAnyProcessing ||
                                    !sourceFileChangedDialog.changes.some(
                                        (item) =>
                                            item.action === "pending" || item.action === "failed",
                                    )
                                }
                                onClick={() => void searchSourceFileReplacements()}
                            >
                                {sourceFileSearchBusy
                                    ? t("recapture_missing_media_searching")
                                    : t("recapture_missing_media_search_folder")}
                            </Button>
                        </Flex>
                        <Flex gap="1" align="center" className="shrink-0">
                            <Button
                                size="1"
                                variant="soft"
                                disabled={sourceFileAnyProcessing || sourceFileReloadAllTotal === 0}
                                onClick={() => void reloadAllModifiedSourceFiles()}
                            >
                                {t("recapture_missing_media_reload_all")}
                            </Button>
                            <Button
                                size="1"
                                variant="soft"
                                disabled={sourceFileAnyProcessing || sourceFileSearchBusy}
                                onClick={() => void refreshSourceFileChanges()}
                            >
                                {t("recapture_missing_media_refresh")}
                            </Button>
                            <Button
                                size="1"
                                variant="soft"
                                color="gray"
                                disabled={sourceFileAnyProcessing}
                                onClick={() => void resetAllSourceFileChanges()}
                            >
                                {t("recapture_missing_media_reset_all")}
                            </Button>
                            <Button
                                size="1"
                                variant="soft"
                                color="gray"
                                disabled={
                                    sourceFileAnyProcessing ||
                                    !sourceFileChangedDialog.changes.some(
                                        (item) =>
                                            item.action !== "ignored" &&
                                            item.action !== "reloaded" &&
                                            item.action !== "replaced" &&
                                            item.action !== "processing",
                                    )
                                }
                                onClick={ignoreAllSourceFileChanges}
                            >
                                {t("recapture_missing_media_ignore_all")}
                            </Button>
                        </Flex>
                    </Flex>

                    {sourceFileSearchMatchTotal > 0 && (
                        <Flex
                            justify="between"
                            align="center"
                            gap="2"
                            mt="1"
                            className="rounded border border-qt-border bg-qt-base px-2 py-1.5"
                            wrap="wrap"
                        >
                            <span className="hs-type-label min-w-0 truncate">
                                {t("recapture_missing_media_search_result_summary")
                                    .replace("{total}", String(sourceFileSearchMatchTotal))
                                    .replace("{exact}", String(sourceFileSearchExactTotal))
                                    .replace("{selected}", String(sourceFileSelectedApplyTotal))}
                            </span>
                            <Flex gap="1" align="center" className="shrink-0">
                                {(sourceFileExactApplyTotal > 0 ||
                                    sourceFileSelectedApplyTotal > 0) && (
                                    <>
                                        <Button
                                            size="1"
                                            variant="soft"
                                            color="green"
                                            disabled={
                                                sourceFileAnyProcessing ||
                                                sourceFileExactApplyTotal === 0
                                            }
                                            onClick={() => void applyAllExactSourceFileMatches()}
                                        >
                                            {t("recapture_missing_media_apply_all_exact")}
                                        </Button>
                                        <Button
                                            size="1"
                                            variant="soft"
                                            disabled={
                                                sourceFileAnyProcessing ||
                                                sourceFileSelectedApplyTotal === 0
                                            }
                                            onClick={() => void applyAllSelectedSourceFileMatches()}
                                        >
                                            {t("recapture_missing_media_apply_all_selected")}
                                        </Button>
                                    </>
                                )}
                            </Flex>
                        </Flex>
                    )}

                    {/*
                     * 对话框 body 已经是 `overflow-y-auto`，这里若再给一个固定的
                     * `max-h-[320px]` 就会出现两条竖直滚动条，而里面那条滚下去什么
                     * 也看不到。改为参与上面的 flex 列：`flex-1 min-h-0` 让列表吃
                     * 掉剩余高度，body 因此永不溢出，只剩一条滚动条。
                     */}
                    <div className="hs-scroll-gutter-flush mt-2 min-h-0 flex-1 overflow-auto rounded border border-qt-border bg-qt-base p-1">
                        <div className="grid grid-cols-[64px_minmax(0,1fr)_76px_64px_84px_48px] items-center gap-2 border-b border-qt-border px-1 py-1 text-qt-micro font-semibold text-qt-text-muted">
                            <div>{t("recapture_missing_media_col_file_status")}</div>
                            <div>{t("recapture_missing_media_col_file")}</div>
                            <div>{t("recapture_missing_media_col_process_status")}</div>
                            <div />
                            <div className="text-right">
                                {t("recapture_missing_media_col_action")}
                            </div>
                            <div className="text-right">
                                {t("recapture_missing_media_reset_item")}
                            </div>
                        </div>
                        {sourceFileChangedDialog.changes.map((item) => {
                            // 【为什么带 source_path】同一 clip 以两个路径、同种变更
                            // 出现时（替换后旧/新路径并存），`clip_id::change` 会撞出
                            // 重复 key，React 列表协调异常。路径参与后 key 唯一。
                            const itemKey = `${item.clip_id}::${item.source_path}::${item.change}`;
                            const isBusy = item.action === "processing";
                            const isProcessed =
                                item.action === "ignored" ||
                                item.action === "reloaded" ||
                                item.action === "replaced";
                            const statusBadgeClass =
                                item.action === "ignored"
                                    ? "border border-qt-border bg-qt-base text-qt-text-muted"
                                    : item.action === "reloaded" || item.action === "replaced"
                                      ? "border border-qt-success-border bg-qt-success-bg text-qt-success-text"
                                      : item.action === "failed"
                                        ? "border border-qt-danger-border bg-qt-danger-bg text-qt-danger-text"
                                        : item.action === "processing"
                                          ? "border border-qt-info-border bg-qt-info-bg text-qt-info-text"
                                          : "border border-qt-border bg-qt-base text-qt-text-muted";
                            const statusLabel =
                                item.action === "ignored"
                                    ? t("recapture_missing_media_item_ignored")
                                    : item.action === "reloaded"
                                      ? t("recapture_missing_media_item_reloaded")
                                      : item.action === "replaced"
                                        ? t("recapture_missing_media_item_replaced")
                                        : item.action === "failed"
                                          ? t("recapture_missing_media_item_failed")
                                          : item.action === "processing"
                                            ? t("recapture_missing_media_item_processing")
                                            : t("recapture_missing_media_item_pending");
                            const useReplaceAction =
                                item.change === "deleted" ||
                                Boolean(item.reloadAttempted) ||
                                item.action === "ignored" ||
                                item.action === "reloaded" ||
                                item.action === "replaced";
                            return (
                                <div
                                    key={itemKey}
                                    className="grid grid-cols-[64px_minmax(0,1fr)_76px_64px_84px_48px] items-center gap-2 border-b border-qt-border px-1 py-1.5 text-qt-xs last:border-b-0"
                                >
                                    <div
                                        className={`shrink-0 whitespace-nowrap rounded px-1 py-0.5 text-center text-qt-micro font-semibold leading-none ${
                                            item.change === "deleted"
                                                ? "border border-qt-danger-border bg-qt-danger-bg text-qt-danger-text"
                                                : "border border-qt-warning-border bg-qt-warning-bg text-qt-warning-text"
                                        }`}
                                    >
                                        {item.change === "deleted"
                                            ? t("recapture_missing_media_status_deleted")
                                            : t("recapture_missing_media_status_modified")}
                                    </div>
                                    <div className="min-w-0">
                                        <div className="truncate" data-tooltip={item.source_path}>
                                            <span className="font-medium">{item.clip_name}</span>
                                            <span className="text-qt-text-muted">
                                                {" "}
                                                — {item.source_path}
                                            </span>
                                        </div>
                                        {item.reloadedPath && (
                                            <div
                                                className="mt-0.5 flex items-center gap-1 truncate text-qt-micro text-qt-success-text"
                                                data-tooltip={item.reloadedPath}
                                            >
                                                <span className="shrink-0 font-semibold">
                                                    {item.action === "reloaded"
                                                        ? t("recapture_missing_media_reloaded_path")
                                                        : t(
                                                              "recapture_missing_media_replaced_path",
                                                          )}
                                                </span>
                                                <span className="truncate">
                                                    {item.reloadedPath}
                                                </span>
                                            </div>
                                        )}
                                        {!isProcessed &&
                                            item.candidates &&
                                            item.candidates.length > 0 && (
                                                <div className="mt-1 flex items-center gap-1">
                                                    <WheelSelect
                                                        className="min-w-0 flex-1 rounded border border-qt-border bg-qt-base px-1 py-0.5 text-qt-micro text-qt-text focus:outline-hidden focus:ring-1 focus:ring-qt-highlight/30"
                                                        value={item.selectedCandidatePath ?? ""}
                                                        disabled={isBusy}
                                                        onValueChange={(value) =>
                                                            selectSourceFileMatchCandidate(
                                                                item.clip_id,
                                                                value,
                                                            )
                                                        }
                                                    >
                                                        {item.candidates.map((candidate) => (
                                                            <option
                                                                key={candidate.path}
                                                                value={candidate.path}
                                                            >
                                                                {candidate.exact_hash
                                                                    ? tVars(
                                                                          "recapture_missing_media_exact_option",
                                                                          { path: candidate.path },
                                                                      )
                                                                    : candidate.path}
                                                            </option>
                                                        ))}
                                                    </WheelSelect>
                                                    <Button
                                                        size="1"
                                                        variant="soft"
                                                        disabled={
                                                            isBusy || !item.selectedCandidatePath
                                                        }
                                                        onClick={() =>
                                                            void applySelectedSourceFileMatch(item)
                                                        }
                                                    >
                                                        {t("recapture_missing_media_use_selected")}
                                                    </Button>
                                                </div>
                                            )}
                                        {!isProcessed &&
                                            item.candidates &&
                                            item.candidates.length === 0 && (
                                                <div className="mt-1 truncate text-qt-micro text-qt-text-muted">
                                                    {t("recapture_missing_media_search_no_matches")}
                                                </div>
                                            )}
                                    </div>
                                    <div
                                        className={`shrink-0 whitespace-nowrap rounded px-1.5 py-0.5 text-center text-qt-micro font-semibold leading-none ${statusBadgeClass}`}
                                    >
                                        {statusLabel}
                                    </div>
                                    <div className="flex justify-start">
                                        <Button
                                            size="1"
                                            variant="soft"
                                            color="gray"
                                            disabled={isBusy || isProcessed}
                                            onClick={() => void ignoreSourceFileChangeItem(item)}
                                        >
                                            {t("recapture_missing_media_ignore")}
                                        </Button>
                                    </div>
                                    <div className="flex justify-end">
                                        <Button
                                            size="1"
                                            variant="soft"
                                            disabled={isBusy}
                                            onClick={() =>
                                                useReplaceAction
                                                    ? void replaceSourceFileChangeItem(item)
                                                    : void reloadSourceFileChangeItem(item)
                                            }
                                        >
                                            {useReplaceAction
                                                ? t("recapture_missing_media_replace")
                                                : t("recapture_missing_media_reload")}
                                        </Button>
                                    </div>
                                    <div className="flex justify-end">
                                        <Button
                                            size="1"
                                            variant="soft"
                                            color="gray"
                                            disabled={isBusy}
                                            onClick={() => resetSourceFileChangeItem(item.clip_id)}
                                        >
                                            {t("recapture_missing_media_reset_item")}
                                        </Button>
                                    </div>
                                </div>
                            );
                        })}
                    </div>
                    <Flex justify="between" align="center" gap="2" mt="3" wrap="wrap">
                        <span className="hs-type-label">
                            {t("recapture_missing_media_summary")
                                .replace(
                                    "{ignored}",
                                    String(
                                        sourceFileChangedDialog.changes.filter(
                                            (item) => item.action === "ignored",
                                        ).length,
                                    ),
                                )
                                .replace(
                                    "{reloaded}",
                                    String(
                                        sourceFileChangedDialog.changes.filter(
                                            (item) => item.action === "reloaded",
                                        ).length,
                                    ),
                                )
                                .replace(
                                    "{replaced}",
                                    String(
                                        sourceFileChangedDialog.changes.filter(
                                            (item) => item.action === "replaced",
                                        ).length,
                                    ),
                                )
                                .replace("{total}", String(sourceFileChangedDialog.changes.length))}
                        </span>
                    </Flex>
                </div>
            </AppDialog>
        </>
    );
}
