import { useCallback, useEffect, useRef, useState } from "react";
import { useAppDispatch, useAppSelector } from "../../app/hooks";
import { undoRemote } from "../../features/session/sessionSlice";
import { useI18n } from "../../i18n/I18nProvider";
import {
    mcpApi,
    type McpActivity,
    type McpGuideInfo,
    type McpStatus,
} from "../../services/api/mcp";
import { fileBrowserApi } from "../../services/api/fileBrowser";
import { listen } from "../../services/hostEvents";
import {
    AppButton,
    AppDialog,
    AppField,
    AppNumberField,
    AppStatusChip,
    AppSwitchRow,
} from "../../ui";
import {
    McpActivityChips,
    McpAllowedFoldersList,
    McpClientConfigSection,
    McpRecentOperationsList,
} from "./McpDialogShared";

/**
 * Agent MCP 设置向导。
 *
 * 【为什么是三段而不是一个开关】普通用户第一眼要回答三个问题：
 * 1）服务开了没有（只读还是可写）；2）配置该粘到哪里；3）接下来对 Agent 说什么。
 * 把权限开关、目录授权与配置示例都塞在同一块纯文本里，等于把开发者文档直接
 * 摊给用户。这里按「开启连接 → 连接客户端 → 发给 Agent」三步排列。
 *
 * 【为什么权限是独立开关】默认只读。编辑工程、控制选区/播放、覆盖已有文件
 * 分别需要用户明确打开，Agent 无法通过工具给自己扩权。
 */
export function McpDialog({
    open,
    onOpenChange,
}: {
    open: boolean;
    onOpenChange: (open: boolean) => void;
}) {
    const { t, tVars } = useI18n();
    const dispatch = useAppDispatch();
    const historyRecords = useAppSelector((state) => state.session.historyRecords);
    const historyPosition = useAppSelector((state) => state.session.historyUndoDepth);
    const currentHistoryStep = historyRecords[historyPosition];
    const canUndoAgentStep = Boolean(historyPosition > 0 && currentHistoryStep?.source === "agent");
    const [status, setStatus] = useState<McpStatus | null>(null);
    const [guide, setGuide] = useState<McpGuideInfo | null>(null);
    const [message, setMessage] = useState("");
    const [testResult, setTestResult] = useState("");
    const statusRef = useRef<McpStatus | null>(null);
    const mutationChain = useRef<Promise<void>>(Promise.resolve());
    const enabledPendingRef = useRef(false);
    const testPendingRef = useRef(false);

    const applyStatus = useCallback((next: McpStatus) => {
        statusRef.current = next;
        setStatus(next);
        if (!next.ok) setMessage(next.message ?? "MCP service failed");
    }, []);

    /**
     * 把会改写 MCP 状态的命令串成一条队列。
     *
     * 【为什么必须串行】每个设置命令提交的是**完整设置快照**（例如
     * set_mcp_preferences 同时带上 token、开机启动和端口）。若两次点击并发，
     * 后一个请求携带的是点击时的旧 status，会把前一次刚保存的字段覆盖回去。
     * 入队后每个任务在执行时才读取 statusRef 里的最新值，因此连续改多个
     * 选项不会互相覆盖。
     *
     * 【为什么不再用全局 busy 禁用控件】每个选项都 setBusy(true) 会把它自己
     * （正持有焦点的开关/输入框）立刻 disabled；Chromium 随即把焦点移回
     * body，Radix Dialog 的 FocusScope 又会把焦点送到第一个可聚焦控件 ——
     * 对话框正文随之滚回顶部。用户看到的就是「改一个选项整个窗口刷新一次」。
     * 设置类操作应当就地完成，不能靠禁用整个对话框来防重入。
     */
    const enqueueMutation = useCallback((task: () => Promise<void>) => {
        const run = mutationChain.current.then(task, task);
        mutationChain.current = run.then(
            () => undefined,
            () => undefined,
        );
        return run;
    }, []);

    useEffect(() => {
        if (!open) return;
        let disposed = false;
        let stopStatus: (() => void) | undefined;
        let stopActivity: (() => void) | undefined;
        void mcpApi
            .status()
            .then((value) => {
                if (!disposed) applyStatus(value);
            })
            .catch((error: unknown) => {
                if (!disposed) setMessage(String(error));
            });
        void mcpApi
            .guideInfo()
            .then((value) => {
                if (!disposed) setGuide(value);
            })
            .catch(() => undefined);
        void listen<McpStatus>("mcp_status_changed", (event) => {
            if (!disposed) applyStatus(event.payload);
        })
            .then((stop) => {
                if (disposed) stop();
                else stopStatus = stop;
            })
            .catch(() => undefined);
        void listen<McpActivity>("mcp_activity_changed", (event) => {
            if (disposed) return;
            const current = statusRef.current;
            if (!current) return;
            const next = { ...current, activity: event.payload };
            statusRef.current = next;
            setStatus(next);
        })
            .then((stop) => {
                if (disposed) stop();
                else stopActivity = stop;
            })
            .catch(() => undefined);
        return () => {
            disposed = true;
            stopStatus?.();
            stopActivity?.();
        };
    }, [open, applyStatus]);

    const permissions = status?.permissions;
    const activity = status?.activity;

    function toggleEnabled() {
        if (enabledPendingRef.current) return;
        enabledPendingRef.current = true;
        void enqueueMutation(async () => {
            const current = statusRef.current;
            if (!current) return;
            setMessage("");
            setTestResult("");
            try {
                const next = await mcpApi.setEnabled(!current.enabled);
                applyStatus(next);
            } catch (error) {
                setMessage(String(error));
            }
        }).finally(() => {
            enabledPendingRef.current = false;
        });
    }

    function patchPreferences(patch: {
        tokenEnabled?: boolean;
        startOnLaunch?: boolean;
        preferredPort?: number | null;
    }) {
        void enqueueMutation(async () => {
            const current = statusRef.current;
            if (!current) return;
            const previousTokenEnabled = current.token_enabled ?? false;
            const tokenEnabled = patch.tokenEnabled ?? previousTokenEnabled;
            const startOnLaunch = patch.startOnLaunch ?? current.start_on_launch ?? false;
            const preferredPort =
                patch.preferredPort !== undefined
                    ? patch.preferredPort
                    : (current.preferred_port ?? null);
            try {
                const next = await mcpApi.setPreferences(
                    tokenEnabled,
                    startOnLaunch,
                    preferredPort,
                );
                applyStatus(next);
                if (
                    current.enabled &&
                    next.enabled &&
                    (next.token_enabled ?? false) !== previousTokenEnabled
                ) {
                    setMessage(t("mcp_token_restarted"));
                } else {
                    setMessage(t("mcp_preferences_saved"));
                }
            } catch (error) {
                setMessage(tVars("mcp_preferences_failed", { message: String(error) }));
            }
        });
    }

    function patchPermissions(patch: {
        editProject?: boolean;
        controlUi?: boolean;
        allowOverwrite?: boolean;
        fileRoots?: string[];
    }) {
        void enqueueMutation(async () => {
            const currentPermissions = statusRef.current?.permissions;
            if (!currentPermissions) return;
            try {
                const next = await mcpApi.setPermissions({
                    editProject: patch.editProject ?? currentPermissions.edit_project,
                    controlUi: patch.controlUi ?? currentPermissions.control_ui,
                    allowOverwrite: patch.allowOverwrite ?? currentPermissions.allow_overwrite,
                    fileRoots: patch.fileRoots ?? currentPermissions.file_roots,
                });
                applyStatus(next);
                if (next.ok) setMessage(t("mcp_permission_saved"));
            } catch (error) {
                setMessage(tVars("mcp_permissions_failed", { message: String(error) }));
            }
        });
    }

    async function addFolder() {
        try {
            const picked = await mcpApi.pickDirectory();
            if (!picked.ok || !picked.path) return;
            const roots = statusRef.current?.permissions?.file_roots ?? [];
            if (roots.includes(picked.path)) return;
            patchPermissions({ fileRoots: [...roots, picked.path] });
        } catch (error) {
            setMessage(String(error));
        }
    }

    async function testConnection() {
        if (testPendingRef.current) return;
        testPendingRef.current = true;
        setTestResult("");
        try {
            const result = await mcpApi.testConnection();
            setTestResult(
                result.ok
                    ? tVars("mcp_test_ok", { ms: result.latency_ms ?? 0 })
                    : tVars("mcp_test_failed", {
                          message: result.message ?? result.code ?? "unknown",
                      }),
            );
        } catch (error) {
            setTestResult(tVars("mcp_test_failed", { message: String(error) }));
        } finally {
            testPendingRef.current = false;
        }
    }

    async function copyText(text: string) {
        try {
            await navigator.clipboard.writeText(text);
            setMessage(t("mcp_copied"));
        } catch (error) {
            setMessage(tVars("mcp_copy_failed", { message: String(error) }));
        }
    }

    async function openDocs() {
        const path = guide?.doc_path;
        if (!path) {
            setMessage(t("mcp_docs_missing"));
            return;
        }
        try {
            await fileBrowserApi.openPathWithDefaultApp(path);
        } catch (error) {
            setMessage(String(error));
        }
    }

    const recent = status?.recent_operations ?? [];

    return (
        <AppDialog
            open={open}
            onOpenChange={onOpenChange}
            title={t("mcp_title")}
            description={t("mcp_description")}
            size="lg"
        >
            <div className="flex flex-col gap-3">
                <div className="flex flex-wrap items-center gap-2">
                    <AppStatusChip tone={status?.enabled ? "success" : "neutral"}>
                        {status?.enabled
                            ? tVars("mcp_status_running", { port: status.port ?? 0 })
                            : t("mcp_status_stopped")}
                    </AppStatusChip>
                    <McpActivityChips enabled={status?.enabled} activity={activity} />
                </div>

                <section className="flex flex-col gap-2">
                    <h3 className="hs-type-label font-medium">{t("mcp_step_enable")}</h3>
                    <span className="hs-type-body text-qt-text-muted">
                        {t("mcp_readonly_hint")}
                    </span>
                    <AppSwitchRow
                        control="switch"
                        label={t("mcp_preference_token")}
                        hint={t("mcp_preference_token_hint")}
                        checked={status?.token_enabled ?? false}
                        disabled={!status}
                        onCheckedChange={(checked) =>
                            void patchPreferences({ tokenEnabled: checked })
                        }
                    />
                    <AppSwitchRow
                        control="switch"
                        label={t("mcp_preference_start_on_launch")}
                        hint={t("mcp_preference_start_on_launch_hint")}
                        checked={status?.start_on_launch ?? false}
                        disabled={!status}
                        onCheckedChange={(checked) =>
                            void patchPreferences({ startOnLaunch: checked })
                        }
                    />
                    <AppField label={t("mcp_preference_port")} hint={t("mcp_preference_port_hint")}>
                        <AppNumberField
                            value={status?.preferred_port ?? 0}
                            unit="integer"
                            min={0}
                            max={65535}
                            width={140}
                            suffix="port"
                            ariaLabel={t("mcp_preference_port")}
                            disabled={!status}
                            onCommit={(value) =>
                                void patchPreferences({
                                    preferredPort: value === 0 ? null : value,
                                })
                            }
                        />
                    </AppField>
                    <div className="flex flex-wrap gap-2">
                        <AppButton disabled={!status} onClick={() => void toggleEnabled()}>
                            {status?.enabled ? t("mcp_stop_service") : t("mcp_enable")}
                        </AppButton>
                        <AppButton
                            disabled={!status?.enabled}
                            onClick={() => void testConnection()}
                        >
                            {t("mcp_test_connection")}
                        </AppButton>
                        <AppButton disabled={!guide?.doc_path} onClick={() => void openDocs()}>
                            {t("mcp_open_docs")}
                        </AppButton>
                    </div>
                    {guide && !guide.doc_path ? (
                        <span className="hs-type-body text-qt-text-muted" role="status">
                            {t("mcp_docs_missing")}
                        </span>
                    ) : null}
                    {testResult ? (
                        <span className="hs-type-body" role="status">
                            {testResult}
                        </span>
                    ) : null}
                </section>

                {status?.enabled && permissions ? (
                    <section className="flex flex-col gap-1.5">
                        <h3 className="hs-type-label font-medium">{t("mcp_permissions_label")}</h3>
                        <AppSwitchRow
                            control="switch"
                            label={t("mcp_permission_edit")}
                            hint={t("mcp_permission_edit_hint")}
                            checked={permissions.edit_project}
                            onCheckedChange={(checked) =>
                                void patchPermissions({ editProject: checked })
                            }
                        />
                        <AppSwitchRow
                            control="switch"
                            label={t("mcp_permission_ui")}
                            hint={t("mcp_permission_ui_hint")}
                            checked={permissions.control_ui}
                            onCheckedChange={(checked) =>
                                void patchPermissions({ controlUi: checked })
                            }
                        />
                        <AppSwitchRow
                            control="switch"
                            label={t("mcp_permission_overwrite")}
                            hint={t("mcp_permission_overwrite_hint")}
                            checked={permissions.allow_overwrite}
                            onCheckedChange={(checked) =>
                                void patchPermissions({ allowOverwrite: checked })
                            }
                        />
                        <div className="mt-1 flex flex-col gap-1">
                            <span className="hs-type-label font-medium">
                                {t("mcp_allowed_folders")}
                            </span>
                            <McpAllowedFoldersList
                                roots={permissions.file_roots}
                                emptyText={t("mcp_allowed_folders_empty")}
                                addLabel={t("mcp_allowed_folder_add")}
                                removeLabel={t("mcp_allowed_folder_remove")}
                                onAdd={() => void addFolder()}
                                onRemove={(root) =>
                                    void patchPermissions({
                                        fileRoots: permissions.file_roots.filter(
                                            (entry) => entry !== root,
                                        ),
                                    })
                                }
                            />
                            {permissions.private_root ? (
                                <span className="hs-type-body text-qt-text-muted">
                                    {tVars("mcp_private_output", {
                                        path: permissions.private_root,
                                    })}
                                </span>
                            ) : null}
                        </div>
                    </section>
                ) : null}

                {status?.enabled ? (
                    <section className="flex flex-col gap-2">
                        <h3 className="hs-type-label font-medium">{t("mcp_step_client")}</h3>
                        <McpClientConfigSection
                            clientConfig={status.client_config}
                            clientConfigStdio={status.client_config_stdio}
                            httpHint={t("mcp_config_http_hint")}
                            stdioHint={t("mcp_config_stdio_hint")}
                            note={t("mcp_token_rotate_hint")}
                        />
                    </section>
                ) : null}

                {status?.enabled ? (
                    <section className="flex flex-col gap-2">
                        <h3 className="hs-type-label font-medium">{t("mcp_step_prompt")}</h3>
                        <span className="hs-type-body">{t("mcp_example_prompt_label")}</span>
                        <textarea
                            readOnly
                            value={t("mcp_example_prompt")}
                            rows={4}
                            aria-label={t("mcp_example_prompt_label")}
                            className="w-full rounded bg-qt-base p-2 text-xs select-text"
                        />
                        <div>
                            <AppButton onClick={() => void copyText(t("mcp_example_prompt"))}>
                                {t("mcp_copy_config")}
                            </AppButton>
                        </div>
                    </section>
                ) : null}

                {status?.enabled ? (
                    <section className="flex flex-col gap-1.5">
                        <h3 className="hs-type-label font-medium">{t("mcp_recent_operations")}</h3>
                        <div>
                            <AppButton
                                disabled={!canUndoAgentStep}
                                onClick={() => void dispatch(undoRemote())}
                            >
                                {t("mcp_undo_last_agent_step")}
                            </AppButton>
                        </div>
                        <McpRecentOperationsList
                            recent={recent}
                            emptyText={t("mcp_recent_operations_empty")}
                        />
                    </section>
                ) : null}

                {message ? (
                    <span className="hs-type-body" role="status">
                        {message}
                    </span>
                ) : null}
            </div>
        </AppDialog>
    );
}
