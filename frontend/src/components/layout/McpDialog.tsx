import { useCallback, useEffect, useMemo, useState } from "react";
import { useAppDispatch, useAppSelector } from "../../app/hooks";
import { undoRemote } from "../../features/session/sessionSlice";
import { useI18n } from "../../i18n/I18nProvider";
import type { MessageKey } from "../../i18n/messages";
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

type ClientTab = "http" | "stdio";
type ClientPreset = "cursor" | "claude" | "codex";

const CLIENT_PRESETS: {
    id: ClientPreset;
    label: MessageKey;
    hint: MessageKey;
}[] = [
    { id: "cursor", label: "mcp_client_cursor", hint: "mcp_client_cursor_hint" },
    { id: "claude", label: "mcp_client_claude", hint: "mcp_client_claude_hint" },
    { id: "codex", label: "mcp_client_codex", hint: "mcp_client_codex_hint" },
];

function phaseKey(activity: McpActivity | undefined): MessageKey {
    switch (activity?.phase) {
        case "editing":
            return "mcp_phase_editing";
        case "rendering":
            return "mcp_phase_rendering";
        case "waiting":
            return "mcp_phase_waiting";
        case "stopping":
            return "mcp_phase_stopping";
        case "connected":
            return "mcp_phase_connected";
        default:
            return "mcp_phase_idle";
    }
}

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
    const { t, tVars, plural } = useI18n();
    const dispatch = useAppDispatch();
    const historyRecords = useAppSelector((state) => state.session.historyRecords);
    const historyPosition = useAppSelector((state) => state.session.historyUndoDepth);
    const currentHistoryStep = historyRecords[historyPosition];
    const canUndoAgentStep = Boolean(historyPosition > 0 && currentHistoryStep?.source === "agent");
    const [status, setStatus] = useState<McpStatus | null>(null);
    const [guide, setGuide] = useState<McpGuideInfo | null>(null);
    const [busy, setBusy] = useState(false);
    const [message, setMessage] = useState("");
    const [testResult, setTestResult] = useState("");
    const [tab, setTab] = useState<ClientTab>("http");
    const [preset, setPreset] = useState<ClientPreset>("cursor");
    const [copied, setCopied] = useState("");

    const applyStatus = useCallback((next: McpStatus) => {
        setStatus(next);
        if (!next.ok) setMessage(next.message ?? "MCP service failed");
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
            setStatus((current) => (current ? { ...current, activity: event.payload } : current));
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

    async function toggleEnabled() {
        setBusy(true);
        setMessage("");
        setTestResult("");
        setCopied("");
        try {
            const next = await mcpApi.setEnabled(!status?.enabled);
            applyStatus(next);
        } catch (error) {
            setMessage(String(error));
        } finally {
            setBusy(false);
        }
    }

    async function patchPreferences(patch: {
        tokenEnabled?: boolean;
        startOnLaunch?: boolean;
        preferredPort?: number | null;
    }) {
        if (!status) return;
        const previous = {
            enabled: status.enabled,
            token_enabled: status.token_enabled ?? false,
            start_on_launch: status.start_on_launch ?? false,
            preferred_port: status.preferred_port ?? null,
        };
        setBusy(true);
        setMessage("");
        try {
            const next = await mcpApi.setPreferences(
                patch.tokenEnabled ?? previous.token_enabled,
                patch.startOnLaunch ?? previous.start_on_launch,
                patch.preferredPort !== undefined ? patch.preferredPort : previous.preferred_port,
            );
            applyStatus(next);
            if (
                previous.enabled &&
                next.enabled &&
                (next.token_enabled ?? false) !== previous.token_enabled
            ) {
                setMessage(t("mcp_token_restarted"));
            } else {
                setMessage(t("mcp_preferences_saved"));
            }
        } catch (error) {
            setMessage(tVars("mcp_preferences_failed", { message: String(error) }));
        } finally {
            setBusy(false);
        }
    }

    async function patchPermissions(patch: {
        editProject?: boolean;
        controlUi?: boolean;
        allowOverwrite?: boolean;
        fileRoots?: string[];
    }) {
        if (!permissions) return;
        setBusy(true);
        setMessage("");
        try {
            const next = await mcpApi.setPermissions({
                editProject: patch.editProject ?? permissions.edit_project,
                controlUi: patch.controlUi ?? permissions.control_ui,
                allowOverwrite: patch.allowOverwrite ?? permissions.allow_overwrite,
                fileRoots: patch.fileRoots ?? permissions.file_roots,
            });
            applyStatus(next);
            if (next.ok) setMessage(t("mcp_permission_saved"));
        } catch (error) {
            setMessage(tVars("mcp_permissions_failed", { message: String(error) }));
        } finally {
            setBusy(false);
        }
    }

    async function addFolder() {
        try {
            const picked = await mcpApi.pickDirectory();
            if (!picked.ok || !picked.path) return;
            if (permissions?.file_roots.includes(picked.path)) return;
            await patchPermissions({
                fileRoots: [...(permissions?.file_roots ?? []), picked.path],
            });
        } catch (error) {
            setMessage(String(error));
        }
    }

    async function testConnection() {
        setBusy(true);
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
            setBusy(false);
        }
    }

    async function copyText(text: string) {
        try {
            await navigator.clipboard.writeText(text);
            setCopied(t("mcp_copied"));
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

    const httpConfig = useMemo(
        () => JSON.stringify(status?.client_config ?? {}, null, 2),
        [status?.client_config],
    );
    const stdioConfig = useMemo(
        () => JSON.stringify(status?.client_config_stdio ?? {}, null, 2),
        [status?.client_config_stdio],
    );
    const configText = tab === "http" ? httpConfig : stdioConfig;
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
                    {status?.enabled ? (
                        <AppStatusChip tone="accent">
                            {activity?.connected_sessions
                                ? plural("mcp_status_connected", activity.connected_sessions)
                                : t("mcp_status_no_clients")}
                        </AppStatusChip>
                    ) : null}
                    {status?.enabled && activity ? (
                        <AppStatusChip tone="neutral">{t(phaseKey(activity))}</AppStatusChip>
                    ) : null}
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
                        disabled={busy || !status}
                        onCheckedChange={(checked) =>
                            void patchPreferences({ tokenEnabled: checked })
                        }
                    />
                    <AppSwitchRow
                        control="switch"
                        label={t("mcp_preference_start_on_launch")}
                        hint={t("mcp_preference_start_on_launch_hint")}
                        checked={status?.start_on_launch ?? false}
                        disabled={busy || !status}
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
                            disabled={busy || !status}
                            onCommit={(value) =>
                                void patchPreferences({
                                    preferredPort: value === 0 ? null : value,
                                })
                            }
                        />
                    </AppField>
                    <div className="flex flex-wrap gap-2">
                        <AppButton disabled={busy || !status} onClick={() => void toggleEnabled()}>
                            {status?.enabled ? t("mcp_stop_service") : t("mcp_enable")}
                        </AppButton>
                        <AppButton
                            disabled={!status?.enabled || busy}
                            onClick={() => void testConnection()}
                        >
                            {t("mcp_test_connection")}
                        </AppButton>
                        <AppButton disabled={!guide?.doc_path} onClick={() => void openDocs()}>
                            {t("mcp_open_docs")}
                        </AppButton>
                    </div>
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
                            disabled={busy}
                            onCheckedChange={(checked) =>
                                void patchPermissions({ editProject: checked })
                            }
                        />
                        <AppSwitchRow
                            control="switch"
                            label={t("mcp_permission_ui")}
                            hint={t("mcp_permission_ui_hint")}
                            checked={permissions.control_ui}
                            disabled={busy}
                            onCheckedChange={(checked) =>
                                void patchPermissions({ controlUi: checked })
                            }
                        />
                        <AppSwitchRow
                            control="switch"
                            label={t("mcp_permission_overwrite")}
                            hint={t("mcp_permission_overwrite_hint")}
                            checked={permissions.allow_overwrite}
                            disabled={busy}
                            onCheckedChange={(checked) =>
                                void patchPermissions({ allowOverwrite: checked })
                            }
                        />
                        <div className="mt-1 flex flex-col gap-1">
                            <span className="hs-type-label font-medium">
                                {t("mcp_allowed_folders")}
                            </span>
                            {permissions.file_roots.length === 0 ? (
                                <span className="hs-type-body text-qt-text-muted">
                                    {t("mcp_allowed_folders_empty")}
                                </span>
                            ) : (
                                <ul className="flex flex-col gap-1">
                                    {permissions.file_roots.map((root) => (
                                        <li key={root} className="flex items-center gap-2">
                                            <span className="hs-type-body min-w-0 flex-1 truncate">
                                                {root}
                                            </span>
                                            <AppButton
                                                disabled={busy}
                                                onClick={() =>
                                                    void patchPermissions({
                                                        fileRoots: permissions.file_roots.filter(
                                                            (entry) => entry !== root,
                                                        ),
                                                    })
                                                }
                                            >
                                                {t("mcp_allowed_folder_remove")}
                                            </AppButton>
                                        </li>
                                    ))}
                                </ul>
                            )}
                            <div>
                                <AppButton disabled={busy} onClick={() => void addFolder()}>
                                    {t("mcp_allowed_folder_add")}
                                </AppButton>
                            </div>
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
                        <div className="flex flex-wrap gap-2">
                            {CLIENT_PRESETS.map((option) => (
                                <AppButton
                                    key={option.id}
                                    disabled={preset === option.id}
                                    onClick={() => setPreset(option.id)}
                                >
                                    {t(option.label)}
                                </AppButton>
                            ))}
                        </div>
                        <span className="hs-type-body text-qt-text-muted">
                            {t(CLIENT_PRESETS.find((option) => option.id === preset)!.hint)}
                        </span>
                        <div className="flex gap-2">
                            <AppButton disabled={tab === "http"} onClick={() => setTab("http")}>
                                {t("mcp_client_http")}
                            </AppButton>
                            <AppButton disabled={tab === "stdio"} onClick={() => setTab("stdio")}>
                                {t("mcp_client_stdio")}
                            </AppButton>
                        </div>
                        <span className="hs-type-body text-qt-text-muted">
                            {tab === "http"
                                ? t("mcp_config_http_hint")
                                : t("mcp_config_stdio_hint")}
                        </span>
                        <textarea
                            readOnly
                            value={configText}
                            rows={9}
                            aria-label={t("mcp_config_label")}
                            className="w-full rounded bg-qt-base p-2 font-mono text-xs select-text"
                        />
                        <div className="flex flex-wrap gap-2">
                            <AppButton disabled={busy} onClick={() => void copyText(configText)}>
                                {tab === "http" ? t("mcp_copy_http") : t("mcp_copy_stdio")}
                            </AppButton>
                            {copied ? (
                                <span className="hs-type-body" role="status">
                                    {copied}
                                </span>
                            ) : null}
                        </div>
                        <span className="hs-type-body text-qt-text-muted">
                            {t("mcp_token_rotate_hint")}
                        </span>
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
                            <AppButton
                                disabled={busy}
                                onClick={() => void copyText(t("mcp_example_prompt"))}
                            >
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
                                disabled={busy || !canUndoAgentStep}
                                onClick={() => void dispatch(undoRemote())}
                            >
                                {t("mcp_undo_last_agent_step")}
                            </AppButton>
                        </div>
                        {recent.length === 0 ? (
                            <span className="hs-type-body text-qt-text-muted">
                                {t("mcp_recent_operations_empty")}
                            </span>
                        ) : (
                            <ul className="flex flex-col gap-1">
                                {recent.slice(0, 5).map((entry, index) => (
                                    <li
                                        key={`${entry.at_ms ?? 0}-${index}`}
                                        className="hs-type-body flex items-center gap-2"
                                    >
                                        <span className="font-mono">{entry.tool}</span>
                                        <span className="min-w-0 flex-1 truncate">
                                            {entry.label ?? ""}
                                        </span>
                                        {entry.ok === false ? (
                                            <AppStatusChip tone="danger">
                                                {tVars("mcp_recent_failed", {
                                                    code: entry.code ?? "UNKNOWN",
                                                })}
                                            </AppStatusChip>
                                        ) : null}
                                    </li>
                                ))}
                            </ul>
                        )}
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
