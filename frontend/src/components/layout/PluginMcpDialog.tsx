/**
 * Plug-in Agent MCP dialog: the same three-step wizard as the App dialog, but
 * for the per-host-process Hub: it can toggle the Hub, test the connection, show
 * HTTP/stdio client configurations, pick a target (ARA document or Capture
 * session) and grant that target's permissions.
 */
import { useCallback, useEffect, useState } from "react";

import { useI18n } from "../../i18n/I18nProvider";
import type { McpActivity, PluginMcpGuideInfo } from "../../services/api/mcp";
import {
    pluginMcpApi,
    type PluginMcpPermissionsPatch,
    type PluginMcpStatus,
} from "../../services/api/mcp";
import { listen } from "../../services/hostEvents";
import { AppButton, AppDialog, AppStatusChip, AppSwitchRow } from "../../ui";
import {
    McpActivityChips,
    McpAllowedFoldersList,
    McpClientConfigSection,
    McpRecentOperationsList,
} from "./McpDialogShared";

/** Placeholder shown only when the real App executable path is unknown. */
const STDIO_CONFIG_PLACEHOLDER = JSON.stringify(
    {
        mcpServers: {
            "HiFiShifter-Plugin": {
                command: "<path to HiFiShifter>",
                args: ["--mcp-stdio", "--mcp-plugin"],
            },
        },
    },
    null,
    2,
);

export function PluginMcpDialog({
    open,
    onOpenChange,
}: {
    open: boolean;
    onOpenChange: (open: boolean) => void;
}) {
    const { t, tVars } = useI18n();
    const [status, setStatus] = useState<PluginMcpStatus | null>(null);
    const [message, setMessage] = useState("");
    const [testResult, setTestResult] = useState("");
    const [busy, setBusy] = useState(false);
    const [selectedTargetId, setSelectedTargetId] = useState<string | null>(null);
    const [copiedTargetId, setCopiedTargetId] = useState<string | null>(null);
    const [guide, setGuide] = useState<PluginMcpGuideInfo | null>(null);
    const [showGuide, setShowGuide] = useState(false);

    const apply = useCallback(
        (next: PluginMcpStatus) => {
            setStatus(next);
            if (!next.ok) setMessage(next.message ?? t("plugin_mcp_error"));
        },
        [t],
    );

    useEffect(() => {
        if (!open) return;
        let disposed = false;
        let stopStatus: (() => void) | undefined;
        let stopActivity: (() => void) | undefined;
        pluginMcpApi
            .status()
            .then((next) => {
                if (!disposed) apply(next);
            })
            .catch((error: unknown) => {
                if (!disposed) setMessage(String(error));
            });
        void pluginMcpApi
            .guideInfo()
            .then((next) => {
                if (!disposed) setGuide(next);
            })
            .catch(() => undefined);
        void listen<PluginMcpStatus>("mcp_status_changed", (event) => {
            if (!disposed && event.payload) apply(event.payload);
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
    }, [open, apply]);

    // Keep a valid selection whenever the target list or current target changes.
    useEffect(() => {
        if (!status) return;
        setSelectedTargetId((previous) => {
            if (previous && status.targets.some((target) => target.target_id === previous)) {
                return previous;
            }
            return status.current_target_id ?? status.targets[0]?.target_id ?? null;
        });
    }, [status]);

    const connectionTest = status?.connection_test;
    useEffect(() => {
        if (!connectionTest) return;
        setTestResult(
            connectionTest.ok
                ? tVars("mcp_test_ok", { ms: connectionTest.latency_ms ?? 0 })
                : tVars("mcp_test_failed", {
                      message: connectionTest.message ?? connectionTest.code ?? "unknown",
                  }),
        );
    }, [connectionTest, tVars]);

    const toggle = async () => {
        if (!status || busy) return;
        setBusy(true);
        try {
            const next = status.enabled
                ? await pluginMcpApi.disable()
                : await pluginMcpApi.enable();
            apply(next);
            setMessage("");
        } catch (error) {
            setMessage(String(error));
        } finally {
            setBusy(false);
        }
    };

    const currentTarget =
        status?.targets.find((target) => target.target_id === selectedTargetId) ?? null;
    const historyBackend = currentTarget?.capabilities_summary?.history_backend ?? "local";
    const recent = status?.recent_operations ?? [];
    const canUndoAgentStep =
        status?.enabled &&
        currentTarget?.target_id === status?.current_target_id &&
        historyBackend === "local" &&
        recent.some((entry) => entry.tool === "hfs_edit" && entry.ok !== false);

    const patchPermissions = async (patch: PluginMcpPermissionsPatch) => {
        if (!currentTarget) return;
        const permissions = currentTarget.permissions;
        try {
            const next = await pluginMcpApi.setPermissions(currentTarget.target_id, {
                edit_document: patch.edit_document ?? permissions.edit_document,
                control_ui: patch.control_ui ?? permissions.control_ui,
                allow_overwrite: patch.allow_overwrite ?? permissions.allow_overwrite,
                file_roots: patch.file_roots ?? permissions.file_roots,
            });
            apply(next);
            if (next.ok) setMessage(t("plugin_mcp_permission_saved"));
        } catch (error) {
            setMessage(tVars("plugin_mcp_permissions_failed", { message: String(error) }));
        }
    };

    const addFolder = async () => {
        if (!currentTarget) return;
        try {
            const picked = await pluginMcpApi.pickDirectory();
            if (!picked.ok || !picked.path) return;
            const roots = currentTarget.permissions.file_roots;
            if (roots.includes(picked.path)) return;
            await patchPermissions({ file_roots: [...roots, picked.path] });
        } catch (error) {
            setMessage(String(error));
        }
    };

    const testConnection = async () => {
        try {
            setTestResult("");
            const result = await pluginMcpApi.testConnection();
            if (!result.ok) {
                setMessage(result.message ?? t("plugin_mcp_error"));
            }
        } catch (error) {
            setMessage(String(error));
        }
    };

    const openDocs = async () => {
        if (guide?.doc_path) {
            try {
                await pluginMcpApi.openDocs();
                return;
            } catch (error) {
                setMessage(String(error));
            }
        }
        setShowGuide((value) => !value);
    };

    const undoLastAgentStep = async () => {
        try {
            const result = await pluginMcpApi.undoLastAgentStep();
            if (result.ok === false) {
                setMessage(String(result.message ?? t("plugin_mcp_error")));
            }
            apply(await pluginMcpApi.status());
        } catch (error) {
            setMessage(String(error));
        }
    };

    const copyText = async (text: string, done?: () => void) => {
        try {
            await navigator.clipboard.writeText(text);
            done?.();
        } catch (error) {
            setMessage(String(error));
        }
    };

    const kindLabel = (kind: string) =>
        kind === "capture" ? t("plugin_mcp_kind_capture") : t("plugin_mcp_kind_ara_document");

    return (
        <AppDialog
            open={open}
            onOpenChange={(next) => {
                if (!next) setShowGuide(false);
                onOpenChange(next);
            }}
            title={t("plugin_mcp_title")}
            description={t("plugin_mcp_description")}
            size="lg"
            actions={[
                {
                    id: "close",
                    label: t("close"),
                    onClick: () => {
                        setShowGuide(false);
                        onOpenChange(false);
                    },
                },
            ]}
        >
            <div className="flex flex-col gap-3">
                <div className="flex flex-wrap items-center gap-2">
                    <AppStatusChip tone={status?.enabled ? "success" : "neutral"}>
                        {status?.enabled
                            ? tVars("plugin_mcp_running", { port: status.port ?? 0 })
                            : t("plugin_mcp_stopped")}
                    </AppStatusChip>
                    <McpActivityChips enabled={status?.enabled} activity={status?.activity} />
                    {status?.host ? <span className="hs-type-caption">{status.host}</span> : null}
                </div>

                <section className="flex flex-col gap-2">
                    <h3 className="hs-type-label font-medium">{t("plugin_mcp_step_enable")}</h3>
                    <div className="flex flex-wrap gap-2">
                        <AppButton disabled={!status || busy} onClick={() => void toggle()}>
                            {status?.enabled ? t("plugin_mcp_disable") : t("plugin_mcp_enable")}
                        </AppButton>
                        <AppButton
                            disabled={!status?.enabled || status?.connection_test_running === true}
                            onClick={() => void testConnection()}
                        >
                            {t("mcp_test_connection")}
                        </AppButton>
                        <AppButton
                            disabled={!guide?.markdown && !guide?.doc_path}
                            aria-expanded={guide?.doc_path ? undefined : showGuide}
                            onClick={() => void openDocs()}
                        >
                            {showGuide ? t("close") : t("mcp_open_docs")}
                        </AppButton>
                    </div>
                    {guide?.guide_version ? (
                        <span className="hs-type-caption">
                            {tVars("plugin_mcp_guide_version", {
                                version: guide.guide_version,
                            })}
                        </span>
                    ) : null}
                    {showGuide && guide?.markdown ? (
                        <div className="max-h-64 overflow-auto rounded border border-qt-border bg-qt-base p-2">
                            <pre className="whitespace-pre-wrap text-xs">{guide.markdown}</pre>
                        </div>
                    ) : null}
                    {testResult ? (
                        <span className="hs-type-body" role="status">
                            {testResult}
                        </span>
                    ) : null}
                    {status?.enabled && status.endpoint ? (
                        <div className="flex flex-col gap-1">
                            <span className="hs-type-muted">{t("plugin_mcp_endpoint")}</span>
                            <span data-hs-selectable="true" className="hs-type-caption">
                                {status.endpoint}
                            </span>
                            <span className="hs-type-muted">{t("plugin_mcp_token")}</span>
                            <span data-hs-selectable="true" className="hs-type-caption">
                                {status.token}
                            </span>
                            <span className="hs-type-caption">{t("plugin_mcp_token_note")}</span>
                            <span className="hs-type-caption">
                                {t("plugin_mcp_token_rotate_http")}
                            </span>
                        </div>
                    ) : null}
                </section>

                {status?.enabled ? (
                    <section className="flex flex-col gap-2">
                        <h3 className="hs-type-label font-medium">{t("plugin_mcp_step_client")}</h3>
                        <McpClientConfigSection
                            clientConfig={status.client_config}
                            clientConfigStdio={status.client_config_stdio}
                            httpHint={t("mcp_config_http_hint")}
                            stdioHint={t("mcp_config_stdio_hint")}
                            stdioMissing={t("plugin_mcp_stdio_missing")}
                            stdioPlaceholder={STDIO_CONFIG_PLACEHOLDER}
                            note={t("plugin_mcp_token_rotate_http")}
                            defaultTab="stdio"
                        />
                    </section>
                ) : null}

                <section className="flex flex-col gap-1.5">
                    <h3 className="hs-type-label font-medium">{t("plugin_mcp_step_target")}</h3>
                    <span className="hs-type-muted">{t("plugin_mcp_targets")}</span>
                    {status && status.targets.length > 0 ? (
                        <ul className="flex flex-col gap-2">
                            {status.targets.map((target) => (
                                <li key={target.target_id} className="flex flex-col gap-1">
                                    <div className="flex flex-wrap items-center gap-2">
                                        <AppButton
                                            intent={
                                                target.target_id === selectedTargetId
                                                    ? "primary"
                                                    : "default"
                                            }
                                            aria-pressed={target.target_id === selectedTargetId}
                                            onClick={() => setSelectedTargetId(target.target_id)}
                                        >
                                            {target.name}
                                        </AppButton>
                                        <AppStatusChip tone="neutral">
                                            {kindLabel(target.kind)}
                                        </AppStatusChip>
                                        <span className="hs-type-caption">{target.host_kind}</span>
                                        <span className="hs-type-caption">
                                            {target.view_attached
                                                ? t("plugin_mcp_target_view_attached")
                                                : t("plugin_mcp_target_view_detached")}
                                        </span>
                                        {target.is_current ? (
                                            <AppStatusChip tone="success">
                                                {t("plugin_mcp_this_document")}
                                            </AppStatusChip>
                                        ) : null}
                                    </div>
                                    <div className="flex flex-wrap items-center gap-2">
                                        <span className="hs-type-caption font-mono">
                                            {target.target_id}
                                        </span>
                                        <AppButton
                                            onClick={() =>
                                                void copyText(target.target_id, () => {
                                                    setCopiedTargetId(target.target_id);
                                                    window.setTimeout(
                                                        () => setCopiedTargetId(null),
                                                        2000,
                                                    );
                                                })
                                            }
                                        >
                                            {copiedTargetId === target.target_id
                                                ? t("plugin_mcp_target_id_copied")
                                                : t("plugin_mcp_copy_target_id")}
                                        </AppButton>
                                        <span className="hs-type-caption">
                                            {tVars("plugin_mcp_bound_sessions", {
                                                count: target.bound_sessions ?? 0,
                                            })}
                                        </span>
                                    </div>
                                    <div className="flex flex-wrap items-center gap-2">
                                        <span className="hs-type-caption">
                                            {tVars("plugin_mcp_target_permissions_summary", {
                                                edit: target.permissions.edit_document
                                                    ? t("plugin_mcp_on")
                                                    : t("plugin_mcp_off"),
                                                ui: target.permissions.control_ui
                                                    ? t("plugin_mcp_on")
                                                    : t("plugin_mcp_off"),
                                                files: target.permissions.file_roots.length,
                                            })}
                                        </span>
                                        <span className="hs-type-caption">
                                            {target.capabilities_summary?.history_backend === "host"
                                                ? t("plugin_mcp_history_host")
                                                : t("plugin_mcp_history_local")}
                                        </span>
                                        <span
                                            className="hs-type-caption font-mono"
                                            data-tooltip={target.revision}
                                        >
                                            {target.revision.length > 28
                                                ? `${target.revision.slice(0, 28)}…`
                                                : target.revision}
                                        </span>
                                    </div>
                                </li>
                            ))}
                        </ul>
                    ) : (
                        <span className="hs-type-caption">{t("plugin_mcp_no_targets")}</span>
                    )}
                    <span className="hs-type-caption">{t("plugin_mcp_readonly_note")}</span>
                    <span className="hs-type-caption">{t("plugin_mcp_targets_note")}</span>
                    {status?.enabled && currentTarget ? (
                        <section className="flex flex-col gap-1.5">
                            <h4 className="hs-type-label font-medium">
                                {t("plugin_mcp_permissions")}
                            </h4>
                            <AppSwitchRow
                                control="switch"
                                label={t("plugin_mcp_permission_edit")}
                                hint={t("plugin_mcp_permission_edit_hint")}
                                checked={currentTarget.permissions.edit_document}
                                onCheckedChange={(checked) =>
                                    void patchPermissions({ edit_document: checked })
                                }
                            />
                            <AppSwitchRow
                                control="switch"
                                label={t("plugin_mcp_permission_ui")}
                                hint={t("plugin_mcp_permission_ui_hint")}
                                checked={currentTarget.permissions.control_ui}
                                onCheckedChange={(checked) =>
                                    void patchPermissions({ control_ui: checked })
                                }
                            />
                            <AppSwitchRow
                                control="switch"
                                label={t("plugin_mcp_permission_overwrite")}
                                hint={t("plugin_mcp_permission_overwrite_hint")}
                                checked={currentTarget.permissions.allow_overwrite}
                                onCheckedChange={(checked) =>
                                    void patchPermissions({ allow_overwrite: checked })
                                }
                            />
                            <span className="hs-type-label font-medium">
                                {t("plugin_mcp_allowed_folders")}
                            </span>
                            <McpAllowedFoldersList
                                roots={currentTarget.permissions.file_roots}
                                emptyText={t("plugin_mcp_allowed_folders_empty")}
                                addLabel={t("plugin_mcp_allowed_folder_add")}
                                removeLabel={t("plugin_mcp_allowed_folder_remove")}
                                onAdd={() => void addFolder()}
                                onRemove={(root) =>
                                    void patchPermissions({
                                        file_roots: currentTarget.permissions.file_roots.filter(
                                            (entry) => entry !== root,
                                        ),
                                    })
                                }
                            />
                        </section>
                    ) : null}
                </section>

                {status?.enabled ? (
                    <section className="flex flex-col gap-2">
                        <h3 className="hs-type-label font-medium">{t("plugin_mcp_step_prompt")}</h3>
                        <span className="hs-type-body">{t("mcp_example_prompt_label")}</span>
                        <textarea
                            readOnly
                            value={t("plugin_mcp_example_prompt")}
                            rows={4}
                            aria-label={t("mcp_example_prompt_label")}
                            className="w-full rounded bg-qt-base p-2 text-xs select-text"
                        />
                        <div>
                            <AppButton
                                onClick={() =>
                                    void copyText(t("plugin_mcp_example_prompt"), () =>
                                        setMessage(t("plugin_mcp_prompt_copied")),
                                    )
                                }
                            >
                                {t("plugin_mcp_copy_prompt")}
                            </AppButton>
                        </div>
                    </section>
                ) : null}

                {status?.enabled ? (
                    <section className="flex flex-col gap-1.5">
                        <h3 className="hs-type-label font-medium">{t("plugin_mcp_step_recent")}</h3>
                        <div>
                            <AppButton
                                disabled={!canUndoAgentStep}
                                onClick={() => void undoLastAgentStep()}
                            >
                                {t("mcp_undo_last_agent_step")}
                            </AppButton>
                        </div>
                        {historyBackend === "host" ? (
                            <span className="hs-type-caption">{t("plugin_mcp_undo_in_daw")}</span>
                        ) : null}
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
