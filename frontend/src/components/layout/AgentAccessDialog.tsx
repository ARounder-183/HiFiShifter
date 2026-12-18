/**
 * Unified Agent MCP settings dialog for the standalone App and the DAW plug-in.
 *
 * The default view answers only four questions: is the Agent allowed to connect,
 * which object does it act on, may it edit, and how do I connect / what changed?
 * Every technical detail (tokens, ports, raw client configs, target diagnostics)
 * lives behind the collapsed “Advanced settings” disclosure.
 */
import { useEffect, useState } from "react";

import { useAppDispatch, useAppSelector } from "../../app/hooks";
import { undoRemote } from "../../features/session/sessionSlice";
import {
    selectedAgentAccessTarget,
    type AgentAccessPermissionsPatch,
    type AgentAccessPreferencesPatch,
    type AgentAccessTarget,
    type AgentAccessView,
} from "../../features/agentAccess/agentAccessModel";
import {
    addAgentAccessFolder,
    refreshAgentAccess,
    selectAgentAccessTarget,
    setAgentAccessEnabled,
    setAgentAccessPermissions,
    setAgentAccessPreferences,
    testAgentAccessConnection,
    useAgentAccess,
} from "../../features/agentAccess/agentAccessStore";
import { useI18n } from "../../i18n/I18nProvider";
import type { MessageKey } from "../../i18n/messages";
import { fileBrowserApi } from "../../services/api/fileBrowser";
import { pluginMcpApi } from "../../services/api/mcp";
import {
    AppButton,
    AppDialog,
    AppField,
    AppNumberField,
    AppSegmentedControl,
    AppSelect,
    AppStatusChip,
    AppSwitchRow,
    type AppStatusTone,
} from "../../ui";

/** Shown only when the real App executable path is unknown. */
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

type ClientPreset = "generic" | "cursor" | "claude" | "codex";
type ConnectionMode = "http" | "stdio";

const CLIENT_PRESET_LABELS: Record<ClientPreset, MessageKey> = {
    generic: "agent_access_client_generic",
    cursor: "agent_access_client_cursor",
    claude: "agent_access_client_claude",
    codex: "agent_access_client_codex",
};

const CLIENT_PRESET_HINTS: Record<ClientPreset, MessageKey> = {
    generic: "agent_access_client_generic_hint",
    cursor: "agent_access_client_cursor_hint",
    claude: "agent_access_client_claude_hint",
    codex: "agent_access_client_codex_hint",
};

function phaseLabel(view: AgentAccessView): MessageKey {
    switch (view.phase) {
        case "editing":
            return "agent_access_status_editing";
        case "rendering":
            return "agent_access_status_rendering";
        case "waiting":
            return "agent_access_status_tool_waiting";
        case "stopping":
            return "agent_access_status_stopping";
        case "connected":
            return "agent_access_status_connected";
        default:
            return "agent_access_status_waiting";
    }
}

function phaseTone(view: AgentAccessView): AppStatusTone {
    switch (view.phase) {
        case "editing":
        case "rendering":
        case "waiting":
            return "warning";
        case "connected":
            return "success";
        default:
            return "neutral";
    }
}

function kindLabelKey(kind: AgentAccessTarget["kind"]): MessageKey {
    if (kind === "capture") return "agent_access_target_kind_capture";
    if (kind === "ara-document") return "agent_access_target_kind_ara";
    return "agent_access_target_kind_project";
}

export function AgentAccessDialog({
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
    const { view, error } = useAgentAccess();

    const [message, setMessage] = useState("");
    const [testResult, setTestResult] = useState("");
    const [testing, setTesting] = useState(false);
    const [advancedOpen, setAdvancedOpen] = useState(false);
    const [morePermissionsOpen, setMorePermissionsOpen] = useState(false);
    const [showGuide, setShowGuide] = useState(false);
    const [connectionMode, setConnectionMode] = useState<ConnectionMode>("http");
    const [clientPreset, setClientPreset] = useState<ClientPreset>("generic");
    const [copiedTargetId, setCopiedTargetId] = useState<string | null>(null);

    const selectedTarget = selectedAgentAccessTarget(view);

    useEffect(() => {
        if (!open) {
            setMessage("");
            setTestResult("");
            setAdvancedOpen(false);
            setMorePermissionsOpen(false);
            setShowGuide(false);
            setTesting(false);
            return;
        }
        void refreshAgentAccess();
    }, [open]);

    const viewSurface = view?.surface;
    useEffect(() => {
        if (!viewSurface) return;
        setConnectionMode(viewSurface === "plugin" ? "stdio" : "http");
    }, [viewSurface]);

    if (!view) {
        return (
            <AppDialog
                open={open}
                onOpenChange={onOpenChange}
                title={t("agent_access_title")}
                description={t("agent_access_description")}
                size="lg"
            >
                <span className="hs-type-body text-qt-text-muted">{t("agent_access_loading")}</span>
            </AppDialog>
        );
    }

    const activeView = view;

    const canUndoAgentStep =
        activeView.surface === "app"
            ? historyPosition > 0 && historyRecords[historyPosition]?.source === "agent"
            : Boolean(
                  selectedTarget &&
                  selectedTarget.id === view.currentTargetId &&
                  selectedTarget.historyBackend === "local" &&
                  view.recentEdits.length > 0,
              );

    const editAllowed = selectedTarget?.permissions.edit ?? false;
    const statusText = tVars("agent_access_status_line", {
        status: t(phaseLabel(view)),
        state: t(editAllowed ? "agent_access_state_edit" : "agent_access_state_readonly"),
    });

    function handleEnabled(checked: boolean) {
        setMessage("");
        setTestResult("");
        void setAgentAccessEnabled(checked).then((result) => {
            if (!result.ok) {
                setMessage(
                    tVars("agent_access_error", {
                        message: result.message ?? t("agent_access_error_generic"),
                    }),
                );
            }
        });
    }

    function handlePermission(patch: AgentAccessPermissionsPatch) {
        void setAgentAccessPermissions(selectedTarget?.id ?? null, patch).then((result) => {
            if (result.ok) setMessage(t("agent_access_permission_saved"));
            else
                setMessage(
                    tVars("agent_access_permissions_failed", {
                        message: result.message ?? t("agent_access_error_generic"),
                    }),
                );
        });
    }

    function handlePreferences(patch: AgentAccessPreferencesPatch) {
        void setAgentAccessPreferences(patch).then((result) => {
            if (result.ok) {
                setMessage(
                    t(
                        patch.tokenEnabled !== undefined && activeView.enabled
                            ? "agent_access_token_restarted"
                            : "agent_access_preferences_saved",
                    ),
                );
            } else {
                setMessage(
                    tVars("agent_access_preferences_failed", {
                        message: result.message ?? t("agent_access_error_generic"),
                    }),
                );
            }
        });
    }

    function handleAddFolder() {
        void addAgentAccessFolder(selectedTarget?.id ?? null).then((result) => {
            if (!result.ok) {
                setMessage(
                    tVars("agent_access_permissions_failed", {
                        message: result.message ?? t("agent_access_error_generic"),
                    }),
                );
            }
        });
    }

    function handleRemoveFolder(root: string) {
        if (!selectedTarget) return;
        handlePermission({
            fileRoots: selectedTarget.permissions.fileRoots.filter((entry) => entry !== root),
        });
    }

    async function handleTestConnection() {
        setTesting(true);
        setTestResult("");
        try {
            const result = await testAgentAccessConnection();
            setTestResult(
                result.ok
                    ? tVars("agent_access_test_ok", { ms: result.latency_ms ?? 0 })
                    : tVars("agent_access_test_failed", {
                          message: result.message ?? result.code ?? "unknown",
                      }),
            );
        } catch (caught) {
            setTestResult(tVars("agent_access_test_failed", { message: String(caught) }));
        } finally {
            setTesting(false);
        }
    }

    async function copyText(text: string, successKey: MessageKey) {
        try {
            await navigator.clipboard.writeText(text);
            setMessage(t(successKey));
        } catch (caught) {
            setMessage(tVars("agent_access_copy_failed", { message: String(caught) }));
        }
    }

    const activeConfig =
        connectionMode === "http"
            ? activeView.connection.clientConfig
            : activeView.connection.clientConfigStdio;
    const stdioUnavailable =
        activeView.surface === "plugin" &&
        connectionMode === "stdio" &&
        !activeView.connection.clientConfigStdio;
    const activeConfigText = stdioUnavailable
        ? STDIO_CONFIG_PLACEHOLDER
        : JSON.stringify(activeConfig ?? {}, null, 2);

    async function handleCopyDefaultConfig() {
        const preferred =
            activeView.surface === "plugin"
                ? (activeView.connection.clientConfigStdio ?? activeView.connection.clientConfig)
                : (activeView.connection.clientConfig ?? activeView.connection.clientConfigStdio);
        if (!preferred) {
            setMessage(t("agent_access_config_unavailable"));
            return;
        }
        await copyText(JSON.stringify(preferred, null, 2), "agent_access_copied");
    }

    async function handleOpenDocs() {
        const docs = activeView.docs;
        if (docs.docPath) {
            if (activeView.surface === "plugin") {
                try {
                    await pluginMcpApi.openDocs();
                    return;
                } catch {
                    // Fall through to the embedded guide below.
                }
            } else {
                try {
                    await fileBrowserApi.openPathWithDefaultApp(docs.docPath);
                    return;
                } catch (caught) {
                    setMessage(String(caught));
                    return;
                }
            }
        }
        if (docs.markdown) {
            setShowGuide((value) => !value);
            return;
        }
        setMessage(t("agent_access_docs_missing"));
    }

    async function handleUndo() {
        try {
            if (activeView.surface === "plugin") {
                const result = (await pluginMcpApi.undoLastAgentStep()) as {
                    ok?: boolean;
                    message?: string;
                };
                if (result?.ok === false) {
                    setMessage(
                        tVars("agent_access_undo_failed", {
                            message: result.message ?? t("agent_access_error_generic"),
                        }),
                    );
                    return;
                }
                await refreshAgentAccess();
            } else {
                await dispatch(undoRemote());
            }
        } catch (caught) {
            setMessage(tVars("agent_access_undo_failed", { message: String(caught) }));
        }
    }

    async function copyTargetId(target: AgentAccessTarget) {
        try {
            await navigator.clipboard.writeText(target.id);
            setCopiedTargetId(target.id);
            window.setTimeout(() => setCopiedTargetId(null), 2000);
        } catch (caught) {
            setMessage(tVars("agent_access_copy_failed", { message: String(caught) }));
        }
    }

    return (
        <AppDialog
            open={open}
            onOpenChange={onOpenChange}
            title={t("agent_access_title")}
            description={t("agent_access_description")}
            size="lg"
        >
            <div className="flex flex-col gap-3">
                {message || error ? (
                    <span className="hs-type-body" role="status">
                        {message || tVars("agent_access_error", { message: error ?? "" })}
                    </span>
                ) : null}

                <AppSwitchRow
                    control="switch"
                    label={t("agent_access_enable")}
                    checked={view.enabled}
                    onCheckedChange={(checked) => void handleEnabled(checked)}
                />

                {view.enabled ? (
                    <>
                        <div className="flex flex-wrap items-center gap-2">
                            <AppStatusChip tone={phaseTone(view)}>{statusText}</AppStatusChip>
                        </div>

                        {view.surface === "plugin" ? (
                            view.targets.length === 0 ? (
                                <span className="hs-type-body text-qt-text-muted">
                                    {t("agent_access_target_empty")}
                                </span>
                            ) : view.targets.length === 1 ? (
                                <div className="hs-type-body">
                                    <span className="text-qt-text-muted">
                                        {t("agent_access_target")}:{" "}
                                    </span>
                                    {view.targets[0].name}
                                </div>
                            ) : (
                                <AppField label={t("agent_access_target")}>
                                    <AppSelect
                                        value={view.selectedTargetId ?? ""}
                                        options={view.targets.map((target) => ({
                                            value: target.id,
                                            label: target.name,
                                        }))}
                                        onValueChange={(value) => selectAgentAccessTarget(value)}
                                        ariaLabel={t("agent_access_target")}
                                    />
                                </AppField>
                            )
                        ) : null}

                        {selectedTarget ? (
                            <section className="flex flex-col gap-1.5">
                                <span className="hs-type-caption">
                                    {view.surface === "plugin"
                                        ? tVars("agent_access_permission_scope", {
                                              target: selectedTarget.name,
                                          })
                                        : t("agent_access_permission_scope_project")}
                                </span>
                                <AppSwitchRow
                                    control="switch"
                                    label={t("agent_access_permission_edit")}
                                    hint={t("agent_access_permission_edit_hint")}
                                    checked={selectedTarget.permissions.edit}
                                    onCheckedChange={(checked) =>
                                        void handlePermission({ edit: checked })
                                    }
                                />
                                <div>
                                    <AppButton
                                        intent="subtle"
                                        size="sm"
                                        aria-expanded={morePermissionsOpen}
                                        onClick={() => setMorePermissionsOpen((value) => !value)}
                                    >
                                        {t("agent_access_more_permissions")}
                                    </AppButton>
                                </div>
                                {morePermissionsOpen ? (
                                    <div className="flex flex-col gap-1.5">
                                        <AppSwitchRow
                                            control="switch"
                                            label={t("agent_access_permission_control")}
                                            hint={t("agent_access_permission_control_hint")}
                                            checked={selectedTarget.permissions.controlUi}
                                            onCheckedChange={(checked) =>
                                                void handlePermission({ controlUi: checked })
                                            }
                                        />
                                        <AppSwitchRow
                                            control="switch"
                                            label={t("agent_access_permission_overwrite")}
                                            hint={t("agent_access_permission_overwrite_hint")}
                                            checked={selectedTarget.permissions.overwrite}
                                            onCheckedChange={(checked) =>
                                                void handlePermission({ overwrite: checked })
                                            }
                                        />
                                        <div className="flex flex-col gap-1">
                                            <span className="hs-type-label font-medium">
                                                {t("agent_access_allowed_folders")}
                                            </span>
                                            {selectedTarget.permissions.fileRoots.length === 0 ? (
                                                <span className="hs-type-caption">
                                                    {t("agent_access_allowed_folders_empty")}
                                                </span>
                                            ) : (
                                                <ul className="flex flex-col gap-1">
                                                    {selectedTarget.permissions.fileRoots.map(
                                                        (root) => (
                                                            <li
                                                                key={root}
                                                                className="flex items-center gap-2"
                                                            >
                                                                <span className="hs-type-caption min-w-0 flex-1 truncate">
                                                                    {root}
                                                                </span>
                                                                <AppButton
                                                                    size="sm"
                                                                    onClick={() =>
                                                                        handleRemoveFolder(root)
                                                                    }
                                                                >
                                                                    {t(
                                                                        "agent_access_allowed_folder_remove",
                                                                    )}
                                                                </AppButton>
                                                            </li>
                                                        ),
                                                    )}
                                                </ul>
                                            )}
                                            <div>
                                                <AppButton
                                                    size="sm"
                                                    onClick={() => void handleAddFolder()}
                                                >
                                                    {t("agent_access_allowed_folder_add")}
                                                </AppButton>
                                            </div>
                                            {selectedTarget.permissions.privateRoot ? (
                                                <span className="hs-type-body text-qt-text-muted">
                                                    {tVars("agent_access_private_output", {
                                                        path: selectedTarget.permissions
                                                            .privateRoot,
                                                    })}
                                                </span>
                                            ) : null}
                                        </div>
                                    </div>
                                ) : null}
                            </section>
                        ) : null}

                        <div className="flex flex-wrap gap-2">
                            <AppButton onClick={() => void handleCopyDefaultConfig()}>
                                {t("agent_access_copy_config")}
                            </AppButton>
                            <AppButton
                                disabled={!view.docs.available}
                                onClick={() => void handleOpenDocs()}
                            >
                                {t("agent_access_open_docs")}
                            </AppButton>
                        </div>
                        {!view.docs.available ? (
                            <span className="hs-type-body text-qt-text-muted" role="status">
                                {t("agent_access_docs_missing")}
                            </span>
                        ) : null}
                        {showGuide && view.docs.markdown ? (
                            <div className="max-h-64 overflow-auto rounded border border-qt-border bg-qt-base p-2">
                                <pre className="whitespace-pre-wrap text-xs">
                                    {view.docs.markdown}
                                </pre>
                            </div>
                        ) : null}

                        {view.recentEdits.length > 0 ? (
                            <section className="flex flex-col gap-1">
                                <h3 className="hs-type-label font-medium">
                                    {t("agent_access_recent_edits")}
                                </h3>
                                <ul className="flex flex-col gap-1">
                                    {view.recentEdits.slice(0, 3).map((edit) => (
                                        <li key={edit.id} className="hs-type-body">
                                            {edit.label ?? t("agent_access_undo_last")}
                                        </li>
                                    ))}
                                </ul>
                                {selectedTarget?.historyBackend === "host" ? (
                                    <span className="hs-type-caption">
                                        {t("agent_access_undo_in_daw")}
                                    </span>
                                ) : (
                                    <div>
                                        <AppButton
                                            size="sm"
                                            disabled={!canUndoAgentStep}
                                            onClick={() => void handleUndo()}
                                        >
                                            {t("agent_access_undo")}
                                        </AppButton>
                                    </div>
                                )}
                            </section>
                        ) : null}

                        <div>
                            <AppButton
                                intent="subtle"
                                size="sm"
                                aria-expanded={advancedOpen}
                                onClick={() => setAdvancedOpen((value) => !value)}
                            >
                                {t("agent_access_advanced")}
                            </AppButton>
                        </div>

                        {advancedOpen ? (
                            <div className="flex flex-col gap-4">
                                <section className="flex flex-col gap-2">
                                    <h3 className="hs-type-label font-medium">
                                        {t("agent_access_connection_title")}
                                    </h3>
                                    <div className="flex flex-wrap items-center gap-2">
                                        <AppButton
                                            disabled={testing}
                                            onClick={() => void handleTestConnection()}
                                        >
                                            {t("agent_access_test_connection")}
                                        </AppButton>
                                        {testResult ? (
                                            <span className="hs-type-body" role="status">
                                                {testResult}
                                            </span>
                                        ) : null}
                                    </div>
                                    <AppField label={t("agent_access_connection_mode")}>
                                        <AppSegmentedControl<ConnectionMode>
                                            value={connectionMode}
                                            options={[
                                                {
                                                    value: "http",
                                                    label: t("agent_access_mode_http"),
                                                },
                                                {
                                                    value: "stdio",
                                                    label: t("agent_access_mode_stdio"),
                                                },
                                            ]}
                                            onChange={setConnectionMode}
                                            ariaLabel={t("agent_access_connection_mode")}
                                        />
                                    </AppField>
                                    <AppField label={t("agent_access_client")}>
                                        <AppSelect
                                            value={clientPreset}
                                            options={(
                                                Object.keys(CLIENT_PRESET_LABELS) as ClientPreset[]
                                            ).map((preset) => ({
                                                value: preset,
                                                label: t(CLIENT_PRESET_LABELS[preset]),
                                            }))}
                                            onValueChange={(value) =>
                                                setClientPreset(value as ClientPreset)
                                            }
                                            ariaLabel={t("agent_access_client")}
                                        />
                                    </AppField>
                                    <span className="hs-type-body text-qt-text-muted">
                                        {t(CLIENT_PRESET_HINTS[clientPreset])}
                                    </span>
                                    <span className="hs-type-body text-qt-text-muted">
                                        {connectionMode === "http"
                                            ? t("agent_access_config_http_hint")
                                            : view.surface === "plugin" &&
                                                !view.connection.clientConfigStdio
                                              ? t("agent_access_stdio_missing")
                                              : t("agent_access_config_stdio_hint")}
                                    </span>
                                    <textarea
                                        readOnly
                                        value={activeConfigText}
                                        rows={8}
                                        aria-label={t("agent_access_config_label")}
                                        className="w-full rounded bg-qt-base p-2 font-mono text-xs select-text"
                                    />
                                    <div className="flex flex-wrap gap-2">
                                        <AppButton
                                            onClick={() =>
                                                void copyText(
                                                    activeConfigText,
                                                    "agent_access_copied",
                                                )
                                            }
                                        >
                                            {connectionMode === "http"
                                                ? t("agent_access_copy_http")
                                                : t("agent_access_copy_stdio")}
                                        </AppButton>
                                    </div>
                                </section>

                                <section className="flex flex-col gap-2">
                                    <h3 className="hs-type-label font-medium">
                                        {t("agent_access_security_title")}
                                    </h3>
                                    {view.capabilities.tokenPreference ? (
                                        <>
                                            <AppSwitchRow
                                                control="switch"
                                                label={t("agent_access_token")}
                                                hint={t("agent_access_token_hint")}
                                                checked={view.connection.tokenEnabled}
                                                onCheckedChange={(checked) =>
                                                    void handlePreferences({
                                                        tokenEnabled: checked,
                                                    })
                                                }
                                            />
                                            <span className="hs-type-caption">
                                                {t("agent_access_token_rotate_hint")}
                                            </span>
                                        </>
                                    ) : (
                                        <>
                                            <span className="hs-type-body">
                                                {t("agent_access_token_always_on")}
                                            </span>
                                            <span className="hs-type-caption">
                                                {t("agent_access_token_plugin_note")}
                                            </span>
                                            <span className="hs-type-caption">
                                                {t("agent_access_token_rotate_plugin")}
                                            </span>
                                        </>
                                    )}
                                </section>

                                {view.capabilities.startupPreferences ||
                                view.capabilities.portPreference ? (
                                    <section className="flex flex-col gap-2">
                                        <h3 className="hs-type-label font-medium">
                                            {t("agent_access_startup_title")}
                                        </h3>
                                        {view.capabilities.startupPreferences ? (
                                            <AppSwitchRow
                                                control="switch"
                                                label={t("agent_access_start_on_launch")}
                                                hint={t("agent_access_start_on_launch_hint")}
                                                checked={view.connection.startOnLaunch}
                                                onCheckedChange={(checked) =>
                                                    void handlePreferences({
                                                        startOnLaunch: checked,
                                                    })
                                                }
                                            />
                                        ) : null}
                                        {view.capabilities.portPreference ? (
                                            <AppField
                                                label={t("agent_access_port")}
                                                hint={t("agent_access_port_hint")}
                                            >
                                                <AppNumberField
                                                    value={view.connection.preferredPort ?? 0}
                                                    unit="integer"
                                                    min={0}
                                                    max={65535}
                                                    width={140}
                                                    suffix={t("agent_access_port_suffix")}
                                                    ariaLabel={t("agent_access_port")}
                                                    onCommit={(value) =>
                                                        void handlePreferences({
                                                            preferredPort:
                                                                value === 0 ? null : value,
                                                        })
                                                    }
                                                />
                                            </AppField>
                                        ) : null}
                                    </section>
                                ) : null}

                                <section className="flex flex-col gap-2">
                                    <h3 className="hs-type-label font-medium">
                                        {t("agent_access_diagnostics_title")}
                                    </h3>
                                    {view.docs.guideVersion ? (
                                        <span className="hs-type-caption">
                                            {tVars("agent_access_guide_version", {
                                                version: view.docs.guideVersion,
                                            })}
                                        </span>
                                    ) : null}
                                    {view.docs.docPath ? (
                                        <span className="hs-type-caption break-all">
                                            {tVars("agent_access_doc_path", {
                                                path: view.docs.docPath,
                                            })}
                                        </span>
                                    ) : null}
                                    {view.docs.guideRoot ? (
                                        <span className="hs-type-caption break-all">
                                            {tVars("agent_access_guide_root", {
                                                path: view.docs.guideRoot,
                                            })}
                                        </span>
                                    ) : null}
                                    {view.surface === "plugin" && selectedTarget ? (
                                        <div className="flex flex-col gap-1">
                                            <h4 className="hs-type-label font-medium">
                                                {t("agent_access_target_details")}
                                            </h4>
                                            <span className="hs-type-caption">
                                                {t(kindLabelKey(selectedTarget.kind))}
                                            </span>
                                            <span className="hs-type-caption break-all">
                                                {tVars("agent_access_target_id", {
                                                    id: selectedTarget.id,
                                                })}
                                            </span>
                                            <div>
                                                <AppButton
                                                    size="sm"
                                                    onClick={() =>
                                                        void copyTargetId(selectedTarget)
                                                    }
                                                >
                                                    {copiedTargetId === selectedTarget.id
                                                        ? t("agent_access_target_id_copied")
                                                        : t("agent_access_copy_target_id")}
                                                </AppButton>
                                            </div>
                                            {selectedTarget.revision ? (
                                                <span className="hs-type-caption break-all">
                                                    {tVars("agent_access_revision", {
                                                        revision: selectedTarget.revision,
                                                    })}
                                                </span>
                                            ) : null}
                                            <span className="hs-type-caption">
                                                {selectedTarget.viewAttached
                                                    ? t("agent_access_view_attached")
                                                    : t("agent_access_view_detached")}
                                            </span>
                                            <span className="hs-type-caption">
                                                {selectedTarget.historyBackend === "host"
                                                    ? t("agent_access_history_host")
                                                    : t("agent_access_history_local")}
                                            </span>
                                            <span className="hs-type-caption">
                                                {tVars("agent_access_bound_sessions", {
                                                    count: selectedTarget.boundSessions,
                                                })}
                                            </span>
                                            {selectedTarget.hostKind ? (
                                                <span className="hs-type-caption">
                                                    {tVars("agent_access_host_kind", {
                                                        kind: selectedTarget.hostKind,
                                                    })}
                                                </span>
                                            ) : null}
                                            {view.diagnostics.host ? (
                                                <span className="hs-type-caption">
                                                    {tVars("agent_access_host", {
                                                        host: view.diagnostics.host,
                                                    })}
                                                </span>
                                            ) : null}
                                            {view.diagnostics.pid ? (
                                                <span className="hs-type-caption">
                                                    {tVars("agent_access_pid", {
                                                        pid: view.diagnostics.pid,
                                                    })}
                                                </span>
                                            ) : null}
                                        </div>
                                    ) : null}
                                </section>

                                <section className="flex flex-col gap-2">
                                    <h3 className="hs-type-label font-medium">
                                        {t("agent_access_example_prompt_label")}
                                    </h3>
                                    <textarea
                                        readOnly
                                        value={t(
                                            view.surface === "plugin"
                                                ? "agent_access_example_prompt_plugin"
                                                : "agent_access_example_prompt",
                                        )}
                                        rows={4}
                                        aria-label={t("agent_access_example_prompt_label")}
                                        className="w-full rounded bg-qt-base p-2 text-xs select-text"
                                    />
                                    <div>
                                        <AppButton
                                            onClick={() =>
                                                void copyText(
                                                    t(
                                                        view.surface === "plugin"
                                                            ? "agent_access_example_prompt_plugin"
                                                            : "agent_access_example_prompt",
                                                    ),
                                                    "agent_access_prompt_copied",
                                                )
                                            }
                                        >
                                            {t("agent_access_copy_prompt")}
                                        </AppButton>
                                    </div>
                                </section>
                            </div>
                        ) : null}
                    </>
                ) : null}
            </div>
        </AppDialog>
    );
}
