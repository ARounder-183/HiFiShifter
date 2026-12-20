import { useEffect, useState } from "react";

import { useAppSelector } from "../../../app/hooks";
import {
    agentAccessAccessToken,
    errorText,
    selectedAgentAccessTarget,
    type AgentAccessPermissionsPatch,
    type AgentAccessPreferencesPatch,
} from "../../../features/agentAccess/agentAccessModel";
import {
    addAgentAccessFolder,
    openAgentAccessDocs,
    refreshAgentAccess,
    setAgentAccessEnabled,
    setAgentAccessPermissions,
    setAgentAccessPreferences,
    testAgentAccessConnection,
    undoLastAgentEdit,
    useAgentAccess,
} from "../../../features/agentAccess/agentAccessStore";
import { useI18n } from "../../../i18n/I18nProvider";
import { copyTextToClipboard } from "../../../utils/copyText";

export function useAgentAccessDialog(open: boolean) {
    const { t, tVars } = useI18n();
    const historyRecords = useAppSelector((state) => state.session.historyRecords);
    const historyPosition = useAppSelector((state) => state.session.historyUndoDepth);
    const { view, error } = useAgentAccess();
    const [message, setMessage] = useState("");
    const [testResult, setTestResult] = useState("");
    const [testing, setTesting] = useState(false);
    const [advancedOpen, setAdvancedOpen] = useState(false);
    const [morePermissionsOpen, setMorePermissionsOpen] = useState(false);
    const [showGuide, setShowGuide] = useState(false);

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

    const selectedTarget = selectedAgentAccessTarget(view);
    const canUndoAgentStep =
        view?.surface === "app"
            ? historyPosition > 0 && historyRecords[historyPosition]?.source === "agent"
            : Boolean(
                  selectedTarget &&
                  selectedTarget.id === view?.currentTargetId &&
                  selectedTarget.historyBackend === "local" &&
                  view?.recentEdits.length,
              );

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
                        patch.tokenEnabled !== undefined && view?.enabled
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

    function handleRemoveFolder(folder: string) {
        if (!selectedTarget) return;
        handlePermission({
            fileRoots: selectedTarget.permissions.fileRoots.filter((entry) => entry !== folder),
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
            setTestResult(tVars("agent_access_test_failed", { message: errorText(caught) }));
        } finally {
            setTesting(false);
        }
    }

    async function copyText(text: string, successMessage: string) {
        try {
            const copied = await copyTextToClipboard(text);
            setMessage(copied ? successMessage : t("agent_access_copy_failed_plain"));
        } catch (caught) {
            setMessage(tVars("agent_access_copy_failed", { message: errorText(caught) }));
        }
    }

    function handleCopyField(field: string, value: string) {
        void copyText(value, tVars("agent_access_connect_copied", { field }));
    }

    function handleCopyToken() {
        const token = view ? agentAccessAccessToken(view) : null;
        if (!token) {
            setMessage(t("agent_access_connect_token_unavailable"));
            return;
        }
        void copyText(token, t("agent_access_connect_token_copied"));
    }

    async function handleCopyDefaultConfig() {
        const config = view?.connection.clientConfig;
        if (!config) {
            setMessage(t("agent_access_config_unavailable"));
            return;
        }
        await copyText(JSON.stringify(config, null, 2), t("agent_access_copied"));
    }

    async function handleCopyStdioConfig() {
        const config = view?.connection.clientConfigStdio;
        if (!config) {
            setMessage(t("agent_access_config_unavailable"));
            return;
        }
        await copyText(JSON.stringify(config, null, 2), t("agent_access_copied"));
    }

    async function handleOpenDocs() {
        const docs = view?.docs;
        if (!docs) return;
        if (docs.docPath) {
            try {
                if (await openAgentAccessDocs(docs.docPath)) return;
            } catch (caught) {
                if (!docs.markdown) {
                    setMessage(errorText(caught));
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
        const result = await undoLastAgentEdit();
        if (!result.ok) {
            setMessage(
                tVars("agent_access_undo_failed", {
                    message: result.message ?? t("agent_access_error_generic"),
                }),
            );
        }
    }

    return {
        view,
        error,
        selectedTarget,
        canUndoAgentStep: Boolean(canUndoAgentStep),
        message,
        testResult,
        testing,
        advancedOpen,
        setAdvancedOpen,
        morePermissionsOpen,
        setMorePermissionsOpen,
        showGuide,
        handleEnabled,
        handlePermission,
        handlePreferences,
        handleAddFolder,
        handleRemoveFolder,
        handleTestConnection,
        handleCopyDefaultConfig,
        handleCopyStdioConfig,
        handleCopyField,
        handleCopyToken,
        handleOpenDocs,
        handleUndo,
    };
}
