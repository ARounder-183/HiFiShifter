/**
 * Unified Agent MCP settings dialog for the standalone App and the DAW plug-in.
 *
 * The default view answers only four questions: may the Agent connect, which
 * object does it act on, may it edit, and how do I connect / what changed?
 * Advanced settings contain only real settings; diagnostics, client presets and
 * example prompts live in the docs.
 */
import { selectAgentAccessTarget } from "../../features/agentAccess/agentAccessStore";
import { useI18n } from "../../i18n/I18nProvider";
import { AppButton, AppDialog } from "../../ui";
import { AgentAccessAdvanced } from "./agentAccess/AgentAccessAdvanced";
import { AgentAccessSummary } from "./agentAccess/AgentAccessSummary";
import { useAgentAccessDialog } from "./agentAccess/useAgentAccessDialog";

export function AgentAccessDialog({
    open,
    onOpenChange,
}: {
    open: boolean;
    onOpenChange: (open: boolean) => void;
}) {
    const { t, tVars } = useI18n();
    const dialog = useAgentAccessDialog(open);
    const { view } = dialog;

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

    return (
        <AppDialog
            open={open}
            onOpenChange={onOpenChange}
            title={t("agent_access_title")}
            description={t("agent_access_description")}
            size="lg"
        >
            <div className="flex flex-col gap-3">
                {dialog.message || dialog.error ? (
                    <span className="hs-type-body" role="status">
                        {dialog.message ||
                            tVars("agent_access_error", { message: dialog.error ?? "" })}
                    </span>
                ) : null}

                <AgentAccessSummary
                    view={view}
                    selectedTarget={dialog.selectedTarget}
                    morePermissionsOpen={dialog.morePermissionsOpen}
                    onMorePermissionsOpenChange={dialog.setMorePermissionsOpen}
                    onEnabledChange={dialog.handleEnabled}
                    onPermission={dialog.handlePermission}
                    onAddFolder={dialog.handleAddFolder}
                    onRemoveFolder={dialog.handleRemoveFolder}
                    onSelectTarget={selectAgentAccessTarget}
                />

                {view.enabled ? (
                    <>
                        <div className="flex flex-wrap gap-2">
                            <AppButton
                                disabled={!view.connection.clientConfig}
                                onClick={() => void dialog.handleCopyDefaultConfig()}
                            >
                                {t("agent_access_copy_config")}
                            </AppButton>
                            <AppButton
                                disabled={!view.docs.available}
                                onClick={() => void dialog.handleOpenDocs()}
                            >
                                {t("agent_access_open_docs")}
                            </AppButton>
                        </div>
                        {!view.docs.available ? (
                            <span className="hs-type-body text-qt-text-muted" role="status">
                                {t("agent_access_docs_missing")}
                            </span>
                        ) : null}
                        {dialog.showGuide && view.docs.markdown ? (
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
                                {dialog.selectedTarget?.historyBackend === "host" ? (
                                    <span className="hs-type-caption">
                                        {t("agent_access_undo_in_daw")}
                                    </span>
                                ) : (
                                    <div>
                                        <AppButton
                                            size="sm"
                                            disabled={!dialog.canUndoAgentStep}
                                            onClick={() => void dialog.handleUndo()}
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
                                aria-expanded={dialog.advancedOpen}
                                onClick={() => dialog.setAdvancedOpen((value) => !value)}
                            >
                                {t("agent_access_advanced")}
                            </AppButton>
                        </div>

                        {dialog.advancedOpen ? (
                            <AgentAccessAdvanced
                                view={view}
                                testing={dialog.testing}
                                testResult={dialog.testResult}
                                onTestConnection={() => void dialog.handleTestConnection()}
                                onPreferences={dialog.handlePreferences}
                                onCopyHttp={() => void dialog.handleCopyDefaultConfig()}
                                onCopyStdio={() => void dialog.handleCopyStdioConfig()}
                            />
                        ) : null}
                    </>
                ) : null}
            </div>
        </AppDialog>
    );
}
