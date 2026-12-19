import {
    type AgentAccessPermissionsPatch,
    type AgentAccessTarget,
    type AgentAccessView,
} from "../../../features/agentAccess/agentAccessModel";
import { useI18n } from "../../../i18n/I18nProvider";
import type { MessageKey } from "../../../i18n/messages";
import {
    AppButton,
    AppField,
    AppSelect,
    AppStatusChip,
    AppSwitchRow,
    type AppStatusTone,
} from "../../../ui";
import { AgentAccessPermissions } from "./AgentAccessPermissions";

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

export function AgentAccessSummary({
    view,
    selectedTarget,
    morePermissionsOpen,
    onMorePermissionsOpenChange,
    onEnabledChange,
    onPermission,
    onAddFolder,
    onRemoveFolder,
    onSelectTarget,
}: {
    view: AgentAccessView;
    selectedTarget: AgentAccessTarget | null;
    morePermissionsOpen: boolean;
    onMorePermissionsOpenChange: (open: boolean) => void;
    onEnabledChange: (checked: boolean) => void;
    onPermission: (patch: AgentAccessPermissionsPatch) => void;
    onAddFolder: () => void;
    onRemoveFolder: (root: string) => void;
    onSelectTarget: (targetId: string) => void;
}) {
    const { t, tVars } = useI18n();
    const editAllowed = selectedTarget?.permissions.edit ?? false;
    const statusText = tVars("agent_access_status_line", {
        status: t(phaseLabel(view)),
        state: t(editAllowed ? "agent_access_state_edit" : "agent_access_state_readonly"),
    });
    return (
        <>
            <AppSwitchRow
                control="switch"
                label={t("agent_access_enable")}
                checked={view.enabled}
                onCheckedChange={onEnabledChange}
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
                            <span className="hs-type-body">{view.targets[0].name}</span>
                        ) : (
                            <AppField label={t("agent_access_target")}>
                                <AppSelect
                                    value={view.selectedTargetId ?? ""}
                                    options={view.targets.map((target) => ({
                                        value: target.id,
                                        label: target.name,
                                    }))}
                                    onValueChange={onSelectTarget}
                                    ariaLabel={t("agent_access_target")}
                                />
                            </AppField>
                        )
                    ) : null}
                    {selectedTarget ? (
                        <section className="flex flex-col gap-1.5">
                            <AppSwitchRow
                                control="switch"
                                label={t(
                                    view.surface === "plugin"
                                        ? "agent_access_permission_edit_document"
                                        : "agent_access_permission_edit",
                                )}
                                checked={selectedTarget.permissions.edit}
                                onCheckedChange={(checked) => onPermission({ edit: checked })}
                            />
                            <div>
                                <AppButton
                                    intent="subtle"
                                    size="sm"
                                    aria-expanded={morePermissionsOpen}
                                    onClick={() =>
                                        onMorePermissionsOpenChange(!morePermissionsOpen)
                                    }
                                >
                                    {t("agent_access_more_permissions")}
                                </AppButton>
                            </div>
                            {morePermissionsOpen ? (
                                <AgentAccessPermissions
                                    target={selectedTarget}
                                    onPermission={onPermission}
                                    onAddFolder={onAddFolder}
                                    onRemoveFolder={onRemoveFolder}
                                />
                            ) : null}
                        </section>
                    ) : null}
                </>
            ) : null}
        </>
    );
}
