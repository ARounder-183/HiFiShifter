/**
 * 每应用窗口唯一的命令带宿主: 连接 Redux/键位/搜索设置/活动目标与纯 UI。
 * 它位于应用壳, 不依赖任何具体编辑器组件。
 */
import React from "react";
import { useAppDispatch, useAppSelector } from "../../../app/hooks";
import { useI18n } from "../../../i18n/I18nProvider";
import type { ActionId } from "../../../features/keybindings/types";
import { selectMergedKeybindings } from "../../../features/keybindings/keybindingsSlice";
import { isBlockSelectionActive } from "../../../features/session/toolMode";
import {
    persistUiSettings,
    recordCommandPaletteRecent,
} from "../../../features/session/sessionSlice";
import { getActiveSurface } from "../../../features/uiFocus/focusSurface";
import { buildActionCommands } from "../../../features/commandPalette/actionCommands";
import { buildMidiCommands } from "../../../features/commandPalette/midiCommandAdapter";
import {
    getMidiCommandTargetsVersion,
    resolveActiveMidiCommandTarget,
    subscribeMidiCommandTargets,
} from "../../../features/commandPalette/midiCommandTargets";
import type { CommandScope, PaletteCommand } from "../../../features/commandPalette/commandTypes";
import { CommandPalette } from "./CommandPalette";

export interface CommandPaletteHostProps {
    readonly open: boolean;
    readonly onClose: () => void;
    readonly runAction: (actionId: ActionId) => void;
    /** 独立窗口/测试可替换的对话框打开方式；默认走当前窗口的全局事件。 */
    readonly openEditDialog?: (dialog: string) => void;
}

function scopesForSurface(surface: ReturnType<typeof getActiveSurface>): CommandScope[] {
    switch (surface) {
        case "timeline":
        case "trackHeader":
            return ["app", "timeline", "track"];
        case "pianoRoll":
            return ["app", "pianoRoll"];
        case "midiEditor":
            return ["app", "midiEditor"];
        default:
            return ["app"];
    }
}

export function CommandPaletteHost(props: CommandPaletteHostProps) {
    // 关闭时不订阅选择器、不构表，也不挂键盘/弹出层副作用。
    return props.open ? <CommandPaletteHostContent {...props} /> : null;
}

function CommandPaletteHostContent(props: CommandPaletteHostProps) {
    const { onClose, runAction, openEditDialog: openEditDialogProp } = props;
    const { t, tVars } = useI18n();
    const dispatch = useAppDispatch();
    const keybindings = useAppSelector(selectMergedKeybindings);
    const searchSettings = useAppSelector((state) => state.session.searchSettings);
    const recentIds = useAppSelector((state) => state.session.commandPaletteRecent ?? []);
    const canUndo = useAppSelector((state) => state.session.historyUndoDepth > 0);
    const canRedo = useAppSelector((state) => state.session.historyRedoDepth > 0);
    const hasClipSelection = useAppSelector(
        (state) =>
            state.session.multiSelectedClipIds.length > 0 || state.session.selectedClipId !== null,
    );
    const hasTrackSelection = useAppSelector((state) => state.session.selectedTrackId !== null);
    const hasParamSelection = useAppSelector((state) => state.session.paramSelectionActive);
    const blockSelectionActive = useAppSelector((state) =>
        isBlockSelectionActive(state.session.toolMode, state.session.selectToolMode),
    );
    React.useSyncExternalStore(
        subscribeMidiCommandTargets,
        getMidiCommandTargetsVersion,
        getMidiCommandTargetsVersion,
    );
    const midiTarget = resolveActiveMidiCommandTarget();

    const commands = React.useMemo<readonly PaletteCommand[]>(() => {
        const openEditDialog =
            openEditDialogProp ??
            ((dialog: string) => {
                window.dispatchEvent(
                    new CustomEvent("hifi:openEditDialog", { detail: { dialog } }),
                );
            });
        const all = buildActionCommands({
            t,
            keybindings,
            flags: {
                canUndo,
                canRedo,
                hasClipSelection,
                hasTrackSelection,
                hasParamSelection,
                blockSelectionActive,
            },
            runAction,
            openEditDialog,
        });
        if (!midiTarget) return all;
        return [
            ...all,
            ...buildMidiCommands(
                {
                    getState: () => midiTarget.getState(),
                    runCommand: (command, payload) => midiTarget.runCommand(command, payload),
                },
                { t, keybindings },
            ),
        ];
    }, [
        t,
        keybindings,
        canUndo,
        canRedo,
        hasClipSelection,
        hasTrackSelection,
        hasParamSelection,
        blockSelectionActive,
        runAction,
        openEditDialogProp,
        midiTarget,
    ]);

    const activeScopes = scopesForSurface(getActiveSurface());

    const onRun = React.useCallback(
        (command: PaletteCommand) => {
            // 调用的最后关口再问一次: 打开期间状态可能变了。
            if (command.getDisabledReason() !== null) return;
            dispatch(recordCommandPaletteRecent(command.id));
            void dispatch(persistUiSettings());
            command.run();
        },
        [dispatch],
    );
    return (
        <CommandPalette
            commands={commands}
            activeScopes={activeScopes}
            recentIds={recentIds}
            keybindings={keybindings}
            searchSettings={searchSettings}
            t={t}
            tVars={tVars}
            onRun={onRun}
            onClose={onClose}
        />
    );
}
