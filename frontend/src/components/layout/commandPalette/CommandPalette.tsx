/**
 * 应用级命令带的纯视图与局部键盘模型。
 *
 * 领域命令由 CommandPaletteHost 注入; 本文件不 import 任何编辑器注册表。
 * 键盘动作只从 ActionId 的绑定表匹配, 不写死 ArrowUp / Enter / Escape。
 */
import React from "react";
import { createPortal } from "react-dom";

import { announce } from "../../../a11y/announcerStore";
import type { MessageKey } from "../../../i18n/messages";
import type { ActionId, KeybindingMap } from "../../../features/keybindings/types";
import { formatKeybindingList } from "../../../features/keybindings/keybindingsSlice";
import { matchesAnyKeybinding } from "../../../features/keybindings/useKeybindings";
import type { SearchSettings } from "../../../features/search/searchSettings";
import { useTranslitIndex } from "../../../features/search/useTranslitIndex";
import {
    COMMAND_GROUP_LABEL_KEYS,
    COMMAND_SCOPE_LABEL_KEYS,
    commandGroupOrder,
    type CommandScope,
    type PaletteCommand,
} from "../../../features/commandPalette/commandTypes";
import {
    recentCommandsFor,
    compareCommandDisplayOrder,
} from "../../../features/commandPalette/commandRecent";
import {
    searchCommands,
    type CommandSearchHit,
} from "../../../features/commandPalette/commandSearch";
import { currentCommandScope } from "../../../features/commandPalette/commandContext";
import { MenuBackdrop } from "../../../ui/Menu";
import { menuPortalContainer } from "../../../ui/portalContainer";
import { pushMenuDismissLayer } from "../../../ui/menuDismissStack";
import { useShortcutSuppression } from "../../../ui/shortcutScope";

export interface CommandPaletteProps {
    readonly commands: readonly PaletteCommand[];
    /** 当前可见的作用域，按优先级排列：当前编辑器在前，app 在最后。 */
    readonly activeScopes: readonly CommandScope[];
    readonly recentIds: readonly string[];
    readonly keybindings: KeybindingMap;
    readonly searchSettings: SearchSettings;
    readonly t: (key: MessageKey) => string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
    readonly onRun: (command: PaletteCommand) => void;
    readonly onClose: () => void;
}

interface PaletteRow {
    readonly command: PaletteCommand;
    readonly disabledReason: string | null;
    readonly scopeUnavailable: boolean;
}

interface PaletteSection {
    readonly id: string;
    readonly label: string;
    readonly rows: readonly PaletteRow[];
}

function isScopeAllowed(command: PaletteCommand, scopes: readonly CommandScope[]): boolean {
    return scopes.includes(command.scope);
}

function scopeLabelFor(scope: CommandScope, t: (key: MessageKey) => string): string {
    return t(COMMAND_SCOPE_LABEL_KEYS[scope]);
}

function scopeLabel(command: PaletteCommand, t: (key: MessageKey) => string): string {
    return scopeLabelFor(command.scope, t);
}

function groupLabel(command: PaletteCommand, t: (key: MessageKey) => string): string {
    return t(COMMAND_GROUP_LABEL_KEYS[command.group]);
}

/**
 * 生成当前视图。空查询按“最近 + 当前可执行”展示; 显式浏览时按组展开。
 * 查询态不分最近段, 同一 CommandId 永远只出现一次。
 */
function buildSections(args: {
    readonly query: string;
    readonly commands: readonly PaletteCommand[];
    readonly scopes: readonly CommandScope[];
    readonly scopeMode: "current" | "all";
    readonly browseAll: boolean;
    readonly recentIds: readonly string[];
    readonly hits: readonly CommandSearchHit[];
    readonly t: (key: MessageKey) => string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
}): { sections: PaletteSection[]; otherScopeMatches: number } {
    const { query, commands, scopes, scopeMode, browseAll, recentIds, hits, t, tVars } = args;
    const inScope = (command: PaletteCommand) =>
        scopeMode === "all" || isScopeAllowed(command, scopes);

    const rowFor = (command: PaletteCommand): PaletteRow => {
        const scopeUnavailable = !isScopeAllowed(command, scopes);
        const disabledReason = scopeUnavailable
            ? tVars("command_palette_reason_other_scope", {
                  scope: scopeLabel(command, t),
              })
            : command.getDisabledReason();
        return { command, disabledReason, scopeUnavailable };
    };

    if (query.trim().length > 0) {
        const visibleHits = hits.filter((hit) => inScope(hit.command));
        const otherScopeMatches = hits.length - visibleHits.length;
        if (visibleHits.length === 0) return { sections: [], otherScopeMatches };
        /*
         * 同分时先可执行再不可执行; 其余仍按相关度。排序稳定, id 作为最后兜底。
         */
        const sorted = [...visibleHits].sort((a, b) => {
            if (b.score !== a.score) return b.score - a.score;
            const aRows = rowFor(a.command);
            const bRows = rowFor(b.command);
            const aDisabled = aRows.disabledReason == null ? 0 : 1;
            const bDisabled = bRows.disabledReason == null ? 0 : 1;
            if (aDisabled !== bDisabled) return aDisabled - bDisabled;
            return compareCommandDisplayOrder(a.command, b.command);
        });
        return {
            sections: [
                {
                    id: "results",
                    label: "",
                    rows: sorted.map((hit) => rowFor(hit.command)),
                },
            ],
            otherScopeMatches,
        };
    }

    if (browseAll || scopeMode === "all") {
        const groups = new Map<string, PaletteRow[]>();
        for (const command of commands) {
            if (!inScope(command)) continue;
            const key = scopeMode === "all" ? command.scope + ":" + command.group : command.group;
            const list = groups.get(key) ?? [];
            list.push(rowFor(command));
            groups.set(key, list);
        }
        const sections = [...groups.entries()]
            .map(([id, rows]) => {
                const first = rows[0]!;
                const label =
                    scopeMode === "all"
                        ? scopeLabel(first.command, t) + " · " + groupLabel(first.command, t)
                        : groupLabel(first.command, t);
                return {
                    id,
                    label,
                    rows: [...rows].sort((a, b) => {
                        const aDisabled = a.disabledReason == null ? 0 : 1;
                        const bDisabled = b.disabledReason == null ? 0 : 1;
                        if (aDisabled !== bDisabled) return aDisabled - bDisabled;
                        return compareCommandDisplayOrder(a.command, b.command);
                    }),
                    order:
                        first.command.scope === "app"
                            ? commandGroupOrder(first.command.group)
                            : commandGroupOrder(first.command.group) + 1000,
                };
            })
            .sort((a, b) => a.order - b.order || a.label.localeCompare(b.label))
            .map(({ id, label, rows }) => ({ id, label, rows }));
        return { sections, otherScopeMatches: 0 };
    }

    const scoped = commands.filter(inScope);
    const recent = recentCommandsFor(commands, recentIds, inScope);
    const recentIdsSet = new Set(recent.map((command) => command.id));
    const contextScope = currentCommandScope(scopes);
    const scopePriority = (command: PaletteCommand) => {
        const index = scopes.indexOf(command.scope);
        return index < 0 ? scopes.length : index;
    };
    const available = scoped
        .filter((command) => !recentIdsSet.has(command.id) && command.getDisabledReason() == null)
        .sort((a, b) => {
            const priority = scopePriority(a) - scopePriority(b);
            return priority !== 0 ? priority : compareCommandDisplayOrder(a, b);
        })
        .slice(0, 8)
        .map(rowFor);
    const recentRows = recent.map(rowFor);
    const sections: PaletteSection[] = [];
    if (recentRows.length > 0) {
        sections.push({
            id: "recent",
            label: t("command_palette_recent"),
            rows: recentRows,
        });
    }
    if (available.length > 0) {
        sections.push({
            id: "available",
            label: t("command_palette_available_now") + " · " + scopeLabelFor(contextScope, t),
            rows: available,
        });
    }
    return { sections, otherScopeMatches: 0 };
}

export function CommandPalette(props: CommandPaletteProps) {
    const {
        commands,
        activeScopes,
        recentIds,
        keybindings,
        searchSettings,
        t,
        tVars,
        onRun,
        onClose,
    } = props;

    const [query, setQuery] = React.useState("");
    const [scopeMode, setScopeMode] = React.useState<"current" | "all">("current");
    const [browseAll, setBrowseAll] = React.useState(false);
    const [activeId, setActiveId] = React.useState<string | null>(null);
    const [notice, setNotice] = React.useState<string | null>(null);
    const inputRef = React.useRef<HTMLInputElement | null>(null);
    const panelRef = React.useRef<HTMLDivElement | null>(null);
    const listRef = React.useRef<HTMLDivElement | null>(null);
    const restoreFocusRef = React.useRef(true);
    const previousFocusRef = React.useRef<HTMLElement | null>(null);
    const baseId = React.useId().replace(/:/g, "");
    const contextScope = currentCommandScope(activeScopes);

    useShortcutSuppression(true);

    React.useEffect(() => {
        previousFocusRef.current =
            document.activeElement instanceof HTMLElement ? document.activeElement : null;
        const focusTimer = window.setTimeout(() => inputRef.current?.focus(), 0);
        return () => {
            window.clearTimeout(focusTimer);
            if (restoreFocusRef.current && previousFocusRef.current?.isConnected) {
                previousFocusRef.current.focus();
            }
        };
    }, []);

    React.useEffect(() => pushMenuDismissLayer(panelRef.current, onClose), [onClose]);

    const searchTexts = React.useMemo(() => {
        const texts = new Set<string>();
        for (const command of commands) {
            texts.add(command.label);
            for (const keyword of command.keywords) texts.add(keyword);
        }
        return [...texts];
    }, [commands]);
    const translitIndex = useTranslitIndex(searchTexts, searchSettings);
    const hits = React.useMemo(
        () => (query.trim() ? searchCommands(commands, query, searchSettings, translitIndex) : []),
        [commands, query, searchSettings, translitIndex],
    );
    const view = buildSections({
        query,
        commands,
        scopes: activeScopes,
        scopeMode,
        browseAll,
        recentIds,
        hits,
        t,
        tVars,
    });
    const rows = view.sections.flatMap((section) => section.rows);

    // 选中项用 CommandId 保持; 结果集变时回到第一条可执行行。
    React.useEffect(() => {
        if (activeId && rows.some((row) => row.command.id === activeId)) return;
        const firstEnabled = rows.find((row) => row.disabledReason == null);
        setActiveId(firstEnabled?.command.id ?? rows[0]?.command.id ?? null);
    }, [activeId, rows]);

    const activeIndex = rows.findIndex((row) => row.command.id === activeId);
    const activeRow = activeIndex >= 0 ? rows[activeIndex] : undefined;
    const optionId = React.useCallback(
        (index: number): string => baseId + "-option-" + index,
        [baseId],
    );

    React.useEffect(() => {
        if (activeIndex < 0) return;
        const option = document.getElementById(optionId(activeIndex));
        if (option && typeof option.scrollIntoView === "function") {
            option.scrollIntoView({ block: "nearest" });
        }
    }, [activeIndex, optionId]);

    const close = React.useCallback(() => {
        restoreFocusRef.current = true;
        onClose();
    }, [onClose]);

    const execute = React.useCallback(
        (row: PaletteRow | undefined) => {
            if (!row) return;
            const reason = row.disabledReason;
            if (reason) {
                setNotice(reason);
                announce(row.command.label + ": " + reason);
                return;
            }
            setNotice(null);
            restoreFocusRef.current = false;
            onRun(row.command);
            onClose();
        },
        [onClose, onRun],
    );

    const move = React.useCallback(
        (delta: number) => {
            if (rows.length === 0) return;
            const current = rows.findIndex((row) => row.command.id === activeId);
            const start = current < 0 ? (delta > 0 ? -1 : 0) : current;
            const next = Math.max(0, Math.min(rows.length - 1, start + delta));
            setActiveId(rows[next]?.command.id ?? null);
            setNotice(null);
        },
        [activeId, rows],
    );

    const matches = React.useCallback(
        (event: React.KeyboardEvent<HTMLDivElement>, id: ActionId): boolean =>
            matchesAnyKeybinding(event.nativeEvent, keybindings[id] ?? []),
        [keybindings],
    );

    const onKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
        if (event.nativeEvent.isComposing || event.nativeEvent.keyCode === 229) return;
        if (event.defaultPrevented) return;

        if (event.key === "Tab") {
            const focusable = [
                ...(panelRef.current?.querySelectorAll<HTMLElement>(
                    "input, button:not([disabled])",
                ) ?? []),
            ].filter((el) => el.tabIndex >= 0);
            if (focusable.length > 0) {
                event.preventDefault();
                const at = focusable.indexOf(document.activeElement as HTMLElement);
                const next = event.shiftKey
                    ? at <= 0
                        ? focusable.length - 1
                        : at - 1
                    : at < 0 || at === focusable.length - 1
                      ? 0
                      : at + 1;
                focusable[next]?.focus();
            }
            return;
        }

        const toggle = matches(event, "commandPalette.open");
        if (toggle) {
            event.preventDefault();
            if (!event.repeat) close();
            return;
        }
        if (matches(event, "commandPalette.previous")) {
            event.preventDefault();
            move(-1);
            return;
        }
        if (matches(event, "commandPalette.next")) {
            event.preventDefault();
            move(1);
            return;
        }
        if (matches(event, "commandPalette.pagePrevious")) {
            event.preventDefault();
            move(-8);
            return;
        }
        if (matches(event, "commandPalette.pageNext")) {
            event.preventDefault();
            move(8);
            return;
        }
        if (matches(event, "commandPalette.accept")) {
            event.preventDefault();
            if (!event.repeat) execute(activeRow);
            return;
        }
        if (matches(event, "commandPalette.close")) {
            event.preventDefault();
            if (!event.repeat) close();
        }
    };

    const activeCommand = activeRow?.command;
    const activeDisabledReason = activeRow?.disabledReason ?? null;
    const currentScopeLabel =
        t("command_palette_scope_current") + " · " + scopeLabelFor(contextScope, t);

    let flatIndex = -1;
    const list = (
        <div
            ref={listRef}
            id={baseId + "-list"}
            className="hs-scroll-gutter min-h-0 flex-1 overflow-y-auto p-1"
            role="listbox"
            aria-label={t("command_palette_title")}
        >
            {view.sections.length === 0 ? (
                <div className="hs-type-caption px-2 py-3" data-hs-command-palette-empty>
                    {query.trim()
                        ? t("command_palette_no_results")
                        : t("command_palette_empty_hint")}
                    {query.trim() && view.otherScopeMatches > 0 ? (
                        <button
                            type="button"
                            className="ml-1 underline"
                            onClick={() => {
                                setScopeMode("all");
                                setBrowseAll(true);
                            }}
                        >
                            {tVars("command_palette_no_results_scope_hint", {
                                count: view.otherScopeMatches,
                                scope: t("command_scope_all_editors"),
                            })}
                        </button>
                    ) : null}
                </div>
            ) : (
                view.sections.map((section) => (
                    <div key={section.id} data-hs-command-palette-section={section.id}>
                        {section.label ? (
                            <div className="hs-menu__label px-2 pb-1 pt-2">{section.label}</div>
                        ) : null}
                        {section.rows.map((row) => {
                            flatIndex += 1;
                            const index = flatIndex;
                            const selected = row.command.id === activeId;
                            const disabled = row.disabledReason != null;
                            return (
                                <div
                                    key={row.command.id}
                                    id={optionId(index)}
                                    role="option"
                                    aria-selected={selected}
                                    aria-disabled={disabled || undefined}
                                    data-hs-command-palette-row={row.command.id}
                                    data-disabled={disabled ? "true" : undefined}
                                    className={
                                        "flex w-full cursor-pointer items-baseline gap-3 rounded-[var(--qt-radius-sm)] px-2 text-left " +
                                        (disabled
                                            ? "text-qt-text-muted opacity-70 "
                                            : "text-qt-text ") +
                                        (selected ? "bg-qt-hover " : "")
                                    }
                                    style={{
                                        minHeight: "var(--qt-menu-item-h)",
                                        paddingTop: 4,
                                        paddingBottom: 4,
                                    }}
                                    onPointerEnter={() => setActiveId(row.command.id)}
                                    onClick={() => {
                                        setActiveId(row.command.id);
                                        if (!disabled) {
                                            execute(row);
                                        } else {
                                            setNotice(row.disabledReason);
                                            announce(row.command.label + ": " + row.disabledReason);
                                        }
                                    }}
                                >
                                    <span className="min-w-0 flex-1 truncate hs-type-body">
                                        {row.command.label}
                                    </span>
                                    {scopeMode === "all" ? (
                                        <span className="shrink-0 hs-type-caption">
                                            {scopeLabel(row.command, t)}
                                        </span>
                                    ) : null}
                                    {row.command.shortcut ? (
                                        <span
                                            data-hs-command-palette-shortcut
                                            className="min-w-20 shrink-0 whitespace-nowrap text-right hs-type-mono tabular-nums"
                                        >
                                            {row.command.shortcut}
                                        </span>
                                    ) : null}
                                </div>
                            );
                        })}
                    </div>
                ))
            )}
        </div>
    );

    return createPortal(
        <>
            <MenuBackdrop />
            <div
                ref={panelRef}
                role="dialog"
                aria-modal="true"
                aria-label={t("command_palette_title")}
                data-hs-command-palette
                data-hs-command-palette-context={contextScope}
                className="fixed left-1/2 flex w-[min(640px,92vw)] -translate-x-1/2 flex-col overflow-hidden rounded-[var(--qt-radius-md)] border border-qt-border bg-qt-panel"
                style={{
                    top: "12vh",
                    maxHeight: "min(66vh, 560px)",
                    zIndex: "var(--qt-z-menu)",
                    boxShadow: "var(--qt-menu-shadow)",
                }}
                onKeyDown={onKeyDown}
            >
                <div className="shrink-0 border-b border-qt-border p-2">
                    <input
                        ref={inputRef}
                        type="text"
                        role="combobox"
                        aria-label={t("command_palette_title")}
                        aria-autocomplete="list"
                        aria-expanded="true"
                        aria-controls={baseId + "-list"}
                        aria-describedby={baseId + "-detail"}
                        aria-activedescendant={activeIndex >= 0 ? optionId(activeIndex) : undefined}
                        autoComplete="off"
                        spellCheck={false}
                        value={query}
                        placeholder={t("command_palette_placeholder")}
                        onChange={(event) => {
                            setQuery(event.currentTarget.value);
                            setActiveId(null);
                            setNotice(null);
                        }}
                        className="w-full bg-transparent p-1 text-qt-text outline-none"
                    />
                </div>
                {list}
                <div
                    id={baseId + "-detail"}
                    className="shrink-0 border-t border-qt-border px-3 py-2 hs-type-caption"
                    data-hs-command-palette-detail
                >
                    {notice ? (
                        <span data-hs-command-palette-notice>{notice}</span>
                    ) : activeCommand ? (
                        <>
                            <span>{activeCommand.label}</span>
                            {activeDisabledReason ? (
                                <>
                                    {" · "}
                                    <span>{activeDisabledReason}</span>
                                </>
                            ) : null}
                        </>
                    ) : (
                        t("command_palette_empty_hint")
                    )}
                </div>
                <div className="flex shrink-0 flex-wrap items-center gap-2 border-t border-qt-border px-2 py-1 hs-type-caption">
                    <button
                        type="button"
                        aria-pressed={scopeMode === "current"}
                        data-hs-command-palette-scope="current"
                        className="hs-type-caption underline-offset-2 aria-pressed:underline"
                        onClick={() => {
                            setScopeMode("current");
                            setBrowseAll(false);
                        }}
                    >
                        {currentScopeLabel}
                    </button>
                    <button
                        type="button"
                        aria-pressed={scopeMode === "all"}
                        data-hs-command-palette-scope="all"
                        className="hs-type-caption underline-offset-2 aria-pressed:underline"
                        onClick={() => {
                            setScopeMode("all");
                            setBrowseAll(true);
                        }}
                    >
                        {t("command_palette_scope_all")}
                    </button>
                    {!browseAll && scopeMode === "current" && !query.trim() ? (
                        <button
                            type="button"
                            data-hs-command-palette-browse
                            className="hs-type-caption underline"
                            onClick={() => setBrowseAll(true)}
                        >
                            {t("command_palette_browse_all")}
                        </button>
                    ) : null}
                    <span className="ml-auto" data-hs-command-palette-hint>
                        {tVars("command_palette_key_hint", {
                            previous: formatKeybindingList(
                                keybindings["commandPalette.previous"],
                                "",
                            ),
                            next: formatKeybindingList(keybindings["commandPalette.next"], ""),
                            accept: formatKeybindingList(keybindings["commandPalette.accept"], ""),
                            close: formatKeybindingList(keybindings["commandPalette.close"], ""),
                        })}
                    </span>
                </div>
            </div>
        </>,
        menuPortalContainer(),
    );
}
