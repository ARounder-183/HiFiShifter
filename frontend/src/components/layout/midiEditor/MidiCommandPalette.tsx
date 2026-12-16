/**
 * 命令带（`Ctrl+K`）：可搜索、可执行、带键位。
 *
 * # 它取代什么
 *
 * `commandIndex` 对话框 —— 那个索引列全了 81 条命令却**不能执行**。用户查到
 * "人性化"没有键位，接下来仍然要去右键菜单里翻三层。REAPER 的 Actions 窗口是
 * 可搜索、可执行、可绑键的；这里此前只抄了"列表"，于是"能做什么"与"怎么做"
 * 分居两处。
 *
 * # 为什么它不是一个 `AppDialog`
 *
 * 它不是"必须做完才能继续"的操作，而是一个**弹出面**：点外面就关、Esc 就关、
 * 选中就关。`AppDialog` 的遮罩与焦点陷阱在这里都是多余的重量 —— 命令带要的
 * 是"打开、输入两个字母、回车"。
 *
 * 它仍然经过 `MidiDialogHost`（那是**唯一**的挂载点，见 I304）：同一时刻只有
 * 一个弹出面，这条结构性保证不该因为"这一个不是对话框"而破例。
 *
 * # 为什么禁用行仍然列出
 *
 * "这个编辑器能做什么"与"现在能做什么"是两个问题。灰着列出回答前者，禁用回答
 * 后者 —— 判据与右键菜单**同一个函数**（`spec.visible` / `spec.disabled`），
 * 不另写一套。
 */
import React from "react";
import { createPortal } from "react-dom";

import { MenuBackdrop } from "../../../ui/Menu";
import { AppTextField } from "../../../ui/Field";
import { menuPortalContainer } from "../../../ui/portalContainer";
import { pushMenuDismissLayer } from "../../../ui/menuDismissStack";
import {
    MIDI_PALETTE_RECENT_SECTION,
    midiPaletteRows,
    type MidiPaletteRow,
} from "./midiCommandPaletteModel";
import type { MidiCommandState, MidiEditCommand } from "./midiCommandSpecs";
import type { MidiMenuShortcuts } from "./midiMenuModel";
import type { Translate } from "./midiCommandIndexModel";

export interface MidiCommandPaletteProps {
    /** 情境状态（与右键菜单同一份，I303）。 */
    readonly state: MidiCommandState;
    readonly shortcuts: MidiMenuShortcuts;
    /** 最近使用（设置里的 `paletteRecent`；已删除的命令在这里自动消失）。 */
    readonly recent: readonly string[];
    readonly onRun: (command: MidiEditCommand) => void;
    readonly onClose: () => void;
    readonly t: Translate;
}

export function MidiCommandPalette(props: MidiCommandPaletteProps) {
    const { state, shortcuts, recent, onRun, onClose, t } = props;
    const [query, setQuery] = React.useState("");
    const [active, setActive] = React.useState(0);
    const panelRef = React.useRef<HTMLDivElement | null>(null);

    /*
     * 读数抑制：命令带打开期间，画布上的悬停气泡必须静音。
     *
     * 【为什么走 `menuDismissStack`】它同时提供"点外面关掉"与"读数静音"两件事，
     * 而这两件事的判据必须一致 —— 分成两个栈就会出现"气泡没了、面板还在"。
     */
    React.useEffect(() => pushMenuDismissLayer(panelRef.current, onClose), [onClose]);

    const sections = React.useMemo(
        () => midiPaletteRows({ query, state, shortcuts, recent, t }),
        [query, state, shortcuts, recent, t],
    );
    /** 键盘导航的线性视图：分节只是视觉分组，`↑↓` 必须跨节连续。 */
    const rows: readonly MidiPaletteRow[] = React.useMemo(
        () => sections.flatMap((section) => section.rows),
        [sections],
    );

    // 过滤之后行数变了：把游标夹回范围内（否则回车会执行一行看不见的命令）。
    React.useEffect(() => {
        setActive((current) => (rows.length === 0 ? 0 : Math.min(current, rows.length - 1)));
    }, [rows.length]);

    const runAt = (index: number) => {
        const row = rows[index];
        if (!row || row.disabled) return;
        onRun(row.command);
    };

    const onKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
        switch (event.key) {
            case "ArrowDown":
                event.preventDefault();
                setActive((current) => (rows.length === 0 ? 0 : (current + 1) % rows.length));
                break;
            case "ArrowUp":
                event.preventDefault();
                setActive((current) =>
                    rows.length === 0 ? 0 : (current - 1 + rows.length) % rows.length,
                );
                break;
            case "Enter":
                event.preventDefault();
                runAt(active);
                break;
            case "Escape":
                event.preventDefault();
                onClose();
                break;
            default:
                break;
        }
    };

    let rowIndex = -1;
    return createPortal(
        <>
            {/* 点外面关掉 + 读数静音：与菜单同一套（见 `menuDismissStack`）。 */}
            <MenuBackdrop />
            <div
                ref={panelRef}
                /*
                 * 【没有 aria-modal】它不是模态：没有焦点陷阱、没有 inert 背景，
                 * Tab 可以走到面板外面。声称 modal 会让读屏用户以为背景不可达，
                 * 而那与事实相反 —— 它是"一个浮起来的列表"，与菜单同级。
                 */
                role="dialog"
                aria-label={t("midi_palette_title")}
                data-hs-midi-command-palette
                className="fixed left-1/2 flex w-[520px] max-w-[92vw] -translate-x-1/2 flex-col overflow-hidden rounded-[var(--qt-radius-md)] border border-qt-border bg-qt-panel"
                style={{
                    top: "12vh",
                    maxHeight: "min(60vh, 520px)",
                    zIndex: "var(--qt-z-menu)",
                    boxShadow: "var(--qt-menu-shadow)",
                }}
                onKeyDown={onKeyDown}
            >
                <div
                    className="shrink-0 border-b border-qt-border p-2"
                    data-hs-midi-command-palette-input
                >
                    <AppTextField
                        autoFocus
                        value={query}
                        placeholder={t("midi_palette_placeholder")}
                        aria-label={t("midi_palette_title")}
                        onChange={(event) => {
                            setQuery(event.currentTarget.value);
                            setActive(0);
                        }}
                    />
                </div>
                <div
                    className="hs-scroll-gutter min-h-0 flex-1 overflow-y-auto p-1"
                    role="listbox"
                    aria-label={t("midi_palette_title")}
                >
                    {rows.length === 0 ? (
                        <div className="hs-type-caption px-2 py-3">{t("midi_palette_empty")}</div>
                    ) : (
                        sections.map((section) => (
                            <div
                                key={section.id}
                                data-hs-midi-palette-section={section.id}
                                data-recent={
                                    section.id === MIDI_PALETTE_RECENT_SECTION ? "true" : undefined
                                }
                            >
                                {section.label ? (
                                    // 分组标题 = 菜单 label 规格（11px / 600 / 弱化）。
                                    <div className="hs-menu__label px-2 pb-1 pt-2">
                                        {section.label}
                                    </div>
                                ) : null}
                                {section.rows.map((row) => {
                                    rowIndex += 1;
                                    const index = rowIndex;
                                    const selected = index === active;
                                    return (
                                        <button
                                            key={row.command}
                                            type="button"
                                            role="option"
                                            aria-selected={selected}
                                            aria-disabled={row.disabled}
                                            data-hs-midi-palette-row={row.command}
                                            data-disabled={row.disabled ? "true" : undefined}
                                            className={
                                                "flex w-full items-baseline gap-3 rounded-[var(--qt-radius-sm)] px-2 text-left " +
                                                (row.disabled
                                                    ? "text-qt-text-muted opacity-60 "
                                                    : "text-qt-text ") +
                                                (selected && !row.disabled ? "bg-qt-hover " : "")
                                            }
                                            style={{ height: "var(--qt-menu-item-h)" }}
                                            onPointerEnter={() => setActive(index)}
                                            onClick={() => runAt(index)}
                                        >
                                            <span className="min-w-0 flex-1 truncate hs-type-body">
                                                {row.label}
                                            </span>
                                            {row.disabled ? (
                                                <span className="shrink-0 hs-type-caption">
                                                    {t("midi_palette_disabled")}
                                                </span>
                                            ) : (
                                                <span className="shrink-0 hs-type-caption">
                                                    {row.whereLabel}
                                                </span>
                                            )}
                                            <span className="w-16 shrink-0 text-right hs-type-mono tabular-nums">
                                                {row.keys ?? ""}
                                            </span>
                                        </button>
                                    );
                                })}
                            </div>
                        ))
                    )}
                </div>
                <div className="shrink-0 border-t border-qt-border px-2 py-1 hs-type-caption">
                    {t("midi_palette_hint")}
                </div>
            </div>
        </>,
        menuPortalContainer(),
    );
}
