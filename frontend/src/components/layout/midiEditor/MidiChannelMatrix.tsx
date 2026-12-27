/**
 * The three-column MIDI channel table (I305): monitor / visible / write.
 *
 * This is a real <table> now, not a fixed-width CSS grid. The old 24px grid
 * columns forced four-character Chinese headers to wrap and made the whole
 * matrix only ~116px wide inside a 520px dialog. A real table lets the three
 * independent questions share the full channel section while keeping 28x28
 * hit targets, column names for screen readers, and visible All / Clear text.
 *
 * The write column is one radiogroup; its radios live in a row-spanning cell so
 * they share a single group rather than one group per row. The accessible
 * labels still name the channel on every radio ("Channel 7 - Default channel").
 */
import { useId, useState } from "react";

import { AppButton } from "../../../ui";
import type { MessageKey } from "../../../i18n/messages";
import {
    midiChannelPaint,
    type MidiChannelTheme,
} from "../../../features/midiEditor/channelIdentity";
import {
    MIDI_CHANNEL_INDICES,
    midiChannelBit,
    type MidiChannelColumn,
} from "../../../features/midiEditor/channels";

/** One column. */
export interface MidiChannelMatrixColumn {
    readonly key: MidiChannelColumn;
    /** Full column name (used for aria labels). */
    readonly label: string;
    /** Short visible header; falls back to label. */
    readonly shortLabel?: string;
    /** Full accessible column name; falls back to label. */
    readonly ariaLabel?: string;
    /** multi = a bitmask, single = one channel number. */
    readonly mode: "multi" | "single";
    /** Multi: the current mask. Single: the current channel (0-15). */
    readonly value: number;
    readonly onToggle: (channel: number) => void;
    /** All row: only multi columns have it (the single column prints a dash). */
    readonly onAll?: () => void;
    readonly onNone?: () => void;
    /** No writable state to change (e.g. the audible column before a take is loaded). */
    readonly disabled?: boolean;
}

export interface MidiChannelMatrixProps {
    readonly columns: readonly MidiChannelMatrixColumn[];
    /**
     * Accessible name for the matrix. Kept as an explicit prop because the
     * channel section and any future consumer have different contexts.
     */
    readonly label: string;
    readonly t: (key: MessageKey) => string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
    /** Channel identity palette for the current theme. */
    readonly theme: MidiChannelTheme;
}

function cellOn(column: MidiChannelMatrixColumn, channel: number): boolean {
    return column.mode === "multi"
        ? (column.value & midiChannelBit(channel)) !== 0
        : column.value === channel;
}

/**
 * The new table component. The old name remains exported as an alias for
 * consumers and tests that still use it.
 */
export function MidiChannelTable(props: MidiChannelMatrixProps) {
    const { columns, label, t, tVars, theme } = props;
    const [hoverColumn, setHoverColumn] = useState<MidiChannelColumn | null>(null);
    const radioGroupId = useId();

    return (
        <table
            data-hs-midi-channel-matrix
            aria-label={label}
            className="w-full table-fixed border-separate border-spacing-0 text-left"
            onMouseLeave={() => setHoverColumn(null)}
        >
            <caption className="sr-only">{label}</caption>
            <colgroup>
                <col className="w-12" />
                {columns.map((column) => (
                    <col key={"col-" + column.key} />
                ))}
            </colgroup>
            <thead>
                <tr>
                    <th
                        scope="col"
                        aria-label={t("midi_channel_column_channel")}
                        className="hs-type-caption h-8 pr-1 text-left font-medium text-qt-text-muted"
                    >
                        <span aria-hidden>#</span>
                    </th>
                    {columns.map((column) => (
                        <th
                            key={"head-" + column.key}
                            scope="col"
                            aria-label={column.ariaLabel ?? column.label}
                            data-hs-midi-channel-column-head={column.key}
                            onMouseEnter={() => setHoverColumn(column.key)}
                            className={
                                "hs-type-caption h-8 px-1 text-center font-medium transition-colors " +
                                (hoverColumn === column.key
                                    ? "bg-qt-hover text-qt-text"
                                    : "text-qt-text-muted")
                            }
                        >
                            <span aria-hidden>{column.shortLabel ?? column.label}</span>
                        </th>
                    ))}
                </tr>
            </thead>
            <tbody>
                {MIDI_CHANNEL_INDICES.map((channel, rowIndex) => {
                    const chip = midiChannelPaint(channel, theme).chip;
                    return (
                        <tr
                            key={channel}
                            data-hs-midi-channel-row={channel}
                            className="transition-colors hover:bg-qt-hover"
                        >
                            <th
                                scope="row"
                                className="hs-type-caption h-8 pr-1 text-left font-normal tabular-nums text-qt-text"
                            >
                                <span className="inline-flex items-center gap-1.5">
                                    <span
                                        aria-hidden
                                        data-hs-midi-channel-chip={channel}
                                        className="inline-block size-1.5 shrink-0 rounded-[var(--qt-radius-sm)]"
                                        style={{ background: chip }}
                                    />
                                    {channel + 1}
                                </span>
                            </th>
                            {columns.map((column) => {
                                if (column.mode === "multi") {
                                    return (
                                        <td
                                            key={"cell-" + column.key}
                                            className="h-8 p-0 text-center align-middle"
                                            onMouseEnter={() => setHoverColumn(column.key)}
                                        >
                                            <ChannelMultiCell
                                                channel={channel}
                                                column={column}
                                                on={cellOn(column, channel)}
                                                chip={chip}
                                                tVars={tVars}
                                                disabled={column.disabled === true}
                                            />
                                        </td>
                                    );
                                }
                                if (rowIndex !== 0) return null;
                                return (
                                    <td
                                        key={"write-" + column.key}
                                        rowSpan={MIDI_CHANNEL_INDICES.length}
                                        className="h-8 p-0 text-center align-middle"
                                        onMouseEnter={() => setHoverColumn(column.key)}
                                    >
                                        <div
                                            role="radiogroup"
                                            aria-label={column.ariaLabel ?? column.label}
                                            data-hs-midi-channel-radiogroup={column.key}
                                            className="flex flex-col"
                                        >
                                            {MIDI_CHANNEL_INDICES.map((writeChannel) => (
                                                <div
                                                    key={writeChannel}
                                                    className="flex h-8 items-center justify-center"
                                                >
                                                    <WriteChannelRadio
                                                        id={radioGroupId + "-" + writeChannel}
                                                        channel={writeChannel}
                                                        column={column}
                                                        on={cellOn(column, writeChannel)}
                                                        chip={
                                                            midiChannelPaint(writeChannel, theme)
                                                                .chip
                                                        }
                                                        tVars={tVars}
                                                        disabled={column.disabled === true}
                                                    />
                                                </div>
                                            ))}
                                        </div>
                                    </td>
                                );
                            })}
                        </tr>
                    );
                })}
            </tbody>
            <tfoot>
                <tr>
                    <th
                        scope="row"
                        className="hs-type-caption border-t border-qt-border py-2 pr-1 text-left font-normal text-qt-text-muted"
                    >
                        {t("midi_channel_all")}
                    </th>
                    {columns.map((column) => (
                        <td
                            key={"all-" + column.key}
                            className="border-t border-qt-border px-1 py-2 text-center align-middle"
                        >
                            {column.mode === "multi" ? (
                                <AllCell column={column} t={t} />
                            ) : (
                                <span className="hs-type-caption text-qt-text-muted">-</span>
                            )}
                        </td>
                    ))}
                </tr>
            </tfoot>
        </table>
    );
}

/** Backwards-compatible name for the old grid; new code should use MidiChannelTable. */
export const MidiChannelMatrix = MidiChannelTable;

function ChannelMultiCell({
    channel,
    column,
    on,
    chip,
    tVars,
    disabled,
}: {
    readonly channel: number;
    readonly column: MidiChannelMatrixColumn;
    readonly on: boolean;
    readonly chip: string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
    readonly disabled: boolean;
}) {
    return (
        <button
            type="button"
            disabled={disabled}
            aria-pressed={on}
            aria-label={tVars("midi_channel_cell", {
                channel: channel + 1,
                column: column.ariaLabel ?? column.label,
            })}
            data-hs-midi-channel-button={channel}
            data-hs-midi-channel-column={column.key}
            data-on={on ? "true" : undefined}
            className={
                "mx-auto flex size-7 cursor-pointer items-center justify-center rounded border p-0 transition-colors disabled:cursor-not-allowed disabled:opacity-50 " +
                (on ? "bg-qt-hover" : "bg-qt-base hover:bg-qt-hover")
            }
            style={{ borderColor: on ? chip : "var(--qt-border)" }}
            onClick={() => {
                if (!disabled) column.onToggle(channel);
            }}
        >
            <span
                aria-hidden
                className={
                    "flex size-[26px] items-center justify-center rounded " +
                    (on ? "text-qt-text" : "text-qt-text-muted")
                }
                style={on ? { color: chip } : undefined}
            >
                {on ? <CheckGlyph /> : <EmptyGlyph />}
            </span>
        </button>
    );
}

function WriteChannelRadio({
    id,
    channel,
    column,
    on,
    chip,
    tVars,
    disabled,
}: {
    readonly id: string;
    readonly channel: number;
    readonly column: MidiChannelMatrixColumn;
    readonly on: boolean;
    readonly chip: string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
    readonly disabled: boolean;
}) {
    return (
        <button
            id={id}
            type="button"
            role="radio"
            disabled={disabled}
            aria-checked={on}
            aria-label={tVars("midi_channel_cell", {
                channel: channel + 1,
                column: column.ariaLabel ?? column.label,
            })}
            data-hs-midi-channel-button={channel}
            data-hs-midi-channel-column={column.key}
            data-on={on ? "true" : undefined}
            className={
                "flex size-7 cursor-pointer items-center justify-center rounded border p-0 transition-colors disabled:cursor-not-allowed disabled:opacity-50 " +
                (on ? "bg-qt-hover" : "bg-qt-base hover:bg-qt-hover")
            }
            style={{ borderColor: on ? chip : "var(--qt-border)" }}
            onClick={() => {
                if (!disabled) column.onToggle(channel);
            }}
        >
            <span aria-hidden style={on ? { color: chip } : undefined}>
                {on ? <DotGlyph /> : <RingGlyph />}
            </span>
        </button>
    );
}

function AllCell({
    column,
    t,
}: {
    readonly column: MidiChannelMatrixColumn;
    readonly t: (key: MessageKey) => string;
}) {
    return (
        <span className="flex flex-wrap items-center justify-center gap-1">
            <AppButton
                size="sm"
                intent="default"
                data-hs-midi-channel-all={column.key}
                className="h-6 px-1.5"
                disabled={column.disabled === true}
                onClick={() => column.onAll?.()}
            >
                {t("midi_channel_select_all")}
            </AppButton>
            <AppButton
                size="sm"
                intent="default"
                data-hs-midi-channel-none={column.key}
                className="h-6 px-1.5"
                disabled={column.disabled === true}
                onClick={() => column.onNone?.()}
            >
                {t("midi_channel_select_none")}
            </AppButton>
        </span>
    );
}

/*
 * Selected state uses geometry instead of dot glyphs: glyph size changes across
 * fonts. Only currentColor is used, so theme/channel identity still owns colour.
 */
function CheckGlyph() {
    return (
        <svg aria-hidden viewBox="0 0 12 12" width="12" height="12" fill="none">
            <path
                d="M2.5 6.2 5 8.6 9.6 3.4"
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
            />
        </svg>
    );
}

function EmptyGlyph() {
    return (
        <svg aria-hidden viewBox="0 0 12 12" width="12" height="12" fill="none">
            <rect x="2.5" y="2.5" width="7" height="7" rx="1" stroke="currentColor" />
        </svg>
    );
}

function DotGlyph() {
    return (
        <svg aria-hidden viewBox="0 0 12 12" width="12" height="12">
            <circle cx="6" cy="6" r="3" fill="currentColor" />
        </svg>
    );
}

function RingGlyph() {
    return (
        <svg aria-hidden viewBox="0 0 12 12" width="12" height="12" fill="none">
            <circle cx="6" cy="6" r="2.6" stroke="currentColor" strokeWidth="1.2" />
        </svg>
    );
}
