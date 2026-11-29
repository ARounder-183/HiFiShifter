import { useI18n } from "../../i18n/I18nProvider";
import { noteName, type MidiNote } from "../../features/midiEditor/types";

interface Props {
    notes: readonly MidiNote[];
    selection: ReadonlySet<number>;
    onChange: (index: number, note: MidiNote) => void;
}

export function MidiNoteInspector({ notes, selection, onChange }: Props) {
    const { tf } = useI18n();
    const indices = [...selection].sort((a, b) => a - b);
    if (indices.length === 0) {
        return (
            <div className="px-2 py-1 text-qt-xs text-qt-text-muted">
                {tf("midi_inspector_empty")}
            </div>
        );
    }
    const first = notes[indices[0]!];
    if (!first) return null;
    const mixed = (pick: (note: MidiNote) => number) =>
        indices.some((index) => pick(notes[index]!) !== pick(first));
    const apply = (patch: Partial<MidiNote>) => {
        for (const index of indices) {
            const note = notes[index];
            if (note) onChange(index, { ...note, ...patch });
        }
    };
    return (
        <div className="flex flex-wrap items-end gap-2 px-2 py-1 text-qt-xs">
            <label className="flex flex-col gap-0.5">
                <span className="text-qt-text-muted">{tf("midi_inspector_note")}</span>
                <span className="tabular-nums">
                    {mixed((note) => note.note)
                        ? "—"
                        : `${noteName(first.note)} (${first.note.toFixed(2)})`}
                </span>
            </label>
            <label className="flex flex-col gap-0.5">
                <span className="text-qt-text-muted">{tf("midi_inspector_start")}</span>
                <input
                    className="w-20 rounded border border-qt-border bg-qt-input px-1 py-0.5 tabular-nums"
                    type="number"
                    step="0.001"
                    value={Number(first.startSec.toFixed(3))}
                    onChange={(event) =>
                        apply({ startSec: Math.max(0, Number(event.target.value) || 0) })
                    }
                />
            </label>
            <label className="flex flex-col gap-0.5">
                <span className="text-qt-text-muted">{tf("midi_inspector_end")}</span>
                <input
                    className="w-20 rounded border border-qt-border bg-qt-input px-1 py-0.5 tabular-nums"
                    type="number"
                    step="0.001"
                    value={Number(first.endSec.toFixed(3))}
                    onChange={(event) =>
                        apply({
                            endSec: Math.max(
                                first.startSec + 0.001,
                                Number(event.target.value) || 0,
                            ),
                        })
                    }
                />
            </label>
            <label className="flex flex-col gap-0.5">
                <span className="text-qt-text-muted">{tf("midi_inspector_velocity")}</span>
                <input
                    className="w-16 rounded border border-qt-border bg-qt-input px-1 py-0.5 tabular-nums"
                    type="number"
                    min={0}
                    max={127}
                    value={first.velocity}
                    onChange={(event) =>
                        apply({
                            velocity: Math.max(0, Math.min(127, Number(event.target.value) || 0)),
                        })
                    }
                />
            </label>
            <label className="flex flex-col gap-0.5">
                <span className="text-qt-text-muted">{tf("midi_inspector_channel")}</span>
                <input
                    className="w-14 rounded border border-qt-border bg-qt-input px-1 py-0.5 tabular-nums"
                    type="number"
                    min={0}
                    max={15}
                    value={first.channel}
                    onChange={(event) =>
                        apply({
                            channel: Math.max(0, Math.min(15, Number(event.target.value) || 0)),
                        })
                    }
                />
            </label>
            <label className="flex items-center gap-1 pb-1">
                <input
                    type="checkbox"
                    checked={first.muted}
                    onChange={(event) => apply({ muted: event.target.checked })}
                />
                <span>{tf("midi_inspector_muted")}</span>
            </label>
            <span className="pb-1 text-qt-text-muted">
                {tf("midi_inspector_selected").replace("{n}", String(indices.length))}
            </span>
        </div>
    );
}
