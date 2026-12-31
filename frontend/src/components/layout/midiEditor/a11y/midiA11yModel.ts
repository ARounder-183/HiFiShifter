/**
 * Pure semantic projection for the MIDI piano-roll notes. The model preserves
 * the original note index (selection and edit commands address that index) while
 * presenting a stable time/pitch ordering to assistive technology.
 */
import { noteName } from "../../../../features/midiEditor/types";
import type { MidiNote } from "../../../../features/midiEditor/types";
import { formatSecondsCursor } from "../../timeline/timeFormat";
import type { TimelineA11yTranslate } from "../../timeline/a11y/timelineA11yModel";

export interface MidiA11yNoteNode {
    readonly key: string;
    readonly index: number;
    readonly selected: boolean;
    readonly posInSet: number;
    readonly setSize: number;
    readonly name: string;
    readonly description: string;
}

export interface MidiA11yModel {
    readonly label: string;
    readonly nodes: readonly MidiA11yNoteNode[];
}

export function buildMidiA11yModel(
    notes: readonly MidiNote[],
    selectedIndices: ReadonlySet<number>,
    clipLabel: string,
    translate: TimelineA11yTranslate,
): MidiA11yModel {
    const ordered = notes
        .map((note, index) => ({ note, index }))
        .sort(
            (a, b) =>
                a.note.startSec - b.note.startSec || a.note.note - b.note.note || a.index - b.index,
        );
    const nodes = ordered.map(({ note, index }, order) => ({
        key: `midi-note:${index}`,
        index,
        selected: selectedIndices.has(index),
        posInSet: order + 1,
        setSize: notes.length,
        name: translate("a11y_midi_note", {
            pitch: noteName(note.note),
            start: formatSecondsCursor(note.startSec),
            length: formatSecondsCursor(Math.max(0, note.endSec - note.startSec)),
            velocity: Math.round(note.velocity),
        }),
        description: translate("a11y_midi_note_description", {
            start: formatSecondsCursor(note.startSec),
            duration: formatSecondsCursor(Math.max(0, note.endSec - note.startSec)),
            velocity: Math.round(note.velocity),
            channel: note.channel + 1,
        }),
    }));
    return {
        label: translate("a11y_midi_notes", { clip: clipLabel }),
        nodes,
    };
}

export function windowMidiA11yNotes(
    nodes: readonly MidiA11yNoteNode[],
    activeIndex: number | null,
    limit = 120,
): readonly MidiA11yNoteNode[] {
    if (nodes.length <= limit) return nodes;
    const found = activeIndex == null ? -1 : nodes.findIndex((node) => node.index === activeIndex);
    const anchor = found < 0 ? 0 : found;
    const start = Math.max(0, Math.min(anchor - Math.floor(limit / 2), nodes.length - limit));
    return nodes.slice(start, start + limit);
}
