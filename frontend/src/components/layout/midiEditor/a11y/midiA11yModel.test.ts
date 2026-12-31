import { describe, expect, it } from "vitest";
import type { MidiNote } from "../../../../features/midiEditor/types";
import { buildMidiA11yModel, windowMidiA11yNotes } from "./midiA11yModel";

const translate = (key: string, vars?: Record<string, string | number>) =>
    vars ? `${key}:${JSON.stringify(vars)}` : key;

function note(overrides: Partial<MidiNote> = {}): MidiNote {
    return {
        startSec: 1,
        endSec: 1.5,
        note: 60,
        velocity: 96,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
        ...overrides,
    };
}

describe("buildMidiA11yModel", () => {
    it("orders notes by time then pitch while preserving the original edit index", () => {
        const notes = [
            note({ startSec: 2, note: 64 }),
            note({ startSec: 1, note: 67 }),
            note({ startSec: 1, note: 60 }),
        ];
        const model = buildMidiA11yModel(notes, new Set([0]), "Verse", translate);
        expect(model.nodes.map((node) => node.index)).toEqual([2, 1, 0]);
        expect(model.nodes.map((node) => node.posInSet)).toEqual([1, 2, 3]);
        expect(model.nodes.every((node) => node.setSize === 3)).toBe(true);
        expect(model.nodes.map((node) => node.selected)).toEqual([false, false, true]);
        expect(model.nodes[0]!.name).toContain("a11y_midi_note");
        expect(model.nodes[0]!.name).toContain("C4");
        expect(model.nodes[0]!.name).toContain("0.500");
        expect(model.nodes[0]!.name).toContain("96");
    });

    it("includes the one-based MIDI channel and duration in the description", () => {
        const model = buildMidiA11yModel(
            [note({ startSec: 0.25, endSec: 0.75, channel: 2 })],
            new Set(),
            "Verse",
            translate,
        );
        expect(model.nodes[0]!.description).toContain("a11y_midi_note_description");
        expect(model.nodes[0]!.description).toContain('"channel":3');
        expect(model.nodes[0]!.description).toContain('"duration":"0.500"');
        expect(model.label).toContain("a11y_midi_notes");
        expect(model.label).toContain("Verse");
    });

    it("keeps the listbox label for an empty clip", () => {
        const model = buildMidiA11yModel([], new Set(), "Empty", translate);
        expect(model.nodes).toEqual([]);
        expect(model.label).toContain("a11y_midi_notes");
    });
});

describe("windowMidiA11yNotes", () => {
    const nodes = Array.from({ length: 300 }, (_, index) => ({
        key: `note-${index}`,
        index,
        selected: false,
        posInSet: index + 1,
        setSize: 300,
        name: `note ${index}`,
        description: "",
    }));

    it("returns all notes when the window is not needed", () => {
        expect(windowMidiA11yNotes(nodes.slice(0, 20), 3, 120)).toHaveLength(20);
    });

    it("centres a bounded window on the active note without losing set metadata", () => {
        const windowed = windowMidiA11yNotes(nodes, 200, 40);
        expect(windowed).toHaveLength(40);
        expect(windowed[0]!.posInSet).toBe(181);
        expect(windowed.some((node) => node.index === 200)).toBe(true);
        expect(windowed.every((node) => node.setSize === 300)).toBe(true);
    });

    it("clamps the window at both ends and falls back to the start", () => {
        expect(windowMidiA11yNotes(nodes, 2, 40)[0]!.index).toBe(0);
        const tail = windowMidiA11yNotes(nodes, 299, 40);
        expect(tail[tail.length - 1]!.index).toBe(299);
        expect(windowMidiA11yNotes(nodes, null, 40)[0]!.index).toBe(0);
    });
});
