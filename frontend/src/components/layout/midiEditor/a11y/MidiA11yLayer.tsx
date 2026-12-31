/**
 * Hidden MIDI note listbox. The canvas keeps its rendering and gestures; this
 * layer exposes the same `notes` array to assistive technology. It is a
 * semantic projection, not a keyboard widget: no key handler and no
 * `aria-activedescendant`. Space / Enter / arrows stay with the application
 * keymap (play, stop, nudge, seek); the listbox container is one Tab stop.
 */
import { useMemo } from "react";
import { useI18n } from "../../../../i18n/I18nProvider";
import type { MidiRollModel } from "../midiModelTypes";
import { buildMidiA11yModel, windowMidiA11yNotes } from "./midiA11yModel";

function optionId(index: number): string {
    return `hs-a11y-midi-note-${index}`;
}

export function MidiA11yLayer({ roll }: { roll: MidiRollModel }) {
    const { tVars } = useI18n();
    const translate = useMemo(
        () => (key: string, vars?: Record<string, string | number>) =>
            tVars(key as Parameters<typeof tVars>[0], vars ?? {}),
        [tVars],
    );
    const notes = roll.notes;
    const selectedIndices = roll.selectedIndexSet;
    const clipLabel = roll.clip?.name ?? "";
    const model = useMemo(
        () => buildMidiA11yModel(notes, selectedIndices, clipLabel, translate),
        [notes, selectedIndices, clipLabel, translate],
    );
    const firstSelected =
        selectedIndices.size > 0 ? (selectedIndices.values().next().value ?? null) : null;
    const windowed = useMemo(
        () => windowMidiA11yNotes(model.nodes, firstSelected),
        [model.nodes, firstSelected],
    );

    if (model.nodes.length === 0) {
        return (
            <div
                role="listbox"
                aria-label={model.label}
                aria-multiselectable="true"
                data-hs-a11y="midi-notes"
                className="pointer-events-none absolute left-0 top-0 z-30 h-px w-px overflow-visible"
            />
        );
    }

    return (
        <div
            role="listbox"
            aria-label={model.label}
            aria-multiselectable="true"
            data-hs-a11y="midi-notes"
            tabIndex={0}
            className="pointer-events-none sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:block focus:max-h-64 focus:overflow-auto hs-scroll-gutter focus:rounded focus:border focus:border-qt-highlight focus:bg-qt-window focus:p-1 focus:text-qt-xs focus:text-qt-text"
        >
            {windowed.map((node) => (
                <div
                    key={node.key}
                    id={optionId(node.index)}
                    role="option"
                    aria-selected={node.selected}
                    aria-posinset={node.posInSet}
                    aria-setsize={node.setSize}
                    aria-describedby={`${optionId(node.index)}-desc`}
                    data-hs-a11y-note-index={node.index}
                    onClick={() => roll.applySelectionIndices([node.index], true)}
                >
                    {node.name}
                    <span id={`${optionId(node.index)}-desc`} className="sr-only">
                        {" "}
                        {node.description}
                    </span>
                </div>
            ))}
        </div>
    );
}
