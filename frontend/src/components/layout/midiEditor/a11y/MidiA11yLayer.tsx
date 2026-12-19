/**
 * Hidden MIDI note listbox. The canvas keeps its rendering and gestures; this
 * layer exposes the same `notes` array to assistive technology and sends every
 * keyboard action through the existing MIDI command layer (no shadow edits).
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { useI18n } from "../../../../i18n/I18nProvider";
import { pitchToY, secToX } from "../midiViewport";
import type { MidiRollModel } from "../midiModelTypes";
import { buildMidiA11yModel, windowMidiA11yNotes, type MidiA11yNoteNode } from "./midiA11yModel";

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

    const [activeIndex, setActiveIndex] = useState<number | null>(null);
    useEffect(() => {
        if (activeIndex !== null && activeIndex >= 0 && activeIndex < notes.length) return;
        const selected =
            model.nodes.find((node) => node.selected)?.index ?? model.nodes[0]?.index ?? null;
        setActiveIndex(selected);
    }, [activeIndex, model.nodes, notes.length]);
    const activeNode = model.nodes.find((node) => node.index === activeIndex) ?? null;
    const windowed = useMemo(
        () => windowMidiA11yNotes(model.nodes, activeIndex),
        [model.nodes, activeIndex],
    );
    const listRef = useRef<HTMLDivElement | null>(null);

    const applySelection = (indices: readonly number[]) => {
        roll.applySelectionIndices(indices, true);
    };

    const selectActive = (next: MidiA11yNoteNode) => {
        setActiveIndex(next.index);
        applySelection([next.index]);
    };

    const anchorRef = useRef<number | null>(null);
    const moveActive = (direction: 1 | -1, extend: boolean) => {
        if (model.nodes.length === 0) return;
        const at = Math.max(
            0,
            model.nodes.findIndex((node) => node.index === activeIndex),
        );
        const next = model.nodes[Math.max(0, Math.min(model.nodes.length - 1, at + direction))]!;
        if (!extend) {
            anchorRef.current = next.index;
            selectActive(next);
            return;
        }
        const anchor = anchorRef.current ?? activeIndex ?? next.index;
        const a = model.nodes.findIndex((node) => node.index === anchor);
        const b = model.nodes.findIndex((node) => node.index === next.index);
        const [from, to] = a <= b ? [a, b] : [b, a];
        setActiveIndex(next.index);
        applySelection(model.nodes.slice(from, to + 1).map((node) => node.index));
    };

    const ensureActiveSelected = () => {
        if (activeIndex == null) return;
        if (!selectedIndices.has(activeIndex)) applySelection([activeIndex]);
        anchorRef.current = activeIndex;
    };

    const openContextMenu = () => {
        if (activeIndex == null) return;
        const note = notes[activeIndex];
        if (!note) return;
        const view = roll.readViewport();
        const rect = roll.viewportApi.scrollerRef.current?.getBoundingClientRect();
        if (!rect) return;
        const x = rect.left + secToX(view, note.startSec) + 4;
        const y = rect.top + pitchToY(view, note.note);
        ensureActiveSelected();
        roll.openMenuAt(x, y, { sec: note.startSec, pitch: note.note });
    };

    const onKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
        if (event.key === "ArrowDown" || event.key === "ArrowRight") {
            event.preventDefault();
            moveActive(1, event.shiftKey);
            return;
        }
        if (event.key === "ArrowUp" || event.key === "ArrowLeft") {
            event.preventDefault();
            moveActive(-1, event.shiftKey);
            return;
        }
        if (event.key === "Home" || event.key === "End") {
            event.preventDefault();
            const next =
                event.key === "Home" ? model.nodes[0] : model.nodes[model.nodes.length - 1];
            if (next) selectActive(next);
            return;
        }
        if (event.key === " " || event.key === "Enter") {
            event.preventDefault();
            if (event.key === "Enter") {
                ensureActiveSelected();
                roll.runMenuCommand("noteProperties");
            } else if (activeIndex != null) {
                const next = new Set(selectedIndices);
                if (next.has(activeIndex)) next.delete(activeIndex);
                else next.add(activeIndex);
                applySelection([...next]);
            }
            return;
        }
        if (event.key === "Delete" || event.key === "Backspace") {
            event.preventDefault();
            ensureActiveSelected();
            roll.runMenuCommand("delete");
            return;
        }
        if (event.key === "F2") {
            event.preventDefault();
            ensureActiveSelected();
            roll.runMenuCommand("noteProperties");
            return;
        }
        if (event.key === "ContextMenu" || (event.shiftKey && event.key === "F10")) {
            event.preventDefault();
            openContextMenu();
            return;
        }
        if (event.ctrlKey || event.metaKey) {
            const command =
                event.key.toLowerCase() === "c"
                    ? "copy"
                    : event.key.toLowerCase() === "x"
                      ? "cut"
                      : event.key.toLowerCase() === "v"
                        ? "paste"
                        : null;
            if (!command) return;
            event.preventDefault();
            event.stopPropagation();
            if (command !== "paste") ensureActiveSelected();
            roll.runMenuCommand(command);
        }
    };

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
            ref={listRef}
            role="listbox"
            aria-label={model.label}
            aria-multiselectable="true"
            aria-activedescendant={activeNode ? optionId(activeNode.index) : undefined}
            data-hs-a11y="midi-notes"
            tabIndex={0}
            onKeyDown={onKeyDown}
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
                    onClick={() => selectActive(node)}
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
