import React from "react";
import { useAppDispatch, useAppSelector } from "../../app/hooks";
import { store } from "../../app/store";
import { useI18n } from "../../i18n/I18nProvider";
import {
    fetchTimeline,
    redoRemote,
    setGrid,
    undoRemote,
} from "../../features/session/sessionSlice";
import { paramsApi } from "../../services/api/params";
import { canImportMidiAsClip, hostMode } from "../../services/hostCapabilities";
import { resolveClipContentKind } from "../../utils/clipContentKind";
import type { GridSize } from "../../features/session/sessionTypes";
import {
    copyNotesRelative,
    createNote,
    duplicateNotes,
    gridSecFor,
    legatoNotesLocal,
    moveNotes,
    nudgeNotes,
    pasteNotesRelative,
    projectToSource,
    quantizeNotesLocal,
    resizeNotes,
    snapSec,
    transposeNotesLocal,
} from "../../features/midiEditor/midiEditorModel";
import {
    normalizeMidiTakeSnapshot,
    toBackendNote,
    type MidiEditOp,
    type MidiNote,
    type MidiTakeSnapshot,
} from "../../features/midiEditor/types";
import { openMidiEditor } from "../../features/midiEditor/openMidiEditor";
import { MidiEditorCanvas } from "./MidiEditorCanvas";
import {
    midiNoteRect,
    MIDI_KEYBOARD_WIDTH,
    MIDI_RULER_HEIGHT,
    midiPitchAtY,
    midiTimeAtX,
    type MidiEditorView,
} from "./midiEditorCanvasGeometry";
import { MidiVelocityLane } from "./MidiVelocityLane";
import { MidiNoteInspector } from "./MidiNoteInspector";
import { NewMidiClipDialog } from "./NewMidiClipDialog";
import { AppDialog } from "../../ui/Dialog";
import { AppField, AppForm } from "../../ui/Field";
import { AppNumberField, AppSelect } from "../../ui";

const VELOCITY_LANE_HEIGHT = 72;
const TOOL_KEYS = ["select", "draw", "erase"] as const;
type Tool = (typeof TOOL_KEYS)[number];

interface Props {
    dockFormId?: string;
    panelProps?: Record<string, unknown>;
}

type Gesture =
    | {
          kind: "move" | "resize-left" | "resize-right";
          startX: number;
          startY: number;
          base: MidiNote[];
          indices: number[];
      }
    | { kind: "draw"; startX: number; index: number }
    | { kind: "erase"; indices: Set<number>; base: MidiNote[] }
    | { kind: "marquee"; x0: number; y0: number }
    | { kind: "velocity"; startY: number; base: MidiNote[]; indices: number[] };

function normalizeSelection(
    notes: readonly MidiNote[],
    rect: { x0: number; y0: number; x1: number; y1: number },
    view: MidiEditorView,
    lengthSec: number,
): Set<number> {
    const left = Math.min(rect.x0, rect.x1);
    const right = Math.max(rect.x0, rect.x1);
    const top = Math.min(rect.y0, rect.y1);
    const bottom = Math.max(rect.y0, rect.y1);
    const out = new Set<number>();
    notes.forEach((note, index) => {
        const box = midiNoteRect(note, view, lengthSec);
        if (
            box.x + box.width >= left &&
            box.x <= right &&
            box.y + box.height >= top &&
            box.y <= bottom
        ) {
            out.add(index);
        }
    });
    return out;
}

export function MidiEditorPanel({ panelProps = {} }: Props) {
    const dispatch = useAppDispatch();
    const { t } = useI18n();
    const clips = useAppSelector((state) => state.session.clips);
    const selectedClipId = useAppSelector((state) => state.session.selectedClipId);
    const playheadSec = useAppSelector((state) => state.session.playheadSec);
    const bpm = useAppSelector((state) => state.session.bpm);
    const beatsPerBar = useAppSelector((state) => state.session.project.beatsPerBar);
    const grid = useAppSelector((state) => state.session.grid);
    const targetClipId = String(panelProps.clipId ?? selectedClipId ?? "");
    const clip = clips.find((entry) => entry.id === targetClipId) ?? null;
    const clipId = clip?.id ?? "";
    const activeTakeId = String(panelProps.takeId ?? clip?.activeTakeId ?? "");
    const isMidi = clip != null && resolveClipContentKind(clip) !== "audio";

    const [takeId, setTakeId] = React.useState(activeTakeId);
    const [snapshot, setSnapshot] = React.useState<MidiTakeSnapshot | null>(null);
    const [notes, setNotes] = React.useState<MidiNote[]>([]);
    const [selection, setSelection] = React.useState<Set<number>>(new Set());
    const [tool, setTool] = React.useState<Tool>("select");
    const [loading, setLoading] = React.useState(false);
    const [busy, setBusy] = React.useState(false);
    const [error, setError] = React.useState("");
    const [viewStartSec, setViewStartSec] = React.useState(0);
    const [pxPerSec, setPxPerSec] = React.useState(64);
    const [pitchTop, setPitchTop] = React.useState(72);
    const [semitones] = React.useState(36);
    const [marquee, setMarquee] = React.useState<{
        x0: number;
        y0: number;
        x1: number;
        y1: number;
    } | null>(null);
    const [showVelocity, setShowVelocity] = React.useState(true);
    const [newClipOpen, setNewClipOpen] = React.useState(false);
    const [quantizeOpen, setQuantizeOpen] = React.useState(false);
    const [transposeOpen, setTransposeOpen] = React.useState(false);
    const [legatoOpen, setLegatoOpen] = React.useState(false);
    const [quantizeTarget, setQuantizeTarget] = React.useState<"start" | "end" | "both">("both");
    const [quantizeStrength, setQuantizeStrength] = React.useState(100);
    const [transposeSemitones, setTransposeSemitones] = React.useState(1);
    const [legatoMode, setLegatoMode] = React.useState<"next" | "overlap" | "fixed">("next");
    const [legatoOverlapMs, setLegatoOverlapMs] = React.useState(10);
    const [legatoFixedSec, setLegatoFixedSec] = React.useState(0.5);
    const [size, setSize] = React.useState({ w: 800, h: 360 });

    const canvasRef = React.useRef<HTMLCanvasElement | null>(null);
    const velocityRef = React.useRef<HTMLCanvasElement | null>(null);
    const wrapRef = React.useRef<HTMLDivElement | null>(null);
    const gestureRef = React.useRef<Gesture | null>(null);
    const notesRef = React.useRef<MidiNote[]>([]);
    notesRef.current = notes;
    const pendingCommitRef = React.useRef<number | null>(null);
    const pendingOpsRef = React.useRef<MidiEditOp[] | null>(null);
    const rootRef = React.useRef<HTMLDivElement | null>(null);
    const [noteClipboard, setNoteClipboard] = React.useState<MidiNote[]>([]);

    React.useEffect(() => {
        setTakeId(activeTakeId);
    }, [activeTakeId]);

    const loadSnapshot = React.useCallback(async () => {
        if (!clipId || !isMidi) {
            setSnapshot(null);
            setNotes([]);
            setSelection(new Set());
            return;
        }
        setLoading(true);
        setError("");
        try {
            const result = await paramsApi.getMidiTake(clipId, takeId || null);
            if (!result.ok || !result.snapshot) {
                setError(String(result.error ?? "midi_take_unavailable"));
                setSnapshot(null);
                return;
            }
            const next = normalizeMidiTakeSnapshot(result.snapshot);
            setSnapshot(next);
            setNotes(next.data.notes);
            setSelection(new Set());
            const maxNote = next.data.notes.reduce((max, note) => Math.max(max, note.note), 60);
            setPitchTop(Math.max(60, Math.min(127, Math.ceil(maxNote) + 2)));
        } catch (cause) {
            setError(String(cause));
        } finally {
            setLoading(false);
        }
    }, [clipId, isMidi, takeId]);

    React.useEffect(() => {
        void loadSnapshot();
    }, [loadSnapshot, clip?.midiTakeContentHash]);

    React.useLayoutEffect(() => {
        const element = wrapRef.current;
        if (!element) return;
        const update = () => {
            const rect = element.getBoundingClientRect();
            setSize({
                w: Math.max(200, Math.round(rect.width)),
                h: Math.max(120, Math.round(rect.height)),
            });
        };
        update();
        const observer = new ResizeObserver(update);
        observer.observe(element);
        return () => observer.disconnect();
    }, []);

    const gridSec = React.useMemo(() => gridSecFor(bpm, grid), [bpm, grid]);
    const view: MidiEditorView = {
        width: size.w,
        height: Math.max(120, size.h - (showVelocity ? VELOCITY_LANE_HEIGHT : 0)),
        pxPerSec,
        viewStartSec,
        pitchTop,
        semitones,
    };
    const lengthSec = Math.max(0.1, snapshot?.data.lengthSec ?? 4);

    const commitOps = React.useCallback(
        async (
            ops: MidiEditOp[],
            currentSnapshot: MidiTakeSnapshot | null = snapshot,
            nextSelection: readonly number[] | null = null,
        ) => {
            if (!currentSnapshot || ops.length === 0) return;
            setBusy(true);
            setError("");
            try {
                const result = await paramsApi.editMidiTake(
                    currentSnapshot.clipId,
                    takeId || null,
                    {
                        expectedHash: currentSnapshot.contentHash,
                        ops,
                    },
                );
                if (result && result.ok === false) {
                    setError(String(result.error ?? "midi_edit_failed"));
                    await loadSnapshot();
                    return;
                }
                if (result?.data) {
                    const next = normalizeMidiTakeSnapshot({
                        ...currentSnapshot,
                        data: result.data,
                        contentHash: result.contentHash ?? currentSnapshot.contentHash,
                    });
                    setSnapshot(next);
                    setNotes(next.data.notes);
                    setSelection(new Set(nextSelection ?? []));
                } else {
                    await loadSnapshot();
                }
                setMarquee(null);
                await dispatch(fetchTimeline()).unwrap();
                if (hostMode() === "plugin") {
                    window.setTimeout(() => void loadSnapshot(), 120);
                }
            } catch (cause) {
                setError(String(cause));
                await loadSnapshot();
            } finally {
                setBusy(false);
            }
        },
        [dispatch, loadSnapshot, snapshot, takeId],
    );

    const scheduleInspectorCommit = React.useCallback(
        (ops: MidiEditOp[]) => {
            pendingOpsRef.current = ops;
            if (pendingCommitRef.current != null) window.clearTimeout(pendingCommitRef.current);
            pendingCommitRef.current = window.setTimeout(() => {
                pendingCommitRef.current = null;
                const pending = pendingOpsRef.current;
                pendingOpsRef.current = null;
                if (pending && pending.length > 0) void commitOps(pending);
            }, 450);
        },
        [commitOps],
    );

    React.useEffect(
        () => () => {
            if (pendingCommitRef.current != null) window.clearTimeout(pendingCommitRef.current);
        },
        [],
    );

    function localPoint(event: React.PointerEvent<HTMLCanvasElement>) {
        const rect = event.currentTarget.getBoundingClientRect();
        return { x: event.clientX - rect.left, y: event.clientY - rect.top };
    }

    function selectIndices(next: Set<number>) {
        setSelection(next);
    }

    function onCanvasPointerDown(event: React.PointerEvent<HTMLCanvasElement>) {
        if (!snapshot) return;
        const { x, y } = localPoint(event);
        const time = midiTimeAtX(view, x);
        const pitch = midiPitchAtY(view, y);
        if (y < MIDI_RULER_HEIGHT) return;
        if (x < MIDI_KEYBOARD_WIDTH) return;
        event.currentTarget.setPointerCapture(event.pointerId);
        const hit = [...notes]
            .map((note, index) => ({ note, index }))
            .reverse()
            .find(({ note }) => {
                const box = midiNoteRect(note, view, lengthSec);
                return (
                    x >= box.x && x <= box.x + box.width && y >= box.y && y <= box.y + box.height
                );
            });
        if (tool === "erase") {
            const indices = new Set<number>();
            if (hit) {
                indices.add(hit.index);
                setNotes((current) => current.filter((_, index) => index !== hit.index));
            }
            gestureRef.current = { kind: "erase", indices, base: notes };
            return;
        }
        if (tool === "draw" && !hit) {
            const note = createNote({ startSec: snapSec(time, gridSec), pitch, gridSec });
            setNotes((current) => [...current, note]);
            gestureRef.current = { kind: "draw", startX: x, index: notes.length };
            return;
        }
        if (hit) {
            const base = notes;
            let nextSelection = new Set(selection);
            if (event.shiftKey) nextSelection.add(hit.index);
            else if (event.ctrlKey || event.metaKey) {
                if (nextSelection.has(hit.index)) nextSelection.delete(hit.index);
                else nextSelection.add(hit.index);
            } else if (!nextSelection.has(hit.index)) nextSelection = new Set([hit.index]);
            selectIndices(nextSelection);
            const box = midiNoteRect(hit.note, view, lengthSec);
            const edge =
                x <= box.x + 5 ? "resize-left" : x >= box.x + box.width - 5 ? "resize-right" : null;
            gestureRef.current = {
                kind: edge ?? "move",
                startX: x,
                startY: y,
                base,
                indices: [...nextSelection].sort((a, b) => a - b),
            };
            return;
        }
        const next = event.shiftKey ? new Set(selection) : new Set<number>();
        selectIndices(next);
        gestureRef.current = { kind: "marquee", x0: x, y0: y };
        setMarquee({ x0: x, y0: y, x1: x, y1: y });
    }

    function onCanvasPointerMove(event: React.PointerEvent<HTMLCanvasElement>) {
        const gesture = gestureRef.current;
        if (!gesture || !snapshot) return;
        const { x, y } = localPoint(event);
        if (gesture.kind === "marquee") {
            setMarquee({ x0: gesture.x0, y0: gesture.y0, x1: x, y1: y });
            return;
        }
        if (gesture.kind === "erase") {
            const hitNote = notes.find((note) => {
                const box = midiNoteRect(note, view, lengthSec);
                return (
                    x >= box.x && x <= box.x + box.width && y >= box.y && y <= box.y + box.height
                );
            });
            const original = hitNote ? gesture.base.indexOf(hitNote) : -1;
            if (hitNote && original >= 0 && !gesture.indices.has(original)) {
                gesture.indices.add(original);
                setNotes((current) => current.filter((note) => note !== hitNote));
            }
            return;
        }
        if (gesture.kind === "draw") {
            const end = snapSec(midiTimeAtX(view, x), gridSec);
            setNotes((current) =>
                current.map((note, index) =>
                    index === gesture.index
                        ? { ...note, endSec: Math.max(note.startSec + 1e-3, end) }
                        : note,
                ),
            );
            return;
        }
        if (
            gesture.kind === "move" ||
            gesture.kind === "resize-left" ||
            gesture.kind === "resize-right"
        ) {
            const rawDelta = (x - gesture.startX) / pxPerSec;
            const delta = event.altKey ? rawDelta : Math.round(rawDelta / gridSec) * gridSec;
            if (gesture.kind === "move") {
                const rowHeight = (view.height - MIDI_RULER_HEIGHT) / Math.max(1, view.semitones);
                const deltaPitch = Math.round((gesture.startY - y) / Math.max(1, rowHeight));
                setNotes(moveNotes(gesture.base, gesture.indices, delta, deltaPitch));
            } else {
                setNotes(
                    resizeNotes(
                        gesture.base,
                        gesture.indices,
                        gesture.kind === "resize-left" ? "left" : "right",
                        delta,
                    ),
                );
            }
        }
    }

    function finishGesture() {
        const gesture = gestureRef.current;
        gestureRef.current = null;
        if (!gesture || !snapshot) return;
        if (gesture.kind === "marquee") {
            if (marquee) selectIndices(normalizeSelection(notes, marquee, view, lengthSec));
            setMarquee(null);
            return;
        }
        if (gesture.kind === "erase") {
            if (gesture.indices.size > 0) {
                void commitOps([
                    { type: "remove_notes", indices: [...gesture.indices].sort((a, b) => a - b) },
                ]);
            }
            return;
        }
        if (gesture.kind === "draw") {
            const note = notesRef.current[gesture.index];
            if (!note) return;
            const ops: MidiEditOp[] = [{ type: "insert_notes", notes: [toBackendNote(note)] }];
            if (note.endSec > snapshot.data.lengthSec) {
                ops.push({ type: "set_length", lengthSec: note.endSec });
            }
            void commitOps(ops);
            return;
        }
        if (
            gesture.kind === "move" ||
            gesture.kind === "resize-left" ||
            gesture.kind === "resize-right"
        ) {
            const updates = gesture.indices
                .filter(
                    (index) =>
                        JSON.stringify(gesture.base[index]) !==
                        JSON.stringify(notesRef.current[index]),
                )
                .map((index) => ({ index, note: toBackendNote(notesRef.current[index]!) }));
            if (updates.length > 0) void commitOps([{ type: "update_notes", updates }]);
        }
    }

    function onVelocityPointerDown(event: React.PointerEvent<HTMLCanvasElement>) {
        if (!snapshot) return;
        const rect = event.currentTarget.getBoundingClientRect();
        const x = event.clientX - rect.left;
        const index = notes.findIndex((note) => {
            const noteX = MIDI_KEYBOARD_WIDTH + (note.startSec - viewStartSec) * pxPerSec;
            return Math.abs(noteX - x) <= 4;
        });
        if (index < 0) return;
        event.currentTarget.setPointerCapture(event.pointerId);
        gestureRef.current = {
            kind: "velocity",
            startY: event.clientY - rect.top,
            base: notes,
            indices: [index],
        };
    }

    function onVelocityPointerMove(event: React.PointerEvent<HTMLCanvasElement>) {
        const gesture = gestureRef.current;
        if (!gesture || gesture.kind !== "velocity") return;
        const rect = event.currentTarget.getBoundingClientRect();
        const value = Math.round(
            127 *
                Math.max(
                    0,
                    Math.min(1, 1 - (event.clientY - rect.top) / Math.max(1, rect.height - 12)),
                ),
        );
        setNotes((current) =>
            current.map((note, index) =>
                gesture.indices.includes(index) ? { ...note, velocity: value } : note,
            ),
        );
    }

    function onVelocityPointerUp() {
        const gesture = gestureRef.current;
        gestureRef.current = null;
        if (!gesture || gesture.kind !== "velocity") return;
        const updates = gesture.indices
            .filter((index) => gesture.base[index]?.velocity !== notesRef.current[index]?.velocity)
            .map((index) => ({ index, note: toBackendNote(notesRef.current[index]!) }));
        if (updates.length > 0) void commitOps([{ type: "update_notes", updates }]);
    }

    function onWheel(event: React.WheelEvent<HTMLCanvasElement>) {
        if (!snapshot) return;
        event.preventDefault();
        if (event.ctrlKey || event.metaKey) {
            const factor = event.deltaY < 0 ? 1.15 : 1 / 1.15;
            setPxPerSec((current) => Math.max(8, Math.min(800, current * factor)));
            return;
        }
        if (event.altKey) {
            const rowHeight = (view.height - MIDI_RULER_HEIGHT) / Math.max(1, view.semitones);
            setPitchTop((current) =>
                Math.max(semitones, Math.min(127, current + event.deltaY / Math.max(4, rowHeight))),
            );
            return;
        }
        const delta = (event.deltaY + event.deltaX) / Math.max(8, pxPerSec);
        setViewStartSec((current) => Math.max(0, current + delta));
    }

    function onDoubleClick(event: React.MouseEvent<HTMLCanvasElement>) {
        if (!snapshot) return;
        const rect = event.currentTarget.getBoundingClientRect();
        const x = event.clientX - rect.left;
        const y = event.clientY - rect.top;
        const hit = notes.findIndex((note) => {
            const box = midiNoteRect(note, view, lengthSec);
            return x >= box.x && x <= box.x + box.width && y >= box.y && y <= box.y + box.height;
        });
        if (hit >= 0) selectIndices(new Set([hit]));
    }

    async function changeRole(role: "midi_take" | "pitch_reference") {
        if (!clip || !snapshot) return;
        await paramsApi.setMidiTakeRole(clip.id, takeId || null, role);
        await dispatch(fetchTimeline()).unwrap();
        await loadSnapshot();
    }

    async function togglePreview() {
        if (!clip || !snapshot) return;
        await paramsApi.setMidiPreview(clip.id, takeId || null, !snapshot.data.preview.enabled);
        await dispatch(fetchTimeline()).unwrap();
        await loadSnapshot();
    }

    function selectedIndices(): number[] {
        return [...selection].sort((a, b) => a - b);
    }

    /** 粘贴锚点：播放头落在片段内就用它（工程域 → 源域），否则退回视图左缘。 */
    function pasteAnchorSec(): number {
        if (clip) {
            const source = projectToSource(clip, playheadSec);
            if (source != null) return Math.max(0, source);
        }
        return Math.max(0, viewStartSec);
    }

    async function insertNotesAt(inserted: MidiNote[]) {
        if (inserted.length === 0 || !snapshot) return;
        const ops: MidiEditOp[] = [{ type: "insert_notes", notes: inserted.map(toBackendNote) }];
        const end = Math.max(...inserted.map((note) => note.endSec));
        if (end > snapshot.data.lengthSec + 1e-9) {
            ops.push({ type: "set_length", lengthSec: end });
        }
        // 内核把 insert_notes 追加到表尾，因此新音符的下标从旧长度开始连续排布。
        const first = snapshot.data.notes.length;
        await commitOps(
            ops,
            snapshot,
            inserted.map((_, offset) => first + offset),
        );
    }

    async function deleteSelectedNotes() {
        const indices = selectedIndices();
        if (indices.length === 0) return;
        const doomed = new Set(indices);
        setNotes((current) => current.filter((_, index) => !doomed.has(index)));
        setSelection(new Set());
        await commitOps([{ type: "remove_notes", indices }]);
    }

    function copySelectedNotes() {
        const clipboard = copyNotesRelative(notes, selectedIndices());
        if (clipboard.length === 0) return;
        setNoteClipboard(clipboard);
    }

    async function cutSelectedNotes() {
        const indices = selectedIndices();
        if (indices.length === 0) return;
        copySelectedNotes();
        const doomed = new Set(indices);
        setNotes((current) => current.filter((_, index) => !doomed.has(index)));
        setSelection(new Set());
        await commitOps([{ type: "remove_notes", indices }]);
    }

    async function pasteClipboardNotes() {
        await insertNotesAt(pasteNotesRelative(noteClipboard, pasteAnchorSec()));
    }

    async function duplicateSelectedNotes() {
        const indices = selectedIndices();
        if (indices.length === 0) return;
        const picked = indices
            .map((index) => notes[index])
            .filter((note): note is MidiNote => note != null);
        if (picked.length === 0) return;
        const span =
            Math.max(...picked.map((note) => note.endSec)) -
            Math.min(...picked.map((note) => note.startSec));
        await insertNotesAt(duplicateNotes(notes, indices, span > 1e-6 ? span : gridSec));
    }

    async function nudgeSelectedNotes(deltaSec: number, deltaPitch: number) {
        const indices = selectedIndices();
        if (indices.length === 0) return;
        const next = nudgeNotes(notes, indices, deltaSec, deltaPitch);
        if (!next) {
            setError(t("midi_transpose_out_of_range"));
            return;
        }
        setNotes(next);
        await commitOps(
            [
                {
                    type: "update_notes",
                    updates: indices.map((index) => ({
                        index,
                        note: toBackendNote(next[index]!),
                    })),
                },
            ],
            snapshot,
            indices,
        );
    }

    /**
     * 键盘手势表。
     *
     * 【为什么走 ref 而不是进 effect 依赖】键位处理要读当下的 notes/selection/snapshot，
     * 而这些每帧都换新引用；把它们放进依赖会让监听器反复解绑重绑。ref 每渲染更新一次，
     * 监听器只装一次。
     */
    const shortcutsRef = React.useRef<(event: KeyboardEvent) => void>(() => {});
    shortcutsRef.current = (event: KeyboardEvent) => {
        if (event.defaultPrevented || !snapshot) return;
        const target = event.target as HTMLElement | null;
        if (target) {
            const tag = target.tagName;
            if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
            if (target.isContentEditable) return;
        }
        const mod = event.ctrlKey || event.metaKey;
        const key = event.key;
        if (mod && (key === "a" || key === "A")) {
            event.preventDefault();
            setSelection(new Set(notes.map((_, index) => index)));
            return;
        }
        if (mod && (key === "c" || key === "C")) {
            event.preventDefault();
            copySelectedNotes();
            return;
        }
        if (mod && (key === "x" || key === "X")) {
            event.preventDefault();
            void cutSelectedNotes();
            return;
        }
        if (mod && (key === "v" || key === "V")) {
            event.preventDefault();
            void pasteClipboardNotes();
            return;
        }
        if (mod && (key === "d" || key === "D")) {
            event.preventDefault();
            void duplicateSelectedNotes();
            return;
        }
        if (mod) return;
        if (key === "Delete" || key === "Backspace") {
            event.preventDefault();
            void deleteSelectedNotes();
            return;
        }
        if (key === "Escape") {
            setSelection(new Set());
            return;
        }
        if (key === "q" || key === "Q") {
            event.preventDefault();
            setQuantizeOpen(true);
            return;
        }
        if (key === "t" || key === "T") {
            event.preventDefault();
            setTransposeOpen(true);
            return;
        }
        if (key === "l" || key === "L") {
            event.preventDefault();
            setLegatoOpen(true);
            return;
        }
        if (key === "ArrowLeft") {
            event.preventDefault();
            void nudgeSelectedNotes(event.altKey ? -1e-3 : -gridSec, 0);
            return;
        }
        if (key === "ArrowRight") {
            event.preventDefault();
            void nudgeSelectedNotes(event.altKey ? 1e-3 : gridSec, 0);
            return;
        }
        if (key === "ArrowUp") {
            event.preventDefault();
            void nudgeSelectedNotes(0, event.shiftKey ? 12 : 1);
            return;
        }
        if (key === "ArrowDown") {
            event.preventDefault();
            void nudgeSelectedNotes(0, event.shiftKey ? -12 : -1);
        }
    };

    React.useEffect(() => {
        const root = rootRef.current;
        if (!root) return;
        const onKeyDown = (event: KeyboardEvent) => shortcutsRef.current(event);
        root.addEventListener("keydown", onKeyDown);
        return () => root.removeEventListener("keydown", onKeyDown);
    }, []);

    const selectedNotes = [...selection];

    if (!clip || !isMidi) {
        return (
            <div className="flex h-full flex-col items-center justify-center gap-3 bg-qt-graph-bg p-6 text-qt-text">
                <div className="text-qt-sm text-qt-text-muted">{t("midi_editor_empty")}</div>
                <div className="flex gap-2">
                    <button
                        className="rounded border border-qt-border bg-qt-button px-3 py-1 text-qt-xs hover:bg-qt-button-hover disabled:opacity-50"
                        disabled={!canImportMidiAsClip()}
                        data-tooltip={
                            !canImportMidiAsClip() ? t("midi_editor_requires_midi_item") : undefined
                        }
                        onClick={() => setNewClipOpen(true)}
                    >
                        {t("midi_new_clip_create")}
                    </button>
                </div>
                <div className="text-qt-xs text-qt-text-muted">{t("midi_editor_empty_hint")}</div>
                <NewMidiClipDialog
                    open={newClipOpen}
                    onOpenChange={setNewClipOpen}
                    onCreated={(clipId) => {
                        if (clipId) openMidiEditor(dispatch, store.getState, clipId);
                    }}
                />
            </div>
        );
    }

    return (
        <div
            ref={rootRef}
            tabIndex={0}
            className="flex h-full min-h-0 flex-col bg-qt-graph-bg text-qt-text outline-none"
        >
            <div className="flex flex-wrap items-center gap-2 border-b border-qt-border bg-qt-window px-2 py-1 text-qt-xs">
                <span className="max-w-48 truncate font-medium" data-tooltip={clip.name}>
                    {clip.name}
                </span>
                <AppSelect
                    value={takeId}
                    onValueChange={setTakeId}
                    ariaLabel={t("midi_take")}
                    options={(clip.takes ?? []).map((take) => ({
                        value: take.id,
                        label: take.name || take.id,
                    }))}
                />
                <AppSelect
                    value={snapshot?.role ?? "midi_take"}
                    onValueChange={(value) =>
                        void changeRole(value as "midi_take" | "pitch_reference")
                    }
                    ariaLabel={t("midi_role")}
                    options={[
                        { value: "midi_take", label: t("midi_role_take") },
                        { value: "pitch_reference", label: t("midi_role_pitch_reference") },
                    ]}
                />
                <button
                    className="rounded border border-qt-border bg-qt-button px-2 py-0.5"
                    onClick={() => void togglePreview()}
                >
                    {snapshot?.data.preview.enabled ? t("midi_preview_on") : t("midi_preview_off")}
                </button>
                <button
                    className="rounded border border-qt-border bg-qt-button px-2 py-0.5"
                    onClick={() => {
                        if (clip) openMidiEditor(dispatch, store.getState, clip.id, takeId);
                    }}
                >
                    {t("midi_locate")}
                </button>
                <span className="ml-auto text-qt-text-muted">
                    {busy ? t("midi_busy") : `${notes.length} ${t("midi_notes_unit")}`}
                </span>
            </div>
            <div className="flex flex-wrap items-center gap-1 border-b border-qt-border bg-qt-window px-2 py-1 text-qt-xs">
                {TOOL_KEYS.map((key) => (
                    <button
                        key={key}
                        className={`rounded border px-2 py-0.5 ${tool === key ? "border-qt-accent bg-qt-accent/20 text-qt-accent" : "border-qt-border bg-qt-button"}`}
                        onClick={() => setTool(key)}
                    >
                        {t(
                            key === "select"
                                ? "midi_tool_select"
                                : key === "draw"
                                  ? "midi_tool_draw"
                                  : "midi_tool_erase",
                        )}
                    </button>
                ))}
                <AppSelect
                    value={grid}
                    onValueChange={(value) => dispatch(setGrid(value as GridSize))}
                    ariaLabel={t("midi_grid")}
                    options={(
                        ["1/4", "1/8", "1/16", "1/32", "1/4t", "1/8t", "1/16t"] as GridSize[]
                    ).map((value) => ({ value, label: value }))}
                />
                <button
                    className="rounded border border-qt-border bg-qt-button px-2 py-0.5"
                    onClick={() => setQuantizeOpen(true)}
                >
                    {t("midi_quantize")}
                </button>
                <button
                    className="rounded border border-qt-border bg-qt-button px-2 py-0.5"
                    onClick={() => setTransposeOpen(true)}
                >
                    {t("midi_transpose")}
                </button>
                <button
                    className="rounded border border-qt-border bg-qt-button px-2 py-0.5"
                    onClick={() => setLegatoOpen(true)}
                >
                    {t("midi_legato")}
                </button>
                <button
                    className="rounded border border-qt-border bg-qt-button px-2 py-0.5 disabled:opacity-50"
                    disabled={selection.size === 0}
                    data-tooltip={t("midi_copy") + " (Ctrl+C)"}
                    onClick={() => copySelectedNotes()}
                >
                    {t("midi_copy")}
                </button>
                <button
                    className="rounded border border-qt-border bg-qt-button px-2 py-0.5 disabled:opacity-50"
                    disabled={selection.size === 0}
                    data-tooltip={t("midi_cut") + " (Ctrl+X)"}
                    onClick={() => void cutSelectedNotes()}
                >
                    {t("midi_cut")}
                </button>
                <button
                    className="rounded border border-qt-border bg-qt-button px-2 py-0.5 disabled:opacity-50"
                    disabled={noteClipboard.length === 0}
                    data-tooltip={t("midi_paste") + " (Ctrl+V)"}
                    onClick={() => void pasteClipboardNotes()}
                >
                    {t("midi_paste")}
                </button>
                <button
                    className="rounded border border-qt-border bg-qt-button px-2 py-0.5 disabled:opacity-50"
                    disabled={selection.size === 0}
                    data-tooltip={t("midi_duplicate") + " (Ctrl+D)"}
                    onClick={() => void duplicateSelectedNotes()}
                >
                    {t("midi_duplicate")}
                </button>
                <button
                    className="rounded border border-qt-border bg-qt-button px-2 py-0.5 disabled:opacity-50"
                    disabled={selection.size === 0}
                    data-tooltip={t("midi_delete") + " (Delete)"}
                    onClick={() => void deleteSelectedNotes()}
                >
                    {t("midi_delete")}
                </button>
                <button
                    className="rounded border border-qt-border bg-qt-button px-2 py-0.5"
                    onClick={() => void dispatch(undoRemote())}
                >
                    {t("menu_undo")}
                </button>
                <button
                    className="rounded border border-qt-border bg-qt-button px-2 py-0.5"
                    onClick={() => void dispatch(redoRemote())}
                >
                    {t("menu_redo")}
                </button>
                <label className="ml-auto flex items-center gap-1">
                    <input
                        type="checkbox"
                        checked={showVelocity}
                        onChange={(event) => setShowVelocity(event.target.checked)}
                    />
                    {t("midi_velocity_lane")}
                </label>
            </div>
            <div
                ref={wrapRef}
                className="relative min-h-0 flex-1"
                onPointerDown={() => rootRef.current?.focus({ preventScroll: true })}
            >
                <MidiEditorCanvas
                    canvasRef={canvasRef}
                    view={view}
                    notes={notes}
                    selection={selection}
                    clip={clip}
                    lengthSec={lengthSec}
                    gridSec={gridSec}
                    bpm={bpm}
                    beatsPerBar={beatsPerBar}
                    playheadSec={Number.isFinite(playheadSec) ? playheadSec : null}
                    marquee={marquee}
                    onPointerDown={onCanvasPointerDown}
                    onPointerMove={onCanvasPointerMove}
                    onPointerUp={finishGesture}
                    onPointerLeave={() => {
                        if (gestureRef.current?.kind === "marquee") setMarquee(null);
                    }}
                    onDoubleClick={onDoubleClick}
                    onWheel={onWheel}
                    onContextMenu={(event) => event.preventDefault()}
                />
                {loading ? (
                    <div className="absolute inset-0 flex items-center justify-center bg-black/30 text-qt-sm">
                        {t("midi_loading")}
                    </div>
                ) : null}
                {error ? (
                    <div className="absolute bottom-2 left-2 right-2 rounded bg-qt-window px-2 py-1 text-qt-xs text-qt-danger-text">
                        {error}
                    </div>
                ) : null}
            </div>
            {showVelocity ? (
                <div
                    className="relative shrink-0 border-t border-qt-border"
                    style={{ height: VELOCITY_LANE_HEIGHT }}
                >
                    <MidiVelocityLane
                        canvasRef={velocityRef}
                        view={view}
                        notes={notes}
                        selection={selection}
                        height={VELOCITY_LANE_HEIGHT}
                        onPointerDown={onVelocityPointerDown}
                        onPointerMove={onVelocityPointerMove}
                        onPointerUp={onVelocityPointerUp}
                        onPointerLeave={() => {
                            if (gestureRef.current?.kind === "velocity") gestureRef.current = null;
                        }}
                    />
                </div>
            ) : null}
            <div className="border-t border-qt-border bg-qt-window">
                <MidiNoteInspector
                    notes={notes}
                    selection={selection}
                    onChange={(index, note) => {
                        setNotes((current) =>
                            current.map((entry, position) => (position === index ? note : entry)),
                        );
                        scheduleInspectorCommit([
                            {
                                type: "update_notes",
                                updates: [{ index, note: toBackendNote(note) }],
                            },
                        ]);
                    }}
                />
            </div>
            <NewMidiClipDialog
                open={newClipOpen}
                onOpenChange={setNewClipOpen}
                onCreated={(clipId) => {
                    if (clipId) {
                        void dispatch(fetchTimeline());
                        openMidiEditor(dispatch, store.getState, clipId);
                    }
                }}
            />
            <QuantizeDialog
                open={quantizeOpen}
                onOpenChange={setQuantizeOpen}
                target={quantizeTarget}
                onTargetChange={setQuantizeTarget}
                strength={quantizeStrength}
                onStrengthChange={setQuantizeStrength}
                onApply={() => {
                    setQuantizeOpen(false);
                    const indices =
                        selectedNotes.length > 0 ? selectedNotes : notes.map((_, index) => index);
                    const next = quantizeNotesLocal({
                        notes,
                        indices,
                        gridSec,
                        strength: quantizeStrength / 100,
                        target: quantizeTarget,
                    });
                    void commitOps([{ type: "replace_notes", notes: next.map(toBackendNote) }]);
                }}
            />
            <TransposeDialog
                open={transposeOpen}
                onOpenChange={setTransposeOpen}
                semitones={transposeSemitones}
                onSemitonesChange={setTransposeSemitones}
                onApply={() => {
                    setTransposeOpen(false);
                    const indices =
                        selectedNotes.length > 0 ? selectedNotes : notes.map((_, index) => index);
                    const next = transposeNotesLocal(notes, indices, transposeSemitones);
                    if (!next) {
                        setError(t("midi_transpose_out_of_range"));
                        return;
                    }
                    void commitOps([{ type: "replace_notes", notes: next.map(toBackendNote) }]);
                }}
            />
            <LegatoDialog
                open={legatoOpen}
                onOpenChange={setLegatoOpen}
                mode={legatoMode}
                onModeChange={setLegatoMode}
                overlapMs={legatoOverlapMs}
                onOverlapMsChange={setLegatoOverlapMs}
                fixedSec={legatoFixedSec}
                onFixedSecChange={setLegatoFixedSec}
                onApply={() => {
                    setLegatoOpen(false);
                    const indices =
                        selectedNotes.length > 0 ? selectedNotes : notes.map((_, index) => index);
                    const next = legatoNotesLocal({
                        notes,
                        indices,
                        mode: legatoMode,
                        overlapSec: legatoOverlapMs / 1000,
                        fixedSec: legatoFixedSec,
                    });
                    void commitOps([{ type: "replace_notes", notes: next.map(toBackendNote) }]);
                }}
            />
        </div>
    );
}

function QuantizeDialog(props: {
    open: boolean;
    onOpenChange: (open: boolean) => void;
    target: "start" | "end" | "both";
    onTargetChange: (target: "start" | "end" | "both") => void;
    strength: number;
    onStrengthChange: (value: number) => void;
    onApply: () => void;
}) {
    const { tf } = useI18n();
    return (
        <AppDialog
            open={props.open}
            onOpenChange={props.onOpenChange}
            title={tf("midi_quantize")}
            size="sm"
            actions={[
                { id: "cancel", label: tf("cancel"), onClick: () => props.onOpenChange(false) },
                { id: "apply", label: tf("ok"), intent: "primary", onClick: props.onApply },
            ]}
        >
            <AppForm>
                <AppField label={tf("midi_quantize_target")}>
                    <AppSelect
                        value={props.target}
                        onValueChange={(value) =>
                            props.onTargetChange(value as "start" | "end" | "both")
                        }
                        options={[
                            { value: "start", label: tf("midi_quantize_start") },
                            { value: "end", label: tf("midi_quantize_end") },
                            { value: "both", label: tf("midi_quantize_both") },
                        ]}
                    />
                </AppField>
                <AppField label={tf("midi_quantize_strength")}>
                    <AppNumberField
                        value={props.strength}
                        unit="percent"
                        onCommit={props.onStrengthChange}
                    />
                </AppField>
            </AppForm>
        </AppDialog>
    );
}

function TransposeDialog(props: {
    open: boolean;
    onOpenChange: (open: boolean) => void;
    semitones: number;
    onSemitonesChange: (value: number) => void;
    onApply: () => void;
}) {
    const { tf } = useI18n();
    return (
        <AppDialog
            open={props.open}
            onOpenChange={props.onOpenChange}
            title={tf("midi_transpose")}
            size="sm"
            actions={[
                { id: "cancel", label: tf("cancel"), onClick: () => props.onOpenChange(false) },
                { id: "apply", label: tf("ok"), intent: "primary", onClick: props.onApply },
            ]}
        >
            <AppForm>
                <AppField label={tf("midi_transpose_semitones")}>
                    <AppNumberField
                        value={props.semitones}
                        unit="semitone"
                        onCommit={props.onSemitonesChange}
                    />
                </AppField>
            </AppForm>
        </AppDialog>
    );
}

function LegatoDialog(props: {
    open: boolean;
    onOpenChange: (open: boolean) => void;
    mode: "next" | "overlap" | "fixed";
    onModeChange: (value: "next" | "overlap" | "fixed") => void;
    overlapMs: number;
    onOverlapMsChange: (value: number) => void;
    fixedSec: number;
    onFixedSecChange: (value: number) => void;
    onApply: () => void;
}) {
    const { tf } = useI18n();
    return (
        <AppDialog
            open={props.open}
            onOpenChange={props.onOpenChange}
            title={tf("midi_legato")}
            size="sm"
            actions={[
                { id: "cancel", label: tf("cancel"), onClick: () => props.onOpenChange(false) },
                { id: "apply", label: tf("ok"), intent: "primary", onClick: props.onApply },
            ]}
        >
            <AppForm>
                <AppField label={tf("midi_legato_mode")}>
                    <AppSelect
                        value={props.mode}
                        onValueChange={(value) =>
                            props.onModeChange(value as "next" | "overlap" | "fixed")
                        }
                        options={[
                            { value: "next", label: tf("midi_legato_next") },
                            { value: "overlap", label: tf("midi_legato_overlap") },
                            { value: "fixed", label: tf("midi_legato_fixed") },
                        ]}
                    />
                </AppField>
                {props.mode === "overlap" ? (
                    <AppField label={tf("midi_legato_overlap_ms")}>
                        <AppNumberField
                            value={props.overlapMs}
                            unit="milliseconds"
                            onCommit={props.onOverlapMsChange}
                        />
                    </AppField>
                ) : null}
                {props.mode === "fixed" ? (
                    <AppField label={tf("midi_legato_fixed_sec")}>
                        <AppNumberField
                            value={props.fixedSec}
                            unit="seconds"
                            onCommit={props.onFixedSecChange}
                        />
                    </AppField>
                ) : null}
            </AppForm>
        </AppDialog>
    );
}
