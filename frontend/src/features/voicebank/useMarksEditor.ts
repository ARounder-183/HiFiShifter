import { useCallback, useEffect, useRef, useState } from "react";
import { voicebankApi } from "../../services/api/voicebank";
import { updateVoicebank } from "./library";
import type { Marks, Phrase } from "./model";
import { completeTimeline } from "./edit";
import { phrasePreview } from "./preview";
import { changedVowelPitches, updateVowelPitches } from "./vowelPitch";

interface Snapshot {
    doc: Marks;
    pendingPitch: Set<string>;
}

/** Serialized sidecar saves; edits arriving during a write keep their own revision. */
export function useMarksEditor(directory: string) {
    const [doc, setDoc] = useState<Marks | null>(null);
    const [error, setError] = useState("");
    const [status, setStatus] = useState<"saved" | "unsaved" | "saving" | "failed">("saved");
    const current = useRef<{
        relative: string;
        path: string;
        doc: Marks;
        preview?: Marks;
        pendingPitch: Set<string>;
        version: number;
        saved: number;
        revision: number;
    } | null>(null);
    const writing = useRef<Promise<boolean> | null>(null);
    const undo = useRef<Snapshot[]>([]),
        redo = useRef<Snapshot[]>([]);
    const [, refresh] = useState(0);
    const change = useCallback((next: Marks, before?: Marks) => {
        const c = current.current;
        if (!c) return;
        c.preview = undefined;
        if (before) {
            undo.current.push({ doc: c.doc, pendingPitch: new Set(c.pendingPitch) });
            undo.current = undo.current.slice(-100);
            redo.current = [];
            for (const id of changedVowelPitches(before, next)) c.pendingPitch.add(id);
            if (c.pendingPitch.size) {
                const buffer = phrasePreview.cachedBuffer(c.path);
                next = updateVowelPitches(next, c.pendingPitch, buffer);
                if (buffer) c.pendingPitch.clear();
            }
        }
        c.doc = next;
        c.version++;
        setDoc(next);
        setStatus("unsaved");
        setError("");
    }, []);
    const preview = (next: Marks) => {
        const c = current.current;
        if (!c) return;
        c.preview = next;
        setDoc(next);
    };
    const save = useCallback(async (): Promise<boolean> => {
        while (writing.current) {
            const activeSave = writing.current;
            if (!(await activeSave)) return false;
        }
        const c = current.current;
        if (!c || c.version === c.saved) return true;
        const task = (async () => {
            try {
                setStatus("saving");
                while (c.version !== c.saved) {
                    if (c.pendingPitch.size) {
                        const buffer = await phrasePreview.buffer(c.path).catch(() => undefined);
                        if (c.pendingPitch.size) {
                            c.doc = updateVowelPitches(c.doc, c.pendingPitch, buffer);
                            c.pendingPitch.clear();
                        }
                    }
                    const version = c.version;
                    const saved = await voicebankApi.save(directory, c.relative, c.doc, c.revision);
                    c.revision = saved.revision;
                    c.saved = version;
                    c.doc = { ...c.doc, revision: saved.revision, source: "manual" };
                    updateVoicebank(c.relative, saved);
                }
                if (current.current === c) {
                    setDoc(c.preview ?? c.doc);
                    setStatus("saved");
                    setError("");
                }
                return true;
            } catch (e) {
                setError(String(e));
                setStatus("failed");
                return false;
            }
        })();
        writing.current = task;
        try {
            return await task;
        } finally {
            if (writing.current === task) writing.current = null;
        }
    }, [directory]);
    const load = useCallback(
        async (phrase: Phrase) => {
            if (!(await save())) return false;
            undo.current = [];
            redo.current = [];
            const completed = phrase.document ? completeTimeline(phrase.document) : null;
            const changed = completed !== phrase.document;
            current.current = completed
                ? {
                      relative: phrase.relative,
                      path: phrase.path,
                      doc: structuredClone(completed),
                      pendingPitch: new Set<string>(),
                      version: changed ? 1 : 0,
                      saved: 0,
                      revision: completed.revision,
                  }
                : null;
            setDoc(current.current?.doc ?? null);
            setStatus(changed ? "unsaved" : "saved");
            setError("");
            return true;
        },
        [save],
    );
    useEffect(() => {
        if (status !== "unsaved") return;
        const timer = setTimeout(() => {
            void save();
        }, 900);
        return () => clearTimeout(timer);
    }, [doc, status, save]);
    useEffect(() => {
        const handler = (e: BeforeUnloadEvent) => {
            const c = current.current;
            if (c && c.saved !== c.version) {
                e.preventDefault();
                e.returnValue = "";
            }
        };
        window.addEventListener("beforeunload", handler);
        return () => window.removeEventListener("beforeunload", handler);
    }, []);
    const history = (back: boolean) => {
        const from = back ? undo.current : redo.current,
            to = back ? redo.current : undo.current;
        const previous = from.pop(),
            c = current.current;
        if (!previous || !c) return;
        to.push({ doc: c.doc, pendingPitch: new Set(c.pendingPitch) });
        c.pendingPitch = previous.pendingPitch;
        change({ ...previous.doc, revision: c.revision });
        refresh((x) => x + 1);
    };
    const commit = (before: Marks) => {
        const c = current.current;
        if (c?.preview && c.preview !== before) change(c.preview, before);
    };
    return {
        commit,
        preview,
        doc,
        error,
        status,
        change,
        save,
        load,
        undo: () => history(true),
        redo: () => history(false),
        canUndo: undo.current.length > 0,
        canRedo: redo.current.length > 0,
    };
}
