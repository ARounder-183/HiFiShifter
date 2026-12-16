import { useSyncExternalStore } from "react";
import { voicebankApi, type VoicebankSaveResult } from "../../services/api/voicebank";
import type { Library, PhraseIndexEntry, PhraseMarks } from "./model";

let library: Library | null = null;
const listeners = new Set<() => void>();
const emit = () => listeners.forEach((fn) => fn());
export function currentVoicebank(): Library | null {
    return library;
}
export function useVoicebank() {
    return useSyncExternalStore(
        (fn) => {
            listeners.add(fn);
            return () => {
                listeners.delete(fn);
            };
        },
        () => library,
    );
}
export async function openVoicebank(directory: string) {
    const result = await voicebankApi.scan(directory);
    library = result;
    localStorage.setItem("voicebank.directory", result.directory);
    emit();
    return result;
}
function indexFromDocument(index: PhraseIndexEntry, document: PhraseMarks): PhraseIndexEntry {
    return {
        ...index,
        phrase_id: document.phrase_id,
        wav_rel_path: document.wav_rel_path,
        content_sha256: document.content_sha256,
        duration_sec: document.duration_sec,
        lyric_summary: document.lyric ?? null,
        review_state: document.review_state,
        tags: [...new Set(document.tags.map((tag) => tag.tag))],
    };
}
export function applyVoicebankSave(phraseId: string, result: VoicebankSaveResult) {
    if (!library) return;
    const document = result.document;
    const files = library.files.map((file) => {
        if (file.index.phrase_id !== phraseId) return file;
        const index = result.index_entry ?? indexFromDocument(file.index, document);
        return { ...file, index, document, error: null };
    });
    let manifest = result.manifest ?? library.manifest;
    const savedIndex = files.find((file) => file.index.phrase_id === phraseId)?.index;
    if (manifest && savedIndex) {
        manifest = {
            ...manifest,
            phrases: manifest.phrases.map((entry) =>
                entry.phrase_id === phraseId ? savedIndex : entry,
            ),
        };
    }
    library = {
        ...library,
        files,
        manifest,
        library_revision: result.library_revision,
    };
    emit();
}
export const openCalibration = () => window.dispatchEvent(new Event("voicebank:calibrate"));
