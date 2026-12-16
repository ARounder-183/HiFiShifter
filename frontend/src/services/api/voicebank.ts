import { invoke } from "../invoke";
import type { TimelineResult } from "../../types/api";
import {
    normalizeIndexEntry,
    normalizeLibrary,
    normalizeManifest,
    normalizePhraseMarks,
    type Library,
    type Part,
    type PhraseIndexEntry,
    type PhraseMarks,
    type VoicebankManifest,
} from "../../features/voicebank/model";
import type { AudioPreviewData } from "./fileBrowser";

/**
 * Expected Tauri contract for the v1 voicebank frontend (backend adapted separately).
 *
 * - `voicebank_scan(directory: string) -> Library`
 *   Scans the library directory, prefers `<dir>/voicebank.json` (v1 `VoicebankManifest`)
 *   and otherwise discovers per-phrase `*.marks.json` / WAV pairs. Returns:
 *   `{ directory, manifest: VoicebankManifest | null, manifest_path?, library_revision,
 *      files: [{ index: PhraseIndexEntry, wav_path: string, document: PhraseMarks | null,
 *                error?: string | null }], errors: string[] }`.
 *   `wav_path` is absolute and resolved inside the library root. Every index/marks mismatch
 *   (ids, wav path, hash, duration, sentence review_state, missing media/marks) is reported
 *   in `errors` / `file.error` without aborting the rest of the scan.
 *
 * - `voicebank_save(directory: string, phrase_id: string, document: PhraseMarks,
 *                   expected_library_revision: string) -> VoicebankSaveResult`
 *   Validates the v1 `PhraseMarks` against the v1 schema/WAV hash/duration and checks
 *   `expected_library_revision` (structured conflict error when stale). Atomically writes
 *   the marks file and synchronizes the matching manifest index entry's
 *   `review_state` / `lyric_summary` / tags. Returns:
 *   `{ library_revision: string, document: PhraseMarks, manifest: VoicebankManifest | null }`.
 *
 * - `voicebank_audio(path: string) -> { sampleRate, channels, pcmBase64 }`
 *   Bounded phrase PCM for waveform, audition and vowel-pitch recalculation.
 *
 * - `voicebank_import(parts, trackId, target, advance, previousClipId, advanceTo)`
 *   Existing timeline placement command; unchanged part shape (absolute wav path + source
 *   seconds + target-relative offset + fades).
 */
export interface VoicebankSaveResult {
    library_revision: string;
    document: PhraseMarks;
    manifest: VoicebankManifest | null;
    /** Optional synchronized index entry; when omitted the client derives it from document. */
    index_entry?: PhraseIndexEntry;
}

export const voicebankApi = {
    scan: async (directory: string) =>
        normalizeLibrary(await invoke<Library>("voicebank_scan", directory)),
    save: async (
        directory: string,
        phraseId: string,
        document: PhraseMarks,
        expectedLibraryRevision: string,
    ): Promise<VoicebankSaveResult> => {
        const result = await invoke<VoicebankSaveResult>(
            "voicebank_save",
            directory,
            phraseId,
            document,
            expectedLibraryRevision,
        );
        return {
            ...result,
            document: normalizePhraseMarks(result.document),
            manifest: result.manifest ? normalizeManifest(result.manifest) : null,
            index_entry: result.index_entry ? normalizeIndexEntry(result.index_entry) : undefined,
        };
    },
    audio: (path: string) => invoke<AudioPreviewData>("voicebank_audio", path),
    import: (
        parts: Part[],
        trackId: string | null,
        target: number,
        advance: boolean,
        previousClipId?: string,
    ) =>
        invoke<TimelineResult>(
            "voicebank_import",
            parts,
            trackId,
            target,
            advance,
            previousClipId ?? null,
            null,
        ),
};
