import { invoke } from "../invoke";
import type { TimelineResult } from "../../types/api";
import type { Library, Marks, Part } from "../../features/voicebank/model";
import type { AudioPreviewData } from "./fileBrowser";

export const voicebankApi = {
    scan: (directory: string) => invoke<Library>("voicebank_scan", directory),
    save: (directory: string, relative: string, document: Marks, revision: number) =>
        invoke<Marks>("voicebank_save", directory, relative, document, revision),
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
