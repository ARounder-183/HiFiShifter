import { useSyncExternalStore } from "react";
import { voicebankApi } from "../../services/api/voicebank";
import type { Library, Marks } from "./model";

let library: Library | null = null;
const listeners = new Set<() => void>();
const emit = () => listeners.forEach((fn) => fn());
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
export function updateVoicebank(relative: string, document: Marks) {
    if (!library) return;
    library = {
        ...library,
        files: library.files.map((f) => (f.relative === relative ? { ...f, document } : f)),
    };
    emit();
}
export const openCalibration = () => window.dispatchEvent(new Event("voicebank:calibrate"));
