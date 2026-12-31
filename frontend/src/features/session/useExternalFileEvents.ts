/*
 * 外部文件事件 hook：把 `window` 上的三条自定义事件
 * （打开工程路径 / 文件浏览器选中待导入工程 / 文件浏览器请求导入 MIDI）
 * 接到 App 的处理器上。
 *
 * 【为什么单独一个 hook】这三条 `useEffect` 曾内联在 `App.tsx` 的 `AppInner`
 * 里。事件源（`projectOpenEvents`）与消费方（App 的处理器）之间的接线是纯
 * 胶水，抽出来后 `AppInner` 的装配面更小；事件契约本身见 `projectOpenEvents`。
 */
import { useEffect } from "react";
import {
    IMPORT_MIDI_PATH_EVENT,
    IMPORT_PROJECT_PICK_EVENT,
    OPEN_PROJECT_PATH_EVENT,
    detectExternalActionKindFromPath,
    type ExternalFileActionDetail,
    type ExternalFileActionKind,
    type ImportMidiRequestDetail,
} from "./projectOpenEvents";

export interface ExternalFileEventHandlers {
    /** 宿主/拖拽/菜单要求打开某个外部文件（工程 / VocalShifter / Reaper / 音频）。 */
    onOpenProjectPath: (kind: ExternalFileActionKind, path: string) => void;
    /** 文件浏览器拖拽工程文件 → 「导入工程」：携带路径打开导入选项对话框。 */
    onImportProjectPick: (path: string) => void;
    /**
     * 文件浏览器右键「导入 MIDI…」。MIDI 导入对话框的十余项选项状态由 App 持有
     * （见 `midiClip*` 一组 state），只有它能在任何面板布局下渲染那个对话框；
     * 文件浏览器因此只发一条请求，这里接住并让 App 用自己的默认值打开。
     */
    onImportMidi: (request: ImportMidiRequestDetail) => void;
}

export function useExternalFileEvents(handlers: ExternalFileEventHandlers): void {
    const { onOpenProjectPath, onImportProjectPick, onImportMidi } = handlers;

    useEffect(() => {
        function handleOpenProjectPathEvent(event: Event) {
            const detail = (event as CustomEvent<ExternalFileActionDetail>).detail;
            const path = String(detail?.path ?? "").trim();
            const kind = detail?.kind ?? detectExternalActionKindFromPath(path);
            if (!path || !kind) return;
            onOpenProjectPath(kind, path);
        }

        window.addEventListener(
            OPEN_PROJECT_PATH_EVENT,
            handleOpenProjectPathEvent as EventListener,
        );
        return () => {
            window.removeEventListener(
                OPEN_PROJECT_PATH_EVENT,
                handleOpenProjectPathEvent as EventListener,
            );
        };
    }, [onOpenProjectPath]);

    useEffect(() => {
        function handleImportProjectPickEvent(event: Event) {
            const path = String(
                (event as CustomEvent<{ path?: string }>).detail?.path ?? "",
            ).trim();
            if (!path) return;
            onImportProjectPick(path);
        }

        window.addEventListener(
            IMPORT_PROJECT_PICK_EVENT,
            handleImportProjectPickEvent as EventListener,
        );
        return () => {
            window.removeEventListener(
                IMPORT_PROJECT_PICK_EVENT,
                handleImportProjectPickEvent as EventListener,
            );
        };
    }, [onImportProjectPick]);

    useEffect(() => {
        function handleImportMidiEvent(event: Event) {
            const detail = (event as CustomEvent<ImportMidiRequestDetail>).detail;
            const path = String(detail?.path ?? "").trim();
            if (!path) return;
            // 插件模式不再需要在这里拦截：对话框自己会把导入目标锁到音高曲线
            // （见 `MidiTrackSelectDialog` 的 `canImportMidiAsClip`）。
            onImportMidi(detail);
        }

        window.addEventListener(IMPORT_MIDI_PATH_EVENT, handleImportMidiEvent as EventListener);
        return () => {
            window.removeEventListener(
                IMPORT_MIDI_PATH_EVENT,
                handleImportMidiEvent as EventListener,
            );
        };
    }, [onImportMidi]);
}
