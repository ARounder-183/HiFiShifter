import { IS_WINDOWS } from "./platform";

/**
 * Normalize Wry 0.57 drag positions to DOM client coordinates. Tauri wraps all
 * platforms in PhysicalPosition without converting them: WebView2 supplies
 * physical client pixels, but AppKit and GTK supply logical coordinates.
 * Dividing the latter by DPR moves both the target track and time up/left.
 * Only native drag payloads belong here; DOM/pointer events already use CSS px.
 */
export function tauriDragPositionToClient(position?: { x?: number; y?: number }) {
    const dpr = window.devicePixelRatio;
    const scale = IS_WINDOWS && Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
    return {
        clientX: typeof position?.x === "number" ? position.x / scale : undefined,
        clientY: typeof position?.y === "number" ? position.y / scale : undefined,
    };
}
