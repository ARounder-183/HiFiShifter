export const QUICK_SEARCH_POPUP_WIDTH = 460;
export const QUICK_SEARCH_POPUP_HEIGHT = 480;

export interface QuickSearchPositionInput {
    viewportWidth: number;
    viewportHeight: number;
    pointer: { x: number; y: number } | null;
}

function clamp(value: number, min: number, max: number): number {
    return Math.min(Math.max(value, min), max);
}

export function getQuickSearchInitialPosition(input: QuickSearchPositionInput): {
    x: number;
    y: number;
} {
    const width = Math.min(input.viewportWidth, QUICK_SEARCH_POPUP_WIDTH);
    const height = Math.min(input.viewportHeight, QUICK_SEARCH_POPUP_HEIGHT);
    const maxX = Math.max(0, input.viewportWidth - width - 20);
    const maxY = input.viewportHeight - height;

    if (input.pointer) {
        return {
            x: clamp(input.pointer.x, 0, maxX),
            y: clamp(input.pointer.y, 0, maxY),
        };
    }

    return {
        x: Math.round((input.viewportWidth - width) / 2),
        y: Math.round((input.viewportHeight - height) / 2),
    };
}
