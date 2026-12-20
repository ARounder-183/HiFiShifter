/**
 * The single screen-reader announcement channel for the application.
 *
 * Components call `announce()` for discrete outcomes (save, undo, Agent edits,
 * render/export completion). Continuous values such as the 30 Hz playhead are
 * deliberately never routed here. Only `A11yAnnouncer` renders live regions.
 */

export type AnnouncePoliteness = "polite" | "assertive";

export interface Announcement {
    id: number;
    message: string;
    politeness: AnnouncePoliteness;
}

const MAX_ANNOUNCEMENTS = 8;
const DEDUPE_WINDOW_MS = 1200;
const CLEAR_AFTER_MS = 8000;

let sequence = 0;
let lastMessage = "";
let lastMessageAt = 0;
let announcements: Announcement[] = [];
const listeners = new Set<() => void>();

function emit(): void {
    for (const listener of listeners) listener();
}

export function subscribe(listener: () => void): () => void {
    listeners.add(listener);
    return () => listeners.delete(listener);
}

export function snapshot(): Announcement[] {
    return announcements;
}

/** Announce one discrete result. Consecutive duplicate text is coalesced. */
export function announce(
    message: string,
    options: { politeness?: AnnouncePoliteness; now?: number } = {},
): void {
    const text = message.trim();
    if (!text) return;
    const now = options.now ?? Date.now();
    if (text === lastMessage && now - lastMessageAt < DEDUPE_WINDOW_MS) return;
    lastMessage = text;
    lastMessageAt = now;
    const next: Announcement = {
        id: ++sequence,
        message: text,
        politeness: options.politeness ?? "polite",
    };
    announcements = [...announcements, next].slice(-MAX_ANNOUNCEMENTS);
    emit();
    if (typeof window !== "undefined") {
        window.setTimeout(() => {
            const before = announcements.length;
            announcements = announcements.filter((entry) => entry.id !== next.id);
            if (announcements.length !== before) emit();
        }, CLEAR_AFTER_MS);
    }
}

/** Clear pending text (used on navigation and by tests). */
export function clearAnnouncements(): void {
    announcements = [];
    lastMessage = "";
    lastMessageAt = 0;
    emit();
}

export function currentAnnouncements(): readonly Announcement[] {
    return announcements;
}

/** Convenience helper: announce a fixed non-empty message only once per call. */
export function announceError(message: string): void {
    announce(message, { politeness: "assertive" });
}
