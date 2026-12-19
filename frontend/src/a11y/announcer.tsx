import { useEffect, useMemo, useSyncExternalStore } from "react";
import { clearAnnouncements, snapshot, subscribe } from "./announcerStore";

/** The only live region pair in the app. It never takes focus. */
export function A11yAnnouncer() {
    const entries = useSyncExternalStore(subscribe, snapshot, snapshot);
    const polite = useMemo(
        () =>
            entries
                .filter((entry) => entry.politeness === "polite")
                .map((entry) => entry.message)
                .join("\n"),
        [entries],
    );
    const assertive = useMemo(
        () =>
            entries
                .filter((entry) => entry.politeness === "assertive")
                .map((entry) => entry.message)
                .join("\n"),
        [entries],
    );

    useEffect(() => {
        return () => clearAnnouncements();
    }, []);

    return (
        <div className="sr-only" data-hs-a11y-announcer="">
            <div role="status" aria-live="polite" aria-atomic="true" data-a11y-live="polite">
                {polite}
            </div>
            <div role="alert" aria-live="assertive" aria-atomic="true" data-a11y-live="assertive">
                {assertive}
            </div>
        </div>
    );
}
