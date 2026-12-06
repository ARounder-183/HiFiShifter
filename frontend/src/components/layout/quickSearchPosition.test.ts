import { test } from "vitest";

import { getQuickSearchInitialPosition } from "./quickSearchPosition.js";

test("components/layout/quickSearchPosition.test.ts scripted checks", async () => {
    function assertEqual(actual: unknown, expected: unknown, label: string): void {
        if (actual !== expected) {
            throw new Error(`${label}: expected ${String(expected)}, received ${String(actual)}`);
        }
    }

    const center = getQuickSearchInitialPosition({
        viewportWidth: 1000,
        viewportHeight: 800,
        pointer: null,
    });

    assertEqual(center.x, 270, "center x");
    assertEqual(center.y, 160, "center y");

    const pointer = getQuickSearchInitialPosition({
        viewportWidth: 1000,
        viewportHeight: 800,
        pointer: { x: 950, y: 760 },
    });

    assertEqual(pointer.x, 520, "pointer x clamped");
    assertEqual(pointer.y, 320, "pointer y clamped");
});
