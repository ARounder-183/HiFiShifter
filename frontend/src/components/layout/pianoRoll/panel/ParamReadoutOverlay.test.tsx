// @vitest-environment jsdom
import { afterEach, expect, test } from "vitest";
import React from "react";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";

import { ParamReadoutOverlay } from "./ParamReadoutOverlay";
import { menuPortalContainer } from "../../../../ui/portalContainer";
import { viewportReadoutTransform } from "../../shared/readoutOverlay";

let container: HTMLDivElement;
let root: Root | undefined;

function render(node: React.ReactElement) {
    container = document.createElement("div");
    container.dataset.pianoRollScroller = "1";
    document.body.appendChild(container);
    root = createRoot(container);
    act(() => root!.render(node));
}

afterEach(() => {
    if (root) act(() => root.unmount());
    root = undefined;
    container.remove();
});

const baseProps = {
    show: true,
    pointerPreview: null,
    vibratoDragHud: null,
    axisPreview: null,
    resolvedVibratoPresets: [],
    editParam: "pitch",
    currentParamRange: undefined,
    formatParamValuePreview: (v: number) => String(v),
    t: (k: string) => k,
} as const;

test("ParamReadoutOverlay renders into the theme portal with fixed positioning and client coordinates", () => {
    render(
        <ParamReadoutOverlay
            {...baseProps}
            pointerPreview={{ clientX: 120, clientY: 80, value: 60, displayText: "60" }}
            axisPreview={{ clientX: 12, clientY: 90, text: "C4" }}
        />
    );

    const pointer = document.querySelector<HTMLElement>('[data-hs-param-readout="pointer"]');
    const axis = document.querySelector<HTMLElement>('[data-hs-param-readout="axis"]');
    expect(pointer).not.toBeNull();
    expect(axis).not.toBeNull();
    for (const node of [pointer!, axis!]) {
        expect(node.closest("[data-piano-roll-scroller]"), "must escape the clipped scroller").toBeNull();
        expect(menuPortalContainer().contains(node), "must live in the theme portal").toBe(true);
        expect(node.style.position).toBe("fixed");
        expect(node.style.zIndex).toContain("--qt-z-popover");
    }
    expect(pointer!.style.transform).toContain("translate3d(120px, 80px, 0)");
    expect(pointer!.style.transform).toContain("translateY(-100%)");
    expect(axis!.style.transform).toContain("translate3d(12px, 90px, 0)");
    expect(pointer!.textContent).toContain("60");
    expect(axis!.textContent).toContain("C4");
});

test("ParamReadoutOverlay renders nothing when hidden", () => {
    render(
        <ParamReadoutOverlay
            {...baseProps}
            show={false}
            pointerPreview={{ clientX: 120, clientY: 80, value: 60 }}
            axisPreview={{ clientX: 12, clientY: 90, text: "C4" }}
        />
    );
    expect(document.querySelector("[data-hs-param-readout]")).toBeNull();
});

test("viewportReadoutTransform clamps non-finite coordinates to zero", () => {
    expect(viewportReadoutTransform({ clientX: Number.NaN, clientY: 40 }).transform).toContain(
        "translate3d(0px, 40px, 0)",
    );
});
