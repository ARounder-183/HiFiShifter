// @vitest-environment jsdom
import { afterEach, expect, test } from "vitest";

import { resetActiveSurfaceForTests, setActiveSurfaceExplicit } from "./focusSurface";
import {
    installFocusManager,
    resetFocusManagerForTests,
    restoreAppFocus,
    snapshotAppFocus,
} from "./focusManager";

let dispose: (() => void) | null = null;

afterEach(() => {
    dispose?.();
    dispose = null;
    resetFocusManagerForTests();
    resetActiveSurfaceForTests();
    document.body.innerHTML = "";
    delete window.hfsFocus;
});

function anchor(): HTMLElement {
    const main = document.createElement("main");
    main.id = "hs-app-focus-anchor";
    main.tabIndex = -1;
    document.body.append(main);
    return main;
}

test("restore returns focus to the last real editing element", () => {
    dispose = installFocusManager();
    const input = document.createElement("input");
    document.body.append(input);
    input.focus();
    input.blur();
    const main = anchor();
    expect(snapshotAppFocus().hasRestorable).toBe(true);
    expect(window.hfsFocus?.restore()).toBe(true);
    expect(document.activeElement).toBe(input);
    expect(document.activeElement).not.toBe(main);
});

test("a removed editor falls back to the neutral anchor, never the menu trigger", () => {
    dispose = installFocusManager();
    const input = document.createElement("input");
    document.body.append(input);
    input.focus();
    input.remove();
    const trigger = document.createElement("button");
    trigger.setAttribute("data-hs-menu-trigger", "");
    document.body.append(trigger);
    trigger.focus();
    const main = anchor();
    expect(window.hfsFocus?.restore()).toBe(true);
    expect(document.activeElement).toBe(main);
    expect(document.activeElement).not.toBe(trigger);
});

test("a remembered editing surface is used when the last element is gone", () => {
    dispose = installFocusManager();
    const surface = document.createElement("div");
    surface.setAttribute("data-hs-surface", "pianoRoll");
    const scroller = document.createElement("div");
    scroller.setAttribute("data-piano-roll-scroller", "");
    scroller.tabIndex = 0;
    surface.append(scroller);
    document.body.append(surface);
    setActiveSurfaceExplicit("pianoRoll");
    anchor();
    expect(restoreAppFocus()).toBe(true);
    expect(document.activeElement).toBe(scroller);
});
