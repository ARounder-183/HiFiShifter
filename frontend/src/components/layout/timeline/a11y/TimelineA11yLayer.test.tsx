// @vitest-environment jsdom
/**
 * Keyboard contract for the hidden timeline tree: roving tab index, navigation
 * without selection, activation through existing store actions, and the
 * existing context-menu / inline-edit events.
 */
import { configureStore } from "@reduxjs/toolkit";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { Provider } from "react-redux";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import sessionReducer, { setTrackVolume } from "../../../../features/session/sessionSlice";
import type { ClipInfo, TrackInfo } from "../../../../features/session/sessionTypes";
import { I18nProvider } from "../../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../../theme/AppThemeProvider";
import { webApi } from "../../../../services/webviewApi";
import { TimelineA11yLayer } from "./TimelineA11yLayer";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

function track(overrides: Partial<TrackInfo> = {}): TrackInfo {
    return {
        id: "track-1",
        name: "Lead",
        muted: false,
        solo: false,
        volume: 1,
        composeEnabled: false,
        pitchAnalysisAlgo: "none",
        ...overrides,
    } as TrackInfo;
}

function clip(overrides: Partial<ClipInfo> = {}): ClipInfo {
    return {
        id: "clip-1",
        trackId: "track-1",
        name: "Phrase",
        startSec: 1,
        lengthSec: 2,
        color: "blue",
        gain: 1,
        muted: false,
        sourceStartSec: 0,
        sourceEndSec: 2,
        playbackRate: 1,
        reversed: false,
        channelMode: 0,
        loopEnabled: false,
        ...overrides,
    } as ClipInfo;
}

function makeStore() {
    const initial = sessionReducer(undefined, { type: "session/init" } as never);
    const preloadedState = {
        session: {
            ...initial,
            tracks: [track(), track({ id: "track-2", name: "Backing" })],
            clips: [
                clip(),
                clip({ id: "clip-2", name: "Second", startSec: 5 }),
                clip({ id: "clip-3", trackId: "track-2", name: "Harmony", startSec: 3 }),
            ],
            clipSelection: {
                ids: ["clip-1"],
                primaryId: "clip-1",
                anchorId: "clip-1",
                intentional: true,
            },
            selectedClipId: "clip-1",
            selectedTrackId: "track-1",
            showAllTakes: false,
        },
    };
    return configureStore({ reducer: { session: sessionReducer }, preloadedState });
}

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    localStorage.setItem("hifishifter.locale", "en-US");
    vi.spyOn(webApi, "selectClip").mockResolvedValue({ ok: false } as never);
    vi.spyOn(webApi, "selectTrack").mockResolvedValue({ ok: false } as never);
    vi.spyOn(webApi, "setClipActiveTake").mockResolvedValue({ ok: false } as never);
    vi.spyOn(webApi, "moveClip").mockResolvedValue({ ok: true } as never);
    vi.spyOn(webApi, "setClipState").mockResolvedValue({ ok: true } as never);
    vi.spyOn(webApi, "setTransport").mockResolvedValue({ ok: true } as never);
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
    vi.restoreAllMocks();
});

async function mount() {
    const store = makeStore();
    await act(async () => {
        root.render(
            <Provider store={store}>
                <AppThemeProvider>
                    <I18nProvider>
                        <TimelineA11yLayer />
                    </I18nProvider>
                </AppThemeProvider>
            </Provider>,
        );
    });
    const tree = document.querySelector<HTMLElement>('[role="tree"]')!;
    return { store, tree };
}

function treeItem(kind: "clip" | "track", label: string): HTMLElement {
    const item = Array.from(document.querySelectorAll<HTMLElement>('[role="treeitem"]')).find(
        (node) => node.dataset.hsA11yNode === kind && (node.textContent ?? "").includes(label),
    );
    expect(item, `${kind}:${label}`).toBeTruthy();
    return item!;
}

async function press(target: HTMLElement, key: string, init: KeyboardEventInit = {}) {
    await act(async () => {
        target.dispatchEvent(
            new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true, ...init }),
        );
    });
}

async function focus(target: HTMLElement) {
    await act(async () => {
        target.focus();
    });
}

async function setInputValue(input: HTMLInputElement, value: string) {
    await act(async () => {
        const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
        setter.call(input, value);
        input.dispatchEvent(new Event("input", { bubbles: true }));
    });
}

describe("TimelineA11yLayer keyboard model", () => {
    it("renders one roving tab stop and reflects selection state", async () => {
        await mount();
        const items = Array.from(document.querySelectorAll<HTMLElement>('[role="treeitem"]'));
        expect(items.length).toBeGreaterThanOrEqual(4);
        expect(items.filter((item) => item.tabIndex === 0)).toHaveLength(1);
        const selected = items.filter((item) => item.getAttribute("aria-selected") === "true");
        expect(selected.map((item) => item.dataset.hsA11yNode)).toEqual(["track", "clip"]);
        expect(treeItem("clip", "Phrase").tabIndex).toBe(0);
    });

    it("moves focus with arrow keys without changing selection", async () => {
        const { store } = await mount();
        const first = treeItem("clip", "Phrase");
        await focus(first);
        await press(first, "ArrowRight");
        const focused = document.activeElement as HTMLElement;
        expect(focused.dataset.hsA11yNode).toBe("clip");
        expect(focused.textContent).toContain("Second");
        expect(store.getState().session.clipSelection.ids).toEqual(["clip-1"]);
        expect(focused.tabIndex).toBe(0);
        expect(first.tabIndex).toBe(-1);
    });

    it("selects the focused clip only when Enter is pressed", async () => {
        const { store } = await mount();
        const first = treeItem("clip", "Phrase");
        await focus(first);
        await press(first, "ArrowRight");
        await press(document.activeElement as HTMLElement, "Enter");
        expect(store.getState().session.clipSelection.ids).toEqual(["clip-2"]);
        expect(store.getState().session.clipSelection.primaryId).toBe("clip-2");
        expect(treeItem("clip", "Second").getAttribute("aria-selected")).toBe("true");
    });

    it("toggles multi-selection with Space", async () => {
        const { store } = await mount();
        const first = treeItem("clip", "Phrase");
        await focus(first);
        await press(first, " ");
        expect(store.getState().session.clipSelection.ids).toEqual([]);
    });

    it("opens the existing inline edit and context-menu bridges from the focused clip", async () => {
        await mount();
        const seen: string[] = [];
        const onEdit = (event: Event) => seen.push(`edit:${(event as CustomEvent).detail.clipId}`);
        const onMenu = (event: Event) => seen.push(`menu:${(event as CustomEvent).detail.clipId}`);
        window.addEventListener("hifi:beginClipInlineEdit", onEdit);
        window.addEventListener("hifi:openClipContextMenu", onMenu);
        const first = treeItem("clip", "Phrase");
        await focus(first);
        await press(first, "F2");
        await press(first, "F10", { shiftKey: true });
        window.removeEventListener("hifi:beginClipInlineEdit", onEdit);
        window.removeEventListener("hifi:openClipContextMenu", onMenu);
        expect(seen).toEqual(["edit:clip-1", "menu:clip-1"]);
    });

    it("dispatches delete and copy through the existing timeline edit bridge", async () => {
        await mount();
        const ops: string[] = [];
        const listener = (event: Event) => ops.push((event as CustomEvent).detail.op);
        window.addEventListener("hifi:timelineEditOp", listener);
        const first = treeItem("clip", "Phrase");
        await focus(first);
        await press(first, "Delete");
        await press(first, "c", { ctrlKey: true });
        window.removeEventListener("hifi:timelineEditOp", listener);
        expect(ops).toEqual(["delete", "copy"]);
    });

    it("edits the playhead and selected clip through the exact-edit fields", async () => {
        const { store } = await mount();
        const playhead = document.getElementById("hs-a11y-playhead-sec") as HTMLInputElement;
        await setInputValue(playhead, "2.5");
        await press(playhead, "Enter");
        expect(store.getState().session.playheadSec).toBe(2.5);
        await act(async () => {});
        expect(webApi.setTransport).toHaveBeenCalledWith({ playheadSec: 2.5 });

        const start = document.getElementById("hs-a11y-clip-start") as HTMLInputElement;
        await setInputValue(start, "3.25");
        await press(start, "Enter");
        await act(async () => {});
        expect(webApi.moveClip).toHaveBeenCalledWith(
            expect.objectContaining({ clipId: "clip-1", startSec: 3.25 }),
        );
        expect(webApi.moveClip).toHaveBeenCalledTimes(1);

        const length = document.getElementById("hs-a11y-clip-length") as HTMLInputElement;
        await setInputValue(length, "1.5");
        await press(length, "Enter");
        await act(async () => {});
        expect(webApi.setClipState).toHaveBeenCalledWith(
            expect.objectContaining({
                clipId: "clip-1",
                lengthSec: 1.5,
                sourceEndSec: 1.5,
                checkpoint: true,
            }),
        );
    });

    it("routes split/delete buttons through the timeline edit bridge", async () => {
        await mount();
        const ops: string[] = [];
        const listener = (event: Event) => ops.push((event as CustomEvent).detail.op);
        window.addEventListener("hifi:timelineEditOp", listener);
        await act(async () => {
            document.getElementById("hs-a11y-split-selection")!.click();
            document.getElementById("hs-a11y-delete-selection")!.click();
        });
        window.removeEventListener("hifi:timelineEditOp", listener);
        expect(ops).toEqual(["split", "delete"]);
    });

    it("shows the track gain field in dB without double-converting the linear volume", async () => {
        const { store } = await mount();
        const gain = document.getElementById("hs-a11y-track-gain-db") as HTMLInputElement;
        expect(gain.value).toBe("0");
        await act(async () => {
            store.dispatch(setTrackVolume({ trackId: "track-1", volume: 10 ** (6 / 20) }));
        });
        expect(gain.value).toBe("6");
    });

    it("routes track name and gain fields through the track action bridge", async () => {
        await mount();
        const events: Array<{ name: string; detail: unknown }> = [];
        const onName = (event: Event) =>
            events.push({ name: "name", detail: (event as CustomEvent).detail });
        const onGain = (event: Event) =>
            events.push({ name: "gain", detail: (event as CustomEvent).detail });
        window.addEventListener("hifi:setTrackName", onName);
        window.addEventListener("hifi:setTrackGainDb", onGain);
        const name = document.getElementById("hs-a11y-track-name") as HTMLInputElement;
        await setInputValue(name, "Lead 2");
        await press(name, "Enter");
        const gain = document.getElementById("hs-a11y-track-gain-db") as HTMLInputElement;
        await setInputValue(gain, "6");
        await press(gain, "Enter");
        window.removeEventListener("hifi:setTrackName", onName);
        window.removeEventListener("hifi:setTrackGainDb", onGain);
        expect(events).toEqual([
            { name: "name", detail: { trackId: "track-1", name: "Lead 2" } },
            { name: "gain", detail: { trackId: "track-1", db: 6 } },
        ]);
    });

    it("opens the track inline editor with F2 from the timeline tree", async () => {
        await mount();
        const seen: string[] = [];
        const onEdit = (event: Event) => seen.push((event as CustomEvent).detail.trackId);
        window.addEventListener("hifi:beginTrackInlineEdit", onEdit);
        const trackNode = treeItem("track", "Lead");
        await focus(trackNode);
        await press(trackNode, "F2");
        window.removeEventListener("hifi:beginTrackInlineEdit", onEdit);
        expect(seen).toEqual(["track-1"]);
    });

    it("collapses a focus bounce after Enter into one moveClip commit", async () => {
        await mount();
        const start = document.getElementById("hs-a11y-clip-start") as HTMLInputElement;
        await focus(start);
        await setInputValue(start, "3.25");
        await press(start, "Enter");
        await act(async () => {});
        expect(webApi.moveClip).toHaveBeenCalledTimes(1);

        // 焦点弹回：再次聚焦/失焦时，props 里的 value 还没追上这次提交的值。
        await focus(start);
        await act(async () => {
            start.blur();
        });
        await act(async () => {});
        expect(webApi.moveClip).toHaveBeenCalledTimes(1);
        expect(webApi.moveClip).toHaveBeenCalledWith(
            expect.objectContaining({ clipId: "clip-1", startSec: 3.25 }),
        );
    });
});
