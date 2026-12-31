// @vitest-environment jsdom
/**
 * Semantic-projection contract for the hidden timeline tree: one Tab stop on
 * the container, no key handler of its own (the application keymap owns Space,
 * Enter and the arrows), selection through the existing store actions.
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

describe("TimelineA11yLayer semantic projection", () => {
    it("renders one Tab stop on the tree container and reflects selection state", async () => {
        const { tree } = await mount();
        const items = Array.from(document.querySelectorAll<HTMLElement>('[role="treeitem"]'));
        expect(items.length).toBeGreaterThanOrEqual(4);
        expect(tree.tabIndex).toBe(0);
        expect(items.filter((item) => item.hasAttribute("tabindex"))).toHaveLength(0);
        expect(tree.hasAttribute("aria-activedescendant")).toBe(false);
        const selected = items.filter((item) => item.getAttribute("aria-selected") === "true");
        expect(selected.map((item) => item.dataset.hsA11yNode)).toEqual(["track", "clip"]);
        expect(treeItem("clip", "Phrase").getAttribute("aria-selected")).toBe("true");
    });

    it("does not consume Enter, Space or arrow keys (the application keymap owns them)", async () => {
        const { store, tree } = await mount();
        await focus(tree);
        for (const key of ["Enter", " ", "ArrowRight", "ArrowDown", "Home", "End"]) {
            await press(tree, key);
        }
        expect(store.getState().session.clipSelection.ids).toEqual(["clip-1"]);
        expect(document.activeElement).toBe(tree);
    });

    it("selects a clip when its semantic treeitem is clicked (UIA Invoke)", async () => {
        const { store } = await mount();
        const second = treeItem("clip", "Second");
        await act(async () => {
            second.click();
        });
        expect(store.getState().session.clipSelection.ids).toEqual(["clip-2"]);
        expect(store.getState().session.clipSelection.primaryId).toBe("clip-2");
        expect(treeItem("clip", "Second").getAttribute("aria-selected")).toBe("true");
    });

    it("reveals the selected clip when the tree container receives focus", async () => {
        const { tree } = await mount();
        const seen: number[] = [];
        const listener = (event: Event) => seen.push((event as CustomEvent).detail.startSec);
        window.addEventListener("hifi:revealTimelineSec", listener);
        await focus(tree);
        window.removeEventListener("hifi:revealTimelineSec", listener);
        expect(seen).toEqual([1]);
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
