// @vitest-environment jsdom
import { act, useState } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { PhraseAnnotationSurface } from "./PhraseAnnotationSurface";
import type { PhraseMarks } from "./model";

vi.mock("../../i18n/I18nProvider", () => ({
    useI18n: () => ({
        shortcut: (key: string) => key,
        t: (key: string) => key,
        tVars: (key: string, values: object) => key + JSON.stringify(values),
    }),
}));
vi.mock("./preview", () => ({
    phrasePreview: { buffer: () => new Promise(() => {}), isPlaying: () => false },
}));

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
let host: HTMLDivElement, root: Root, current: PhraseMarks;
const commit = vi.fn(),
    seek = vi.fn(),
    undo = vi.fn(),
    redo = vi.fn();
let captures: Set<number>;
let frameQueue: FrameRequestCallback[];

const fixture = (): PhraseMarks => ({
    schema_version: 1,
    phrase_id: "ai",
    wav_rel_path: "ai.wav",
    content_sha256: "0".repeat(64),
    sample_rate: 44100,
    duration_sec: 1,
    language: "ja",
    lyric: "ai",
    review_state: "auto_draft",
    phones: [
        {
            id: "a",
            label: "a",
            role: "nucleus",
            start_sec: 0,
            end_sec: 0.3,
            provenance: "auto",
        },
        {
            id: "i",
            label: "i",
            role: "nucleus",
            start_sec: 0.3,
            end_sec: 1,
            provenance: "auto",
        },
    ],
    syllables: [
        {
            id: "s1",
            reading: "a",
            start_sec: 0,
            end_sec: 0.3,
            phone_ids: ["a"],
            vowel_onset_sec: 0.05,
            stable_vowel_regions_sec: [[0.1, 0.25]],
            review_state: "auto_draft",
            provenance: "auto",
        },
        {
            id: "s2",
            reading: "i",
            start_sec: 0.3,
            end_sec: 1,
            phone_ids: ["i"],
            vowel_onset_sec: 0.3,
            stable_vowel_regions_sec: [],
            review_state: "confirmed",
            provenance: "manual",
        },
    ],
    transitions: [
        {
            id: "tr",
            reading: "ai",
            kind: "vv",
            from_syllable_id: "s1",
            to_syllable_id: "s2",
            start_sec: 0.25,
            boundary_sec: 0.3,
            end_sec: 0.35,
            review_state: "needs_review",
            provenance: "auto",
        },
    ],
    tags: [
        { tag: "soft", scope: { kind: "phrase" }, provenance: "auto" },
        {
            tag: "front",
            scope: { kind: "syllable", syllable_id: "s1" },
            provenance: "manual",
        },
        {
            tag: "tail",
            scope: { kind: "span", start_sec: 0.8, end_sec: 1 },
            provenance: "auto",
        },
    ],
});
function Harness() {
    const [doc, setDoc] = useState(fixture);
    const [selected, select] = useState<string | null>(null);
    current = doc;
    return (
        <PhraseAnnotationSurface
            path="/test.wav"
            document={doc}
            selected={selected}
            onSelect={select}
            onChange={setDoc}
            onCommit={commit}
            onUndo={undo}
            onRedo={redo}
            playhead={0.5}
            onSeek={seek}
        />
    );
}
const surface = () => host.querySelector<HTMLElement>(".vb-boundary-surface")!;
const scroll = () => host.querySelector<HTMLElement>(".vb-wave-scroll")!;
const names = () => [...host.querySelectorAll<HTMLInputElement>(".vb-interval-label input")];
const lines = () => [...host.querySelectorAll<HTMLElement>(".vb-boundary-line")];
async function pointer(target: HTMLElement, type: string, x: number, button = 0) {
    await act(async () => {
        const event = new MouseEvent(type, { bubbles: true, cancelable: true, button, clientX: x });
        Object.defineProperty(event, "pointerId", { value: 1 });
        target.dispatchEvent(event);
    });
}
async function frames() {
    await act(async () => {
        const queue = frameQueue.splice(0);
        queue.forEach((f) => f(0));
    });
}
beforeEach(async () => {
    captures = new Set();
    frameQueue = [];
    commit.mockClear();
    seek.mockClear();
    undo.mockClear();
    redo.mockClear();
    vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => {
        frameQueue.push(callback);
        return frameQueue.length;
    });
    vi.stubGlobal(
        "ResizeObserver",
        class {
            callback: ResizeObserverCallback;
            constructor(callback: ResizeObserverCallback) {
                this.callback = callback;
            }
            observe() {
                this.callback(
                    [{ contentRect: { width: 800 } }] as ResizeObserverEntry[],
                    this as unknown as ResizeObserver,
                );
            }
            disconnect() {}
        },
    );
    if (!HTMLElement.prototype.scrollIntoView)
        Object.defineProperty(HTMLElement.prototype, "scrollIntoView", {
            configurable: true,
            writable: true,
            value: () => {},
        });
    vi.spyOn(HTMLElement.prototype, "scrollIntoView").mockImplementation(() => {});
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (
        this: HTMLElement,
    ) {
        return {
            left: this.classList.contains("vb-boundary-surface") ? 100 - scroll().scrollLeft : 100,
            width: this.classList.contains("vb-boundary-surface")
                ? (800 * parseFloat(this.style.width)) / 100
                : 800,
        } as DOMRect;
    });
    vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockImplementation(function (
        this: HTMLElement,
    ) {
        if (this.classList.contains("vb-boundary-surface"))
            return (800 * parseFloat(this.style.width)) / 100;
        if (this.classList.contains("vb-interval-label"))
            return (parseFloat(this.style.width) / 100) * surface().offsetWidth;
        return 800;
    });
    vi.spyOn(HTMLElement.prototype, "offsetLeft", "get").mockImplementation(function (
        this: HTMLElement,
    ) {
        return (parseFloat(this.style.left || "0") / 100) * surface().offsetWidth;
    });
    host = document.createElement("div");
    document.body.appendChild(host);
    root = createRoot(host);
    await act(async () => root.render(<Harness />));
    surface().setPointerCapture = (id) => {
        captures.add(id);
    };
    surface().hasPointerCapture = (id) => captures.has(id);
    surface().releasePointerCapture = (id) => {
        captures.delete(id);
    };
});
afterEach(async () => {
    await act(async () => root.unmount());
    host.remove();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
});

it("drags a full-height shared line, commits once, and restores a cancelled drag", async () => {
    await pointer(lines()[0], "pointerdown", 340);
    await pointer(surface(), "pointermove", 500);
    expect(current.phones[0].end_sec).toBe(0.5);
    expect(current.phones[1].start_sec).toBe(0.5);
    await pointer(surface(), "pointerup", 500);
    expect(commit).toHaveBeenCalledTimes(1);
    expect(captures.size).toBe(0);
    await pointer(lines()[0], "pointerdown", 500);
    await pointer(surface(), "pointermove", 600);
    await pointer(surface(), "pointercancel", 600);
    expect(current.phones[0].end_sec).toBe(0.5);
    expect(commit).toHaveBeenCalledTimes(1);
});

it("splits with inherited names and left focus, then deletes the line into an empty focused name", async () => {
    scroll().scrollLeft = 137;
    await act(async () => {
        surface().dispatchEvent(new MouseEvent("dblclick", { bubbles: true, clientX: 500 }));
    });
    await frames();
    expect(scroll().scrollLeft).toBe(137);
    expect(names().map((n) => n.value)).toEqual(["a", "i", "i"]);
    expect(document.activeElement).toBe(names()[1]);
    expect(names()[1].selectionEnd).toBe(1);
    await pointer(lines()[1], "pointerdown", 500);
    await pointer(surface(), "pointerup", 500);
    await act(async () => {
        surface().dispatchEvent(new KeyboardEvent("keydown", { key: "Delete", bubbles: true }));
    });
    await frames();
    expect(names().map((n) => n.value)).toEqual(["a", ""]);
    expect(document.activeElement).toBe(names()[1]);
    expect(current.phones[1].end_sec).toBe(1);
});

it("splits with S at the playhead without moving the viewport", async () => {
    scroll().scrollLeft = 211;
    await act(async () => {
        surface().dispatchEvent(
            new KeyboardEvent("keydown", { key: "s", bubbles: true, cancelable: true }),
        );
    });
    await frames();
    expect(scroll().scrollLeft).toBe(211);
    expect(names().map((n) => n.value)).toEqual(["a", "i", "i"]);
    expect(document.activeElement).toBe(names()[1]);
    await act(async () => {
        names()[1].dispatchEvent(
            new KeyboardEvent("keydown", {
                key: "z",
                ctrlKey: true,
                bubbles: true,
                cancelable: true,
            }),
        );
    });
    expect(undo).toHaveBeenCalledTimes(1);
    await act(async () => {
        names()[1].dispatchEvent(
            new KeyboardEvent("keydown", {
                key: "z",
                ctrlKey: true,
                shiftKey: true,
                bubbles: true,
                cancelable: true,
            }),
        );
    });
    expect(redo).toHaveBeenCalledTimes(1);
});

it("owns wheel zoom at the cursor, and middle-button pan never edits or seeks", async () => {
    const event = new WheelEvent("wheel", {
        deltaY: -300,
        clientX: 500,
        bubbles: true,
        cancelable: true,
    });
    await act(async () => {
        scroll().dispatchEvent(event);
    });
    expect(event.defaultPrevented).toBe(true);
    expect((scroll().scrollLeft + 400) / surface().offsetWidth).toBeCloseTo(0.5);
    scroll().scrollLeft = 200;
    await pointer(names()[0], "pointerdown", 400, 1);
    await pointer(surface(), "pointermove", 500, 1);
    await pointer(surface(), "pointerup", 500, 1);
    expect(scroll().scrollLeft).toBe(100);
    expect(seek).not.toHaveBeenCalled();
    expect(commit).not.toHaveBeenCalled();
    expect(current.phones).toHaveLength(2);
    expect(captures.size).toBe(0);
});

it("focuses a tiny newly split interval without zooming or scrolling the view", async () => {
    scroll().scrollLeft = 29;
    await act(async () => {
        surface().dispatchEvent(new MouseEvent("dblclick", { bubbles: true, clientX: 348 }));
    });
    await frames();
    expect(names().map((n) => n.value)).toEqual(["a", "i", "i"]);
    expect(document.activeElement).toBe(names()[1]);
    expect(names()[1].parentElement!.offsetWidth).toBeLessThan(70);
    expect(Number.parseFloat(surface().style.width)).toBe(100);
    expect(scroll().scrollLeft).toBe(29);
});

it("keeps the grabbed line offset and consumes the final release position", async () => {
    await pointer(lines()[0], "pointerdown", 335);
    await pointer(surface(), "pointermove", 415);
    expect(current.phones[0].end_sec).toBeCloseTo(0.4);
    await pointer(surface(), "pointerup", 495);
    expect(current.phones[0].end_sec).toBeCloseTo(0.5);
    expect(current.phones[1].start_sec).toBeCloseTo(0.5);
    expect(commit).toHaveBeenCalledTimes(1);
});

it("supports keyboard fine adjustment and Escape restores a drag without committing", async () => {
    await act(async () => {
        lines()[0].focus();
    });
    await act(async () => {
        lines()[0].dispatchEvent(
            new KeyboardEvent("keydown", { key: "ArrowRight", altKey: true, bubbles: true }),
        );
    });
    expect(current.phones[0].end_sec).toBeCloseTo(0.301);
    expect(commit).toHaveBeenCalledTimes(1);
    await pointer(lines()[0], "pointerdown", 340.8);
    await pointer(surface(), "pointermove", 500);
    await act(async () => {
        surface().dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    });
    expect(current.phones[0].end_sec).toBeCloseTo(0.301);
    expect(commit).toHaveBeenCalledTimes(1);
    expect(captures.size).toBe(0);
});

it("shows anchors, stable regions, layers, scoped tags and review states", async () => {
    expect(host.querySelectorAll(".vb-vowel-anchor")).toHaveLength(2);
    expect(host.querySelectorAll(".vb-stable-region")).toHaveLength(1);
    expect(host.querySelectorAll(".vb-syllable-chip")).toHaveLength(2);
    expect(host.querySelectorAll(".vb-transition-chip")).toHaveLength(1);
    expect(host.querySelectorAll(".vb-tag-chip")).toHaveLength(3);
    expect(host.querySelector('.vb-syllable-chip [data-review-state="auto_draft"]')).not.toBeNull();
    expect(
        host.querySelector('.vb-transition-chip [data-review-state="needs_review"]'),
    ).not.toBeNull();
});
