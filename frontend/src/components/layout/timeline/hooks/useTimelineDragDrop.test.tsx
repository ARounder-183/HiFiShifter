// @vitest-environment jsdom
import { act, useState } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { RootState } from "../../../../app/store";
import {
    useTimelineDragDrop,
    type TimelineDropPreview,
    type UseTimelineDragDropArgs,
} from "./useTimelineDragDrop";
import { useTimelineFileDrop } from "./useTimelineFileDrop";
import {
    probeDropPreviewDuration,
    readDropPreviewDuration,
    resetDropPreviewDurationCache,
} from "../../../../features/timeline/dropPreviewDuration";
import {
    SNAP_HIGHLIGHT_GROUP,
    getSnapHighlightSnapshot,
    publishSnapHighlights,
} from "../../../../utils/snapHighlight";

const native = vi.hoisted(() => ({
    listener: null as null | ((event: { payload: unknown }) => Promise<void>),
    platform: "windows",
    statPaths: vi.fn(async () => []),
    getAudioFileInfo: vi.fn(async () => ({ durationSec: 12.5 })),
}));
// Keep path classification real without loading the timeline component barrel and application store.
vi.mock("../", async () => import("../dnd"));
vi.mock("../../../../features/dock/windowEventBridge", () => ({ emitWindowEvent: vi.fn() }));
vi.mock("../../../../utils/platform", () => ({
    get IS_WINDOWS() {
        return native.platform === "windows";
    },
    get IS_MAC() {
        return native.platform === "macos";
    },
    get IS_LINUX() {
        return native.platform === "linux";
    },
}));
vi.mock("../../../../services/hostWindow", () => ({
    loadStandaloneWindowApi: async () => ({
        getCurrentWindow: () => ({
            onDragDropEvent: async (listener: typeof native.listener) => {
                native.listener = listener;
                return () => {
                    native.listener = null;
                };
            },
        }),
    }),
}));
vi.mock("../../../../services/api", () => ({
    fileBrowserApi: {
        statPaths: native.statPaths,
        getAudioFileInfo: native.getAudioFileInfo,
    },
    paramsApi: { readMidiFileSummary: vi.fn() },
}));
vi.mock("../../../../features/session/sessionSlice", () => ({
    importAudioAtPosition: (payload: unknown) => ({ type: "importAudio", payload }),
    importMultipleAudioAtPosition: (payload: unknown) => ({ type: "importMultipleAudio", payload }),
    importAudioFileAtPosition: (payload: unknown) => ({ type: "importFile", payload }),
    importMultipleAudioFilesAtPosition: (payload: unknown) => ({ type: "importFiles", payload }),
    importMidiFileObject: (payload: unknown) => ({ type: "importMidiFile", payload }),
}));

type Preview = {
    path: string;
    fileName: string;
    trackId: string | null;
    startSec: number;
    durationSec: number;
};
type Args = UseTimelineDragDropArgs;
const tracks = ["track-1", "track-2", "track-3", "track-4"].map((id) => ({ id }));
const path = "/music/drag.wav";
let root: Root;
let container: HTMLDivElement;
let args: Args;
let preview: Preview | null;
let rerender: () => void;
let finishDuration: () => void;
let nativeResult: ReturnType<typeof useTimelineDragDrop>;
let domHandlers: ReturnType<typeof useTimelineFileDrop>;
let setPreviewValue: React.Dispatch<React.SetStateAction<Preview | null>>;

function Harness() {
    const [value, setValue] = useState<Preview | null>(null);
    setPreviewValue = setValue;
    const [renderCount, setRenderCount] = useState(0);
    preview = value;
    rerender = () => setRenderCount((n) => n + 1);
    finishDuration = () => setValue((prev) => (prev ? { ...prev, durationSec: 3 } : prev));
    nativeResult = useTimelineDragDrop({
        ...args,
        dropPreview: value as TimelineDropPreview | null,
        setDropPreview: setValue,
    });
    domHandlers = useTimelineFileDrop({
        ...nativeResult,
        initialDropPreviewDurationSec: args.initialDropPreviewDurationSec,
        viewRect: () => new DOMRect(300, 100, 800, 500),
        headerRect: () => null,
        scrollLeftPx: () => 200,
        pxPerSec: 100,
        playheadSec: () => 0,
        snapDropStartSec: (sec: number) => sec,
        resolveTrackIdAtClientY: args.trackIdFromClientY,
        dropPreview: value as TimelineDropPreview | null,
        setDropPreview: setValue,
        ensureDropPreviewDuration: args.ensureDropPreviewDuration,
        dispatch: args.dispatch,
        onDirectMidiImport: vi.fn(),
    });
    return (
        <div data-render={renderCount}>
            {value && (
                <div
                    data-preview
                    ref={args.dropPreviewRef}
                    style={{
                        left: value.startSec * 100,
                        top:
                            (value.trackId === null
                                ? 4
                                : tracks.findIndex((t) => t.id === value.trackId)) *
                                80 +
                            8,
                        width: value.durationSec * 100,
                    }}
                />
            )}
        </div>
    );
}

beforeEach(async () => {
    native.platform = "windows";
    native.statPaths.mockReset().mockResolvedValue([]);
    native.getAudioFileInfo.mockReset().mockResolvedValue({ durationSec: 12.5 });
    resetDropPreviewDurationCache();
    vi.stubGlobal("devicePixelRatio", 1);
    container = document.createElement("div");
    document.body.append(container);
    root = createRoot(container);
    const trackAt = (y: number) => tracks[Math.floor((y - 100 + 40) / 80)]?.id ?? null;
    args = {
        dispatch: vi.fn(),
        viewport: {
            getRect: () => new DOMRect(300, 100, 800, 500),
            getScrollLeft: () => 200,
            isKernel: () => true,
            getScrollTop: () => 40,
            getViewportWidth: () => 800,
            getPxPerSec: () => 100,
            getViewportHeight: () => 500,
            setScrollLeft: (px: number) => px,
            setScrollTop: (px: number) => px,
            setZoomAndScroll: (pxPerSec: number, scrollLeft: number) => ({ pxPerSec, scrollLeft }),
        },
        sessionRef: {
            current: {
                tracks,
                playheadSec: 0,
                timelineSnap: { enabled: false },
            } as RootState["session"],
        },
        pxPerSecRef: { current: 100 },
        rowHeightRef: { current: 80 },
        dropPreviewRef: { current: null },
        pendingDropDurationPathRef: { current: null },
        beatFromClientX: (x, rect, scroll) => Math.max(0, (x - rect.left + scroll) / 100),
        trackIdFromClientY: trackAt,
        rowTopForTrackId: (id) => (id === null ? 4 : tracks.findIndex((t) => t.id === id)) * 80,
        getDropPreviewWidthPx: (duration) => (duration > 0 ? duration * 100 : 80),
        initialDropPreviewDurationSec: (p, kind) =>
            readDropPreviewDuration(p) ?? (kind === "importMidi" ? 1 : 0),
        ensureDropPreviewDuration: (p, kind) => {
            void probeDropPreviewDuration(p, kind ?? "importAudio").then((durationSec) => {
                setPreviewValue((prev) =>
                    prev && prev.path === p ? { ...prev, durationSec } : prev,
                );
            });
        },
        setDropPreview: vi.fn(),
        setImportModeMenu: vi.fn(),
        pxPerSec: 100,
        rowHeight: 80,
    };
    await act(async () => {
        root.render(<Harness />);
    });
    await vi.waitFor(() => expect(native.listener).not.toBeNull());
});
afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
});

async function fileMove(x: number, y: number) {
    await act(async () => dispatchFileMove(x, y));
}
function dispatchFileMove(x: number, y: number) {
    window.dispatchEvent(
        new CustomEvent("hifi-file-drag", {
            detail: {
                type: "move",
                filePath: path,
                fileName: "drag.wav",
                clientX: x,
                clientY: y,
                durationSec: 3,
                filePaths: [path],
                isRightDrag: false,
            },
        }),
    );
}
function expectPosition(left: number, top: number) {
    expect(args.dropPreviewRef.current?.style.left).toBe(`${left}px`);
    expect(args.dropPreviewRef.current?.style.top).toBe(`${top}px`);
}

describe("file drag preview follows the current pointer", () => {
    it("keeps moving after consecutive same-track state bailouts", async () => {
        await fileMove(400, 120);
        await fileMove(500, 120);
        await fileMove(600, 120);
        await fileMove(700, 120);
        expectPosition(600, 8);
    });
    it("keeps the latest position when duration resolves after a cross-track move", async () => {
        await fileMove(400, 120);
        await act(async () => {
            dispatchFileMove(600, 280);
            dispatchFileMove(800, 280);
        });
        expectPosition(700, 168);
        await act(async () => finishDuration());
        expect(preview?.durationSec).toBe(3);
        expectPosition(700, 168);
    });
    it("does not replay old positions during an unrelated render", async () => {
        await fileMove(400, 120);
        await fileMove(550, 120);
        await fileMove(900, 340);
        await fileMove(1000, 340);
        await act(async () => rerender());
        expectPosition(900, 248);
    });
});

describe("native drop coordinates", () => {
    it.each([
        ["windows", 1, 900, 340],
        ["windows", 1.5, 1350, 510],
        ["windows", 2, 1800, 680],
        ["macos", 2, 900, 340],
        ["linux", 2, 900, 340],
    ])(
        "%s at DPR %s previews and imports on the pointer's track and time",
        async (platform, dpr, x, y) => {
            native.platform = platform as string;
            vi.stubGlobal("devicePixelRatio", dpr);
            await act(async () => {
                await native.listener!({
                    payload: { type: "enter", paths: [path], position: { x, y } },
                });
            });
            expectPosition(800, 248);
            await act(async () => {
                await native.listener!({
                    payload: { type: "drop", paths: [path], position: { x, y } },
                });
            });
            expect(args.dispatch).toHaveBeenCalledExactlyOnceWith({
                type: "importAudio",
                payload: { audioPath: path, trackId: "track-4", startSec: 8 },
            });
        },
    );
    it("marks a native drop handled before asynchronous path inspection", async () => {
        let resolve!: (value: []) => void;
        native.statPaths.mockReturnValueOnce(
            new Promise<[]>((r) => {
                resolve = r;
            }),
        );
        let pending!: Promise<void>;
        await act(async () => {
            pending = native.listener!({
                payload: { type: "drop", paths: [path], position: { x: 900, y: 340 } },
            });
        });
        expect(nativeResult.tauriDropHandledAtRef.current).toBeGreaterThanOrEqual(
            Date.now() - 1000,
        );
        await act(async () => {
            resolve([]);
            await pending;
        });
    });
});

describe("native and DOM event ownership", () => {
    function domEvent() {
        return {
            preventDefault: vi.fn(),
            clientX: 400,
            clientY: 120,
            currentTarget: container,
            dataTransfer: { files: [], types: ["Files"], getData: () => "" },
        } as unknown as React.DragEvent<HTMLDivElement>;
    }
    it("does not let DOM dragover replace the native track and time", async () => {
        vi.stubGlobal("__TAURI__", {});
        await act(async () => {
            await native.listener!({
                payload: { type: "enter", paths: [path], position: { x: 900, y: 340 } },
            });
        });
        const event = domEvent();
        domHandlers.handleTimelineDragOver(event);
        expect(event.preventDefault).toHaveBeenCalled();
        expect(args.setDropPreview).not.toHaveBeenCalled();
        expectPosition(800, 248);
    });
    it("leaves a native drag to the native drop handler when DOM drop arrives first", async () => {
        vi.stubGlobal("__TAURI__", {});
        await act(async () => {
            await native.listener!({
                payload: { type: "enter", paths: [path], position: { x: 900, y: 340 } },
            });
        });
        domHandlers.handleTimelineDrop(domEvent());
        expect(args.dispatch).not.toHaveBeenCalled();
        await act(async () => {
            await native.listener!({
                payload: { type: "drop", paths: [path], position: { x: 900, y: 340 } },
            });
        });
        expect(args.dispatch).toHaveBeenCalledExactlyOnceWith({
            type: "importAudio",
            payload: { audioPath: path, trackId: "track-4", startSec: 8 },
        });
    });
});

describe("repeated drag of the same media file", () => {
    it("renders the cached real duration on the second drag (native channel)", async () => {
        const first = async () => {
            await act(async () => {
                await native.listener!({
                    payload: { type: "enter", paths: [path], position: { x: 900, y: 340 } },
                });
            });
            expect(preview?.durationSec).toBe(12.5);
            expect(args.dropPreviewRef.current?.style.width).toBe("1250px");
            await act(async () => {
                await native.listener!({
                    payload: { type: "drop", paths: [path], position: { x: 900, y: 340 } },
                });
            });
        };
        await first();
        await first();
        expect(native.getAudioFileInfo).toHaveBeenCalledTimes(1);
    });

    it("renders the cached real duration on the second drag (custom channel)", async () => {
        const first = async () => {
            await act(async () => fileMove(400, 120));
            expect(preview?.durationSec).toBe(12.5);
            expect(args.dropPreviewRef.current?.style.width).toBe("1250px");
            await act(async () => {
                window.dispatchEvent(
                    new CustomEvent("hifi-file-drag", {
                        detail: { type: "drop", filePath: path, filePaths: [path] },
                    }),
                );
            });
        };
        await first();
        await first();
        expect(native.getAudioFileInfo).toHaveBeenCalledTimes(1);
    });

    it("renders the cached real duration on the second drag (HTML5 channel)", async () => {
        // DOM dragover 走的是 Tauri 运行态下的浏览器验收入口：
        // 自定义 MIME 带路径，但没有原生 enter 抢先认领。
        vi.stubGlobal("__TAURI__", {});
        const dragOver = async () => {
            await act(async () => {
                domHandlers.handleTimelineDragOver({
                    preventDefault: vi.fn(),
                    clientX: 400,
                    clientY: 120,
                    currentTarget: container,
                    dataTransfer: {
                        files: [],
                        types: ["Files"],
                        getData: (type: string) =>
                            type === "application/x-hifishifter-path" ? path : "",
                    },
                } as unknown as React.DragEvent<HTMLDivElement>);
            });
        };
        await dragOver();
        expect(preview?.durationSec).toBe(12.5);
        await dragOver();
        expect(preview?.durationSec).toBe(12.5);
        expect(native.getAudioFileInfo).toHaveBeenCalledTimes(1);
    });

    it("does not mistake the pending duration for a cached one on a failed first probe", async () => {
        native.getAudioFileInfo.mockRejectedValueOnce(new Error("file busy"));
        await act(async () => {
            await native.listener!({
                payload: { type: "enter", paths: [path], position: { x: 900, y: 340 } },
            });
        });
        expect(preview?.durationSec).toBe(0);
        await act(async () => {
            await native.listener!({
                payload: { type: "drop", paths: [path], position: { x: 900, y: 340 } },
            });
        });
        await act(async () => {
            await native.listener!({
                payload: { type: "enter", paths: [path], position: { x: 900, y: 340 } },
            });
        });
        expect(preview?.durationSec).toBe(12.5);
        expect(args.dropPreviewRef.current?.style.width).toBe("1250px");
        expect(native.getAudioFileInfo).toHaveBeenCalledTimes(2);
    });
});

describe("DOM File MIDI drops route to the native MIDI bridge", () => {
    it("a .mid File without a disk path dispatches importMidiFileObject, never the audio import", async () => {
        const file = new File([new Uint8Array(4)], "melody.mid", { type: "" });
        vi.mocked(args.dispatch).mockClear();
        await act(async () => {
            domHandlers.handleTimelineDrop({
                preventDefault: vi.fn(),
                clientX: 400,
                clientY: 120,
                currentTarget: container,
                dataTransfer: { files: [file], types: ["Files"], getData: () => "" },
            } as unknown as React.DragEvent<HTMLDivElement>);
        });
        const actions = vi
            .mocked(args.dispatch)
            .mock.calls.map((call) => call[0] as { type: string; payload?: unknown });
        expect(actions).toEqual([
            {
                type: "importMidiFile",
                payload: { file, trackId: "track-1", startSec: 3 },
            },
        ]);
        expect(actions.some((action) => action.type === "importFile")).toBe(false);
    });
});

describe("DOM file drop clears snap highlights", () => {
    function seedHighlight() {
        publishSnapHighlights(SNAP_HIGHLIGHT_GROUP, [
            {
                id: "seed",
                kind: "grid",
                markers: [
                    { role: "target", position: 1, axis: "time", trackId: null, clipId: null },
                ],
                surface: "timeline",
            },
        ]);
        expect(getSnapHighlightSnapshot().entries.length).toBeGreaterThan(0);
    }

    it("clears after a drop (cleanup runs after dropTargetAt)", async () => {
        seedHighlight();
        await act(async () => {
            domHandlers.handleTimelineDrop({
                preventDefault: vi.fn(),
                clientX: 400,
                clientY: 120,
                currentTarget: container,
                dataTransfer: { files: [], types: ["Files"], getData: () => "" },
            } as unknown as React.DragEvent<HTMLDivElement>);
        });
        expect(getSnapHighlightSnapshot().entries).toEqual([]);
    });

    it("clears when dragover has no target", async () => {
        seedHighlight();
        await act(async () => {
            domHandlers.handleTimelineDragOver({
                preventDefault: vi.fn(),
                clientX: 10,
                clientY: 10,
                currentTarget: container,
                dataTransfer: { files: [], types: ["Files"], getData: () => "" },
            } as unknown as React.DragEvent<HTMLDivElement>);
        });
        expect(getSnapHighlightSnapshot().entries).toEqual([]);
    });
});
