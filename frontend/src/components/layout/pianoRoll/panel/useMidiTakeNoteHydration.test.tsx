// @vitest-environment jsdom
/**
 * Take 级补水：**每条 MIDI Take 各请求一次**（F8 / I402）。
 *
 * lite 载荷把 `midi_take_note_data` 剥掉，只留 count 与 hash。旧实现只补
 * active Take 的扁平字段，混合 Clip 里非活跃 MIDI Take 的 lane 于是永远是空的。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const getMidiTake = vi.fn();
vi.mock("../../../../services/api/params", () => ({
    paramsApi: { getMidiTake: (...args: unknown[]) => getMidiTake(...args) },
}));

import type { ClipInfo } from "../../../../features/session/sessionTypes";
import { useMidiTakeNoteHydration } from "./useMidiTakeNoteHydration";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const snapshot = (hash: string, note: number) => ({
    ok: true,
    snapshot: {
        clipId: "mix",
        takeId: "midi-a",
        contentHash: hash,
        data: {
            lengthSec: 1,
            notes: [
                {
                    note,
                    startSec: 0,
                    endSec: 0.5,
                    velocity: 100,
                    releaseVelocity: 0,
                    channel: 0,
                    muted: false,
                },
            ],
        },
    },
});

function mixedClip(): ClipInfo {
    return {
        id: "mix",
        trackId: "track-1",
        name: "Mix",
        startSec: 0,
        lengthSec: 3,
        activeTakeId: "midi-a",
        takes: [
            {
                id: "midi-a",
                name: "MIDI A",
                midiContentKind: "midi_take",
                midiTakeNoteCount: 1,
                midiTakeContentHash: "hash-a",
            },
            {
                id: "midi-b",
                name: "MIDI B",
                midiContentKind: "midi_take",
                midiTakeNoteCount: 1,
                midiTakeContentHash: "hash-b",
            },
        ],
    } as ClipInfo;
}

function Harness({
    clips,
    includeInactiveTakes,
    hydrate,
}: {
    clips: readonly ClipInfo[];
    includeInactiveTakes?: boolean;
    hydrate: (payload: unknown) => void;
}) {
    useMidiTakeNoteHydration({ clips, includeInactiveTakes, hydrate });
    return null;
}

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    getMidiTake.mockReset();
    host = document.createElement("div");
    document.body.appendChild(host);
    root = createRoot(host);
});

afterEach(() => {
    act(() => root.unmount());
    host.remove();
});

async function flush() {
    await act(async () => {
        await Promise.resolve();
        await Promise.resolve();
    });
}

describe("useMidiTakeNoteHydration", () => {
    it("展开全部 Take 时，每条缺音符的 Take 各请求一次", async () => {
        getMidiTake.mockImplementation((_clipId: string, takeId: string) =>
            Promise.resolve(
                snapshot(takeId === "midi-a" ? "hash-a" : "hash-b", takeId === "midi-a" ? 60 : 72),
            ),
        );
        const hydrate = vi.fn();
        act(() => {
            root.render(<Harness clips={[mixedClip()]} includeInactiveTakes hydrate={hydrate} />);
        });
        await flush();
        expect(getMidiTake.mock.calls.map((call) => call[1])).toEqual(["midi-a", "midi-b"]);
        expect(hydrate).toHaveBeenCalledTimes(2);
        expect(hydrate.mock.calls.map((call) => (call[0] as { takeId: string }).takeId)).toEqual([
            "midi-a",
            "midi-b",
        ]);
    });

    it("不展开时只补 active Take", async () => {
        getMidiTake.mockImplementation(() => Promise.resolve(snapshot("hash-a", 60)));
        const hydrate = vi.fn();
        act(() => {
            root.render(<Harness clips={[mixedClip()]} hydrate={hydrate} />);
        });
        await flush();
        expect(getMidiTake.mock.calls.map((call) => call[1])).toEqual(["midi-a"]);
    });

    it("同一 key 只请求一次（重复渲染不重复打 IPC）", async () => {
        getMidiTake.mockImplementation(() => Promise.resolve(snapshot("hash-a", 60)));
        const hydrate = vi.fn();
        const clip = mixedClip();
        act(() => {
            root.render(<Harness clips={[clip]} includeInactiveTakes hydrate={hydrate} />);
        });
        await flush();
        act(() => {
            root.render(<Harness clips={[clip]} includeInactiveTakes hydrate={hydrate} />);
        });
        await flush();
        expect(getMidiTake).toHaveBeenCalledTimes(2);
    });

    it("哈希不匹配的响应被丢弃（不借旧内容）", async () => {
        getMidiTake.mockImplementation(() => Promise.resolve(snapshot("stale", 60)));
        const hydrate = vi.fn();
        act(() => {
            root.render(<Harness clips={[mixedClip()]} includeInactiveTakes hydrate={hydrate} />);
        });
        await flush();
        expect(hydrate).not.toHaveBeenCalled();
    });
});
