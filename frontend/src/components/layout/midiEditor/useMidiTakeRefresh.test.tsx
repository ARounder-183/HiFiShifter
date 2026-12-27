// @vitest-environment jsdom
/**
 * MIDI 编辑器重读：内容哈希只回答「音符变了吗」。
 *
 * 钉住：同一内容哈希下，pitchSource 的 enabled / channels / flatten / fillGaps /
 * provenance 变化必须触发 invalidateWrites → cancelGesture → refreshTake；
 * store 与屏幕签名相同（自己写出去的那份到了）则不多读。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
    DEFAULT_MIDI_PITCH_SOURCE,
    pitchSourceSignature,
} from "../../../features/midiEditor/pitchSource";
import { useMidiTakeRefresh } from "./useMidiTakeRefresh";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

type Args = Parameters<typeof useMidiTakeRefresh>[0];
type Take = Args["takes"][number];

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    host = document.createElement("div");
    document.body.appendChild(host);
    root = createRoot(host);
});

afterEach(() => {
    act(() => root.unmount());
    host.remove();
    document.body.innerHTML = "";
});

function Harness({ args }: { args: Args }) {
    useMidiTakeRefresh(args);
    return null;
}

function makeState(enabled = false, channels = 0xffff) {
    return { enabled, options: { ...DEFAULT_MIDI_PITCH_SOURCE, channels } };
}

function makeTake(overrides: Partial<Take> = {}): Take {
    return {
        id: "t1",
        midiTakeContentHash: "hash-1",
        midiTakeNoteCount: 2,
        midiContentKind: "midi_take",
        midiPitchSource: makeState(),
        ...overrides,
    };
}

function setup() {
    const calls = {
        invalidateWrites: vi.fn(),
        cancelGesture: vi.fn(),
        refreshTake: vi.fn(),
    };
    const snapshot = {
        hash: "hash-1" as string | null,
        signature: pitchSourceSignature(makeState()) as string | null,
    };
    const args = (take: Take, historyRevision = 0): Args => ({
        historyRevision,
        takes: [take],
        takeId: "t1",
        ...calls,
        readSnapshotHash: () => snapshot.hash,
        readSnapshotPitchSourceSignature: () => snapshot.signature,
    });
    return { calls, snapshot, args };
}

function mount(args: Args) {
    act(() => {
        root.render(<Harness args={args} />);
    });
}

describe("useMidiTakeRefresh：派生状态签名", () => {
    it("同一内容哈希、不同 channels → 必须重读", () => {
        const { calls, args } = setup();
        mount(args(makeTake()));
        expect(calls.refreshTake).not.toHaveBeenCalled();
        mount(args(makeTake({ midiPitchSource: makeState(false, 1 << 2) })));
        expect(calls.invalidateWrites).toHaveBeenCalledTimes(1);
        expect(calls.cancelGesture).toHaveBeenCalledTimes(1);
        expect(calls.refreshTake).toHaveBeenCalledTimes(1);
    });

    it("同一内容哈希、enabled 翻转 → 必须重读（即使内容键里的 enabled 没变也一样）", () => {
        const { calls, args } = setup();
        mount(args(makeTake()));
        mount(args(makeTake({ midiPitchSource: makeState(true) })));
        expect(calls.refreshTake).toHaveBeenCalledTimes(1);
    });

    it("flatten / fillGaps 变化也重读", () => {
        const { calls, args } = setup();
        mount(args(makeTake()));
        mount(
            args(
                makeTake({
                    midiPitchSource: {
                        enabled: false,
                        options: { ...DEFAULT_MIDI_PITCH_SOURCE, flatten: "lowest" },
                    },
                }),
            ),
        );
        expect(calls.refreshTake).toHaveBeenCalledTimes(1);
        mount(
            args(
                makeTake({
                    midiPitchSource: {
                        enabled: false,
                        options: { ...DEFAULT_MIDI_PITCH_SOURCE, fillGaps: true },
                    },
                }),
            ),
        );
        expect(calls.refreshTake).toHaveBeenCalledTimes(2);
    });

    it("provenance 变化也重读", () => {
        const { calls, args } = setup();
        mount(args(makeTake()));
        mount(
            args(
                makeTake({
                    midiPitchReference: { clipId: "src", takeId: "t1", sourceName: "Bass" },
                }),
            ),
        );
        expect(calls.refreshTake).toHaveBeenCalledTimes(1);
    });

    it("store 与屏幕签名相同（自己写出去的那份到了）→ 不多读", () => {
        const { calls, snapshot, args } = setup();
        mount(args(makeTake()));
        // 自己的写入：store 的 options 改了，屏幕快照也已经是同一份。
        const next = makeTake({ midiPitchSource: makeState(false, 1 << 2) });
        snapshot.signature = pitchSourceSignature(next.midiPitchSource);
        mount(args(next));
        expect(calls.invalidateWrites).not.toHaveBeenCalled();
        expect(calls.cancelGesture).not.toHaveBeenCalled();
        expect(calls.refreshTake).not.toHaveBeenCalled();
    });

    it("内容哈希变化仍然重读（旧信号不受影响）", () => {
        const { calls, args } = setup();
        mount(args(makeTake()));
        mount(args(makeTake({ midiTakeContentHash: "hash-2" })));
        expect(calls.refreshTake).toHaveBeenCalledTimes(1);
    });

    it("historyRevision 变化无条件重读", () => {
        const { calls, args } = setup();
        mount(args(makeTake()));
        mount(args(makeTake(), 1));
        expect(calls.refreshTake).toHaveBeenCalledTimes(1);
    });
});
