// @vitest-environment jsdom
/**
 * 时间轴侧的音高参考：开关 / 设置窗口 / 从 MIDI 片段取参考。
 *
 * 钉住：
 * 1. toggle 只发 {enabled}，成功不弹通知；失败 notifyPanel（带 raw detail）；
 * 2. 设置窗口在来源关闭时也能打开，预填目标 Take 的 options，并显示根轨作用范围；
 * 3. attach 先开窗口（预填目标 options、显式源 Take id），确认时一次传
 *    sourceTakeId + options；
 * 4. store 没音符时用 getMidiTake 读真实音符。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { enUS } from "../../../../i18n/en-US";
import type { TimelineSessionSlice } from "./useTimelineState";
import {
    DEFAULT_MIDI_PITCH_SOURCE,
    type MidiPitchSourceOptions,
} from "../../../../features/midiEditor/pitchSource";
import { useTimelinePitchReference } from "./useTimelinePitchReference";

const params = vi.hoisted(() => ({
    setMidiPitchSource: vi.fn(),
    attachMidiPitchSource: vi.fn(),
    getMidiTake: vi.fn(),
}));
const notifyPanel = vi.hoisted(() => vi.fn());
vi.mock("../../../../services/api/params", () => ({ paramsApi: params }));
vi.mock("../../../../utils/appNoticeBus", () => ({ notifyPanel }));

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const t = (key: keyof typeof enUS): string => String(enUS[key]);
const tVars = (key: keyof typeof enUS, vars: Record<string, string | number>): string =>
    String(enUS[key]).replace(/\{(\w+)\}/g, (_match, name: string) => String(vars[name] ?? ""));

const NOTES = [
    {
        startSec: 0,
        endSec: 0.5,
        note: 60,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
    },
    {
        startSec: 0.5,
        endSec: 1,
        note: 64,
        velocity: 100,
        channel: 2,
        muted: false,
        releaseVelocity: 0,
    },
];

function clip(overrides: Record<string, unknown> = {}) {
    return {
        id: "clip-1",
        trackId: "child",
        name: "Vocal",
        startSec: 0,
        lengthSec: 4,
        color: "blue",
        gain: 1,
        muted: false,
        sourceStartSec: 0,
        sourceEndSec: 4,
        playbackRate: 1,
        reversed: false,
        channelMode: 0,
        loopEnabled: false,
        ...overrides,
    };
}

function take(overrides: Record<string, unknown> = {}) {
    return {
        id: "t1",
        name: "Take A",
        gain: 1,
        sourceStartSec: 0,
        sourceEndSec: 4,
        playbackRate: 1,
        reversed: false,
        channelMode: 0,
        loopEnabled: false,
        ...overrides,
    };
}

function midiTake(overrides: Record<string, unknown> = {}) {
    return take({
        midiContentKind: "midi_take",
        midiTakeNoteCount: 2,
        midiTakeLengthSec: 4,
        midiTakeNoteData: NOTES,
        midiPitchSource: { enabled: false, options: OPTIONS },
        ...overrides,
    });
}

const OPTIONS: MidiPitchSourceOptions = {
    channels: 1 << 2,
    flatten: "lowest",
    fillGaps: true,
};

const TRACKS = [
    { id: "root", name: "Vocal Root" },
    { id: "child", name: "Lead", parentId: "root" },
];

let host: HTMLDivElement;
let root: Root;
let api: ReturnType<typeof useTimelinePitchReference> | null = null;

beforeEach(() => {
    params.setMidiPitchSource.mockReset();
    params.attachMidiPitchSource.mockReset();
    params.getMidiTake.mockReset();
    notifyPanel.mockReset();
    host = document.createElement("div");
    document.body.appendChild(host);
    root = createRoot(host);
    api = null;
});

afterEach(() => {
    act(() => root.unmount());
    host.remove();
    document.body.innerHTML = "";
});

function Harness({ sessionRef }: { sessionRef: { current: TimelineSessionSlice } }) {
    api = useTimelinePitchReference({
        dispatch: vi.fn(async () => undefined) as never,
        sessionRef: sessionRef as never,
        t,
        tVars,
    });
    return null;
}

function mount(clips: unknown[]) {
    const sessionRef = {
        current: { clips, tracks: TRACKS } as unknown as TimelineSessionSlice,
    };
    act(() => {
        root.render(<Harness sessionRef={sessionRef} />);
    });
    return sessionRef;
}

async function flush() {
    await act(async () => {
        await Promise.resolve();
        await Promise.resolve();
    });
}

describe("toggle", () => {
    it("只发 {enabled}，成功不弹通知", async () => {
        params.setMidiPitchSource.mockResolvedValue({ ok: true });
        mount([clip()]);
        await act(async () => {
            await api!.toggle("clip-1", "t1", true);
        });
        expect(params.setMidiPitchSource).toHaveBeenCalledWith("clip-1", "t1", {
            enabled: true,
        });
        expect(notifyPanel).not.toHaveBeenCalled();
    });

    it("失败走 notifyPanel（stale 文案 + raw detail）", async () => {
        params.setMidiPitchSource.mockResolvedValue({
            ok: false,
            error: "midi_pitch_source_stale",
        });
        mount([clip()]);
        await act(async () => {
            await api!.toggle("clip-1", "t1", false);
        });
        expect(notifyPanel).toHaveBeenCalledWith(
            String(enUS.midi_pitch_source_stale),
            expect.objectContaining({ tone: "danger", detail: "midi_pitch_source_stale" }),
        );
    });
});

describe("设置窗口（options 模式）", () => {
    it("来源关闭时也能打开：预填 target.options，显示根轨作用范围，音符来自 store", () => {
        mount([clip({ takes: [midiTake()], activeTakeId: "t1" })]);
        act(() => api!.openOptions("clip-1"));
        const dialog = api!.dialog!;
        expect(dialog.mode).toBe("options");
        if (dialog.mode !== "options") return;
        expect(dialog.takeId).toBe("t1");
        expect(dialog.options).toEqual(OPTIONS);
        expect(dialog.notes).toEqual(NOTES);
        expect(dialog.scopeLabel).toContain("Vocal Root");
        expect(params.getMidiTake).not.toHaveBeenCalled();
    });

    it("store 没有音符时用 getMidiTake 读真实音符（先 null 后填上）", async () => {
        const clipWithNoNotes = clip({
            takes: [midiTake({ midiTakeNoteData: undefined })],
            activeTakeId: "t1",
        });
        params.getMidiTake.mockResolvedValue({
            ok: true,
            snapshot: {
                clipId: "clip-1",
                takeId: "t1",
                contentHash: "h1",
                pitchSource: { enabled: false, options: OPTIONS },
                data: {
                    notes: NOTES.map((note) => ({
                        start_sec: note.startSec,
                        end_sec: note.endSec,
                        note: note.note,
                        velocity: note.velocity,
                        channel: note.channel,
                        muted: note.muted,
                        release_velocity: note.releaseVelocity,
                    })),
                },
            },
        });
        mount([clipWithNoNotes]);
        act(() => api!.openOptions("clip-1"));
        expect(api!.dialog && "notes" in api!.dialog ? api!.dialog.notes : undefined).toBeNull();
        expect(params.getMidiTake).toHaveBeenCalledWith("clip-1", "t1");
        await flush();
        const dialog = api!.dialog!;
        if (dialog.mode !== "options") return;
        expect(dialog.notes).toEqual(NOTES);
    });

    it("确定：一次 setMidiPitchSource(enabled:true + options)，然后关闭窗口", async () => {
        params.setMidiPitchSource.mockResolvedValue({ ok: true });
        mount([clip({ takes: [midiTake()], activeTakeId: "t1" })]);
        act(() => api!.openOptions("clip-1"));
        await act(async () => {
            await api!.confirm({ channels: 1 << 1, flatten: "highest", fillGaps: false });
        });
        expect(params.setMidiPitchSource).toHaveBeenCalledTimes(1);
        expect(params.setMidiPitchSource).toHaveBeenCalledWith("clip-1", "t1", {
            enabled: true,
            options: { channels: 1 << 1, flatten: "highest", fill_gaps: false },
        });
        expect(api!.dialog).toBeNull();
    });
});

describe("从 MIDI 片段取参考（attach 模式）", () => {
    function setupAttach() {
        const target = clip({
            id: "target",
            name: "Vocal",
            takes: [take({ id: "a1", name: "Main" })],
            activeTakeId: "a1",
        });
        const source = clip({
            id: "source",
            name: "Bass MIDI",
            takes: [
                midiTake({ id: "m1", name: "Lead" }),
                midiTake({
                    id: "m2",
                    name: "Harmony",
                    midiPitchSource: { enabled: true, options: DEFAULT_MIDI_PITCH_SOURCE },
                }),
            ],
            activeTakeId: "m1",
        });
        return { target, source };
    }

    it("不立即 attach：先开窗口，显式源 Take，预填目标 options 与复制语义提示", () => {
        const { target, source } = setupAttach();
        mount([target, source]);
        act(() => api!.openAttach("target", "source", "m2"));
        expect(params.attachMidiPitchSource).not.toHaveBeenCalled();
        const dialog = api!.dialog!;
        expect(dialog.mode).toBe("attach");
        if (dialog.mode !== "attach") return;
        expect(dialog.sourceTakeId).toBe("m2");
        expect(dialog.options).toEqual(DEFAULT_MIDI_PITCH_SOURCE);
        expect(dialog.sourceLabel).toContain("Bass MIDI");
        expect(dialog.sourceLabel).toContain("Harmony");
        expect(dialog.targetLabel).toContain("Main");
        expect(dialog.hint).toBe(String(enUS.midi_reference_attach_copy_hint));
        expect(dialog.notes).toEqual(NOTES);
    });

    it("确认：attach 传显式 sourceTakeId + options，且只调用一次", async () => {
        params.attachMidiPitchSource.mockResolvedValue({ ok: true });
        const { target, source } = setupAttach();
        mount([target, source]);
        act(() => api!.openAttach("target", "source", "m2"));
        const options = { channels: 1 << 1, flatten: "lowest" as const, fillGaps: true };
        await act(async () => {
            await api!.confirm(options);
        });
        expect(params.attachMidiPitchSource).toHaveBeenCalledTimes(1);
        expect(params.attachMidiPitchSource).toHaveBeenCalledWith("target", "source", "m2", {
            channels: 1 << 1,
            flatten: "lowest",
            fill_gaps: true,
        });
        expect(params.setMidiPitchSource).not.toHaveBeenCalled();
        expect(api!.dialog).toBeNull();
    });

    it("attach 失败：窗口保留并带错误文案，不弹成功通知", async () => {
        params.attachMidiPitchSource.mockResolvedValue({ ok: false, error: "not_a_midi_take" });
        const { target, source } = setupAttach();
        mount([target, source]);
        act(() => api!.openAttach("target", "source", "m2"));
        await act(async () => {
            await api!.confirm(OPTIONS);
        });
        expect(notifyPanel).toHaveBeenCalledWith(
            String(enUS.midi_pitch_source_failed),
            expect.objectContaining({ detail: "not_a_midi_take" }),
        );
        const dialog = api!.dialog!;
        if (dialog.mode !== "attach") return;
        expect(dialog.error).toBe(String(enUS.midi_pitch_source_failed));
    });
});

describe("splitSourcePathFor", () => {
    it("取 active Take 的 midiSourcePath；没有就是 null", () => {
        mount([
            clip({
                takes: [midiTake({ midiSourcePath: "C:/midi/vocal.mid" })],
                activeTakeId: "t1",
            }),
        ]);
        expect(api!.splitSourcePathFor("clip-1")).toBe("C:/midi/vocal.mid");
        expect(api!.splitSourcePathFor("missing")).toBeNull();
    });
});
