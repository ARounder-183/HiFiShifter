// 统一 MIDI 直接导入：按能力路由落点、透传 tempo map 三开关、默认不启用音高来源。
// @vitest-environment jsdom
import { configureStore } from "@reduxjs/toolkit";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

const params = vi.hoisted(() => ({ getMidiTracks: vi.fn() }));
vi.mock("../../../services/api/params", async () => {
    const actual = await vi.importActual<typeof import("../../../services/api/params")>(
        "../../../services/api/params",
    );
    return { ...actual, paramsApi: { ...actual.paramsApi, getMidiTracks: params.getMidiTracks } };
});
vi.mock("../../../services/webviewApi", () => ({
    webApi: {
        beginUndoGroup: vi.fn(async () => ({ ok: true })),
        endUndoGroup: vi.fn(async () => ({ ok: true })),
        importMidiAsTake: vi.fn(),
        importMidiAsHostTake: vi.fn(),
        importMidiAsClip: vi.fn(),
    },
}));

import { webApi } from "../../../services/webviewApi";
import { araOnlyCaps } from "../../../services/pluginBootstrapFixtures";
import reducer from "../sessionSlice";
import { runMidiDirectImport } from "./importThunks";

beforeEach(() => {
    vi.clearAllMocks();
    params.getMidiTracks.mockResolvedValue({
        ok: true,
        tracks: [
            { index: 0, note_count: 3 },
            { index: 1, note_count: 0 },
            { index: 2, note_count: 2 },
        ],
    });
});
afterEach(() => {
    delete window.__HFS_PLUGIN_BOOTSTRAP__;
});

function store() {
    return configureStore({ reducer: { session: reducer } });
}

const tempoMap = { tempo: true, timeSignature: true, keySignature: false };

test("a host MIDI capability routes to the host take command with the tempo switches", async () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = {
        version: 1,
        viewId: "midi-direct-host",
        hostCapabilities: araOnlyCaps({ midiCreate: true }),
        tempoAuthority: "host_map",
    };
    vi.mocked(webApi.importMidiAsHostTake).mockResolvedValue({
        ok: true,
        imported_clip_id: "host-item-1",
    } as never);
    const result = await store()
        .dispatch(
            runMidiDirectImport({
                midiPath: "C:/music/song.mid",
                trackId: "track-1",
                startSec: 2.5,
                tempoMap,
            }),
        )
        .unwrap();
    expect(result).toMatchObject({
        ok: true,
        clipId: "host-item-1",
        trackCount: 2,
        notesCount: 5,
    });
    expect(webApi.importMidiAsHostTake).toHaveBeenCalledWith(
        "C:/music/song.mid",
        [0, 2],
        "track-1",
        2.5,
        true,
        "midi",
        undefined,
        false,
        undefined,
        true,
        false,
        true,
        true,
        true,
        false,
    );
    // 音高来源默认关闭：不能因为导入就自动变成参考。
    expect(vi.mocked(webApi.importMidiAsHostTake).mock.calls[0][10]).toBe(false);
});

test("a local MIDI capability routes to the plugin take command with the same defaults", async () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = {
        version: 1,
        viewId: "midi-direct-local",
        hostCapabilities: araOnlyCaps({ midiCreateLocal: true }),
        tempoAuthority: "plugin",
    };
    vi.mocked(webApi.importMidiAsTake).mockResolvedValue({
        ok: true,
        clips: [{ id: "capture-midi-1" }],
    } as never);
    const result = await store()
        .dispatch(
            runMidiDirectImport({
                midiPath: "C:/music/song.mid",
                trackId: null,
                startSec: 0,
                tempoMap: { tempo: true, timeSignature: false, keySignature: false },
            }),
        )
        .unwrap();
    expect(result).toMatchObject({ ok: true, clipId: "capture-midi-1" });
    expect(webApi.importMidiAsTake).toHaveBeenCalledWith(
        "C:/music/song.mid",
        [0, 2],
        undefined,
        0,
        true,
        "midi",
        undefined,
        undefined,
        undefined,
        true,
        false,
        true,
        true,
        false,
        false,
    );
    expect(vi.mocked(webApi.importMidiAsTake).mock.calls[0][10]).toBe(false);
});

test("neither MIDI target capability fails explicitly instead of calling a dead command", async () => {
    window.__HFS_PLUGIN_BOOTSTRAP__ = {
        version: 1,
        viewId: "midi-direct-none",
        hostCapabilities: araOnlyCaps(),
    };
    const result = await store()
        .dispatch(
            runMidiDirectImport({
                midiPath: "C:/music/song.mid",
                trackId: "track-1",
                startSec: 0,
            }),
        )
        .unwrap();
    expect(result).toMatchObject({ ok: false, error: "midi_import_unavailable" });
    expect(webApi.importMidiAsHostTake).not.toHaveBeenCalled();
    expect(webApi.importMidiAsTake).not.toHaveBeenCalled();
    expect(webApi.importMidiAsClip).not.toHaveBeenCalled();
});
