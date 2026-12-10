// @vitest-environment jsdom
/**
 * 源选择器：**混合 Take 的 Clip 必须在列表里**（F16 / I403）。
 *
 * 旧判据是扁平投影：active Take 是音频时，整个 Clip 被判成音频 —— 用户在源
 * 列表里根本找不到那条 MIDI Take。这里直接量清单本身（纯函数），再补一条
 * 渲染断言：绑定到混合 Clip 时触发器显示它的名字。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import sessionReducer from "../../../features/session/sessionSlice";
import { enUS } from "../../../i18n/en-US";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiSourceMenu } from "./MidiSourceMenu";
import { buildMidiSourceEntries } from "./midiSourceEntries";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
if ((globalThis as { ResizeObserver?: unknown }).ResizeObserver === undefined) {
    (globalThis as { ResizeObserver: unknown }).ResizeObserver = class {
        observe(): void {}
        unobserve(): void {}
        disconnect(): void {}
    };
}

const t = (key: keyof typeof enUS) => String(enUS[key]);

const MIXED_CLIP = {
    id: "mix",
    track_id: "track-1",
    name: "Mix",
    start_sec: 0,
    length_sec: 3,
    color: "blue",
    source_start_sec: 0,
    source_end_sec: 3,
    duration_sec: 3,
    gain: 0,
    clip_gain: 0,
    muted: false,
    playback_rate: 1,
    clip_playback_rate: 1,
    reversed: false,
    loop_enabled: false,
    active_take_id: "audio",
    takes: [
        {
            id: "audio",
            name: "Audio",
            source_path: "/mock/a.wav",
            source_start_sec: 0,
            source_end_sec: 3,
            playback_rate: 1,
            reversed: false,
            loop_enabled: false,
        },
        {
            id: "midi-a",
            name: "MIDI A",
            midi_content_kind: "midi_take",
            midi_take_note_count: 1,
            midi_take_length_sec: 1,
            midi_take_note_data: [{ start_sec: 0, end_sec: 0.5, note: 60 }],
            source_start_sec: 0,
            source_end_sec: 1,
            playback_rate: 1,
            reversed: false,
            loop_enabled: true,
        },
    ],
};

const AUDIO_ONLY_CLIP = {
    ...MIXED_CLIP,
    id: "audio-only",
    name: "Audio Only",
    active_take_id: "audio",
    takes: [MIXED_CLIP.takes[0]],
};

function payload() {
    return {
        tracks: [{ id: "track-1", name: "Track 1", parent_id: null, color: "blue" }],
        clips: [MIXED_CLIP, AUDIO_ONLY_CLIP],
        selected_track_id: "track-1",
        selected_clip_id: "mix",
    };
}

describe("MIDI 源选择器 · 混合 Take", () => {
    it("清单只收「有 MIDI Take」的 Clip", () => {
        const store = configureStore({ reducer: { session: sessionReducer } });
        store.dispatch({ type: "session/applyTimelinePayload", payload: payload() } as never);
        const state = store.getState().session;
        const entries = buildMidiSourceEntries({
            clips: state.clips,
            tracks: state.tracks,
            t,
            clipLabel: (name, trackName) => (trackName ? trackName + " / " + name : name),
        });
        const values = entries.flatMap((entry) => ("separator" in entry ? [] : [entry.value]));
        expect(values).toContain("mix");
        expect(values).not.toContain("audio-only");
    });

    it("只有音频 Take 时清单给出「没有可编辑的 MIDI 片段」", () => {
        const entries = buildMidiSourceEntries({
            clips: [AUDIO_ONLY_CLIP] as never,
            tracks: payload().tracks as never,
            t,
            clipLabel: (name) => name,
        });
        expect(entries).toEqual([
            { value: "__hfs_midi_none__", label: t("midi_editor_source_empty") },
        ]);
    });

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
    });

    it("绑定混合 Clip 时触发器显示它的名字", () => {
        const store = configureStore({ reducer: { session: sessionReducer } });
        store.dispatch({ type: "session/applyTimelinePayload", payload: payload() } as never);
        store.dispatch({
            type: "session/setMidiEditorBinding",
            payload: { clipId: "mix", takeId: null },
        });
        act(() => {
            root.render(
                <Provider store={store}>
                    <I18nProvider>
                        <AppThemeProvider>
                            <MidiSourceMenu variant="select" runCommand={() => undefined} />
                        </AppThemeProvider>
                    </I18nProvider>
                </Provider>,
            );
        });
        const trigger = document.querySelector('[role="combobox"]') as HTMLElement;
        expect(trigger).toBeTruthy();
        expect((trigger.textContent ?? "").trim()).toContain("Mix");
    });
});
