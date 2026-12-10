/**
 * 混合 Take 的片段右键菜单（F19 / F42 / I403 / I414）。
 *
 * 旧判据读的是 Clip 的扁平投影：active Take 是音频时整个 Clip 被判成音频，
 * 「编辑 MIDI」「复制 MIDI」「宿主编辑器」全部消失 —— 用户以为这个 Clip 里
 * 没有 MIDI。新判据是 `clipHasMidiTake`，并给出「编辑 MIDI Take ▸」子菜单。
 */
import { expect, test } from "vitest";

import { enUS } from "../../../i18n/en-US";
import type { ClipInfo } from "../../../features/session/sessionTypes";
import {
    buildClipMenuModel,
    collapseClipMenuEntries,
    type ClipMenuCaps,
    type ClipMenuEntry,
    type ClipMenuInput,
} from "./clipMenuModel";

const t = (key: keyof typeof enUS): string => enUS[key] as string;

const CAPS: ClipMenuCaps = {
    editClips: true,
    clipboard: true,
    split: true,
    takes: true,
    glue: true,
    silenceDetection: true,
    fakeStereoScan: true,
    reverse: true,
    quickExport: true,
    pitchBridge: false,
    midiAsClip: true,
    midiWrite: true,
    fadeShape: true,
};

function mixedClip(): ClipInfo {
    return {
        id: "mix",
        trackId: "track-1",
        name: "Mix",
        startSec: 0,
        lengthSec: 3,
        color: "blue",
        activeTakeId: "audio",
        takes: [
            {
                id: "audio",
                name: "Audio",
                sourcePath: "C:/audio/a.wav",
                gain: 1,
                reversed: false,
                channelMode: 0,
                loopEnabled: false,
                sourceStartSec: 0,
                sourceEndSec: 3,
                playbackRate: 1,
            },
            {
                id: "midi-a",
                name: "MIDI A",
                midiContentKind: "midi_take",
                midiTakeNoteCount: 1,
                midiTakeLengthSec: 1,
                midiTakeNoteData: [{ startSec: 0, endSec: 0.5, note: 60 }],
                gain: 1,
                reversed: false,
                channelMode: 0,
                loopEnabled: true,
                sourceStartSec: 0,
                sourceEndSec: 1,
                playbackRate: 1,
            },
            {
                id: "midi-b",
                name: "MIDI B",
                midiContentKind: "midi_take",
                midiTakeNoteCount: 1,
                midiTakeLengthSec: 2,
                midiTakeNoteData: [{ startSec: 0.5, endSec: 1.5, note: 72 }],
                gain: 1,
                reversed: false,
                channelMode: 0,
                loopEnabled: false,
                sourceStartSec: 0,
                sourceEndSec: 2,
                playbackRate: 1,
            },
        ],
        sourcePath: "C:/audio/a.wav",
        gain: 1,
        muted: false,
        sourceStartSec: 0,
        sourceEndSec: 3,
        playbackRate: 1,
        reversed: false,
        channelMode: 0,
        loopEnabled: false,
        snapOffsetSec: 0,
        fadeInSec: 0,
        fadeOutSec: 0,
        fadeInShape: 0,
        fadeOutShape: 0,
    } as ClipInfo;
}

function build(clip: ClipInfo, overrides: Partial<ClipMenuInput> = {}): ClipMenuEntry[] {
    return collapseClipMenuEntries(
        buildClipMenuModel({
            clip,
            selectedClips: [clip],
            playheadInClip: true,
            canSplitSelected: true,
            pluginMode: false,
            caps: CAPS,
            available: {
                replaceMidi: true,
                group: true,
                ungroup: true,
                convertToPitchRef: true,
                updatePitchRef: true,
                exportMidi: true,
                midiTake: true,
                midiPreview: true,
                editMidi: true,
                copyMidi: true,
                openHostMidiEditor: true,
                addToParamSelection: true,
                silenceDetection: true,
                scanFakeStereo: true,
                toggleLoop: true,
                channelMode: true,
                editRate: true,
                fadeShape: true,
            },
            shortcuts: {},
            t,
            ...overrides,
        }),
    );
}

function findSubmenu(entries: readonly ClipMenuEntry[], key: string): ClipMenuEntry | undefined {
    for (const entry of entries) {
        if (entry.kind === "submenu") {
            if (entry.key === key) return entry;
            const nested = findSubmenu(entry.children, key);
            if (nested) return nested;
        }
    }
    return undefined;
}

test("active 是音频、inactive 是 MIDI 时出现「编辑 MIDI Take ▸」", () => {
    const entries = build(mixedClip());
    const submenu = findSubmenu(entries, "edit-midi-take");
    expect(submenu, "混合 Clip 没有编辑 MIDI Take 子菜单").toBeTruthy();
    if (submenu?.kind !== "submenu") return;
    const items = submenu.children.filter((entry) => entry.kind === "item");
    expect(items.map((entry) => entry.key)).toEqual([
        "edit-midi-take:midi-a",
        "edit-midi-take:midi-b",
    ]);
    // active Take 是音频 ⇒ 两条 MIDI Take 的标签都不带 "✓ " 前缀。
    expect(items.map((entry) => (entry.kind === "item" ? entry.label : ""))).toEqual([
        "\u2003 MIDI A",
        "\u2003 MIDI B",
    ]);
});

test("只有音频 Take 的 Clip 不出现 MIDI Take 子菜单", () => {
    const clip = mixedClip();
    clip.takes = clip.takes!.slice(0, 1);
    const entries = build(clip);
    expect(findSubmenu(entries, "edit-midi-take")).toBeUndefined();
});

test("混合 Clip 仍保留复制 MIDI / 宿主编辑器入口", () => {
    const entries = build(mixedClip());
    const keys = entries
        .filter((entry) => entry.kind === "item")
        .map((entry) => (entry.kind === "item" ? entry.key : ""));
    expect(keys).toContain("copy-midi");
    expect(keys).toContain("host-midi-editor");
});
