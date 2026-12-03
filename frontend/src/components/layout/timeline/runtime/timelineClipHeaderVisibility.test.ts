import { test } from "vitest";

import { resolveTimelineClipHeaderVisibility } from "./timelineClipHeaderVisibility.js";

test("components/layout/timeline/runtime/timelineClipHeaderVisibility.test.ts scripted checks", async () => {
    function assertEqual(actual: unknown, expected: unknown, label: string): void {
        const actualJson = JSON.stringify(actual);
        const expectedJson = JSON.stringify(expected);
        if (actualJson !== expectedJson) {
            throw new Error(`${label}: expected ${expectedJson}, received ${actualJson}`);
        }
    }

    assertEqual(
        resolveTimelineClipHeaderVisibility(24),
        {
            showAny: false,
            showChain: false,
            showMute: false,
            showFormant: false,
            showGainKnob: false,
            showGainLabel: false,
            showPlaybackRate: false,
            showName: false,
            showSourceBadge: false,
            showMidiBadge: false,
        },
        "very narrow clips hide header contents",
    );

    assertEqual(
        resolveTimelineClipHeaderVisibility(40),
        {
            showAny: true,
            showChain: true,
            showMute: false,
            showFormant: false,
            showGainKnob: true,
            showGainLabel: false,
            showPlaybackRate: false,
            showName: false,
            showSourceBadge: false,
            showMidiBadge: false,
        },
        "narrow clips prioritize gain knob before mute",
    );

    assertEqual(
        resolveTimelineClipHeaderVisibility(56),
        {
            showAny: true,
            showChain: true,
            showMute: true,
            showFormant: false,
            showGainKnob: true,
            showGainLabel: false,
            showPlaybackRate: false,
            showName: false,
            showSourceBadge: false,
            showMidiBadge: false,
        },
        "medium clips keep mute and gain knob visible",
    );

    assertEqual(
        resolveTimelineClipHeaderVisibility(120),
        {
            showAny: true,
            showChain: true,
            showMute: true,
            showFormant: true,
            showGainKnob: true,
            showGainLabel: true,
            showPlaybackRate: true,
            showName: false,
            showSourceBadge: false,
            showMidiBadge: false,
        },
        "playback rate appears before name when width is limited",
    );

    assertEqual(
        resolveTimelineClipHeaderVisibility(160),
        {
            showAny: true,
            showChain: true,
            showMute: true,
            showFormant: true,
            showGainKnob: true,
            showGainLabel: true,
            showPlaybackRate: true,
            showName: true,
            showSourceBadge: false,
            showMidiBadge: false,
        },
        "wide clips keep full header contents visible",
    );

    assertEqual(
        resolveTimelineClipHeaderVisibility(160, true),
        {
            showAny: true,
            showChain: true,
            showMute: true,
            showFormant: false,
            showGainKnob: false,
            showGainLabel: true,
            showPlaybackRate: true,
            showName: true,
            showSourceBadge: false,
            showMidiBadge: false,
        },
        "pitch-adjustment clips hide formant badge and gain knob",
    );
    assertEqual(
        resolveTimelineClipHeaderVisibility(160, "midi_take"),
        {
            showAny: true,
            showChain: true,
            showMute: true,
            showFormant: false,
            showGainKnob: true,
            showGainLabel: true,
            showPlaybackRate: true,
            showName: true,
            showSourceBadge: false,
            showMidiBadge: false,
        },
        "MIDI Take keeps gain/mute controls but hides the formant badge",
    );

    /*
     * 身份徽标（I28）：一条片段在预览上只有一种身份，因此两个字段互斥。
     * 阈值不同是因为 `MIDI` 比 `SRC` 宽一个字符。
     */
    const sourceAt = (width: number) =>
        resolveTimelineClipHeaderVisibility(width, "midi_take", "midiPitchSource");
    assertEqual(
        [sourceAt(40).showSourceBadge, sourceAt(40).showMidiBadge],
        [false, false],
        "太窄的来源片段不挂徽标（连 `SRC` 都放不下）",
    );
    assertEqual(
        [sourceAt(52).showSourceBadge, sourceAt(52).showMidiBadge],
        [true, false],
        "52px 起挂 SRC",
    );
    const notesAt = (width: number) =>
        resolveTimelineClipHeaderVisibility(width, "midi_take", "midiNotes");
    assertEqual(
        [notesAt(40).showMidiBadge, notesAt(40).showSourceBadge],
        [true, false],
        "40px 起挂 MIDI",
    );
    assertEqual(
        [notesAt(160).showMidiBadge, notesAt(160).showSourceBadge],
        [true, false],
        "宽片段也只挂一个身份徽标",
    );
    assertEqual(
        [
            resolveTimelineClipHeaderVisibility(160, "audio", "audio").showSourceBadge,
            resolveTimelineClipHeaderVisibility(160, "audio", "audio").showMidiBadge,
        ],
        [false, false],
        "音频片段没有身份徽标",
    );
});
