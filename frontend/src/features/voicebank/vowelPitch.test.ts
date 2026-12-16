import { expect, it } from "vitest";
import { moveBoundary, type PhraseMarks } from "./model";
import { changedVowelPitches, updateVowelPitches } from "./vowelPitch";
import { nearestVoicebankGridLine, placementParts } from "./placement";

function audio(ts: (time: number) => number): AudioBuffer {
    const sampleRate = 12000;
    const samples = Float32Array.from({ length: sampleRate }, (_, i) => ts(i / sampleRate));
    return {
        length: samples.length,
        numberOfChannels: 1,
        sampleRate,
        getChannelData: () => samples,
    } as unknown as AudioBuffer;
}

it("recomputes the affected vowel from the adjusted PCM and leaves other marks alone", () => {
    const before: PhraseMarks = {
        schema_version: 1,
        phrase_id: "ka",
        wav_rel_path: "ka.wav",
        content_sha256: "0".repeat(64),
        sample_rate: 44100,
        duration_sec: 1,
        language: "ja",
        lyric: "ka",
        review_state: "needs_review",
        phones: [
            {
                id: "c",
                label: "k",
                role: "onset",
                start_sec: 0,
                end_sec: 0.3,
                provenance: "manual",
            },
            {
                id: "v",
                label: "a",
                role: "nucleus",
                start_sec: 0.3,
                end_sec: 0.8,
                provenance: "manual",
            },
            {
                id: "b",
                label: "br",
                role: "breath",
                start_sec: 0.8,
                end_sec: 1,
                provenance: "manual",
            },
        ],
        syllables: [
            {
                id: "cv",
                reading: "ka",
                start_sec: 0,
                end_sec: 0.8,
                phone_ids: ["c", "v"],
                vowel_onset_sec: 0.3,
                stable_vowel_regions_sec: [],
                f0_median_midi: 57,
                review_state: "needs_review",
                provenance: "manual",
            },
            {
                id: "br",
                reading: "br",
                start_sec: 0.8,
                end_sec: 1,
                phone_ids: ["b"],
                stable_vowel_regions_sec: [],
                review_state: "needs_review",
                provenance: "manual",
            },
        ],
        transitions: [],
        tags: [],
    };
    const after = moveBoundary(before, 1, "start", 0.55);
    const changed = changedVowelPitches(before, after);
    expect(changed).toEqual(["cv"]);
    const tones = audio((t) => 0.25 * Math.sin(2 * Math.PI * (t < 0.55 ? 220 : 440) * t));
    const measured = updateVowelPitches(after, new Set(changed), tones);
    expect(measured.syllables[0].f0_median_midi).toBeCloseTo(69, 0);
    expect(measured.syllables[1]).toBe(after.syllables[1]);
    expect(
        updateVowelPitches(
            after,
            new Set(changed),
            audio(() => 0),
        ).syllables[0].f0_median_midi,
    ).toBeUndefined();
    expect(before.syllables[0].f0_median_midi).toBe(57);
});

it("prefers explicit stable vowel regions when measuring pitch", () => {
    const doc: PhraseMarks = {
        schema_version: 1,
        phrase_id: "ka",
        wav_rel_path: "ka.wav",
        content_sha256: "0".repeat(64),
        sample_rate: 44100,
        duration_sec: 1,
        language: "ja",
        review_state: "confirmed",
        phones: [
            {
                id: "v",
                label: "a",
                role: "nucleus",
                start_sec: 0.2,
                end_sec: 0.8,
                provenance: "auto",
            },
        ],
        syllables: [
            {
                id: "s",
                reading: "a",
                start_sec: 0.2,
                end_sec: 0.8,
                phone_ids: ["v"],
                vowel_onset_sec: 0.2,
                stable_vowel_regions_sec: [[0.4, 0.6]],
                review_state: "confirmed",
                provenance: "auto",
            },
        ],
        transitions: [],
        tags: [],
    };
    const tones = audio((t) => 0.25 * Math.sin(2 * Math.PI * (t < 0.4 ? 220 : 440) * t));
    const measured = updateVowelPitches(doc, new Set(["s"]), tones);
    expect(measured.syllables[0].f0_median_midi).toBeCloseTo(69, 0);
    expect(changedVowelPitches(doc, measured)).toEqual([]);
});

it("keeps the vowel aligned when the beginning of a pickup would fall before the project", () => {
    const part = {
        path: "/take.wav",
        start: 1,
        end: 1.8,
        offset: -0.25,
        fadeIn: 0.003,
        fadeOut: 0.005,
    };
    expect(placementParts([part], 0.1)[0]).toMatchObject({ start: 1.15, end: 1.8, offset: -0.1 });
    expect(placementParts([part], 0.5)).toEqual([part]);
    expect(placementParts([{ ...part, end: 1.1 }], 0)).toEqual([]);
});

it("chooses the nearest BPM grid line even immediately before a tempo change", () => {
    const settings = {
        bpm: 120,
        beats: 4,
        grid: "1/4",
        tempoMap: null,
        timelineSnap: { swingEnabled: false, swingPercent: 0 },
    };
    expect(nearestVoicebankGridLine(1.3, settings)).toBeCloseTo(1.5);
    expect(
        nearestVoicebankGridLine(0.21, {
            ...settings,
            tempoMap: {
                points: [
                    {
                        id: "first",
                        positionSec: 0,
                        bpm: 120,
                        timeSignature: { numerator: 4, denominator: 4 },
                        scale: null,
                    },
                    { id: "second", positionSec: 0.23, bpm: 90, timeSignature: null, scale: null },
                ],
            },
        }),
    ).toBeCloseTo(0.23);
});
