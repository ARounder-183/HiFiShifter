import { expect, it } from "vitest";
import { moveBoundary, type Marks } from "./model";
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
    const before: Marks = {
        version: 1,
        duration: 1,
        revision: 1,
        text: "ka",
        language: "ja",
        source: "manual",
        review: "review",
        tags: [],
        phones: [
            { id: "c", label: "k", role: "onset", start: 0, end: 0.3, tags: [], review: "review" },
            {
                id: "v",
                label: "a",
                role: "nucleus",
                start: 0.3,
                end: 0.8,
                tags: [],
                review: "review",
            },
            {
                id: "b",
                label: "br",
                role: "breath",
                start: 0.8,
                end: 1,
                tags: [],
                review: "review",
            },
        ],
        syllables: [
            {
                id: "cv",
                label: "ka",
                phones: ["c", "v"],
                vowelAnchor: 0.3,
                pitch: 57,
                tags: [],
                review: "review",
            },
            { id: "br", label: "br", phones: ["b"], vowelAnchor: 0.8, tags: [], review: "review" },
        ],
    };
    const after = moveBoundary(before, 1, "start", 0.55);
    const changed = changedVowelPitches(before, after);
    expect(changed).toEqual(["cv"]);
    const tones = audio((t) => 0.25 * Math.sin(2 * Math.PI * (t < 0.55 ? 220 : 440) * t));
    const measured = updateVowelPitches(after, new Set(changed), tones);
    expect(measured.syllables[0].pitch).toBeCloseTo(69, 0);
    expect(measured.syllables[1]).toBe(after.syllables[1]);
    expect(
        updateVowelPitches(
            after,
            new Set(changed),
            audio(() => 0),
        ).syllables[0].pitch,
    ).toBeNull();
    expect(before.syllables[0].pitch).toBe(57);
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
