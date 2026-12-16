import { syllablePhones, type PhraseMarks, type SyllableSegment } from "./model";

function vowelWindows(doc: PhraseMarks, syllable: SyllableSegment): [number, number][] {
    const vowels = syllablePhones(doc, syllable).filter(
        (p) => p.role === "nucleus" && p.label.trim(),
    );
    const full = vowels.map((p): [number, number] => [p.start_sec, p.end_sec]);
    const stable = (syllable.stable_vowel_regions_sec ?? [])
        .map(([start, end]): [number, number] => [start, end])
        .filter(([start, end]) => end - start >= 0.045);
    return stable.length ? stable : full;
}

export function changedVowelPitches(before: PhraseMarks, next: PhraseMarks): string[] {
    const previous = new Map(before.syllables.map((s) => [s.id, s]));
    return next.syllables.flatMap((s) => {
        const old = previous.get(s.id);
        const oldWindows = old ? vowelWindows(before, old) : [];
        const windows = vowelWindows(next, s);
        const changed =
            oldWindows.length !== windows.length ||
            windows.some(
                ([start, end], i) => start !== oldWindows[i]?.[0] || end !== oldWindows[i]?.[1],
            );
        return changed ? [s.id] : [];
    });
}

/** Short-window autocorrelation on the same decoded PCM that the waveform uses. */
function framePitch(frame: Float64Array, rate: number): number | undefined {
    const mean = frame.reduce((sum, sample) => sum + sample, 0) / frame.length;
    let energy = 0;
    for (let i = 0; i < frame.length; i++) {
        const centered = frame[i] - mean;
        energy += centered * centered;
        frame[i] = centered * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (frame.length - 1)));
    }
    if (energy / frame.length < 0.003 ** 2) return;
    const minLag = Math.max(2, Math.floor(rate / 1100));
    const maxLag = Math.min(frame.length - 2, Math.ceil(rate / 65));
    const correlation = (lag: number) => {
        let sum = 0;
        for (let i = lag; i < frame.length; i++) sum += frame[i] * frame[i - lag];
        return sum;
    };
    const values = Array.from({ length: maxLag + 2 }, (_, lag) =>
        lag === 0 || lag >= minLag - 1 ? correlation(lag) : 0,
    );
    let best = 0;
    for (let i = minLag; i <= maxLag; i++) {
        if (values[i] > values[best] || best === 0) {
            if (values[i] > values[i - 1] && values[i] >= values[i + 1]) best = i;
        }
    }
    if (best === 0 || values[best] < values[0] * 0.45) return;
    const [left, center, right] = values.slice(best - 1, best + 2);
    const lag = best + (left - right) / (2 * (left - 2 * center + right));
    return 69 + 12 * Math.log2(rate / lag / 440);
}

function estimate(buffer: AudioBuffer, windows: [number, number][]): number | null {
    if (!windows.length) return null;
    const channels = Array.from({ length: buffer.numberOfChannels }, (_, i) =>
        buffer.getChannelData(i),
    );
    const stride = Math.max(1, Math.floor(buffer.sampleRate / 12000));
    const rate = buffer.sampleRate / stride;
    const length = Math.floor(rate * 0.045);
    const frame = new Float64Array(length);
    const values: number[] = [];
    for (const [low, high] of windows) {
        const first = Math.max(0, Math.ceil(low * buffer.sampleRate));
        const last =
            Math.min(buffer.length, Math.floor(high * buffer.sampleRate)) - length * stride;
        if (last < first) continue;
        const count = Math.min(9, Math.floor((last - first) / ((length * stride) / 2)) + 1);
        for (let i = 0; i < count; i++) {
            const start = Math.round(
                count === 1 ? (first + last) / 2 : first + ((last - first) * i) / (count - 1),
            );
            for (let n = 0; n < length; n++) {
                frame[n] =
                    channels.reduce((sum, channel) => sum + channel[start + n * stride], 0) /
                    channels.length;
            }
            const pitch = framePitch(frame, rate);
            if (pitch !== undefined) values.push(pitch);
        }
    }
    values.sort((a, b) => a - b);
    if (!values.length) return null;
    const median =
        (values[Math.floor(values.length / 2)] + values[Math.floor((values.length - 1) / 2)]) / 2;
    return Math.round(median * 100) / 100;
}

export function updateVowelPitches(
    doc: PhraseMarks,
    ids: ReadonlySet<string>,
    buffer?: AudioBuffer,
): PhraseMarks {
    return {
        ...doc,
        syllables: doc.syllables.map((s) =>
            ids.has(s.id)
                ? {
                      ...s,
                      f0_median_midi: buffer
                          ? (estimate(buffer, vowelWindows(doc, s)) ?? undefined)
                          : undefined,
                  }
                : s,
        ),
    };
}
