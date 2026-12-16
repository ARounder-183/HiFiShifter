import { describe, expect, it } from "vitest";
import {
    completeTimeline,
    labelInterval,
    removeBoundary,
    removeTransition,
    splitBoundary,
    updateTransition,
} from "./edit";
import {
    moveBoundary,
    normalizeLibrary,
    normalizePhraseMarks,
    searchLibrary,
    setScopeTags,
    type Phrase,
    type PhraseMarks,
} from "./model";

const HASH = "0".repeat(64);

export function fixture(): Phrase {
    const document: PhraseMarks = {
        schema_version: 1,
        phrase_id: "kata",
        wav_rel_path: "kata.wav",
        content_sha256: HASH,
        sample_rate: 44100,
        duration_sec: 1,
        language: "ja",
        lyric: "kata",
        review_state: "confirmed",
        phones: [
            {
                id: "k",
                label: "k",
                role: "onset",
                start_sec: 0,
                end_sec: 0.1,
                provenance: "auto",
            },
            {
                id: "a",
                label: "a",
                role: "nucleus",
                start_sec: 0.1,
                end_sec: 0.5,
                provenance: "auto",
            },
            {
                id: "t",
                label: "t",
                role: "onset",
                start_sec: 0.5,
                end_sec: 0.6,
                provenance: "auto",
            },
            {
                id: "a2",
                label: "a",
                role: "nucleus",
                start_sec: 0.6,
                end_sec: 1,
                provenance: "auto",
            },
        ],
        syllables: [
            {
                id: "ka",
                reading: "ka",
                start_sec: 0,
                end_sec: 0.5,
                phone_ids: ["k", "a"],
                vowel_onset_sec: 0.1,
                stable_vowel_regions_sec: [[0.2, 0.42]],
                f0_median_midi: 60,
                review_state: "confirmed",
                provenance: "auto",
            },
            {
                id: "ta",
                reading: "ta",
                start_sec: 0.5,
                end_sec: 1,
                phone_ids: ["t", "a2"],
                vowel_onset_sec: 0.6,
                stable_vowel_regions_sec: [[0.7, 0.92]],
                f0_median_midi: 64,
                review_state: "confirmed",
                provenance: "auto",
            },
        ],
        transitions: [
            {
                id: "tr1",
                reading: "at",
                kind: "cross_syllable_vc",
                from_syllable_id: "ka",
                to_syllable_id: "ta",
                start_sec: 0.39,
                boundary_sec: 0.5,
                end_sec: 0.6,
                review_state: "confirmed",
                provenance: "auto",
            },
        ],
        tags: [
            { tag: "soft", scope: { kind: "phrase" }, provenance: "auto" },
            {
                tag: "front",
                scope: { kind: "syllable", syllable_id: "ka" },
                provenance: "auto",
            },
        ],
    };
    return {
        index: {
            phrase_id: "kata",
            wav_rel_path: "kata.wav",
            marks_rel_path: "kata.marks.json",
            content_sha256: HASH,
            duration_sec: 1,
            lyric_summary: "kata",
            review_state: "confirmed",
            tags: ["soft", "front"],
        },
        wav_path: "/kata.wav",
        document,
    };
}

function confirmAll(doc: PhraseMarks): PhraseMarks {
    const next = structuredClone(doc);
    next.review_state = "confirmed";
    for (const syllable of next.syllables) syllable.review_state = "confirmed";
    for (const transition of next.transitions) transition.review_state = "confirmed";
    return next;
}

function phraseWith(doc: PhraseMarks, source: Phrase = fixture()): Phrase {
    return { ...source, document: doc };
}

describe("structural voicebank search", () => {
    it("finds real CV, explicit transition and continuous spans with source seconds", () => {
        const f = fixture();
        const cv = searchLibrary([f], "ka")[0];
        expect(cv.kind).toBe("natural");
        expect(cv).toMatchObject({ context: "ka", next: "ta", review_state: "confirmed" });
        expect(searchLibrary([f], "ta")[0]).toMatchObject({ context: "ta", previous: "ka" });
        expect(cv.parts[0]).toMatchObject({ start: 0, end: 0.5, offset: -0.1 });
        const vc = searchLibrary([f], "at")[0];
        expect(vc.kind).toBe("transition");
        expect(vc.start).toBe(0.39);
        expect(vc.end).toBe(0.6);
        expect(vc.anchor).toBe(0.5);
        expect(searchLibrary([f], "kata")[0]).toMatchObject({
            kind: "phrase",
            start: 0,
            end: 1,
        });
        expect(searchLibrary([f], "kat")).toHaveLength(0);
    });
    it("filters scoped tags, review states and disabled ranges", () => {
        const f = fixture();
        expect(searchLibrary([f], "ka #soft").length).toBeGreaterThan(0);
        expect(searchLibrary([f], "ka #front").length).toBeGreaterThan(0);
        expect(searchLibrary([f], "ka #bright")).toHaveLength(0);
        const tagged = setScopeTags(f.document!, { kind: "span", start_sec: 0.2, end_sec: 0.3 }, [
            "bright",
        ]);
        expect(searchLibrary([phraseWith(tagged)], "ka #bright").length).toBeGreaterThan(0);
        const taNatural = searchLibrary([phraseWith(tagged)], "ta").find(
            (candidate) => candidate.kind === "natural",
        )!;
        expect(taNatural.tags).toContain("soft");
        expect(taNatural.tags).not.toContain("bright");
        expect(taNatural.tags).not.toContain("front");
        f.document!.review_state = "disabled";
        expect(searchLibrary([f], "ka")).toHaveLength(0);
        expect(searchLibrary([f], "at")).toHaveLength(0);
        const pending = fixture();
        pending.document!.syllables[0].review_state = "needs_review";
        expect(searchLibrary([pending], "ka")).toHaveLength(0);
        expect(searchLibrary([pending], "at")).toHaveLength(0);
        expect(searchLibrary([pending], "ta").length).toBeGreaterThan(0);
        const draft = fixture();
        draft.document!.review_state = "auto_draft";
        expect(searchLibrary([draft], "ka")).toHaveLength(0);
        expect(searchLibrary([draft], "ka", { allowUnconfirmedAuto: true }).length).toBeGreaterThan(
            0,
        );
    });
    it("labels fallback provenance and overlaps its consonant/vowel fades", () => {
        const f = fixture(),
            other = fixture();
        other.index = { ...other.index, phrase_id: "ki", wav_rel_path: "ki.wav" };
        other.wav_path = "/ki.wav";
        other.document = {
            ...other.document!,
            phrase_id: "ki",
            wav_rel_path: "ki.wav",
        };
        other.document.syllables[0].reading = "ki";
        other.document.phones[1].label = "i";
        f.document!.phones[0].label = "g";
        f.document!.syllables[0].reading = "ga";
        const c = searchLibrary([f, other], "ka").find((c) => c.kind === "other-vowel")!;
        expect(c.donor).toEqual({ file: "ki.wav", label: "ki" });
        expect(c.parts).toHaveLength(2);
        const [consonant, vowel] = c.parts;
        expect(consonant.end).toBeCloseTo(0.112);
        expect(consonant.offset + 0.1).toBeCloseTo(vowel.offset);
        expect(consonant.end - consonant.fadeOut).toBeCloseTo(0.1);
        expect(vowel).toMatchObject({ start: 0.1, fadeIn: 0.012 });
    });
    it("can show combinations even if a natural result exists", () => {
        const f = fixture();
        expect(searchLibrary([f], "ka")[0].kind).toBe("natural");
        expect(searchLibrary([f], "ka", { combinationsOnly: true })[0]).toMatchObject({
            kind: "same-vowel",
            donor: { file: "kata.wav", label: "ka" },
            context: "ta",
        });
    });
    it("keeps continuous phonemes intact and joins separate sources within their vowel regions", () => {
        const f = fixture();
        const other = fixture();
        other.index = { ...other.index, wav_rel_path: "other.wav" };
        other.wav_path = "/other.wav";
        const [ka] = searchLibrary([f], "ka");
        const [at] = searchLibrary([f], "at");
        const [k] = searchLibrary([f], "k");
        expect(k.component).toBe("consonant");
        expect(searchLibrary([f], "*a", { left: ka })[0]).toMatchObject({
            kind: "joined",
            label: "ka",
            parts: [expect.objectContaining({ start: 0, end: 0.5, offset: -0.1 })],
        });
        expect(searchLibrary([f], "*a", { left: at })[0]).toMatchObject({
            kind: "joined",
            label: "at",
            parts: [expect.objectContaining({ start: 0.1, end: 0.6, offset: 0 })],
        });
        expect(searchLibrary([f], "ta", { left: ka })).toHaveLength(0);
        expect(searchLibrary([f], "ka+at")).toHaveLength(0);
        const cross = searchLibrary([other], "*a", { left: ka })[0];
        const [a, b] = cross.parts;
        expect([a.path, b.path]).toEqual([f.wav_path, other.wav_path]);
        expect(a.end).toBeCloseTo(0.112);
        expect(b.start).toBe(0.1);
        expect(a.offset + 0.1).toBeCloseTo(b.offset);
        expect(a.offset + a.end - a.start - b.offset).toBeCloseTo(a.fadeOut);
        expect(b.fadeIn).toBe(a.fadeOut);

        const vc = searchLibrary([other], "*a", { left: at })[0];
        const [vowel, consonant] = vc.parts;
        expect(consonant.path).toBe(f.wav_path);
        expect(consonant.start + consonant.fadeIn).toBeCloseTo(0.5);
        expect(consonant.offset + consonant.fadeIn).toBeCloseTo(
            vowel.offset + vowel.end - vowel.start,
        );
        expect(vowel.fadeOut).toBe(0.012);
    });
    it("keeps a consonant separate from the replacement vowel if the donor has a gap", () => {
        const donor = fixture(),
            target = fixture();
        donor.document!.phones[1].start_sec = 0.12;
        donor.document!.syllables[0].vowel_onset_sec = 0.12;
        target.index = { ...target.index, wav_rel_path: "replacement.wav" };
        target.wav_path = "/replacement.wav";
        const [ka] = searchLibrary([donor], "ka");
        const [c, v] = searchLibrary([target], "*a", { left: ka })[0].parts;
        expect(c.end).toBe(0.1);
        expect(c.offset + c.end - c.start).toBeCloseTo(v.offset);
    });
    it("prioritizes the desired pitch within the same match tier without changing the source", () => {
        const f = fixture(),
            g = fixture(),
            unknown = fixture();
        g.index = { ...g.index, wav_rel_path: "other.wav" };
        g.wav_path = "/other.wav";
        g.document!.syllables[0].f0_median_midi = 72;
        unknown.index = { ...unknown.index, wav_rel_path: "first.wav" };
        unknown.wav_path = "/first.wav";
        unknown.document!.syllables[0].f0_median_midi = null;
        const [c, second, third] = searchLibrary([f, g, unknown], "ka", { pitch: 72 });
        expect(c.phrase.index.wav_rel_path).toBe("other.wav");
        expect(second.phrase.index.wav_rel_path).toBe("kata.wav");
        expect(third.pitch).toBeNull();
        expect(c.parts[0].end).toBe(0.5);
    });
});

describe("annotation invariants", () => {
    it("moves shared boundaries together, clamps anchors and marks manual provenance", () => {
        const d = fixture().document!,
            n = moveBoundary(d, 0, "end", 0.3);
        expect(n.phones[0].end_sec).toBe(0.3);
        expect(n.phones[1].start_sec).toBe(0.3);
        expect(n.phones[0]).toMatchObject({ provenance: "manual" });
        expect(n.syllables[0].vowel_onset_sec).toBeGreaterThanOrEqual(0.3);
        expect(n.syllables[0].review_state).toBe("needs_review");
        expect(n.review_state).toBe("needs_review");
        expect(d.phones[0].end_sec).toBe(0.1);
    });
    it("splits into two names copied from the original and requests left-hand focus", () => {
        const d = fixture().document!;
        const split = splitBoundary(d, 0.3)!;
        expect(split.id).toBe("a");
        expect(split.document.phones).toHaveLength(5);
        expect(split.document.phones.slice(1, 3).map((p) => p.label)).toEqual(["a", "a"]);
        expect(split.document.phones[1].end_sec).toBe(0.3);
        expect(split.document.phones[2].start_sec).toBe(0.3);
        expect(split.document.syllables[0].phone_ids).toHaveLength(3);
        expect(split.document.phones[2]).toMatchObject({ provenance: "manual" });
        expect(d.phones).toHaveLength(4);
        expect(splitBoundary(d, 0)).toBeNull();
        expect(splitBoundary(d, 0.1)).toBeNull();
    });
    it("deleting a line merges across syllables, clears the name and keeps anchors valid", () => {
        const d = fixture().document!;
        const merged = removeBoundary(d, "t")!;
        expect(merged.id).toBe("a");
        expect(merged.document.phones[1]).toMatchObject({
            label: "",
            start_sec: 0.1,
            end_sec: 0.6,
        });
        expect(merged.document.syllables[1].phone_ids).toEqual(["a2"]);
        expect(merged.document.syllables[1].vowel_onset_sec).toBeGreaterThanOrEqual(0.6);
        expect(merged.document.syllables.flatMap((s) => s.phone_ids).sort()).toEqual(
            merged.document.phones.map((p) => p.id).sort(),
        );
        expect(removeBoundary(d, "k")).toBeNull();
        const withoutLast = removeBoundary(merged.document, "a2")!;
        expect(withoutLast.document.syllables).toHaveLength(1);
        expect(withoutLast.document.phones.at(-1)?.end_sec).toBe(1);
    });
    it("keeps stable timing when a vowel is split or a neighbouring line moves", () => {
        const d = fixture().document!;
        d.syllables[0].vowel_onset_sec = 0.4;
        d.syllables[0].stable_vowel_regions_sec = [[0.2, 0.45]];
        const split = splitBoundary(d, 0.3)!;
        expect(split.document.syllables[0]).toMatchObject({
            vowel_onset_sec: 0.4,
            stable_vowel_regions_sec: [[0.2, 0.45]],
        });
        const moved = moveBoundary(split.document, 2, "start", 0.35);
        expect(moved.syllables[0].vowel_onset_sec).toBe(0.4);
        expect(moved.phones[1].end_sec).toBe(moved.phones[2].start_sec);
        const clamped = moveBoundary(d, 1, "start", 0.9);
        expect(clamped.phones[1].start_sec).toBeLessThan(clamped.phones[1].end_sec);
        expect(clamped.phones[0].end_sec).toBe(clamped.phones[1].start_sec);
    });
    it("fills silence gaps so every visible interval can be named or marked as breath", () => {
        const d = fixture().document!;
        d.phones[0].start_sec = 0.03;
        d.phones[1].end_sec = 0.45;
        d.phones[3].end_sec = 0.9;
        const full = completeTimeline(d);
        expect(full.phones[0].start_sec).toBe(0);
        expect(full.phones.at(-1)?.end_sec).toBe(1);
        expect(full.phones).toHaveLength(7);
        expect(full.phones.filter((p) => p.role === "silence")).toHaveLength(3);
        for (let i = 1; i < full.phones.length; i++)
            expect(full.phones[i].start_sec).toBe(full.phones[i - 1].end_sec);
        const br = labelInterval(full, full.phones[0].id, "br", "breath");
        const confirmed = confirmAll(br);
        const results = searchLibrary([phraseWith(confirmed)], "br");
        expect(results).toHaveLength(1);
        expect(results[0]).toMatchObject({
            label: "br",
            start: 0,
            end: 0.03,
            pitch: null,
        });
        expect(completeTimeline(full)).toBe(full);
    });
    it("updates search names after direct edits only once confirmed again", () => {
        const d = fixture().document!;
        const renamed = labelInterval(d, "a", "i");
        expect(renamed.syllables[0].reading).toBe("ki");
        expect(renamed.review_state).toBe("needs_review");
        expect(searchLibrary([phraseWith(renamed)], "ki")).toHaveLength(0);
        const confirmed = confirmAll(renamed);
        expect(searchLibrary([phraseWith(confirmed)], "ki")[0]).toMatchObject({
            label: "ki",
        });
        const merged = removeBoundary(d, "a")!;
        expect(merged.document.phones[0].end_sec).toBe(0.5);
        expect(merged.document.syllables[0].phone_ids).toEqual(["k"]);
        expect(searchLibrary([phraseWith(confirmAll(merged.document))], "ka")).toHaveLength(0);
        const breath = labelInterval(d, "a", "br");
        expect(breath.phones[1].role).toBe("breath");
        const unnamedBreath = removeBoundary(breath, "t")!.document;
        expect(unnamedBreath.phones[1]).toMatchObject({ label: "", role: "coda" });
        expect(searchLibrary([phraseWith(confirmAll(unnamedBreath))], "br")).toHaveLength(0);
        expect(labelInterval(breath, "a", "a").phones[1].role).toBe("nucleus");
        expect(d.phones[1]).toMatchObject({
            label: "a",
            role: "nucleus",
        });
    });
    it("updates and removes explicit transitions with manual provenance", () => {
        const d = fixture().document!;
        const updated = updateTransition(d, "tr1", { boundary_sec: 0.48 });
        expect(updated.transitions[0]).toMatchObject({
            boundary_sec: 0.48,
            provenance: "manual",
            review_state: "needs_review",
        });
        expect(updated.review_state).toBe("needs_review");
        const removed = removeTransition(d, "tr1");
        expect(removed.transitions).toHaveLength(0);
        expect(removed.review_state).toBe("needs_review");
    });
});

describe("v1 wire normalization", () => {
    it("restores empty optional arrays omitted by the v1 serializer", () => {
        const raw = {
            schema_version: 1,
            phrase_id: "p1",
            wav_rel_path: "p1.wav",
            content_sha256: "0".repeat(64),
            sample_rate: 44100,
            duration_sec: 1,
            language: "ja",
            phones: [],
            syllables: [
                {
                    id: "s1",
                    reading: "a",
                    start_sec: 0,
                    end_sec: 1,
                    phone_ids: [],
                },
            ],
        } as unknown as PhraseMarks;
        const normalized = normalizePhraseMarks(raw);
        expect(normalized.review_state).toBe("auto_draft");
        expect(normalized.syllables[0].stable_vowel_regions_sec).toEqual([]);
        expect(normalized.syllables[0].review_state).toBe("auto_draft");
        expect(normalized.transitions).toEqual([]);
        expect(normalized.tags).toEqual([]);
        const library = normalizeLibrary({
            directory: "/bank",
            manifest: null,
            library_revision: undefined as unknown as string,
            files: [
                {
                    index: {
                        phrase_id: "p1",
                        wav_rel_path: "p1.wav",
                        marks_rel_path: "p1.marks.json",
                        content_sha256: "0".repeat(64),
                        duration_sec: 1,
                    } as unknown as Phrase["index"],
                    wav_path: "/bank/p1.wav",
                    document: raw,
                },
            ],
            errors: undefined as unknown as string[],
        });
        expect(library.library_revision).toBe("");
        expect(library.files[0].index.review_state).toBe("auto_draft");
        expect(library.files[0].index.tags).toEqual([]);
        expect(library.errors).toEqual([]);
        expect(library.files[0].document?.tags).toEqual([]);
    });
});
