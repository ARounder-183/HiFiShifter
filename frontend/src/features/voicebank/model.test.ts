import { describe, expect, it } from "vitest";
import { completeTimeline, labelInterval, removeBoundary, splitBoundary } from "./edit";
import { moveBoundary, searchLibrary, type Marks, type Phrase } from "./model";

export function fixture(): Phrase {
    const phones = [
        { id: "k", label: "k", role: "onset", start: 0, end: 0.1 },
        { id: "a", label: "a", role: "nucleus", start: 0.1, end: 0.5 },
        { id: "t", label: "t", role: "onset", start: 0.5, end: 0.6 },
        { id: "a2", label: "a", role: "nucleus", start: 0.6, end: 1 },
    ].map((p) => ({ ...p, tags: [], review: "confirmed" }));
    return {
        relative: "kata.wav",
        path: "/kata.wav",
        document: {
            version: 1,
            revision: 0,
            duration: 1,
            text: "kata",
            language: "ja-romaji",
            source: "automatic",
            review: "confirmed",
            tags: ["soft"],
            phones,
            syllables: [
                {
                    id: "ka",
                    label: "ka",
                    phones: ["k", "a"],
                    vowelAnchor: 0.1,
                    pitch: 60,
                    tags: [],
                    review: "confirmed",
                },
                {
                    id: "ta",
                    label: "ta",
                    phones: ["t", "a2"],
                    vowelAnchor: 0.6,
                    pitch: 64,
                    tags: [],
                    review: "confirmed",
                },
            ],
        } as Marks,
    };
}
describe("structural voicebank search", () => {
    it("finds real CV, cross-syllable VC and continuous spans with source seconds", () => {
        const f = fixture();
        const cv = searchLibrary([f], "ka")[0];
        expect(cv.kind).toBe("natural");
        expect(cv).toMatchObject({ context: "ka", next: "ta" });
        expect(searchLibrary([f], "ta")[0]).toMatchObject({ context: "ta", previous: "ka" });
        expect(cv.parts[0]).toMatchObject({ start: 0, end: 0.5, offset: -0.1 });
        const vc = searchLibrary([f], "at")[0];
        expect(vc.kind).toBe("transition");
        expect(vc.end).toBe(0.6);
        expect(vc.start).toBeGreaterThan(0.1);
        expect(searchLibrary([f], "kata")[0]).toMatchObject({ kind: "phrase", start: 0, end: 1 });
        expect(searchLibrary([f], "kat")).toHaveLength(0);
    });
    it("filters tags and disabled ranges; file names are never phonetic matches", () => {
        const f = fixture();
        expect(searchLibrary([f], "ka #soft").length).toBeGreaterThan(0);
        expect(searchLibrary([f], "ka #bright")).toHaveLength(0);
        f.document!.syllables[0].review = "disabled";
        expect(searchLibrary([f], "ka")).toHaveLength(0);
        expect(searchLibrary([f], "at")).toHaveLength(0);
    });
    it("labels fallback provenance and overlaps its consonant/vowel fades", () => {
        const f = fixture(),
            other = fixture();
        other.path = "/ki.wav";
        other.relative = "ki.wav";
        other.document!.syllables[0].label = "ki";
        other.document!.phones[1].label = "i";
        f.document!.phones[0].label = "g";
        f.document!.syllables[0].label = "ga";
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
        other.relative = "other.wav";
        other.path = "/other.wav";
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
        expect([a.path, b.path]).toEqual([f.path, other.path]);
        expect(a.end).toBeCloseTo(0.112);
        expect(b.start).toBe(0.1);
        expect(a.offset + 0.1).toBeCloseTo(b.offset);
        expect(a.offset + a.end - a.start - b.offset).toBeCloseTo(a.fadeOut);
        expect(b.fadeIn).toBe(a.fadeOut);

        const vc = searchLibrary([other], "*a", { left: at })[0];
        const [vowel, consonant] = vc.parts;
        expect(consonant.path).toBe(f.path);
        expect(consonant.start + consonant.fadeIn).toBeCloseTo(0.5);
        expect(consonant.offset + consonant.fadeIn).toBeCloseTo(
            vowel.offset + vowel.end - vowel.start,
        );
        expect(vowel.fadeOut).toBe(0.012);
    });
    it("keeps a consonant separate from the replacement vowel if the donor has a gap", () => {
        const donor = fixture(),
            target = fixture();
        donor.document!.phones[1].start = 0.12;
        donor.document!.syllables[0].vowelAnchor = 0.12;
        target.relative = "replacement.wav";
        target.path = "/replacement.wav";
        const [ka] = searchLibrary([donor], "ka");
        const [c, v] = searchLibrary([target], "*a", { left: ka })[0].parts;
        expect(c.end).toBe(0.1);
        expect(c.offset + c.end - c.start).toBeCloseTo(v.offset);
    });
    it("prioritizes the desired pitch within the same match tier without changing the source", () => {
        const f = fixture(),
            g = fixture(),
            unknown = fixture();
        g.relative = "other.wav";
        g.document!.syllables[0].pitch = 72;
        unknown.relative = "first.wav";
        unknown.document!.syllables[0].pitch = null;
        const [c, second, third] = searchLibrary([f, g, unknown], "ka", { pitch: 72 });
        expect(c.phrase.relative).toBe("other.wav");
        expect(second.phrase.relative).toBe("kata.wav");
        expect(third.pitch).toBeNull();
        expect(c.parts[0].end).toBe(0.5);
    });
});
describe("annotation invariants", () => {
    it("moves shared boundary together and clamps anchors", () => {
        const d = fixture().document!,
            n = moveBoundary(d, 0, "end", 0.3);
        expect(n.phones[0].end).toBe(0.3);
        expect(n.phones[1].start).toBe(0.3);
        expect(n.syllables[0].vowelAnchor).toBeGreaterThanOrEqual(0);
        expect(d.phones[0].end).toBe(0.1);
    });
    it("splits into two names copied from the original and requests left-hand focus", () => {
        const d = fixture().document!;
        const split = splitBoundary(d, 0.3)!;
        expect(split.id).toBe("a");
        expect(split.document.phones).toHaveLength(5);
        expect(split.document.phones.slice(1, 3).map((p) => p.label)).toEqual(["a", "a"]);
        expect(split.document.phones[1].end).toBe(0.3);
        expect(split.document.phones[2].start).toBe(0.3);
        expect(split.document.syllables[0].phones).toHaveLength(3);
        expect(d.phones).toHaveLength(4);
        expect(splitBoundary(d, 0)).toBeNull();
        expect(splitBoundary(d, 0.1)).toBeNull();
    });
    it("deleting a line merges across syllables, clears the name and keeps anchors valid", () => {
        const d = fixture().document!;
        const merged = removeBoundary(d, "t")!;
        expect(merged.id).toBe("a");
        expect(merged.document.phones[1]).toMatchObject({ label: "", start: 0.1, end: 0.6 });
        expect(merged.document.syllables[1].phones).toEqual(["a2"]);
        expect(merged.document.syllables[1].vowelAnchor).toBeGreaterThanOrEqual(0.6);
        expect(merged.document.syllables.flatMap((s) => s.phones).sort()).toEqual(
            merged.document.phones.map((p) => p.id).sort(),
        );
        expect(removeBoundary(d, "k")).toBeNull();
        const withoutLast = removeBoundary(merged.document, "a2")!;
        expect(withoutLast.document.syllables).toHaveLength(1);
        expect(withoutLast.document.phones.at(-1)?.end).toBe(1);
    });
    it("keeps stable timing when a vowel is split or a neighbouring line moves", () => {
        const d = fixture().document!;
        d.syllables[0].vowelAnchor = 0.4;
        d.syllables[0].stableStart = 0.2;
        d.syllables[0].stableEnd = 0.45;
        const split = splitBoundary(d, 0.3)!;
        expect(split.document.syllables[0]).toMatchObject({
            vowelAnchor: 0.4,
            stableStart: 0.2,
            stableEnd: 0.45,
        });
        const moved = moveBoundary(split.document, 2, "start", 0.35);
        expect(moved.syllables[0].vowelAnchor).toBe(0.4);
        expect(moved.phones[1].end).toBe(moved.phones[2].start);
        const clamped = moveBoundary(d, 1, "start", 0.9);
        expect(clamped.phones[1].start).toBeLessThan(clamped.phones[1].end);
        expect(clamped.phones[0].end).toBe(clamped.phones[1].start);
    });
    it("fills silence gaps so every visible interval can be named or marked as breath", () => {
        const d = fixture().document!;
        d.phones[0].start = 0.03;
        d.phones[1].end = 0.45;
        d.phones[3].end = 0.9;
        const full = completeTimeline(d);
        expect(full.phones[0].start).toBe(0);
        expect(full.phones.at(-1)?.end).toBe(1);
        expect(full.phones).toHaveLength(7);
        for (let i = 1; i < full.phones.length; i++)
            expect(full.phones[i].start).toBe(full.phones[i - 1].end);
        const br = labelInterval(full, full.phones[0].id, "br", "breath");
        const results = searchLibrary([{ ...fixture(), document: br }], "br");
        expect(results).toHaveLength(1);
        expect(results[0]).toMatchObject({ label: "br", start: 0, end: 0.03, pitch: null });
        expect(completeTimeline(full)).toBe(full);
    });
    it("updates search names after direct edits and excludes unnamed merged spans", () => {
        const d = fixture().document!;
        const renamed = labelInterval(d, "a", "i");
        expect(searchLibrary([{ ...fixture(), document: renamed }], "ki")[0]).toMatchObject({
            label: "ki",
        });
        const merged = removeBoundary(d, "a")!;
        expect(searchLibrary([{ ...fixture(), document: merged.document }], "ka")).toHaveLength(0);
        const breath = labelInterval(d, "a", "br");
        expect(breath.phones[1].role).toBe("breath");
        const unnamedBreath = removeBoundary(breath, "t")!.document;
        expect(unnamedBreath.phones[1]).toMatchObject({ label: "", role: "coda" });
        expect(searchLibrary([{ ...fixture(), document: unnamedBreath }], "br")).toHaveLength(0);
        expect(labelInterval(breath, "a", "a").phones[1].role).toBe("nucleus");
        expect(d.phones[1]).toMatchObject({
            label: "a",
            role: "nucleus",
        });
    });
});
