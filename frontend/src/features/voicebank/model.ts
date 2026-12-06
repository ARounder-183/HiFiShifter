import type { MessageKey } from "../../i18n/messages";

export type ReviewState = "draft" | "confirmed" | "review" | "disabled";
export interface Phone {
    id: string;
    label: string;
    role: "onset" | "nucleus" | "coda" | "breath";
    start: number;
    end: number;
    tags: string[];
    review: ReviewState;
}
export interface Syllable {
    id: string;
    label: string;
    phones: string[];
    vowelAnchor: number;
    stableStart?: number;
    stableEnd?: number;
    pitch?: number | null;
    tags: string[];
    review: ReviewState;
}
export interface Marks {
    version: 1;
    revision: number;
    duration: number;
    text: string;
    language: string;
    source: "manual" | "automatic";
    review: ReviewState;
    tags: string[];
    phones: Phone[];
    syllables: Syllable[];
    automatic?: { phones: Phone[]; syllables: Syllable[] };
    warnings?: string[];
}
export interface Phrase {
    relative: string;
    path: string;
    document: Marks | null;
}
export interface Library {
    directory: string;
    files: Phrase[];
    errors: string[];
}
export interface Part {
    path: string;
    start: number;
    end: number;
    offset: number;
    fadeIn: number;
    fadeOut: number;
}
export interface Candidate {
    id: string;
    label: string;
    kind:
        | "natural"
        | "transition"
        | "phrase"
        | "same-vowel"
        | "similar-vowel"
        | "other-vowel"
        | "consonant"
        | "vowel"
        | "joined";
    phrase: Phrase;
    context: string;
    previous?: string;
    next?: string;
    tags: string[];
    review: ReviewState;
    start: number;
    end: number;
    anchor: number;
    pitch?: number | null;
    parts: Part[];
    donor?: { file: string; label: string };
    component?: "consonant" | "vowel";
    vowelHandles?: { before: number; after: number };
    composition?: { consonant: Candidate; vowel: string; consonantFirst: boolean };
    join?: { leftFile: string; rightFile: string };
}
export const reviewLabels: Record<ReviewState, MessageKey> = {
    draft: "vb_review_draft",
    confirmed: "vb_confirmed",
    review: "vb_review_pending",
    disabled: "vb_disabled",
};
export const kindLabels: Record<Candidate["kind"], MessageKey> = {
    natural: "vb_candidate_single",
    transition: "vb_candidate_transition",
    phrase: "vb_candidate_phrase",
    "same-vowel": "vb_candidate_same_vowel",
    "similar-vowel": "vb_candidate_similar_vowel",
    "other-vowel": "vb_candidate_other_vowel",
    consonant: "vb_candidate_consonant",
    vowel: "vb_candidate_vowel",
    joined: "vb_candidate_joined",
};
const normalize = (s: string) => s.toLowerCase().normalize("NFKC");
export function queryParts(query: string) {
    const tags = [...query.matchAll(/#([^\s#]+)/g)].map((m) => normalize(m[1]));
    return { tags, sound: normalize(query.replace(/#[^\s#]+/g, "").replace(/[\s'-]/g, "")) };
}
export function syllablePhones(doc: Marks, s: Syllable) {
    return s.phones.map((id) => doc.phones.find((p) => p.id === id)).filter((p): p is Phone => !!p);
}
export function tagsFor(doc: Marks, s: Syllable[]) {
    return [
        ...new Set([
            ...doc.tags,
            ...s.flatMap((x) => [...x.tags, ...syllablePhones(doc, x).flatMap((p) => p.tags)]),
        ]),
    ];
}
function usable(doc: Marks, s: Syllable[]) {
    return (
        doc.review !== "disabled" &&
        s.every(
            (x) =>
                x.review !== "disabled" &&
                syllablePhones(doc, x).every((p) => p.review !== "disabled"),
        )
    );
}
function candidate(
    phrase: Phrase,
    ss: Syllable[],
    start: number,
    end: number,
    anchor: number,
    label: string,
    kind: Candidate["kind"],
): Candidate {
    const doc = phrase.document!;
    const first = doc.syllables.indexOf(ss[0]);
    return {
        id: `${phrase.relative}:${ss.map((s) => s.id).join(":")}:${kind}`,
        label,
        kind,
        phrase,
        context: ss.map((s) => s.label).join(" "),
        previous: doc.syllables[first - 1]?.label,
        next: doc.syllables[first + ss.length]?.label,
        tags: tagsFor(doc, ss),
        review:
            ss.every((s) => s.review === "confirmed") && doc.review === "confirmed"
                ? "confirmed"
                : "draft",
        start,
        end,
        anchor,
        pitch: ss[0].pitch,
        parts: [
            {
                path: phrase.path,
                start,
                end,
                offset: start - anchor,
                fadeIn: 0.003,
                fadeOut: 0.005,
            },
        ],
    };
}

const BOUNDARY_EPSILON = 1e-6;

/** Use the consonant recording's adjacent vowel for the overlap, keeping the consonant's timing. */
function spliceComponents(consonant: Candidate, vowel: Candidate, consonantFirst: boolean): Part[] {
    const c = consonant.parts[0];
    const v = vowel.parts[0];
    const [first, second] = consonantFirst ? [c, v] : [v, c];
    if (first.path === second.path && Math.abs(first.end - second.start) <= BOUNDARY_EPSILON) {
        return [
            {
                ...first,
                end: second.end,
                offset: first.start - vowel.anchor,
                fadeOut: second.fadeOut,
            },
        ];
    }

    const consonantLength = c.end - c.start;
    const vowelLength = v.end - v.start;
    const handle = consonantFirst ? consonant.vowelHandles?.after : consonant.vowelHandles?.before;
    const overlap = Math.min(0.012, handle ?? 0, consonantLength, vowelLength / 4);
    const fade = overlap || Math.min(0.003, consonantLength / 4, vowelLength / 4);
    // Both offsets are relative to the replacement vowel's anchor.
    return consonantFirst
        ? [
              { ...c, end: c.end + overlap, offset: v.offset - consonantLength, fadeOut: fade },
              { ...v, fadeIn: fade },
          ]
        : [
              { ...v, fadeOut: fade },
              {
                  ...c,
                  start: c.start - overlap,
                  offset: v.offset + vowelLength - overlap,
                  fadeIn: fade,
              },
          ];
}

function joinComponents(left: Candidate, right: Candidate): Candidate | undefined {
    if (!left.component || !right.component || left.component === right.component) return;
    const consonantFirst = left.component === "consonant";
    const vowel = consonantFirst ? right : left;
    const parts = spliceComponents(consonantFirst ? left : right, vowel, consonantFirst);
    const continuous = parts.length === 1;
    return {
        ...vowel,
        id: `${left.id}+${right.id}`,
        label: left.label + right.label,
        kind: "joined",
        component: undefined,
        context:
            continuous && left.context === right.context
                ? left.context
                : `${left.context} → ${right.context}`,
        previous: left.previous,
        next: right.next,
        start: continuous ? parts[0].start : vowel.start,
        end: continuous ? parts[0].end : vowel.end,
        review: left.review === right.review ? left.review : "draft",
        tags: [...new Set([...left.tags, ...right.tags])],
        parts,
        join: { leftFile: left.phrase.relative, rightFile: right.phrase.relative },
    };
}

function phonemeCandidate(
    phrase: Phrase,
    s: Syllable,
    phones: Phone[],
    kind: "consonant" | "vowel",
): Candidate {
    const start = phones[0].start;
    const end = phones.at(-1)!.end;
    const anchor = kind === "vowel" ? Math.max(start, Math.min(end, s.vowelAnchor)) : start;
    const c = candidate(phrase, [s], start, end, anchor, phones.map((p) => p.label).join(""), kind);
    c.id += `:${phones.map((p) => p.id).join(":")}`;
    c.component = kind;
    if (kind === "consonant") {
        c.pitch = null;
        const doc = phrase.document!;
        const before = doc.phones[doc.phones.indexOf(phones[0]) - 1];
        const after = doc.phones[doc.phones.indexOf(phones.at(-1)!) + 1];
        const handleLength = (p: Phone | undefined, boundary: number | undefined) => {
            if (
                !p ||
                p.role !== "nucleus" ||
                !p.label.trim() ||
                p.review === "disabled" ||
                boundary === undefined ||
                Math.abs(boundary) > BOUNDARY_EPSILON
            )
                return 0;
            const owner = doc.syllables.find((syllable) => syllable.phones.includes(p.id));
            return owner && owner.review !== "disabled" ? p.end - p.start : 0;
        };
        c.vowelHandles = {
            before: handleLength(before, before && start - before.end),
            after: handleLength(after, after && after.start - end),
        };
    }
    return c;
}

/** Search structural phones, never character offsets in a filename. No audio is decoded here. */
export function searchLibrary(
    files: Phrase[],
    query: string,
    {
        pitch,
        combinationsOnly = false,
        left,
    }: { pitch?: number; combinationsOnly?: boolean; left?: Candidate } = {},
): Candidate[] {
    const parsed = queryParts(query);
    const sound = left ? parsed.sound.replace(/^\*/, "") : parsed.sound;
    const tags = parsed.tags;
    const firstComponent = left?.composition?.consonant ?? left;
    const results: Candidate[] = [];
    const vowels: Array<{ phrase: Phrase; s: Syllable; ps: Phone[] }> = [];
    const onsets: typeof vowels = [];
    const pitchDistance = (value: number | null | undefined) =>
        pitch === undefined ? 0 : value == null ? 128 : Math.abs(value - pitch);
    for (const phrase of files) {
        const doc = phrase.document;
        if (!doc || doc.review === "disabled") continue;
        const syllables = doc.syllables;
        for (let i = 0; i < syllables.length; i++) {
            const s = syllables[i],
                ps = syllablePhones(doc, s);
            if (!ps.length || !usable(doc, [s])) continue;
            for (const p of ps.filter((p) => p.role === "breath" && p.label.trim())) {
                if (sound && !["br", "breath", "呼吸", "换气", normalize(p.label)].includes(sound))
                    continue;
                const breath = candidate(
                    phrase,
                    [s],
                    p.start,
                    p.end,
                    p.start,
                    p.label || "br",
                    "natural",
                );
                breath.id += `:breath:${p.id}`;
                breath.pitch = null;
                results.push(breath);
            }
            if (ps.some((p) => !p.label.trim())) continue;
            const v = ps.find((p) => p.role === "nucleus");
            if (v) vowels.push({ phrase, s, ps });
            if (ps.some((p) => p.role === "onset")) onsets.push({ phrase, s, ps });
            if ((!sound || normalize(s.label) === sound) && !ps.every((p) => p.role === "breath")) {
                const natural = candidate(
                    phrase,
                    [s],
                    ps[0].start,
                    ps.at(-1)!.end,
                    s.vowelAnchor,
                    s.label,
                    "natural",
                );
                if (ps.length === 1 && v) natural.component = "vowel";
                const onset = ps.filter((p) => p.role === "onset");
                if (v && onset.length && ps[0] === onset[0]) {
                    natural.composition = {
                        consonant: phonemeCandidate(phrase, s, onset, "consonant"),
                        vowel: v.label,
                        consonantFirst: true,
                    };
                }
                results.push(natural);
            }
            if (sound || left) {
                for (const p of ps) {
                    if (p.role === "breath" || (sound && normalize(p.label) !== sound)) continue;
                    if (p === v && ps.length === 1 && (!sound || normalize(s.label) === sound))
                        continue;
                    const kind = p.role === "nucleus" ? "vowel" : "consonant";
                    if (firstComponent?.component === kind) continue;
                    results.push(phonemeCandidate(phrase, s, [p], kind));
                }
            }
            const next = syllables[i + 1];
            const tailVowel = ps.at(-1);
            if (next && usable(doc, [s, next]) && tailVowel?.role === "nucleus") {
                const onset = syllablePhones(doc, next).filter((p) => p.role === "onset");
                if (
                    onset.length &&
                    onset[0].start - tailVowel.end < 0.08 &&
                    normalize(tailVowel.label + onset.map((p) => p.label).join("")) === sound
                ) {
                    const start = Math.max(
                        tailVowel.start,
                        Math.min(
                            s.stableEnd ??
                                tailVowel.start + (tailVowel.end - tailVowel.start) * 0.65,
                            tailVowel.end - 0.01,
                        ),
                    );
                    const transition = candidate(
                        phrase,
                        [s, next],
                        start,
                        onset.at(-1)!.end,
                        start,
                        sound,
                        "transition",
                    );
                    transition.composition = {
                        consonant: phonemeCandidate(phrase, next, onset, "consonant"),
                        vowel: tailVowel.label,
                        consonantFirst: false,
                    };
                    results.push(transition);
                }
            }
            if (sound) {
                let text = normalize(s.label);
                for (let j = i + 1; j < syllables.length && text.length < sound.length; j++) {
                    text += normalize(syllables[j].label);
                    if (text === sound && usable(doc, syllables.slice(i, j + 1))) {
                        const tail = syllablePhones(doc, syllables[j]);
                        results.push(
                            candidate(
                                phrase,
                                syllables.slice(i, j + 1),
                                ps[0].start,
                                tail.at(-1)!.end,
                                s.vowelAnchor,
                                sound,
                                "phrase",
                            ),
                        );
                    }
                }
            }
        }
    }
    // Consonants retain their vowel context; prefer natural CVs, then same/similar/other vowels.
    const cv = sound.match(/^([^aeiou]+)([aeiou])$/);
    if (cv && !left) {
        const targets = vowels.filter((x) =>
            x.ps.some((p) => p.role === "nucleus" && normalize(p.label) === cv[2]),
        );
        const donors = onsets.filter(
            (x) =>
                normalize(
                    x.ps
                        .filter((p) => p.role === "onset")
                        .map((p) => p.label)
                        .join(""),
                ) === cv[1],
        );
        // Bound synthesis work even for large libraries; acoustic ranking chooses useful targets first.
        targets.sort((a, b) => pitchDistance(a.s.pitch) - pitchDistance(b.s.pitch));
        for (const t of targets.slice(0, 100)) {
            if (normalize(t.s.label) === sound) continue;
            const ranked = donors
                .filter((d) => d.s.id !== t.s.id || d.phrase.path !== t.phrase.path)
                .map((d) => {
                    const v = normalize(d.ps.find((p) => p.role === "nucleus")?.label ?? "");
                    const rank =
                        v === cv[2]
                            ? 1
                            : v &&
                                ["ae", "ei", "ou"].some(
                                    (pair) => pair.includes(v) && pair.includes(cv[2]),
                                )
                              ? 2
                              : 3;
                    return { d, rank };
                })
                .sort(
                    (a, b) =>
                        a.rank - b.rank ||
                        Number(b.d.phrase.path === t.phrase.path) -
                            Number(a.d.phrase.path === t.phrase.path),
                );
            for (const { d, rank } of ranked.slice(0, 3)) {
                const onset = d.ps.filter((p) => p.role === "onset"),
                    v = t.ps.find((p) => p.role === "nucleus" && normalize(p.label) === cv[2])!;
                const kind = (["same-vowel", "similar-vowel", "other-vowel"] as const)[rank - 1];
                const c = candidate(
                    t.phrase,
                    [t.s],
                    v.start,
                    v.end,
                    Math.max(v.start, Math.min(v.end, t.s.vowelAnchor)),
                    sound,
                    kind,
                );
                const consonant = phonemeCandidate(d.phrase, d.s, onset, "consonant");
                c.id += `:${d.phrase.relative}:${d.s.id}`;
                c.donor = { file: d.phrase.relative, label: d.s.label };
                c.composition = {
                    consonant,
                    vowel: v.label,
                    consonantFirst: true,
                };
                c.tags = [...new Set([...c.tags, ...tagsFor(d.phrase.document!, [d.s])])];
                c.parts = spliceComponents(consonant, c, true);
                results.push(c);
            }
        }
    }
    const tiers: Record<Candidate["kind"], number> = {
        natural: 0,
        transition: 0,
        phrase: 0,
        "same-vowel": 1,
        "similar-vowel": 2,
        "other-vowel": 3,
        consonant: 0,
        vowel: 0,
        joined: 0,
    };
    results.sort(
        (a, b) =>
            tiers[a.kind] - tiers[b.kind] ||
            pitchDistance(a.pitch) - pitchDistance(b.pitch) ||
            Number(b.review === "confirmed") - Number(a.review === "confirmed") ||
            a.id.localeCompare(b.id),
    );
    const candidates = firstComponent
        ? results
              .flatMap(
                  (right) =>
                      (left?.composition?.consonantFirst === false
                          ? joinComponents(right, firstComponent)
                          : joinComponents(firstComponent, right)) ?? [],
              )
              .sort((a, b) => a.parts.length - b.parts.length)
        : combinationsOnly
          ? results.filter((c) => c.donor)
          : results;
    return candidates
        .filter((c) => tags.every((t) => c.tags.some((tag) => normalize(tag) === t)))
        .slice(0, 500);
}

/** A split vowel still has one continuous editable vowel range. */
export function vowelRange(doc: Marks, s: Syllable): [number, number] {
    const phones = syllablePhones(doc, s);
    const vowels = phones.filter((p) => p.role === "nucleus");
    const range = vowels.length ? vowels : phones;
    return [range[0]?.start ?? 0, range.at(-1)?.end ?? doc.duration];
}

export function constrainSyllableTiming(doc: Marks, s: Syllable) {
    const [start, end] = vowelRange(doc, s);
    s.vowelAnchor = Math.max(start, Math.min(end, s.vowelAnchor));
    if (s.stableStart !== undefined) s.stableStart = Math.max(start, Math.min(end, s.stableStart));
    if (s.stableEnd !== undefined)
        s.stableEnd = Math.max(s.stableStart ?? start, Math.min(end, s.stableEnd));
}

/** Move an interval atomically so shared edges cannot change its duration. */
export function moveInterval(doc: Marks, ids: string[], delta: number): Marks {
    const selected = new Set(ids);
    const firstIndex = doc.phones.findIndex((p) => selected.has(p.id));
    let lastIndex = -1;
    for (let i = doc.phones.length - 1; i >= 0; i -= 1) {
        if (selected.has(doc.phones[i].id)) {
            lastIndex = i;
            break;
        }
    }
    if (firstIndex < 0 || !Number.isFinite(delta)) return doc;
    const first = doc.phones[firstIndex],
        last = doc.phones[lastIndex];
    const previous = doc.phones[firstIndex - 1],
        following = doc.phones[lastIndex + 1];
    const sharedStart = previous && Math.abs(previous.end - first.start) < 1e-5;
    const sharedEnd = following && Math.abs(following.start - last.end) < 1e-5;
    const min = previous ? (sharedStart ? previous.start + 0.005 : previous.end) : 0;
    const max = following ? (sharedEnd ? following.end - 0.005 : following.start) : doc.duration;
    const offset = Math.max(min - first.start, Math.min(max - last.end, delta));
    if (Math.abs(offset) < 1e-8) return doc;
    const next = structuredClone(doc);
    for (const p of next.phones) {
        if (selected.has(p.id)) {
            p.start += offset;
            p.end += offset;
            p.review = "review";
        }
    }
    if (sharedStart) next.phones[firstIndex - 1].end = first.start + offset;
    if (sharedEnd) next.phones[lastIndex + 1].start = last.end + offset;
    for (const s of next.syllables) {
        const affected =
            s.phones.some((id) => selected.has(id)) ||
            (sharedStart && s.phones.includes(previous.id)) ||
            (sharedEnd && s.phones.includes(following.id));
        if (!affected) continue;
        const all = s.phones.every((id) => selected.has(id));
        const anchorPhone = doc.phones.find(
            (p) =>
                selected.has(p.id) &&
                s.phones.includes(p.id) &&
                s.vowelAnchor >= p.start &&
                s.vowelAnchor <= p.end,
        );
        if (all || anchorPhone) s.vowelAnchor += offset;
        if (all) {
            if (s.stableStart !== undefined) s.stableStart += offset;
            if (s.stableEnd !== undefined) s.stableEnd += offset;
        }
        constrainSyllableTiming(next, s);
        s.review = "review";
    }
    next.source = "manual";
    next.review = "review";
    return next;
}

/** Shared phone boundaries move together; existing vowel timing is preserved. */
export function moveBoundary(
    doc: Marks,
    index: number,
    edge: "start" | "end",
    time: number,
): Marks {
    if (!doc.phones[index] || !Number.isFinite(time)) return doc;
    const next = structuredClone(doc),
        p = next.phones[index];
    const other = next.phones[index + (edge === "start" ? -1 : 1)];
    const shared = other && Math.abs(p[edge] - other[edge === "start" ? "end" : "start"]) < 1e-5;
    const min =
        edge === "start" ? (shared ? other.start + 0.005 : (other?.end ?? 0)) : p.start + 0.005;
    const max =
        edge === "end"
            ? shared
                ? other.end - 0.005
                : (other?.start ?? doc.duration)
            : p.end - 0.005;
    p[edge] = Math.max(min, Math.min(max, time));
    if (Math.abs(p[edge] - doc.phones[index][edge]) < 1e-8) return doc;
    if (shared) other[edge === "start" ? "end" : "start"] = p[edge];
    for (const s of next.syllables) {
        if (s.phones.includes(p.id) || (shared && s.phones.includes(other.id))) {
            constrainSyllableTiming(next, s);
            s.review = "review";
        }
    }
    next.source = "manual";
    next.review = "review";
    return next;
}

export function noteName(pitch: number) {
    const n = Math.round(pitch);
    return `${["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"][((n % 12) + 12) % 12]}${Math.floor(n / 12) - 1}`;
}
