import type { MessageKey } from "../../i18n/messages";

export type ReviewState = "auto_draft" | "needs_review" | "confirmed" | "disabled";
export type MarkProvenance = "auto" | "manual";
export type PhoneRole = "onset" | "nucleus" | "coda" | "silence" | "breath";
export type TransitionKind = "cross_syllable_vc" | "intra_syllable_vc" | "vv";

export interface PhoneSegment {
    id: string;
    label: string;
    start_sec: number;
    end_sec: number;
    role: PhoneRole;
    provenance?: MarkProvenance;
    confidence?: number | null;
}
export interface SyllableSegment {
    id: string;
    reading: string;
    start_sec: number;
    end_sec: number;
    phone_ids: string[];
    vowel_onset_sec?: number | null;
    stable_vowel_regions_sec: [number, number][];
    f0_median_midi?: number | null;
    review_state: ReviewState;
    provenance?: MarkProvenance;
}
export interface TransitionSegment {
    id: string;
    reading: string;
    kind: TransitionKind;
    from_syllable_id: string;
    to_syllable_id?: string | null;
    start_sec: number;
    boundary_sec: number;
    end_sec: number;
    review_state: ReviewState;
    provenance?: MarkProvenance;
}
export type TagScope =
    | { kind: "phrase" }
    | { kind: "syllable"; syllable_id: string }
    | { kind: "span"; start_sec: number; end_sec: number };
export interface ScopedTag {
    tag: string;
    scope: TagScope;
    provenance?: MarkProvenance;
}
export interface PhraseMarks {
    schema_version: 1;
    phrase_id: string;
    wav_rel_path: string;
    content_sha256: string;
    sample_rate: number;
    duration_sec: number;
    language: string;
    lyric?: string | null;
    review_state: ReviewState;
    phones: PhoneSegment[];
    syllables: SyllableSegment[];
    transitions: TransitionSegment[];
    tags: ScopedTag[];
}
export interface PhraseIndexEntry {
    phrase_id: string;
    wav_rel_path: string;
    marks_rel_path: string;
    content_sha256: string;
    duration_sec: number;
    lyric_summary?: string | null;
    review_state: ReviewState;
    tags: string[];
}
export interface VoicebankManifest {
    schema_version: 1;
    library_id: string;
    name: string;
    singer?: string | null;
    default_language: string;
    aligner_revision?: string | null;
    phrases: PhraseIndexEntry[];
}
export interface Phrase {
    index: PhraseIndexEntry;
    /** Absolute path used for audio decoding and timeline placement. */
    wav_path: string;
    document: PhraseMarks | null;
    error?: string | null;
}
export interface Library {
    directory: string;
    manifest: VoicebankManifest | null;
    manifest_path?: string | null;
    library_revision: string;
    files: Phrase[];
    errors: string[];
}

export function normalizePhraseMarks(input: PhraseMarks): PhraseMarks {
    return {
        ...input,
        review_state: input.review_state ?? "auto_draft",
        phones: (input.phones ?? []).map((phone) => ({
            ...phone,
            label: phone.label ?? "",
            provenance: phone.provenance ?? "auto",
        })),
        syllables: (input.syllables ?? []).map((syllable) => ({
            ...syllable,
            reading: syllable.reading ?? "",
            phone_ids: syllable.phone_ids ?? [],
            stable_vowel_regions_sec: (syllable.stable_vowel_regions_sec ?? []).map(
                ([start, end]) => [start, end] as [number, number],
            ),
            review_state: syllable.review_state ?? "auto_draft",
            provenance: syllable.provenance ?? "auto",
        })),
        transitions: (input.transitions ?? []).map((transition) => ({
            ...transition,
            review_state: transition.review_state ?? "auto_draft",
            provenance: transition.provenance ?? "auto",
        })),
        tags: (input.tags ?? []).map((tag) => ({
            ...tag,
            provenance: tag.provenance ?? "auto",
        })),
    };
}
export function normalizeManifest(input: VoicebankManifest): VoicebankManifest {
    return {
        ...input,
        phrases: (input.phrases ?? []).map((entry) => ({
            ...entry,
            review_state: entry.review_state ?? "auto_draft",
            tags: entry.tags ?? [],
        })),
    };
}
export function normalizeIndexEntry(input: PhraseIndexEntry): PhraseIndexEntry {
    return {
        ...input,
        review_state: input.review_state ?? "auto_draft",
        tags: input.tags ?? [],
    };
}
/** v1 marks omit empty optional arrays on the wire; restore the editor's array invariants. */
export function normalizeLibrary(input: Library): Library {
    return {
        ...input,
        manifest: input.manifest ? normalizeManifest(input.manifest) : null,
        library_revision: input.library_revision ?? "",
        files: (input.files ?? []).map((file) => ({
            ...file,
            index: normalizeIndexEntry(file.index),
            document: file.document ? normalizePhraseMarks(file.document) : null,
        })),
        errors: input.errors ?? [],
    };
}
export interface Part {
    path: string;
    start: number;
    end: number;
    offset: number;
    fadeIn: number;
    fadeOut: number;
}
export type CandidateKind =
    | "natural"
    | "transition"
    | "phrase"
    | "same-vowel"
    | "similar-vowel"
    | "other-vowel"
    | "consonant"
    | "vowel"
    | "joined";
export interface Candidate {
    id: string;
    label: string;
    kind: CandidateKind;
    phrase: Phrase;
    context: string;
    previous?: string;
    next?: string;
    tags: string[];
    review_state: ReviewState;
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

export type MarkSelectionKind = "phone" | "syllable" | "transition";
export interface MarkSelection {
    kind: MarkSelectionKind;
    id: string;
}
export function selectionKey(kind: MarkSelectionKind, id: string): string {
    return `${kind}:${id}`;
}
export function parseSelection(value: string | null | undefined): MarkSelection | null {
    if (!value) return null;
    const separator = value.indexOf(":");
    if (separator <= 0) return null;
    const kind = value.slice(0, separator);
    if (kind !== "phone" && kind !== "syllable" && kind !== "transition") return null;
    return { kind, id: value.slice(separator + 1) };
}

export type TagTarget =
    | { kind: "phrase" }
    | { kind: "syllable"; syllable_id: string }
    | { kind: "span"; start_sec: number; end_sec: number };

export const reviewLabels: Record<ReviewState, MessageKey> = {
    auto_draft: "vb_review_draft",
    needs_review: "vb_review_pending",
    confirmed: "vb_confirmed",
    disabled: "vb_disabled",
};
export const provenanceLabels: Record<MarkProvenance, MessageKey> = {
    auto: "vb_provenance_auto",
    manual: "vb_provenance_manual",
};
export const kindLabels: Record<CandidateKind, MessageKey> = {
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
export const transitionKindLabels: Record<TransitionKind, MessageKey> = {
    cross_syllable_vc: "vb_transition_kind_cross_syllable_vc",
    intra_syllable_vc: "vb_transition_kind_intra_syllable_vc",
    vv: "vb_transition_kind_vv",
};
export const phoneRoleLabels: Record<PhoneRole, MessageKey> = {
    onset: "vb_onset",
    nucleus: "vb_vowel_body",
    coda: "vb_coda",
    silence: "vb_silence",
    breath: "vb_breath",
};

const normalize = (s: string) => s.toLowerCase().normalize("NFKC");
export function phraseWavRel(phrase: Phrase): string {
    return phrase.index.wav_rel_path;
}
export function queryParts(query: string) {
    const tags = [...query.matchAll(/#([^\s#]+)/g)].map((m) => normalize(m[1]));
    return { tags, sound: normalize(query.replace(/#[^\s#]+/g, "").replace(/[\s'-]/g, "")) };
}
export function syllablePhones(doc: PhraseMarks, s: SyllableSegment): PhoneSegment[] {
    return s.phone_ids
        .map((id) => doc.phones.find((p) => p.id === id))
        .filter((p): p is PhoneSegment => !!p);
}
export function syllableForPhone(doc: PhraseMarks, phoneId: string): SyllableSegment | undefined {
    return doc.syllables.find((s) => s.phone_ids.includes(phoneId));
}

const reviewSeverity: Record<ReviewState, number> = {
    confirmed: 0,
    auto_draft: 1,
    needs_review: 2,
    disabled: 3,
};
/** Combine sentence, candidate and involved syllable states into the strictest one. */
export function strictestReviewState(states: readonly ReviewState[]): ReviewState {
    let strictest: ReviewState = "confirmed";
    for (const state of states) {
        if (reviewSeverity[state] > reviewSeverity[strictest]) strictest = state;
    }
    return strictest;
}
export function isSelectableReview(state: ReviewState, allowUnconfirmedAuto: boolean): boolean {
    return state === "confirmed" || (allowUnconfirmedAuto && state === "auto_draft");
}
function reviewOf(
    doc: PhraseMarks,
    syllables: readonly SyllableSegment[],
    extra: readonly ReviewState[] = [],
): ReviewState {
    return strictestReviewState([
        doc.review_state,
        ...syllables.map((s) => s.review_state),
        ...extra,
    ]);
}
function usable(
    doc: PhraseMarks,
    syllables: readonly SyllableSegment[],
    allowUnconfirmedAuto: boolean,
    extra: readonly ReviewState[] = [],
): boolean {
    return isSelectableReview(reviewOf(doc, syllables, extra), allowUnconfirmedAuto);
}

function sameTagScope(a: TagScope, b: TagScope): boolean {
    if (a.kind !== b.kind) return false;
    if (a.kind === "phrase") return true;
    if (a.kind === "syllable") return b.kind === "syllable" && a.syllable_id === b.syllable_id;
    return (
        b.kind === "span" &&
        Math.abs(a.start_sec - b.start_sec) < 1e-6 &&
        Math.abs(a.end_sec - b.end_sec) < 1e-6
    );
}
function cloneScope(scope: TagScope): TagScope {
    if (scope.kind === "syllable") return { kind: "syllable", syllable_id: scope.syllable_id };
    if (scope.kind === "span")
        return { kind: "span", start_sec: scope.start_sec, end_sec: scope.end_sec };
    return { kind: "phrase" };
}
export function tagsAtScope(doc: PhraseMarks, scope: TagScope): string[] {
    return doc.tags.filter((tag) => sameTagScope(tag.scope, scope)).map((tag) => tag.tag);
}
export function setScopeTags(
    doc: PhraseMarks,
    scope: TagScope,
    tags: readonly string[],
    provenance: MarkProvenance = "manual",
): PhraseMarks {
    const preserved = doc.tags.filter((tag) => !sameTagScope(tag.scope, scope));
    const names = [...new Set(tags.map((tag) => tag.trim()).filter(Boolean))];
    return {
        ...doc,
        tags: [
            ...preserved.map((tag) => ({ ...tag, scope: cloneScope(tag.scope) })),
            ...names.map((tag) => ({ tag, scope: cloneScope(scope), provenance })),
        ],
    };
}
export function allTagNames(doc: PhraseMarks): string[] {
    return [...new Set(doc.tags.map((tag) => tag.tag))];
}
function tagsForCandidate(
    doc: PhraseMarks,
    syllableIds: readonly string[],
    start: number,
    end: number,
): string[] {
    const ids = new Set(syllableIds);
    return [
        ...new Set(
            doc.tags
                .filter(({ scope }) => {
                    if (scope.kind === "phrase") return true;
                    if (scope.kind === "syllable") return ids.has(scope.syllable_id);
                    return scope.start_sec < end + 1e-6 && scope.end_sec > start - 1e-6;
                })
                .map(({ tag }) => tag),
        ),
    ];
}

const BOUNDARY_EPSILON = 1e-6;
const clampTime = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value));

function candidate(
    phrase: Phrase,
    syllables: SyllableSegment[],
    start: number,
    end: number,
    anchor: number,
    label: string,
    kind: CandidateKind,
    extraStates: readonly ReviewState[] = [],
): Candidate {
    const doc = phrase.document!;
    const first = doc.syllables.indexOf(syllables[0]);
    return {
        id: `${phraseWavRel(phrase)}:${syllables.map((s) => s.id).join(":")}:${kind}`,
        label,
        kind,
        phrase,
        context: syllables.map((s) => s.reading).join(" "),
        previous: first > 0 ? doc.syllables[first - 1]?.reading : undefined,
        next:
            first >= 0 && syllables.length > 0
                ? doc.syllables[first + syllables.length]?.reading
                : undefined,
        tags: tagsForCandidate(
            doc,
            syllables.map((s) => s.id),
            start,
            end,
        ),
        review_state: reviewOf(doc, syllables, extraStates),
        start,
        end,
        anchor,
        pitch: syllables[0]?.f0_median_midi ?? null,
        parts: [
            {
                path: phrase.wav_path,
                start,
                end,
                offset: start - anchor,
                fadeIn: 0.003,
                fadeOut: 0.005,
            },
        ],
    };
}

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
        review_state: strictestReviewState([left.review_state, right.review_state]),
        tags: [...new Set([...left.tags, ...right.tags])],
        parts,
        join: { leftFile: phraseWavRel(left.phrase), rightFile: phraseWavRel(right.phrase) },
    };
}

function phonemeCandidate(
    phrase: Phrase,
    s: SyllableSegment,
    phones: PhoneSegment[],
    kind: "consonant" | "vowel",
    allowUnconfirmedAuto: boolean,
): Candidate {
    const doc = phrase.document!;
    const start = phones[0].start_sec;
    const end = phones.at(-1)!.end_sec;
    const anchor =
        kind === "vowel"
            ? s.vowel_onset_sec == null
                ? start
                : clampTime(s.vowel_onset_sec, start, end)
            : start;
    const c = candidate(phrase, [s], start, end, anchor, phones.map((p) => p.label).join(""), kind);
    c.id += `:${phones.map((p) => p.id).join(":")}`;
    c.component = kind;
    if (kind === "consonant") {
        c.pitch = null;
        const firstIndex = doc.phones.indexOf(phones[0]);
        const lastIndex = doc.phones.indexOf(phones.at(-1)!);
        const before = firstIndex > 0 ? doc.phones[firstIndex - 1] : undefined;
        const after = lastIndex >= 0 ? doc.phones[lastIndex + 1] : undefined;
        const handleLength = (p: PhoneSegment | undefined, boundary: number | undefined) => {
            if (
                !p ||
                p.role !== "nucleus" ||
                !p.label.trim() ||
                boundary === undefined ||
                Math.abs(boundary) > BOUNDARY_EPSILON
            )
                return 0;
            const owner = syllableForPhone(doc, p.id);
            return owner && usable(doc, [owner], allowUnconfirmedAuto)
                ? p.end_sec - p.start_sec
                : 0;
        };
        c.vowelHandles = {
            before: handleLength(before, before ? start - before.end_sec : undefined),
            after: handleLength(after, after ? after.start_sec - end : undefined),
        };
    }
    return c;
}

/** Search structured phones/syllables/transitions. No audio is decoded here. */
export function searchLibrary(
    files: Phrase[],
    query: string,
    {
        pitch,
        combinationsOnly = false,
        left,
        allowUnconfirmedAuto = false,
    }: {
        pitch?: number;
        combinationsOnly?: boolean;
        left?: Candidate;
        allowUnconfirmedAuto?: boolean;
    } = {},
): Candidate[] {
    const parsed = queryParts(query);
    const sound = left ? parsed.sound.replace(/^\*/, "") : parsed.sound;
    const tags = parsed.tags;
    const firstComponent = left?.composition?.consonant ?? left;
    const results: Candidate[] = [];
    type SyllableRef = { phrase: Phrase; s: SyllableSegment; ps: PhoneSegment[] };
    const vowels: SyllableRef[] = [];
    const onsets: SyllableRef[] = [];
    const pitchDistance = (value: number | null | undefined) =>
        pitch === undefined ? 0 : value == null ? 128 : Math.abs(value - pitch);

    for (const phrase of files) {
        const doc = phrase.document;
        if (!doc || !isSelectableReview(doc.review_state, allowUnconfirmedAuto)) continue;
        const syllables = doc.syllables;
        for (let i = 0; i < syllables.length; i++) {
            const s = syllables[i],
                ps = syllablePhones(doc, s);
            if (!ps.length || !usable(doc, [s], allowUnconfirmedAuto)) continue;
            for (const p of ps.filter((p) => p.role === "breath" && p.label.trim())) {
                if (sound && !["br", "breath", "呼吸", "换气", normalize(p.label)].includes(sound))
                    continue;
                const breath = candidate(
                    phrase,
                    [s],
                    p.start_sec,
                    p.end_sec,
                    p.start_sec,
                    p.label || "br",
                    "natural",
                );
                breath.id += `:breath:${p.id}`;
                breath.pitch = null;
                if (isSelectableReview(breath.review_state, allowUnconfirmedAuto))
                    results.push(breath);
            }
            if (ps.some((p) => !p.label.trim())) continue;
            const v = ps.find((p) => p.role === "nucleus");
            if (v) vowels.push({ phrase, s, ps });
            if (ps.some((p) => p.role === "onset")) onsets.push({ phrase, s, ps });
            if (
                (!sound || normalize(s.reading) === sound) &&
                s.reading.trim() &&
                !ps.every((p) => p.role === "breath")
            ) {
                const start = ps[0].start_sec;
                const end = ps.at(-1)!.end_sec;
                const anchor =
                    s.vowel_onset_sec == null ? start : clampTime(s.vowel_onset_sec, start, end);
                const natural = candidate(phrase, [s], start, end, anchor, s.reading, "natural");
                if (ps.length === 1 && v) natural.component = "vowel";
                const onset = ps.filter((p) => p.role === "onset");
                if (v && onset.length && ps[0] === onset[0]) {
                    const consonant = phonemeCandidate(
                        phrase,
                        s,
                        onset,
                        "consonant",
                        allowUnconfirmedAuto,
                    );
                    if (isSelectableReview(consonant.review_state, allowUnconfirmedAuto)) {
                        natural.composition = {
                            consonant,
                            vowel: v.label,
                            consonantFirst: true,
                        };
                    }
                }
                if (isSelectableReview(natural.review_state, allowUnconfirmedAuto))
                    results.push(natural);
            }
            if (sound || left) {
                for (const p of ps) {
                    if (p.role === "breath" || p.role === "silence") continue;
                    if (sound && normalize(p.label) !== sound) continue;
                    if (p === v && ps.length === 1 && (!sound || normalize(s.reading) === sound))
                        continue;
                    const kind = p.role === "nucleus" ? "vowel" : "consonant";
                    if (firstComponent?.component === kind) continue;
                    const pc = phonemeCandidate(phrase, s, [p], kind, allowUnconfirmedAuto);
                    if (isSelectableReview(pc.review_state, allowUnconfirmedAuto)) results.push(pc);
                }
            }
            if (sound) {
                let text = normalize(s.reading);
                for (let j = i + 1; j < syllables.length && text.length < sound.length; j++) {
                    text += normalize(syllables[j].reading);
                    if (
                        text === sound &&
                        usable(doc, syllables.slice(i, j + 1), allowUnconfirmedAuto)
                    ) {
                        const tail = syllablePhones(doc, syllables[j]);
                        if (!tail.length) continue;
                        const start = ps[0].start_sec;
                        const end = tail.at(-1)!.end_sec;
                        const anchor =
                            s.vowel_onset_sec == null
                                ? start
                                : clampTime(s.vowel_onset_sec, start, end);
                        results.push(
                            candidate(
                                phrase,
                                syllables.slice(i, j + 1),
                                start,
                                end,
                                anchor,
                                sound,
                                "phrase",
                            ),
                        );
                    }
                }
            }
        }
        for (const tr of doc.transitions) {
            if (!sound || normalize(tr.reading) !== sound) continue;
            const from = doc.syllables.find((s) => s.id === tr.from_syllable_id);
            if (!from) continue;
            const to = tr.to_syllable_id
                ? doc.syllables.find((s) => s.id === tr.to_syllable_id)
                : undefined;
            if (tr.to_syllable_id && !to) continue;
            if (
                !usable(doc, to && to !== from ? [from, to] : [from], allowUnconfirmedAuto, [
                    tr.review_state,
                ])
            )
                continue;
            const involved = (to && to !== from ? [from, to] : [from]).sort(
                (a, b) => doc.syllables.indexOf(a) - doc.syllables.indexOf(b),
            );
            const transition = candidate(
                phrase,
                involved,
                tr.start_sec,
                tr.end_sec,
                tr.boundary_sec,
                tr.reading,
                "transition",
                [tr.review_state],
            );
            transition.id += `:transition:${tr.id}`;
            if (to && to !== from) {
                const tailPhone = [...from.phone_ids]
                    .reverse()
                    .map((id) => doc.phones.find((p) => p.id === id))
                    .find(
                        (p): p is PhoneSegment => !!p && p.role === "nucleus" && !!p.label.trim(),
                    );
                const onsetPhones = to.phone_ids
                    .map((id) => doc.phones.find((p) => p.id === id))
                    .filter((p): p is PhoneSegment => !!p && p.role === "onset");
                if (tailPhone && onsetPhones.length) {
                    const consonant = phonemeCandidate(
                        phrase,
                        to,
                        onsetPhones,
                        "consonant",
                        allowUnconfirmedAuto,
                    );
                    if (isSelectableReview(consonant.review_state, allowUnconfirmedAuto)) {
                        transition.composition = {
                            consonant,
                            vowel: tailPhone.label,
                            consonantFirst: false,
                        };
                    }
                }
            }
            if (isSelectableReview(transition.review_state, allowUnconfirmedAuto))
                results.push(transition);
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
        targets.sort(
            (a, b) => pitchDistance(a.s.f0_median_midi) - pitchDistance(b.s.f0_median_midi),
        );
        for (const t of targets.slice(0, 100)) {
            if (normalize(t.s.reading) === sound) continue;
            const ranked = donors
                .filter(
                    (d) => d.s.id !== t.s.id || phraseWavRel(d.phrase) !== phraseWavRel(t.phrase),
                )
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
                        Number(phraseWavRel(b.d.phrase) === phraseWavRel(t.phrase)) -
                            Number(phraseWavRel(a.d.phrase) === phraseWavRel(t.phrase)),
                );
            for (const { d, rank } of ranked.slice(0, 3)) {
                const targetDoc = t.phrase.document!;
                const donorDoc = d.phrase.document!;
                const onset = d.ps.filter((p) => p.role === "onset");
                const v = t.ps.find((p) => p.role === "nucleus" && normalize(p.label) === cv[2])!;
                const kind = (["same-vowel", "similar-vowel", "other-vowel"] as const)[rank - 1];
                const targetAnchor =
                    t.s.vowel_onset_sec == null
                        ? v.start_sec
                        : clampTime(t.s.vowel_onset_sec, v.start_sec, v.end_sec);
                const c = candidate(
                    t.phrase,
                    [t.s],
                    v.start_sec,
                    v.end_sec,
                    targetAnchor,
                    sound,
                    kind,
                );
                const consonant = phonemeCandidate(
                    d.phrase,
                    d.s,
                    onset,
                    "consonant",
                    allowUnconfirmedAuto,
                );
                c.id += `:${phraseWavRel(d.phrase)}:${d.s.id}`;
                c.donor = { file: phraseWavRel(d.phrase), label: d.s.reading };
                c.composition = {
                    consonant,
                    vowel: v.label,
                    consonantFirst: true,
                };
                c.review_state = strictestReviewState([
                    targetDoc.review_state,
                    donorDoc.review_state,
                    t.s.review_state,
                    d.s.review_state,
                ]);
                c.tags = [
                    ...new Set([
                        ...c.tags,
                        ...tagsForCandidate(
                            donorDoc,
                            [d.s.id],
                            d.ps[0].start_sec,
                            d.ps.at(-1)!.end_sec,
                        ),
                    ]),
                ];
                c.parts = spliceComponents(consonant, c, true);
                results.push(c);
            }
        }
    }
    const tiers: Record<CandidateKind, number> = {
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
            Number(b.review_state === "confirmed") - Number(a.review_state === "confirmed") ||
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
        .filter((c) => isSelectableReview(c.review_state, allowUnconfirmedAuto))
        .filter((c) => tags.every((t) => c.tags.some((tag) => normalize(tag) === t)))
        .slice(0, 500);
}

/** A split vowel still has one continuous editable vowel range. */
export function vowelRange(doc: PhraseMarks, s: SyllableSegment): [number, number] {
    const phones = syllablePhones(doc, s);
    const vowels = phones.filter((p) => p.role === "nucleus");
    const range = vowels.length ? vowels : phones;
    if (!range.length) {
        return s.end_sec > s.start_sec ? [s.start_sec, s.end_sec] : [0, doc.duration_sec];
    }
    return [Math.min(...range.map((p) => p.start_sec)), Math.max(...range.map((p) => p.end_sec))];
}

export function normalizeStableRegions(
    regions: readonly (readonly [number, number] | number[])[],
    low: number,
    high: number,
): [number, number][] {
    const cleaned = regions
        .filter(
            (region): region is readonly [number, number] =>
                region.length >= 2 && Number.isFinite(region[0]) && Number.isFinite(region[1]),
        )
        .map(([start, end]): [number, number] => [
            clampTime(start, low, high),
            clampTime(end, low, high),
        ])
        .filter(([start, end]) => end - start > 1e-6)
        .sort((a, b) => a[0] - b[0]);
    const output: [number, number][] = [];
    for (const [start, end] of cleaned) {
        const nextStart = output.length ? Math.max(start, output[output.length - 1][1]) : start;
        if (end - nextStart > 1e-6) output.push([nextStart, end]);
    }
    return output;
}

export function constrainSyllableTiming(doc: PhraseMarks, s: SyllableSegment) {
    const phones = syllablePhones(doc, s);
    if (phones.length) {
        s.start_sec = Math.min(...phones.map((p) => p.start_sec));
        s.end_sec = Math.max(...phones.map((p) => p.end_sec));
    }
    const [low, high] = vowelRange(doc, s);
    if (s.vowel_onset_sec != null) {
        if (Number.isFinite(s.vowel_onset_sec)) {
            s.vowel_onset_sec = clampTime(s.vowel_onset_sec, low, high);
        } else {
            delete s.vowel_onset_sec;
        }
    }
    s.stable_vowel_regions_sec = normalizeStableRegions(
        s.stable_vowel_regions_sec ?? [],
        low,
        high,
    );
}

/** Move an interval atomically so shared edges cannot change its duration. */
export function moveInterval(doc: PhraseMarks, ids: string[], delta: number): PhraseMarks {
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
    const sharedStart = previous && Math.abs(previous.end_sec - first.start_sec) < 1e-5;
    const sharedEnd = following && Math.abs(following.start_sec - last.end_sec) < 1e-5;
    const min = previous ? (sharedStart ? previous.start_sec + 0.005 : previous.end_sec) : 0;
    const max = following
        ? sharedEnd
            ? following.end_sec - 0.005
            : following.start_sec
        : doc.duration_sec;
    const offset = Math.max(min - first.start_sec, Math.min(max - last.end_sec, delta));
    if (Math.abs(offset) < 1e-8) return doc;
    const next = structuredClone(doc);
    const markManual = (p: PhoneSegment) => {
        p.provenance = "manual";
        delete p.confidence;
    };
    for (const p of next.phones) {
        if (selected.has(p.id)) {
            p.start_sec += offset;
            p.end_sec += offset;
            markManual(p);
        }
    }
    if (sharedStart) {
        next.phones[firstIndex - 1].end_sec = first.start_sec + offset;
        markManual(next.phones[firstIndex - 1]);
    }
    if (sharedEnd) {
        next.phones[lastIndex + 1].start_sec = last.end_sec + offset;
        markManual(next.phones[lastIndex + 1]);
    }
    for (const s of next.syllables) {
        const affected =
            s.phone_ids.some((id) => selected.has(id)) ||
            (sharedStart && s.phone_ids.includes(previous.id)) ||
            (sharedEnd && s.phone_ids.includes(following.id));
        if (!affected) continue;
        const all = s.phone_ids.length > 0 && s.phone_ids.every((id) => selected.has(id));
        const anchorPhone = doc.phones.find(
            (p) =>
                selected.has(p.id) &&
                s.phone_ids.includes(p.id) &&
                s.vowel_onset_sec != null &&
                s.vowel_onset_sec >= p.start_sec &&
                s.vowel_onset_sec <= p.end_sec,
        );
        if (all || anchorPhone) {
            if (s.vowel_onset_sec != null) s.vowel_onset_sec += offset;
        }
        if (all) {
            s.stable_vowel_regions_sec = s.stable_vowel_regions_sec.map(([start, end]) => [
                start + offset,
                end + offset,
            ]);
        }
        constrainSyllableTiming(next, s);
        if (s.review_state !== "disabled") s.review_state = "needs_review";
        s.provenance = "manual";
    }
    if (next.review_state !== "disabled") next.review_state = "needs_review";
    return next;
}

/** Shared phone boundaries move together; existing vowel timing is preserved. */
export function moveBoundary(
    doc: PhraseMarks,
    index: number,
    edge: "start" | "end",
    time: number,
): PhraseMarks {
    if (!doc.phones[index] || !Number.isFinite(time)) return doc;
    const next = structuredClone(doc);
    const p = next.phones[index];
    const other = next.phones[index + (edge === "start" ? -1 : 1)];
    const shared =
        other &&
        Math.abs(
            (edge === "start" ? p.start_sec : p.end_sec) -
                (edge === "start" ? other.end_sec : other.start_sec),
        ) < 1e-5;
    const min =
        edge === "start"
            ? shared
                ? other.start_sec + 0.005
                : (other?.end_sec ?? 0)
            : p.start_sec + 0.005;
    const max =
        edge === "end"
            ? shared
                ? other.end_sec - 0.005
                : (other?.start_sec ?? doc.duration_sec)
            : p.end_sec - 0.005;
    const value = clampTime(time, min, max);
    if (Math.abs(value - (edge === "start" ? p.start_sec : p.end_sec)) < 1e-8) return doc;
    if (edge === "start") p.start_sec = value;
    else p.end_sec = value;
    p.provenance = "manual";
    delete p.confidence;
    if (shared) {
        if (edge === "start") other.end_sec = value;
        else other.start_sec = value;
        other.provenance = "manual";
        delete other.confidence;
    }
    for (const s of next.syllables) {
        if (s.phone_ids.includes(p.id) || (shared && s.phone_ids.includes(other.id))) {
            constrainSyllableTiming(next, s);
            if (s.review_state !== "disabled") s.review_state = "needs_review";
            s.provenance = "manual";
        }
    }
    if (next.review_state !== "disabled") next.review_state = "needs_review";
    return next;
}

export function noteName(pitch: number) {
    const n = Math.round(pitch);
    return `${["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"][((n % 12) + 12) % 12]}${Math.floor(n / 12) - 1}`;
}
