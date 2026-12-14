import {
    constrainSyllableTiming,
    syllablePhones,
    type PhraseMarks,
    type PhoneRole,
    type PhoneSegment,
    type SyllableSegment,
    type TransitionKind,
    type TransitionSegment,
} from "./model";

export interface BoundaryEdit {
    document: PhraseMarks;
    /** Interval whose name should receive focus after the operation. */
    id: string;
}

const MIN_INTERVAL = 0.005;

function cleanupDangling(next: PhraseMarks) {
    const phoneIds = new Set(next.phones.map((p) => p.id));
    for (const s of next.syllables) {
        s.phone_ids = [...new Set(s.phone_ids.filter((id) => phoneIds.has(id)))];
    }
    const removed = new Set(
        next.syllables.filter((s) => s.phone_ids.length === 0).map((s) => s.id),
    );
    if (!removed.size) return;
    next.syllables = next.syllables.filter((s) => !removed.has(s.id));
    const remaining = new Set(next.syllables.map((s) => s.id));
    next.transitions = next.transitions.filter(
        (t) =>
            remaining.has(t.from_syllable_id) &&
            (!t.to_syllable_id || remaining.has(t.to_syllable_id)),
    );
    next.tags = next.tags.filter(
        (tag) => tag.scope.kind !== "syllable" || remaining.has(tag.scope.syllable_id),
    );
}

function finish(next: PhraseMarks, affected: Set<string>) {
    cleanupDangling(next);
    for (const s of next.syllables) {
        if (!s.phone_ids.some((id) => affected.has(id))) continue;
        const phones = syllablePhones(next, s);
        if (!phones.length) continue;
        s.reading = phones.map((p) => p.label).join("");
        if (s.review_state !== "disabled") s.review_state = "needs_review";
        s.provenance = "manual";
        constrainSyllableTiming(next, s);
    }
    if (next.review_state !== "disabled") next.review_state = "needs_review";
    return next;
}

/** Give the annotation editor a continuous partition, including leading/trailing silence. */
export function completeTimeline(doc: PhraseMarks): PhraseMarks {
    const next = structuredClone(doc);
    const phones: PhoneSegment[] = [];
    const ordered = [...next.phones].sort((a, b) => a.start_sec - b.start_sec);
    let end = 0;
    const gap = (start: number, stop: number) => {
        if (stop - start < 1e-6) return;
        phones.push({
            id: crypto.randomUUID(),
            label: "",
            role: "silence",
            start_sec: start,
            end_sec: stop,
            provenance: "manual",
        });
    };
    for (const p of ordered) {
        gap(end, p.start_sec);
        phones.push(p);
        end = p.end_sec;
    }
    gap(end, next.duration_sec);
    if (phones.length === doc.phones.length) return doc;
    next.phones = phones;
    if (next.review_state !== "disabled") next.review_state = "needs_review";
    return next;
}

/** Both halves inherit the old name. Focus the left half for correction. */
export function splitBoundary(doc: PhraseMarks, time: number): BoundaryEdit | null {
    const index = doc.phones.findIndex(
        (p) => time >= p.start_sec + MIN_INTERVAL && time <= p.end_sec - MIN_INTERVAL,
    );
    if (index < 0 || !Number.isFinite(time)) return null;
    const next = structuredClone(doc);
    const left = next.phones[index];
    const right: PhoneSegment = {
        id: crypto.randomUUID(),
        label: left.label,
        role: left.role,
        start_sec: time,
        end_sec: left.end_sec,
        provenance: "manual",
    };
    left.end_sec = time;
    left.provenance = "manual";
    delete left.confidence;
    next.phones.splice(index + 1, 0, right);
    const owner = next.syllables.find((s) => s.phone_ids.includes(left.id));
    if (owner) owner.phone_ids.splice(owner.phone_ids.indexOf(left.id) + 1, 0, right.id);
    return { document: finish(next, new Set([left.id, right.id])), id: left.id };
}

/** The boundary is identified by the interval on its right, so ids survive undo/redo. */
export function removeBoundary(doc: PhraseMarks, rightId: string): BoundaryEdit | null {
    const index = doc.phones.findIndex((p) => p.id === rightId);
    if (index <= 0) return null;
    const next = structuredClone(doc);
    const left = next.phones[index - 1],
        right = next.phones[index];
    const affected = new Set([left.id]);
    left.end_sec = right.end_sec;
    left.label = "";
    if (left.role === "breath") left.role = "coda";
    left.provenance = "manual";
    delete left.confidence;
    next.phones.splice(index, 1);
    for (const s of next.syllables) {
        if (!s.phone_ids.includes(right.id)) continue;
        s.phone_ids = s.phone_ids.filter((id) => id !== right.id);
        for (const id of s.phone_ids) affected.add(id);
    }
    return { document: finish(next, affected), id: left.id };
}

function inferRole(label: string, current: PhoneRole): PhoneRole {
    if (/^(br|breath|息|呼吸|换气)$/i.test(label)) return "breath";
    if (/^[aeiouɑɐɒæəɛɜɞɪɔœøʊʌɯɤɨʉɶɚɝ]+$/i.test(label)) return "nucleus";
    if (!label.trim() && current === "silence") return "silence";
    return current === "coda" ? "coda" : "onset";
}

export function labelInterval(
    doc: PhraseMarks,
    id: string,
    label: string,
    role?: PhoneRole,
): PhraseMarks {
    const next = structuredClone(doc);
    const p = next.phones.find((p) => p.id === id);
    if (!p) return doc;
    p.label = label;
    p.role = role ?? inferRole(label, p.role);
    p.provenance = "manual";
    delete p.confidence;
    const owner = next.syllables.find((s) => s.phone_ids.includes(id));
    if (!owner && label.trim()) {
        const syllable: SyllableSegment = {
            id: crypto.randomUUID(),
            reading: label,
            start_sec: p.start_sec,
            end_sec: p.end_sec,
            phone_ids: [p.id],
            stable_vowel_regions_sec: [],
            review_state: "needs_review",
            provenance: "manual",
        };
        next.syllables.push(syllable);
        next.syllables.sort((a, b) => a.start_sec - b.start_sec);
        return finish(next, new Set([id]));
    }
    if (!owner) {
        if (next.review_state !== "disabled") next.review_state = "needs_review";
        return next;
    }
    return finish(next, new Set([id]));
}

export type TransitionPatch = Partial<
    Pick<TransitionSegment, "reading" | "kind" | "start_sec" | "boundary_sec" | "end_sec">
>;

export function updateTransition(
    doc: PhraseMarks,
    id: string,
    patch: TransitionPatch,
): PhraseMarks {
    const existing = doc.transitions.find((t) => t.id === id);
    if (!existing) return doc;
    const changed =
        (patch.reading !== undefined && patch.reading !== existing.reading) ||
        (patch.kind !== undefined && patch.kind !== existing.kind) ||
        (patch.start_sec !== undefined && patch.start_sec !== existing.start_sec) ||
        (patch.boundary_sec !== undefined && patch.boundary_sec !== existing.boundary_sec) ||
        (patch.end_sec !== undefined && patch.end_sec !== existing.end_sec);
    if (!changed) return doc;
    const next = structuredClone(doc);
    const transition = next.transitions.find((t) => t.id === id)!;
    if (patch.reading !== undefined) transition.reading = patch.reading;
    if (patch.kind !== undefined) transition.kind = patch.kind as TransitionKind;
    if (patch.start_sec !== undefined && Number.isFinite(patch.start_sec))
        transition.start_sec = patch.start_sec;
    if (patch.boundary_sec !== undefined && Number.isFinite(patch.boundary_sec))
        transition.boundary_sec = patch.boundary_sec;
    if (patch.end_sec !== undefined && Number.isFinite(patch.end_sec))
        transition.end_sec = patch.end_sec;
    transition.start_sec = Math.max(
        0,
        Math.min(transition.start_sec, next.duration_sec - MIN_INTERVAL),
    );
    transition.end_sec = Math.max(
        transition.start_sec + MIN_INTERVAL,
        Math.min(transition.end_sec, next.duration_sec),
    );
    transition.boundary_sec = Math.max(
        transition.start_sec,
        Math.min(transition.end_sec, transition.boundary_sec),
    );
    transition.provenance = "manual";
    if (transition.review_state !== "disabled") transition.review_state = "needs_review";
    if (next.review_state !== "disabled") next.review_state = "needs_review";
    return next;
}

export function removeTransition(doc: PhraseMarks, id: string): PhraseMarks {
    if (!doc.transitions.some((t) => t.id === id)) return doc;
    const next = structuredClone(doc);
    next.transitions = next.transitions.filter((t) => t.id !== id);
    if (next.review_state !== "disabled") next.review_state = "needs_review";
    return next;
}
