import { constrainSyllableTiming, syllablePhones, type Marks, type Phone } from "./model";

export interface BoundaryEdit {
    document: Marks;
    /** Interval whose name should receive focus after the operation. */
    id: string;
}

const MIN_INTERVAL = 0.005;

function finish(next: Marks, affected: Set<string>) {
    next.syllables = next.syllables.filter((s) => s.phones.length > 0);
    for (const s of next.syllables) {
        if (!s.phones.some((id) => affected.has(id))) continue;
        s.label = syllablePhones(next, s)
            .map((p) => p.label)
            .join("");
        s.review = "review";
        constrainSyllableTiming(next, s);
    }
    next.source = "manual";
    next.review = "review";
    return next;
}

/** Give the annotation editor a continuous partition, including leading/trailing silence. */
export function completeTimeline(doc: Marks): Marks {
    const next = structuredClone(doc);
    const phones: Phone[] = [];
    let end = 0;
    const gap = (start: number, stop: number) => {
        if (stop - start < 1e-6) return;
        const id = crypto.randomUUID();
        phones.push({ id, label: "", role: "coda", start, end: stop, tags: [], review: "draft" });
        next.syllables.push({
            id: crypto.randomUUID(),
            label: "",
            phones: [id],
            vowelAnchor: start,
            tags: [],
            review: "draft",
        });
    };
    for (const p of next.phones) {
        gap(end, p.start);
        phones.push(p);
        end = p.end;
    }
    gap(end, next.duration);
    if (phones.length === doc.phones.length) return doc;
    next.phones = phones;
    next.syllables.sort(
        (a, b) => syllablePhones(next, a)[0].start - syllablePhones(next, b)[0].start,
    );
    return next;
}

/** Both halves inherit the old name. Focus the left half for correction. */
export function splitBoundary(doc: Marks, time: number): BoundaryEdit | null {
    const index = doc.phones.findIndex(
        (p) => time >= p.start + MIN_INTERVAL && time <= p.end - MIN_INTERVAL,
    );
    if (index < 0 || !Number.isFinite(time)) return null;
    const next = structuredClone(doc);
    const left = next.phones[index];
    const right = {
        ...left,
        tags: [...left.tags],
        id: crypto.randomUUID(),
        start: time,
        review: "review" as const,
    };
    left.end = time;
    left.review = "review";
    next.phones.splice(index + 1, 0, right);
    const owner = next.syllables.find((s) => s.phones.includes(left.id));
    owner?.phones.splice(owner.phones.indexOf(left.id) + 1, 0, right.id);
    return { document: finish(next, new Set([left.id, right.id])), id: left.id };
}

/** The boundary is identified by the interval on its right, so ids survive undo/redo. */
export function removeBoundary(doc: Marks, rightId: string): BoundaryEdit | null {
    const index = doc.phones.findIndex((p) => p.id === rightId);
    if (index <= 0) return null;
    const next = structuredClone(doc);
    const left = next.phones[index - 1],
        right = next.phones[index];
    const affected = new Set([left.id]);
    left.end = right.end;
    left.label = "";
    if (left.role === "breath") left.role = "coda";
    left.tags = [...new Set([...left.tags, ...right.tags])];
    left.review = "review";
    next.phones.splice(index, 1);
    for (const s of next.syllables) {
        if (!s.phones.includes(right.id)) continue;
        s.phones = s.phones.filter((id) => id !== right.id);
        for (const id of s.phones) affected.add(id);
    }
    return { document: finish(next, affected), id: left.id };
}

export function labelInterval(doc: Marks, id: string, label: string, role?: Phone["role"]): Marks {
    const next = structuredClone(doc),
        p = next.phones.find((p) => p.id === id);
    if (!p) return doc;
    p.label = label;
    p.role =
        role ??
        (/^(br|breath|息|呼吸|换气)$/i.test(label)
            ? "breath"
            : /^[aeiouɑɐɒæəɛɜɞɪɔœøʊʌɯɤɨʉɶɚɝ]+$/i.test(label)
              ? "nucleus"
              : p.role === "coda"
                ? "coda"
                : "onset");
    p.review = "review";
    return finish(next, new Set([id]));
}
