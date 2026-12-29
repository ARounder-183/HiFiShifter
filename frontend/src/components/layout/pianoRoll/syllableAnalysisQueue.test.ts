import { describe, expect, it, vi } from "vitest";
import { createSyllableAnalysisQueue } from "./syllableAnalysisQueue";

function deferred<T>() {
    let resolve!: (value: T) => void;
    const promise = new Promise<T>((done) => {
        resolve = done;
    });
    return { promise, resolve };
}

describe("automatic block analysis batching", () => {
    it("issues one command for a batch of 52 clips", async () => {
        const clips = Array.from({ length: 52 }, (_, id) => ({
            id: String(id),
            name: "clip " + id,
        }));
        const analyze = vi.fn(async (batch: readonly (typeof clips)[number][]) =>
            batch.map((clip) => ({ clipId: clip.id, analyzed: true })),
        );
        const onStart = vi.fn();
        const results = await createSyllableAnalysisQueue().runBatch({
            clips,
            analyze,
            shouldStart: () => true,
            onStart,
            onSkipped: () => {},
        });
        expect(analyze).toHaveBeenCalledOnce();
        expect(analyze.mock.calls[0][0]).toHaveLength(52);
        expect(onStart).toHaveBeenCalledOnce();
        expect(results).toHaveLength(52);
        expect(results.every((result) => result.analyzed)).toBe(true);
    });

    it("shares the in-flight limit across batches created by different renders", async () => {
        const queue = createSyllableAnalysisQueue();
        const gate = deferred<readonly { clipId: string; analyzed: boolean }[]>();
        const first = vi.fn(() => gate.promise);
        const second = vi.fn(async () => [{ clipId: "b", analyzed: true }]);
        const common = { shouldStart: () => true, onStart: () => {}, onSkipped: () => {} };
        const a = queue.runBatch({ ...common, clips: [{ id: "a", name: "a" }], analyze: first });
        const b = queue.runBatch({ ...common, clips: [{ id: "b", name: "b" }], analyze: second });
        await Promise.resolve();
        expect(first).toHaveBeenCalledOnce();
        expect(second).not.toHaveBeenCalled();
        gate.resolve([{ clipId: "a", analyzed: true }]);
        await Promise.all([a, b]);
        expect(second).toHaveBeenCalledOnce();
    });

    it("skips the whole batch when the scope already changed", async () => {
        const analyze = vi.fn(async () => []);
        const onSkipped = vi.fn();
        const results = await createSyllableAnalysisQueue().runBatch({
            clips: [
                { id: "a", name: "a" },
                { id: "b", name: "b" },
            ],
            analyze,
            shouldStart: () => false,
            onStart: () => {},
            onSkipped,
        });
        expect(results).toEqual([]);
        expect(analyze).not.toHaveBeenCalled();
        expect(onSkipped).toHaveBeenCalledTimes(2);
    });

    it("reports every clip as unanalyzed when the batch command fails", async () => {
        const analyze = vi.fn(async () => {
            throw new Error("unavailable");
        });
        const results = await createSyllableAnalysisQueue().runBatch({
            clips: [
                { id: "a", name: "a" },
                { id: "b", name: "b" },
            ],
            analyze,
            shouldStart: () => true,
            onStart: () => {},
            onSkipped: () => {},
        });
        expect(results).toEqual([
            { clipId: "a", analyzed: false, error: "batch_failed" },
            { clipId: "b", analyzed: false, error: "batch_failed" },
        ]);
    });

    it("fills a missing result entry with an unanalyzed terminal state", async () => {
        const results = await createSyllableAnalysisQueue().runBatch({
            clips: [
                { id: "a", name: "a" },
                { id: "b", name: "b" },
            ],
            analyze: async () => [{ clipId: "a", analyzed: true }],
            shouldStart: () => true,
            onStart: () => {},
            onSkipped: () => {},
        });
        expect(results).toEqual([
            { clipId: "a", analyzed: true },
            { clipId: "b", analyzed: false, error: "analysis_missing" },
        ]);
    });
});
