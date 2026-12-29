export interface SyllableAnalysisClip {
    readonly id: string;
    readonly name: string;
}

export interface SyllableAnalysisResult {
    readonly clipId: string;
    readonly analyzed: boolean;
    /** 失败才有（取消 / 传输失败 / 缺项）；空分析是成功，不算错误。 */
    readonly error?: string;
}

/**
 * 批量音节分析的串行闸门。
 *
 * 【为什么是"一批一条命令"】52 条 Clip 是**一个**用户动作（打开块层），
 * 逐条 invoke 会让 52 个 Promise、52 次进度覆盖、52 份回执。后端按源文件
 * 分组后只需要一次解码与合并推理；前端的职责只是保证**同一时刻只有一批**
 * 在飞，避免 effect 重跑把同一批再排一次。
 */
export function createSyllableAnalysisQueue() {
    let tail: Promise<unknown> = Promise.resolve();
    return {
        runBatch<
            T extends SyllableAnalysisClip,
            R extends SyllableAnalysisResult = SyllableAnalysisResult,
        >(args: {
            readonly clips: readonly T[];
            readonly analyze: (clips: readonly T[]) => Promise<readonly R[]>;
            readonly shouldStart: () => boolean;
            readonly onStart: (clips: readonly T[]) => void;
            readonly onSkipped: (clip: T) => void;
        }): Promise<R[]> {
            const run = tail.then(async () => {
                if (args.clips.length === 0) return [];
                if (!args.shouldStart()) {
                    for (const clip of args.clips) args.onSkipped(clip);
                    return [];
                }
                args.onStart(args.clips);
                try {
                    const results = await args.analyze(args.clips);
                    const byId = new Map(results.map((result) => [result.clipId, result]));
                    // 后端按输入顺序返回；缺项仍要给出终态，否则那条 Clip 的
                    // “已尝试”标记不会被清理，下一次永远不会重试。
                    return args.clips.map(
                        (clip) =>
                            byId.get(clip.id) ??
                            ({ clipId: clip.id, analyzed: false, error: "analysis_missing" } as R),
                    );
                } catch {
                    return args.clips.map(
                        (clip) =>
                            ({ clipId: clip.id, analyzed: false, error: "batch_failed" }) as R,
                    );
                }
            });
            tail = run.catch(() => undefined);
            return run;
        },
    };
}
