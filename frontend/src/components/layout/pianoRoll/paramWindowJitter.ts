/**
 * 参数取数窗口的抖动读数。
 *
 * 【为什么需要它】现场日志里"同一窗口每秒 6 次"既可能是正常的补窗，也可能是
 * 一条自激循环。只记次数无法区分；把**前后两次窗口**与**来源标记**一起记下来，
 * 才能看出窗口是在两个值之间来回跳，还是单向前进。
 *
 * 【为什么限流】抖动本身可能是逐帧的；每个作用域每 5 秒最多一条，日志里只留
 * "换过窗口"的事实，不把诊断变成新的刷屏源。
 */
export interface ParamWindowSample {
    readonly startFrame: number;
    readonly frameCount: number;
    /** 产生这次请求的调用点（effect / refresh / viewport / immediate …）。 */
    readonly source: string;
}

export interface ParamWindowJitterEvent {
    readonly scope: string;
    readonly from: ParamWindowSample;
    readonly to: ParamWindowSample;
}

export function createParamWindowJitterReporter(args?: {
    readonly now?: () => number;
    readonly intervalMs?: number;
    readonly emit?: (event: ParamWindowJitterEvent) => void;
}) {
    const last = new Map<string, ParamWindowSample>();
    const loggedAt = new Map<string, number>();
    const now = args?.now ?? (() => Date.now());
    const intervalMs = args?.intervalMs ?? 5_000;
    return {
        /** Returns true when this sample produced a diagnostic line. */
        note(scope: string, sample: ParamWindowSample): boolean {
            const previous = last.get(scope);
            last.set(scope, sample);
            if (previous === undefined) return false;
            if (
                previous.startFrame === sample.startFrame &&
                previous.frameCount === sample.frameCount
            ) {
                return false;
            }
            const timestamp = now();
            const lastLogged = loggedAt.get(scope);
            if (lastLogged !== undefined && timestamp - lastLogged < intervalMs) return false;
            loggedAt.set(scope, timestamp);
            args?.emit?.({ scope, from: previous, to: sample });
            return true;
        },
    };
}
