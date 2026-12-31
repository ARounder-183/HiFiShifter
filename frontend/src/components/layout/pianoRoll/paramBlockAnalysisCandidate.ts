import type { ClipInfo } from "../../../features/session/sessionTypes";
import {
    analysisWindowStatus,
    audibleSourceWindow,
    paramBlockAnalysisRequestKey,
    projectionForClip,
    toParamBlockSourceClip,
} from "./paramBlockProjection";

export function paramBlockStaleAnalysisCandidates(args: {
    readonly clips: readonly ClipInfo[];
    readonly rootTrackId: string | null;
    readonly framePeriodMs: number;
    readonly attemptedKeys: ReadonlySet<string>;
}): { clips: ClipInfo[]; keysByClipId: Map<string, string> } {
    const keysByClipId = new Map<string, string>();
    const clips = args.clips.filter((clip) => {
        if (clip.trackId.length === 0 || (clip.midiNoteData?.length ?? 0) > 0 || !clip.sourcePath)
            return false;
        const take = clip.takes?.find((item) => item.id === clip.activeTakeId) ?? clip.takes?.[0];
        const spans = take?.syllableSpansSec ?? clip.syllableSpansSec;
        const analyzed = take?.syllableAnalysisWindowSec ?? clip.syllableAnalysisWindowSec;
        const audible = audibleSourceWindow(projectionForClip(toParamBlockSourceClip(clip)));
        if (analysisWindowStatus(audible, analyzed, spans) === "current") return false;
        const key = paramBlockAnalysisRequestKey({
            rootTrackId: args.rootTrackId ?? "",
            clipId: clip.id,
            activeTakeId: clip.activeTakeId ?? take?.id,
            sourceDigest: clip.sourcePath,
            algorithm: clip.gameBlockBaseline?.algorithm,
            algorithmVersion: clip.gameBlockBaseline?.algorithmVersion,
            audible,
            framePeriodMs: args.framePeriodMs,
        });
        keysByClipId.set(clip.id, key);
        return !args.attemptedKeys.has(key);
    });
    return { clips, keysByClipId };
}

/**
 * 一次自动分析结果是否应当清掉“已尝试”标记、允许下一次重试。
 *
 * 【只有真失败才重试】`analyzed:false` 且没有 `error` 是一次**成功**的空分析
 * （这个窗口里没有浊音音符）——请求键没变，立刻重试只会拿到同一个空结果，
 * 于是无限重放（现场：52 条里 39 条空转 9 分钟，状态栏一直停在「音符块分析」）。
 * 带 `error` 的才是失败（取消 / 身份过期 / 模型不可用），值得重试。
 */
export function shouldRetrySyllableAnalysis(result: {
    readonly analyzed: boolean;
    readonly error?: string;
}): boolean {
    return !result.analyzed && result.error !== undefined;
}
