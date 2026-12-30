/**
 * 拖放伪影要画多宽 —— 也就是"这个文件落下去之后有多长"。
 *
 * # 它解决什么
 *
 * 伪影宽度此前是一个**字面量 2**（秒）。拖入一段 8 秒的 MIDI，用户看到的是一个
 * 两秒宽的方块，松手之后它突然变成八秒 —— 而拖放的全部意义就是"先看看它落在哪、
 * 有多长"。音频那一边早就有 `get_audio_file_info` 在探真实时长，MIDI 这一边没有。
 *
 * # 为什么是"探针"而不是"解析"
 *
 * 伪影只需要一个数。把整份音符送到前端只为了量一个宽度，等于每次拖拽都传几百 KB
 * 的 JSON；后端因此只回摘要（`read_midi_file_summary`），并按 `(path, mtime, size)`
 * 缓存解析结果。
 *
 * # 为什么按路径缓存
 *
 * 拖拽期间 `over` 每秒几十次，同一个文件的答案不会变。缓存住"这个路径已经问过、
 * 答案是 X"就够了 —— 后端那一层缓存解决的是"解析一次"，这一层解决的是"IPC 一次"。
 */
import { fileBrowserApi, paramsApi } from "../../services/api";

/**
 * 探不到真实跨度时给伪影的宽度（秒）。
 *
 * 【为什么是 1 而不是 2】它是一个"还不知道"的占位。1 秒在常用缩放下约 20–80px，
 * 既看得见、也不会假装自己是一段真实的素材。2 秒会让人以为文件真有两秒。
 */
export const MIDI_DROP_PREVIEW_FALLBACK_SEC = 1;

/** 一次探测的结果（秒）。0 = 还不知道（音频还在解码 / 文件读不到）。 */
export type DropPreviewDurationKind = "importAudio" | "importMidi";

const cache = new Map<string, number>();
const pending = new Map<string, Promise<number>>();
/** 清空缓存（测试与"文件被覆盖"的场景用）。 */
export function resetDropPreviewDurationCache(): void {
    cache.clear();
    pending.clear();
}

/**
 * 这个路径的伪影宽度（秒）；探不到时给 fallback。
 *
 * 【为什么要去重 in-flight】`over` 事件每秒几十次，而一次 IPC 要几十毫秒：不去重
 * 就会在同一个文件上并发几十条命令（后端有缓存，但排队本身也是成本）。
 */
export async function probeDropPreviewDuration(
    path: string,
    kind: DropPreviewDurationKind,
): Promise<number> {
    if (!path) return kind === "importMidi" ? MIDI_DROP_PREVIEW_FALLBACK_SEC : 0;
    const cached = cache.get(path);
    if (cached !== undefined) return cached;
    const inflight = pending.get(path);
    if (inflight) return inflight;
    const task = (async () => {
        try {
            if (kind === "importMidi") {
                const summary = await paramsApi.readMidiFileSummary(path);
                if (summary?.ok === false) return MIDI_DROP_PREVIEW_FALLBACK_SEC;
                const duration = Number(summary?.durationSec);
                return Number.isFinite(duration) && duration > 0
                    ? duration
                    : MIDI_DROP_PREVIEW_FALLBACK_SEC;
            }
            const info = await fileBrowserApi.getAudioFileInfo(path);
            const duration = Number(info?.durationSec);
            return Number.isFinite(duration) && duration > 0 ? duration : 0;
        } catch {
            // 探测失败不是错误：伪影给一个占位宽度，导入流程照旧。
            return kind === "importMidi" ? MIDI_DROP_PREVIEW_FALLBACK_SEC : 0;
        }
    })();
    pending.set(path, task);
    try {
        const duration = await task;
        /*
         * 不缓存 0（"还不知道"）。
         *
         * 【为什么必须这样】第一次拖拽如果探测恰好失败 / 文件还没写完 / 后端忙而
         * 返回失败，把 0 永久按路径缓存住之后，同一个文件第二次拖拽会直接命中
         * 缓存里的 0，再也不会发第二次 IPC —— 伪影永远停在 1 秒占位宽度，
         * 而落下的 clip 仍是真实时长。只有探到有效正数才值得缓存。
         */
        if (duration > 0) cache.set(path, duration);
        return duration;
    } finally {
        pending.delete(path);
    }
}

/** 同步读"已经探到"的宽度；还没探到时返回 undefined（伪影先按 fallback 画）。 */
export function readDropPreviewDuration(path: string): number | undefined {
    return cache.get(path);
}
