/**
 * 片段**循环开关**的唯一写路径（I307）。
 *
 * # 为什么它必须只有一份
 *
 * 打开 / 关闭循环看起来只是改一个布尔，但**关掉的那一瞬间**有一段算术：非 Loop
 * 正放片段的 `sourceEndSec` 要按派生窗口模型归一（= 起点 + 长度 × 速率）。
 * 循环期间锚点被回绕、窗口被保持，直接关掉会把一个陈旧窗口带进非 Loop 状态 ——
 * 用户看到的是"静音区冻结""音频错位"。
 *
 * 这段算术此前写在时间轴片段菜单的内联处理器里。MIDI 编辑器也要有一个循环开关
 * （用户不该为了改循环回到时间轴），第二份实现必定漏掉三个坑里的一个：
 *
 * 1. Loop 期间锚点被回绕；
 * 2. 静音区冻结；
 * 3. 与后端 `clip_effective_source_end_sec` 对齐（不按 `midiNoteData` 排除 ——
 *    音高参考块等无源媒体片段同样使用派生窗口）。
 *
 * 因此它在这里，**两个入口共用**：时间轴片段菜单与 MIDI 工具条的循环开关。
 */
import type { AppDispatch } from "../../app/store";
import type { ClipInfo } from "./sessionTypes";
import { setClipsStateBulkRemote } from "./thunks/timelineThunks";

/**
 * 片段的循环开关（**Clip 级事实**，不是 Take 投影）。
 *
 * 循环属于片段容器：开关一次改的是整条片段（与时间轴片段右键同一条命令）。
 * 编辑器目录不直接读 `clip.loopEnabled`，统一走这里 —— 它同时提醒读代码的人
 * "这不是绑定 Take 的属性"，避免有人把它塞进 `projectClipForTake`。
 */
export function clipLoopEnabled(
    clip: { readonly loopEnabled?: boolean | null } | null | undefined,
): boolean {
    return clip?.loopEnabled === true;
}

/** 一条批量更新（与 `setClipsStateBulkRemote` 的载荷同形）。 */
export interface ClipLoopUpdate {
    readonly clipId: string;
    readonly loopEnabled: boolean;
    readonly sourceEndSec?: number;
}

/**
 * 算出一批片段的循环更新（纯函数，可单测）。
 *
 * 【为什么"关"要归一而"开"不用】打开循环时派生窗口还没有被使用过，`sourceEndSec`
 * 就是用户上一次设的那个值 —— 原样留着是对的（关掉时还要用它）。
 */
export function planClipLoopUpdates(
    clips: readonly ClipInfo[],
    ids: readonly string[],
    loopEnabled: boolean,
): ClipLoopUpdate[] {
    return ids.map((id) => {
        const clip = clips.find((entry) => entry.id === id);
        if (loopEnabled || !clip || clip.reversed) return { clipId: id, loopEnabled };
        const rate = Number(clip.playbackRate) > 0 ? Number(clip.playbackRate) : 1;
        return {
            clipId: id,
            loopEnabled,
            sourceEndSec: (Number(clip.sourceStartSec) || 0) + Math.max(0, clip.lengthSec) * rate,
        };
    });
}

/**
 * 打开 / 关闭一批片段的循环。
 *
 * 【为什么走 bulk 通道】逐个 `setClipStateRemote` 会产生 N 次 IPC、N 个撤销步；
 * bulk 是一次 IPC + 一个撤销步 —— 与"反转"「通道模式」同一条纪律。
 */
export function toggleClipLoop(args: {
    readonly clips: readonly ClipInfo[];
    readonly ids: readonly string[];
    readonly loopEnabled: boolean;
    readonly dispatch: AppDispatch;
}): void {
    if (args.ids.length === 0) return;
    void args.dispatch(
        setClipsStateBulkRemote({
            updates: planClipLoopUpdates(args.clips, args.ids, args.loopEnabled),
            checkpoint: true,
        }),
    );
}
