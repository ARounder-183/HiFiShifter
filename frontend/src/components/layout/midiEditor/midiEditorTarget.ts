/**
 * MIDI 编辑器的**目标**：绑定 Take 的唯一投影。
 *
 * # 为什么需要第二层
 *
 * `midiItemTarget.resolveMidiTakeTarget` 已经回答了「编辑器现在作用于哪一段」，
 * 但它的输入 `MidiClipBoundary` 一直是由调用方从 **Clip 的扁平字段**拼出来的。
 * 扁平字段是 active Take 的投影：一旦编辑器绑定到一条 **inactive** 的 MIDI Take，
 * 标尺、播放头、播放范围带、内容长度手柄就全部按 **另一条** Take 解释。
 *
 * 这个模块只做一件事：**把一条 Take 投影成一段边界**（`projectClipForTake`），
 * 再把它连同身份 / 可写性一起交给编辑器（`resolveMidiEditorTarget`）。
 *
 * 口径与后端 `apply_to_clip` 一致：
 *
 *     playbackRate = clipPlaybackRate × take.playbackRate
 *
 * 这条乘法是"Clip 拉伸"与"Take 变速"两个独立量的合成 —— 少乘任何一边，预览与
 * 播放头都会按错误的速度前进。
 */
import type { ClipInfo, ClipTakeInfo } from "../../../features/session/sessionTypes";
import { resolveClipContentKind } from "../../../utils/clipContentKind";
import {
    clipHasMidiTake,
    isMidiTake,
    resolveActiveMidiTake,
    resolveTakeContentKind,
    type TakeContentKind,
} from "../../../utils/takeContentKind";
import type { MidiClipBoundary, MidiItemRole } from "./midiItemTarget";

/** 编辑器当前绑定的那条 Take（解析后的唯一结论）。 */
export interface MidiEditorTarget {
    readonly clip: ClipInfo;
    /** 绑定到的 Take；旧载荷没有 `takes` 时为 null（扁平投影即唯一内容）。 */
    readonly take: ClipTakeInfo | null;
    /** 解析后的 Take id：读取快照 / 补水都用它，而不是绑定里的原始值。 */
    readonly takeId: string | null;
    readonly contentKind: TakeContentKind;
    /** 交给 `resolveMidiTakeTarget` 的窗口（唯一来源）。 */
    readonly boundary: MidiClipBoundary;
    readonly role: MidiItemRole;
    readonly writable: boolean;
    readonly readonlyReason: "host" | "inactive_take" | null;
}

function finitePositive(value: unknown, fallback: number): number {
    const n = Number(value);
    return Number.isFinite(n) && n > 1e-9 ? n : fallback;
}

/**
 * 把一条 Take 投影成编辑器使用的**片段边界**。
 *
 * - 容器事实（id / trackId / startSec / lengthSec）来自 Clip —— Take 不拥有它们；
 * - 消费事实（源窗口 / 速率 / 方向 / Loop / 内容长度）来自 Take；
 * - `take == null` 时退回 Clip 的扁平投影（旧载荷 / 纯音频片段）。
 *
 * # 只有 **源窗口 / 内容长度** 在 active Take 上读扁平字段
 *
 * 扁平字段就是 active Take 的投影（`applyActiveTakeToFlat` 物化、
 * `updateActiveTakeFromFlat` 回收）。**Slip / trim 的实时预览**写在扁平字段上，
 * 而 Take 条目要等 reducer 同步后才跟上；若这里也读 Take 条目，拖动中的波形会
 * **慢一帧**（"松手之后才跳到位"）。
 *
 * 速率不在此列：它是 `clipPlaybackRate × take.playbackRate` 两个独立量的合成，
 * 而扁平 `playbackRate` 只是 active Take 那一个组合结果。读扁平会让"Clip 拉伸"
 * 在 active lane 上生效、在 inactive lane 上失效 —— 也就是这一轮要修的 F1。
 * 方向 / Loop 同理：它们逐 Take 独立，扁平值只代表 active。
 */
export function projectClipForTake(clip: ClipInfo, take: ClipTakeInfo | null): MidiClipBoundary {
    const clipRate = finitePositive(clip.clipPlaybackRate, 1);
    const takeRate = finitePositive(take?.playbackRate, 1);
    /** 源窗口是否取 Clip 的乐观投影（active Take / 无 Take 条目）。 */
    const optimisticWindow = take == null || take.id === clip.activeTakeId;
    return {
        id: clip.id,
        trackId: clip.trackId,
        startSec: clip.startSec,
        lengthSec: clip.lengthSec,
        sourceStartSec: optimisticWindow
            ? Number(clip.sourceStartSec) || 0
            : Number(take!.sourceStartSec) || 0,
        sourceEndSec: optimisticWindow
            ? Number(clip.sourceEndSec) || 0
            : Number(take!.sourceEndSec) || 0,
        playbackRate: take ? clipRate * takeRate : finitePositive(clip.playbackRate, 1),
        reversed: take ? Boolean(take.reversed) : Boolean(clip.reversed),
        loopEnabled: take ? Boolean(take.loopEnabled) : Boolean(clip.loopEnabled),
        loopPeriodSec: clip.loopPeriodSec ?? null,
        midiTakeLengthSec: optimisticWindow
            ? (clip.midiTakeLengthSec ?? null)
            : (take!.midiTakeLengthSec ?? null),
    };
}

/**
 * 解析"绑定指向哪条 Take"（只做身份，不做窗口）。
 *
 * 空绑定 = 跟随 active；但混合 Clip 的 active 可能是音频，而编辑器是 MIDI 编辑器，
 * 因此退回第一条 MIDI Take。绑定指向一条**音频** Take 时同样退回 —— 那不是编辑器
 * 能编辑的东西，留在音频 Take 上只会让整块画布空白。
 */
export function resolveMidiTargetTake(
    clip: ClipInfo | null,
    takeId: string | null,
): ClipTakeInfo | null {
    if (!clip) return null;
    const takes = clip.takes ?? [];
    const explicit = takeId ? takes.find((take) => take.id === takeId) : undefined;
    if (explicit && isMidiTake(explicit)) return explicit;
    return resolveActiveMidiTake(clip);
}

/**
 * 解析"编辑器现在绑定的是哪条 Take"。
 *
 * 绑定 `takeId` 为空 = **跟随 active**。但"跟随 active"在混合 Clip 上不能直接取
 * `clip.activeTakeId`：active 可能是音频，而编辑器是 MIDI 编辑器。因此空绑定的
 * 语义是"active 是 MIDI 就用它，否则用第一条 MIDI Take"（`resolveActiveMidiTake`）。
 *
 * @returns 这个 Clip 里没有 MIDI 内容时返回 null（调用方据此进入草稿态）。
 */
export function resolveMidiEditorTarget(args: {
    readonly clip: ClipInfo | null;
    readonly takeId: string | null;
    /** 宿主是否允许写入（独立 App 恒真；插件按能力位）。 */
    readonly hostWritable: boolean;
    /** 插件里只有 active Take 可写；由调用方按宿主能力位算好。 */
    readonly takeReadonly?: boolean;
}): MidiEditorTarget | null {
    const { clip } = args;
    if (!clip) return null;
    const take = resolveMidiTargetTake(clip, args.takeId);
    if (!take && !clipHasMidiTake(clip)) return null;
    const contentKind: TakeContentKind = take
        ? resolveTakeContentKind(take)
        : resolveClipContentKind(clip);
    if (contentKind === "audio") return null;
    const readonlyReason: MidiEditorTarget["readonlyReason"] = !args.hostWritable
        ? "host"
        : args.takeReadonly
          ? "inactive_take"
          : null;
    return {
        clip,
        take,
        takeId: take?.id ?? null,
        contentKind,
        boundary: projectClipForTake(clip, take),
        role: contentKind === "pitch_reference" ? "pitch_reference" : "midi_take",
        writable: readonlyReason === null,
        readonlyReason,
    };
}
