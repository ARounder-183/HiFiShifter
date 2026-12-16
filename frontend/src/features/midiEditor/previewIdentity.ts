/**
 * 片段身份：**一条 MIDI / 音频片段到底是什么**（I28）。
 *
 * # 为什么需要这一层
 *
 * 在此之前，"这条片段是什么"由五个互不相干的字段各自回答：
 * `midiContentKind`（内容种类）、`midiPitchSource`（是不是来源）、`pitchSource`
 * （派生规则）、`preview.enabled`（是否试听）、`visibleChannels`（可见通道）。
 * 每个表面各取所需，于是同一个片段在四个地方长得完全不一样：
 *
 * | 表面 | 一条"当音高来源"的 MIDI 片段曾经长什么样 |
 * |---|---|
 * | 时间轴 body | **复调音符块**（跟不当来源时逐像素相同） |
 * | 参数编辑器 | 音符 div（最多 4000 个）+ 一条虚线参考线 |
 * | 卷帘 | 音符块 + 一条画错位置的青线 |
 * | 导出 / 装配 | 单线（压平后的派生行） |
 *
 * 四个表面里只有一个画对了。这不是"某处忘了改"，是"没有一处知道这条片段到底
 * 是什么"。身份就是"先回答我是谁，再决定我长什么样"。
 *
 * # 判据顺序即语义
 *
 * 1. **来源优先于内容种类**。一条当来源的片段**听起来**不是"这些音符"，而是
 *    "一条音高曲线"。画出音符块等于告诉用户"这里会响这些音"，而实际响的是
 *    派生线 —— 这是第五轮 Q3 的核心答案。
 * 2. 旧 `pitch_reference` 内容种类是历史形态的镜像，行为不变。
 * 3. 其余 MIDI take 画音符。
 * 4. 都不是 ⇒ 音频。
 */
import { resolveClipContentKind } from "../../utils/clipContentKind";
import { normalizePitchSourceState, type MidiPitchSourceOptions } from "./pitchSource";

/** 一条片段在**预览**上的身份（四选一，互斥）。 */
export type MidiPreviewIdentity =
    | { readonly kind: "audio" }
    | { readonly kind: "midiNotes"; readonly noteCount: number }
    | {
          readonly kind: "midiPitchSource";
          readonly options: MidiPitchSourceOptions;
          readonly noteCount: number;
      }
    | { readonly kind: "midiPitchReference" };

/** 身份的 kind 联合（供只关心"哪一种"的消费者使用）。 */
export type MidiPreviewIdentityKind = MidiPreviewIdentity["kind"];

/** 判据的输入（只读，结构兼容 `ClipInfo` / `SparseRenderClip` / 参数编辑器快照）。 */
export interface MidiPreviewIdentityFields {
    readonly midiContentKind?: "midi_take" | "pitch_reference" | string | null;
    readonly midiNoteCount?: number | null;
    readonly midiTakeNoteCount?: number | null;
    /**
     * 旧镜像音符（`midi_note_data`）。
     *
     * 【为什么要读它】旧载荷没有 `midi_content_kind`，也没有 `midi_note_count`，
     * 但**有**这串镜像音符 —— 按历史语义它就是音高参考。判据必须接住这个形状，
     * 否则老工程上的参考线会整条消失（"身份只有一个判据"不等于"只认新字段"）。
     */
    readonly midiNoteData?: readonly unknown[] | null;
    readonly midiTakeNoteData?: readonly unknown[] | null;
    /** 载荷形状（规则对象）或旧布尔；由 `normalizeMidiPitchSource` 归一化。 */
    readonly midiPitchSource?: unknown;
}

/**
 * 解析片段身份 —— **唯一**判据（I28）。
 *
 * 任何"这条片段该画波形 / 音符块 / 派生线"的问题都必须经过这里。两条静态门禁
 * 守住它：除本文件外不得同时比较 `midiContentKind` 与 `midiPitchSource`；
 * 且全仓不得再有第二个"是不是来源"的函数（旧的 `isPitchSourceClip` 已删除 ——
 * 它有两个调用点，各自都绕过了身份判据）。
 */
export function resolveMidiPreviewIdentity(
    clip: MidiPreviewIdentityFields | null | undefined,
): MidiPreviewIdentity {
    if (!clip) return { kind: "audio" };
    const content = resolveClipContentKind(clip);
    const noteCount = Math.max(0, Number(clip.midiTakeNoteCount ?? 0) || 0);
    // 判据只看 `enabled`：规则存在 ≠ 是来源（关闭后规则仍被保留，见 PitchSourceState）。
    const pitchSource = normalizePitchSourceState(clip.midiPitchSource);
    if (pitchSource.enabled && content !== "audio") {
        return { kind: "midiPitchSource", options: pitchSource.options, noteCount };
    }
    if (content === "pitch_reference") return { kind: "midiPitchReference" };
    // 旧镜像兜底：有镜像音符 = 音高参考（见 `midiNoteData` 的说明）。
    if (Array.isArray(clip.midiNoteData) && clip.midiNoteData.length > 0) {
        return { kind: "midiPitchReference" };
    }
    if (content === "midi_take") return { kind: "midiNotes", noteCount };
    return { kind: "audio" };
}

/** 这条片段是否是音高来源（身份判据的派生问题，不另设判据）。 */
export function isMidiPitchSourceIdentity(identity: MidiPreviewIdentity): boolean {
    return identity.kind === "midiPitchSource";
}
