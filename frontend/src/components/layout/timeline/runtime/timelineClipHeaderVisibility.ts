/**
 * Clip header 的控件可见性档位。
 *
 * 三个输入各回答一件事：
 * - `widthPx`：还有多少横向空间（档位表）。
 * - `contentKind`：这是音频 / MIDI 内容 / 旧音高参考（决定哪些控件**有意义**）。
 * - `identityKind`：这条片段在**预览**上是什么（决定身份徽标）。它与 contentKind
 *   正交 —— 一条 `midi_take` 既可能是 `midiNotes`（画音符块）也可能是
 *   `midiPitchSource`（画派生线）。
 *
 * 【为什么身份徽标是必需的】当一条片段是音高来源时，时间轴 body 不再画音符块
 * （画的是它产生的派生线）。少了音符块，"里面有没有东西"就失去了视觉证据 ——
 * 徽标是那个补偿：它说"这是一条来源"，tooltip 说"规则是什么"。
 */
export type TimelineClipHeaderContentKind = "audio" | "pitch_reference" | "midi_take";

/** 预览身份（与 `features/midiEditor/previewIdentity` 的四选一同一份）。 */
export type TimelineClipIdentityKind =
    "audio" | "midiNotes" | "midiPitchSource" | "midiPitchReference";

/**
 * 【宽度阶梯就是优先级】档位阈值按“空间不够时先牺牲谁”排定：
 * 增益旋钮 → 链 → 静音 → 共振峰 → 增益读数 → 倍率 → 名称。
 * 传进来的 `widthPx` 是**可见宽度**（sticky header 下的可用宽度）时，这个阶梯
 * 就是「尽量多展示控件」的取舍结果：放得下的档位全开，放不下的档位整组隐藏，
 * 不会出现半截控件。
 */
export function resolveTimelineClipHeaderVisibility(
    widthPx: number,
    contentKind: TimelineClipHeaderContentKind | boolean = "audio",
    identityKind: TimelineClipIdentityKind | null = null,
): {
    showAny: boolean;
    showChain: boolean;
    showMute: boolean;
    showFormant: boolean;
    showGainKnob: boolean;
    showPlaybackRate: boolean;
    showGainLabel: boolean;
    showName: boolean;
    /** `SRC` 徽标：这条片段是音高来源。 */
    showSourceBadge: boolean;
    /** `MIDI` 徽标：这条片段是普通 MIDI 内容。 */
    showMidiBadge: boolean;
} {
    const width = Math.max(0, widthPx);
    // boolean 是旧调用形态的兼容别名：true = 旧音高参考语义。
    const kind: TimelineClipHeaderContentKind =
        contentKind === true ? "pitch_reference" : contentKind === false ? "audio" : contentKind;
    /*
     * 阈值：`SRC` 三个字母比 `MIDI` 四个字母窄，但徽标宽度是固定的两档；
     * 两者都要求"徽标 + 至少几个字符的名字"放得下。52 / 40 与 `showMute` 的
     * 52 同源（同一行里至少要能站住一个控件）。
     */
    const badges = {
        showSourceBadge: identityKind === "midiPitchSource" && width >= 52,
        showMidiBadge: identityKind === "midiNotes" && width >= 40,
    };

    if (kind === "pitch_reference") {
        return {
            showAny: width >= 52,
            showChain: width >= 52,
            showMute: width >= 52,
            showFormant: false,
            showGainKnob: false,
            showGainLabel: width >= 96,
            showPlaybackRate: width >= 116,
            showName: width >= 152,
            ...badges,
        };
    }

    // MIDI Take 是**普通内容片段**：增益/静音/链/速率全部沿用音频阈值，
    // 只隐藏共振峰（它只对音频共振峰分析有意义）。音高参考仍走上面的
    // 精简布局：它的增益不参与音高覆盖，显示旋钮会制造"调了没反应"的假象。
    return {
        showAny: width >= 32,
        showChain: width >= 36,
        showMute: width >= 52,
        showFormant: kind === "audio" && width >= 68,
        showGainKnob: width >= 32,
        showGainLabel: width >= 96,
        showPlaybackRate: width >= 116,
        showName: width >= 152,
        ...badges,
    };
}
