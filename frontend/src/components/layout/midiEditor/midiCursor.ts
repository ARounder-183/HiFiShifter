/**
 * 卷帘的**光标语义**（纯函数）。
 *
 * # 为什么光标也要有唯一真值
 *
 * 光标的含义是“这一下按下去会发生什么”：移动、拉伸、画、擦、框选、平移。
 * 它与命中测试共用同一份几何（midiHitTest），因此不能在组件里各写一套三元式 ——
 * 那正是“看起来是拉伸光标、拖出来却是移动”的来源。
 *
 * # 为什么不再有“工具”
 *
 * 旧实现的光标按 `tool === "draw" | "erase"` 分三支。工具模式删除之后，光标只描述
 * **这一下会发生什么**：空白且可写 = 十字（画音符），音符主体 = move，边缘 =
 * ew-resize，按住擦除修饰键 = not-allowed。这才是 REAPER 的表达。
 *
 * # 只读恒为 default
 *
 * 只读形态下拖动不会改变任何东西；给出 move / ew-resize 光标等于承诺一个做不到的
 * 动作。DAW 里只读轨道的光标恒为箭头，这条照抄。
 */

/** 卷帘上可能出现的光标。 */
export type MidiCursor =
    "default" | "move" | "ew-resize" | "crosshair" | "grabbing" | "ns-resize" | "not-allowed";

/** 光标判定的输入。 */
export interface MidiCursorInput {
    /** 命中的音符；null = 空白。只关心它是否落在左右边缘带上。 */
    readonly hit: { readonly edge: "left" | "right" | null } | null;
    /** 是否有手势正在进行（拖动中一律 grabbing）。 */
    readonly dragging: boolean;
    /** 指针是否悬停在力度柱上（力度行的可拖区）。 */
    readonly overVelocityBar: boolean;
    /** 能否写入；false 时恒为 default。 */
    readonly canWrite: boolean;
    /** 是否按住了“擦除”修饰键（Alt）。 */
    readonly eraseModifier?: boolean;
}

/**
 * 判定光标。
 *
 * 顺序即优先级：
 *
 * 1. 只读 → default（不承诺任何动作）
 * 2. 拖动中 → grabbing
 * 3. 力度柱 → ns-resize（上下拖动改力度）
 * 4. 擦除修饰键 → not-allowed（按下会删，不是移动）
 * 4b. 擦除修饰键 + 右缘 → ew-resize（那是**时间伸缩**，不是擦除）
 * 5. 命中边缘 → ew-resize；命中主体 → move
 * 6. 空白且可写 → crosshair（左键按下即画）
 */
export function midiCursorFor(input: MidiCursorInput): MidiCursor {
    if (!input.canWrite) return "default";
    if (input.dragging) return "grabbing";
    if (input.overVelocityBar) return "ns-resize";
    /*
     * Alt + **右缘** = 时间伸缩（与片段边缘的时间伸缩同一条语言）。
     * 它承诺的是"拉长 / 缩短"，不是"删除" —— 光标必须说同一句话。
     */
    if (input.eraseModifier) return input.hit?.edge === "right" ? "ew-resize" : "not-allowed";
    if (!input.hit) return "crosshair";
    return input.hit.edge ? "ew-resize" : "move";
}
