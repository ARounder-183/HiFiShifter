/**
 * 预览形态（LOD）的**迟滞与手势冻结**（I46）。
 *
 * # 它取代了什么
 *
 * 旧实现是一条单阈值链：
 *
 * ~~~ts
 * if (notesPerPixel <= 0.5) return blocks;
 * if (columns < 48) return profile;
 * return grid;
 * ~~~
 *
 * 三种模式的**厚度规则完全不同**（blocks 是逐枚块、grid 是整行 run、profile 是
 * p10–p90 带），而"每像素多少枚音符"在 Slip 拖动期间逐帧变化 —— 于是一条片段会在
 * "细横条"与"厚色带"之间反复切换。用户按住 Alt 拖动时看到的"线在跳、粗细不一"，
 * 一半来自这里（另一半来自行格栅，见 `pitchLattice`）。
 *
 * # 现在的两条规则
 *
 * 1. **双阈值迟滞**：进入与退出用不同的阈值，带内的抖动不翻转；
 * 2. **手势冻结**：手势进行中恒等返回上一次的模式。冻结只影响 LOD 与音域，
 *    **不影响窗口** —— 窗口必须逐帧更新，否则 Slip 时画面完全不动（历史上修过）。
 *
 * # 阈值取值
 *
 * | 迁移 | 阈值 | 理由 |
 * |---|---|---|
 * | blocks → grid | `notesPerPx > 0.50` | 与既有常量同值 |
 * | grid → blocks | `notesPerPx < 0.35` | 30% 迟滞，覆盖 Slip 期间可见音符数的正常波动 |
 * | grid → profile | `columns < 48` | 窗口化之后 `columns` 是物理像素，等价于"片段 < 48 物理像素" |
 * | profile → grid | `columns >= 64` | 迟滞 |
 */

/** 预览形态。 */
export type PreviewLodMode = "blocks" | "grid" | "profile";

/** 进入 grid 的密度阈值（每 CSS 像素超过半枚就认为块会互相盖住）。 */
export const MIDI_PREVIEW_LOD_BLOCKS_ENTER = 0.5;

/** 退回 blocks 的密度阈值（迟滞带的下沿）。 */
export const MIDI_PREVIEW_LOD_BLOCKS_EXIT = 0.35;

/** 进入 profile 的列数阈值。 */
export const MIDI_PREVIEW_LOD_PROFILE_ENTER_COLUMNS = 48;

/** 退回 grid 的列数阈值（迟滞带的上沿）。 */
export const MIDI_PREVIEW_LOD_PROFILE_EXIT_COLUMNS = 64;

/**
 * 解析本次预览的形态。
 *
 * @param args.notesPerPx 每 CSS 像素的可见音符数。
 * @param args.columns 本次窗口的列数。
 * @param args.previous 上一次的形态（`null` = 没有历史，按阈值直判）。
 * @param args.frozen 手势进行中：形态冻结，不允许翻转。
 */
export function resolvePreviewLod(args: {
    readonly notesPerPx: number;
    readonly columns: number;
    readonly previous: PreviewLodMode | null;
    readonly frozen: boolean;
}): PreviewLodMode {
    const previous = args.previous ?? null;
    // 冻结只对"已经有形态"的帧生效：没有历史时没有任何东西可冻结。
    if (args.frozen && previous !== null) return previous;

    const notesPerPx = Number.isFinite(args.notesPerPx) ? args.notesPerPx : 0;
    const columns = Math.max(1, Number.isFinite(args.columns) ? args.columns : 1);

    /*
     * 第一步：要不要逐枚画。
     *
     * 【为什么只有"已经在密集档"才用低阈值】迟滞的方向是**留住现状**：
     * - 已经在 grid / profile：密度要跌破**低**阈值才回到 blocks（避免抖动）；
     * - 已经在 blocks、或没有历史：要超过**高**阈值才离开 —— 没有历史时用高阈值
     *   意味着"首帧的分类与旧实现的单阈值完全一致"，迟滞只在此后生效。
     */
    const wasDense = previous === "grid" || previous === "profile";
    const dense =
        notesPerPx > (wasDense ? MIDI_PREVIEW_LOD_BLOCKS_EXIT : MIDI_PREVIEW_LOD_BLOCKS_ENTER);
    if (!dense) return "blocks";

    // 第二步：栅格还是轮廓（同一条规则：只有已经在 profile 才用退出阈值）。
    const narrow =
        columns <
        (previous === "profile"
            ? MIDI_PREVIEW_LOD_PROFILE_EXIT_COLUMNS
            : MIDI_PREVIEW_LOD_PROFILE_ENTER_COLUMNS);
    return narrow ? "profile" : "grid";
}
