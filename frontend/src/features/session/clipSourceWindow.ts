/**
 * 片段**源窗口**的唯一解析与唯一写入口。
 *
 * # 它解决什么
 *
 * 崩溃现场唯一一个稳定复现、且与崩溃一一对应的状态破坏是：Slip 一次就把一条
 * 115 秒 MIDI Take 的存储窗口从 `[0, 115.211)` 塌成 `[99.211, 99.211)`（零宽），
 * 再一次变成 `[45.411, 45.411)`。
 *
 * 而窗口跨度是**所有** Loop / 回绕 / 平铺数学的周期来源：跨度归零之后，那条链
 * 退化成"每 1 帧一个周期"，一条 115 秒的片段被放大 23 042 倍。
 *
 * # 根因：谓词用错了
 *
 * 旧实现的判据是"有没有 `sourcePath`（源媒体）"：
 *
 * | 片段 | 旧谓词 | 正确谓词 |
 * |---|---|---|
 * | 纯 MIDI Take，正放 | 不派生 ⇒ 保持跨度 ⇒ **把 0 原样保留** | 派生（终点 = 起点 + 长度 × 速率） |
 * | 有源媒体，正放 | 派生 | 派生 |
 * | 倒放 / Loop（任意素材） | 锚点，平移 | 锚点，平移 |
 *
 * 正确的判据是**锚点语义**：`source_end_sec` 是不是一个独立事实。
 * 非 Loop 正放的终点由"起点 + 长度 × 速率"决定，写进去的值没有意义；
 * 倒放与 Loop 的终点是锚点，必须跟着平移。
 *
 * # 为什么纯 MIDI Take 会拿到 0
 *
 * lite 载荷里的纯 MIDI 片段**可以不带** `sourceEndSec`（见 `resolveMidiClipWindow`
 * 的三级兜底注释）。前端把它读成 `0`，于是"保持跨度"这条分支保住的恰好是
 * "跨度 0"。
 *
 * # 与 `slipWindow` 的关系
 *
 * `slipWindow.computeSlipWindow` 保留为稳定入口（既有单测与两个调用点不破），
 * 内部改为委托本模块的 {@link proposeSourceWindow}。这样"窗口怎么算"与"窗口
 * 什么时候可以写"只有一个实现。
 */

/** 判"塌陷"的容差：与内核 `1e-9` 同一把尺子。 */
const COLLAPSE_EPSILON = 1e-9;

/**
 * 派生窗口的**最小跨度**。
 *
 * 零长度片段（`lengthSec = 0`）的派生跨度是 0 —— 那会让"跨度必须为正"这条
 * 不变量在合法输入上失效。1 µs 远小于任何可听的时长，同时保证后续除法不会
 * 出现 `0/0`。
 */
const MIN_SPAN_SEC = 1e-6;

/** Slip 平移量的上下限：与内核 `±1e6` 同一口径（见 `computeSlipWindow` 的说明）。 */
const MAX_SHIFT_SEC = 1_000_000;

export interface ClipSourceWindowInput {
    readonly sourceStartSec?: number | null;
    readonly sourceEndSec?: number | null;
    readonly lengthSec?: number | null;
    readonly playbackRate?: number | null;
    readonly reversed?: boolean;
    readonly loopEnabled?: boolean;
    /** 内容时长（Loop 的回绕周期 / 媒体总时长）；未知为 null。 */
    readonly contentDurSec?: number | null;
}

export interface ClipSourceWindow {
    /** 存储的起点（可为负 = 前导静音）。 */
    readonly startSec: number;
    /** **派生**的终点（消费窗口右端）。非 Loop 正放 = 起点 + 长度 × 速率。 */
    readonly endSec: number;
    /** 存储的终点原值（可能是 NaN —— 载荷没给）。 */
    readonly storedEndSec: number;
    /** `endSec − startSec`。非 Loop 正放恒 > 0；Loop 倒绕窗口可为负。 */
    readonly spanSec: number;
    /** `source_end_sec` 是否是**独立锚点**（= `loopEnabled || reversed`）。 */
    readonly anchored: boolean;
}

export interface SourceWindowProposal {
    readonly sourceStartSec: number;
    readonly sourceEndSec: number;
}

function finiteOr(value: unknown, fallback: number): number {
    const numeric = Number(value);
    return Number.isFinite(numeric) ? numeric : fallback;
}

/** |playbackRate|，恒 > 0（与 `resolveMidiClipWindow` 同一口径）。 */
function absRate(value: unknown): number {
    const rate = Math.abs(Number(value) || 1);
    return Number.isFinite(rate) && rate > 1e-6 ? rate : 1;
}

/** 一条片段**消费掉**的源域时长（长度 × 速率），恒 ≥ {@link MIN_SPAN_SEC}。 */
function consumedSpanSec(input: ClipSourceWindowInput): number {
    const length = Math.max(0, finiteOr(input.lengthSec, 0));
    return Math.max(MIN_SPAN_SEC, length * absRate(input.playbackRate));
}

/** `source_end_sec` 是否是独立锚点。**这是全仓唯一的判据**（I-05）。 */
export function isSourceWindowAnchored(input: {
    readonly reversed?: boolean;
    readonly loopEnabled?: boolean;
}): boolean {
    return Boolean(input.loopEnabled) || Boolean(input.reversed);
}

/**
 * 解析一条片段的源窗口。
 *
 * @returns null = 无法修复（调用方必须按"没有内容"处理，而不是拿一个零跨度
 *          窗口继续算下去）。
 */
export function resolveClipSourceWindow(input: ClipSourceWindowInput): ClipSourceWindow | null {
    const startSec = finiteOr(input.sourceStartSec, 0);
    const storedEndSec = finiteOr(input.sourceEndSec, Number.NaN);
    const anchored = isSourceWindowAnchored(input);
    const consumed = Math.max(MIN_SPAN_SEC, consumedSpanSec(input));

    if (!anchored) {
        // 派生语义：终点只由起点、长度与速率决定，**不读**存储值。
        return {
            startSec,
            endSec: startSec + consumed,
            storedEndSec,
            spanSec: consumed,
            anchored: false,
        };
    }

    let endSec = storedEndSec;
    if (!Number.isFinite(endSec) || Math.abs(endSec - startSec) <= COLLAPSE_EPSILON) {
        // 锚点塌了：先按内容时长修（Loop 的一个完整周期），否则退回消费跨度。
        const contentDur = finiteOr(input.contentDurSec, Number.NaN);
        endSec =
            Boolean(input.loopEnabled) &&
            Number.isFinite(contentDur) &&
            contentDur > COLLAPSE_EPSILON
                ? startSec + contentDur
                : startSec + consumed;
    }
    const spanSec = endSec - startSec;
    if (!(Math.abs(spanSec) > COLLAPSE_EPSILON)) return null;
    return { startSec, endSec, storedEndSec, spanSec, anchored: true };
}

/**
 * Slip / trim 的**唯一写入口**：把窗口整体平移 `shiftSec`，并保证结果可用。
 *
 * 【方向语义】`shiftSec` 是**窗口平移量**（正 = 向素材后段平移）。倒放的播放
 * 时间轴是镜像的，源窗口必须沿指针**反方向**平移 —— 这一步在这里做，调用方只管
 * 屏幕位移与它的换算。
 *
 * @returns null = 这一帧不写（调用方沿用上一帧的合法窗口）。
 */
export function proposeSourceWindow(
    input: ClipSourceWindowInput,
    shiftSec: number,
): SourceWindowProposal | null {
    if (!Number.isFinite(shiftSec)) return null;
    const rate = absRate(input.playbackRate);
    const clamped = Math.max(-MAX_SHIFT_SEC, Math.min(MAX_SHIFT_SEC, shiftSec));
    const deltaSrcSec = clamped * rate * (input.reversed ? -1 : 1);

    const current = resolveClipSourceWindow(input);
    const startSec = finiteOr(input.sourceStartSec, 0);
    // 没有可用窗口时以"起点 + 消费跨度"为基准，而不是以塌陷的存储值为基准。
    const baseEndSec = current === null ? startSec + consumedSpanSec(input) : current.endSec;

    let nextSourceStart = startSec + deltaSrcSec;
    let nextSourceEnd = baseEndSec + deltaSrcSec;

    if (input.loopEnabled) {
        /*
         * Loop：两端对内容时长取模环绕（floor_mod），与渲染/引擎的回绕映射一致。
         *
         * 【为什么环绕之后还要看一眼跨度】当窗口跨度**恰好等于一个完整周期**时，
         * 两端环绕到同一点 —— 跨度 0。那不是一个"锚点更精确"的结果，而是把一个
         * 合法窗口写坏：跨度是"这条片段消费多长素材"的唯一记录。
         * 环绕塌陷时保留**未环绕**的平移量：引擎与渲染对锚点做的都是 floor_mod，
         * 存 1e5 与存 0 等价，而跨度 4 与跨度 0 不等价。
         */
        const contentDur = finiteOr(input.contentDurSec, Number.NaN);
        if (Number.isFinite(contentDur) && contentDur > COLLAPSE_EPSILON) {
            const wrappedStart = ((nextSourceStart % contentDur) + contentDur) % contentDur;
            const wrappedEnd = ((nextSourceEnd % contentDur) + contentDur) % contentDur;
            if (Math.abs(wrappedEnd - wrappedStart) > COLLAPSE_EPSILON) {
                nextSourceStart = wrappedStart;
                nextSourceEnd = wrappedEnd;
            }
        }
    } else if (!input.reversed) {
        /*
         * 非 Loop **正放**：派生窗口模型 —— 终点 = 起点 + 长度 × 速率。
         *
         * 【为什么纯 MIDI Take 也走这里】这是本轮修掉的那条分支。旧实现把它归到
         * "锚点"一侧（因为它没有 `sourcePath`），于是 Slip 只做整体平移，
         * 把"跨度 0"原样保留下来 —— 而那正是后面所有平铺爆炸的周期来源。
         */
        nextSourceEnd = nextSourceStart + consumedSpanSec(input);
    }
    // 其余分支（倒放）：只做整体平移，保持跨度。

    if (!Number.isFinite(nextSourceStart) || !Number.isFinite(nextSourceEnd)) return null;
    /*
     * 【最后一道闸】塌陷窗口绝不离开本函数。
     *
     * 上一步在 Loop 环绕跨越边界时可能给出 `end < start` —— 那是合法的"环绕窗口"
     * （引擎与渲染都按 floor_mod 处理），因此判据是**跨度绝对值**而不是符号。
     * 只有真正的零跨度才是非法状态：它让所有周期数学退化成"每 1 帧一个周期"。
     */
    if (!(Math.abs(nextSourceEnd - nextSourceStart) > COLLAPSE_EPSILON)) return null;
    return { sourceStartSec: nextSourceStart, sourceEndSec: nextSourceEnd };
}

/** 一条窗口是否可用（供 reducer / 命令层共用同一判据）。 */
export function isUsableSourceWindow(startSec: unknown, endSec: unknown): boolean {
    const start = Number(startSec);
    const end = Number(endSec);
    if (!Number.isFinite(start) || !Number.isFinite(end)) return false;
    return Math.abs(end - start) > COLLAPSE_EPSILON;
}
