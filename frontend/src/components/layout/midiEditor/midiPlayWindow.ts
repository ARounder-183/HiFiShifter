/**
 * 播放窗口的**纯规划**：这条片段播 take 的哪一段、播几遍、要不要画范围带 / 洗色。
 *
 * # 为什么需要一个纯函数
 *
 * 同一个事实有四个消费者：标尺上的范围带、画布的背景洗色、范围带右端的 `×N`、
 * 播放头旁的 `n/N`。四处各写一遍判据，就会出现"带子画了、洗色没画"，或者
 * "非 Loop 片段也写着 ×1"—— 那不是四个小缺陷，那是**四份事实**。
 *
 * 这里只回答数，不碰 DOM、不碰 canvas、不读设置：DOM 与 canvas 都消费它的输出。
 *
 * # 三个判据
 *
 * ```text
 * playedSpan = min(一遍跨度, 放置长度 × 速率)     // Loop 片段可能比一个周期还短
 * start      = 倒放 ? 锚点末端 − playedSpan : 取用起点
 * end        = start + playedSpan
 * showBand   = 起点 ≠ 0 或 末端 ≠ 内容末端 或 圈数 > 1
 * showWash   = 起点 > 0 或 末端 < 内容末端
 * ```
 *
 * 【为什么 `playedSpan` 不是直接取 `spanSec`】放置 2 秒、周期 4 秒的 Loop 片段
 * 只播 0..2，不是 0..4。范围带必须画"真的被播的那一段"。
 *
 * 【为什么洗色只在"有内容落在窗口之外"时出现】窗口比内容还宽（rate > 1）时，
 * 窗口之外只有空白，没有内容可洗 —— 那时只画范围带。反过来，给整块画布压一层
 * 灰会让用户以为"这块内容不属于我"，而它属于：只是这条片段不播它。
 */
import type { ClipConsumption } from "../../../features/timeline/clipConsumption";

/** 一份播放窗口的读数（源域秒）。 */
export interface MidiPlayWindow {
    /** 真的会被播的那一段的起点（源域秒）。 */
    readonly startSec: number;
    /** 真的会被播的那一段的末端（源域秒）。 */
    readonly endSec: number;
    /** 圈数（整数；最后不满一圈也算一圈）。播放头徽标的分母。 */
    readonly laps: number;
    /**
     * 范围带右端的圈数标签（精确值，如 `4.5`）；`null` = 只播一遍，不写标签。
     *
     * 【为什么与 `laps` 是两个数】`laps` 是"一共有几圈"（整数，用于 `n/N`），
     * 而标签要说的是"这条片段播了几遍"—— 4.5 圈就该写 `×4.5`，写成 `×5`
     * 会让用户以为最后那半圈也是满的。
     */
    readonly lapLabel: number | null;
    /** 要不要画标尺上的范围带。 */
    readonly showBand: boolean;
    /** 要不要在窗口之外的**背景**上洗一层淡色（音符不参与）。 */
    readonly showWash: boolean;
}

/** 浮点容差（秒）：与内核 `1e-9` 同一把尺子。 */
const EPS = 1e-9;

/** 圈数标签保留两位（`4.5` / `4.25`），够表达任何人类会做的循环长度。 */
function roundLaps(value: number): number {
    return Math.round(value * 100) / 100;
}

/**
 * 规划一份播放窗口。
 *
 * @param args.consumption 这条 take 怎么被片段消费；`null` ⇒ 没有窗口可画。
 * @param args.contentLengthSec take 的**内容长度**（源域秒）。它回答"内容到哪儿
 *        为止"，与"这条片段播到哪儿"是两个数 —— 洗色的右边界用的是它。
 * @returns `null` = 什么都不画（草稿 / 没有片段）。
 */
export function planMidiPlayWindow(args: {
    readonly consumption: ClipConsumption | null;
    readonly contentLengthSec: number;
}): MidiPlayWindow | null {
    const consumption = args.consumption;
    if (!consumption) return null;
    /*
     * 【为什么取 min】Loop 片段可能比一个周期还短（放置 2 秒、周期 4 秒）：
     * 这时它只播 0..2。范围带必须画"真的被播的那一段"。
     *
     * 【为什么倒放取末端】倒放从窗口**末端**往回播，所以短片段的可播段贴着
     * 锚点末端，而不是锚点起点。
     */
    const playedSpanSec = Math.min(
        consumption.spanSec,
        consumption.projectLengthSec * consumption.rate,
    );
    if (!(playedSpanSec > EPS)) return null;
    const startSec = consumption.reversed
        ? consumption.passEndSec - playedSpanSec
        : consumption.passStartSec;
    const endSec = startSec + playedSpanSec;
    const content = Number.isFinite(args.contentLengthSec) ? Math.max(0, args.contentLengthSec) : 0;
    const differs = Math.abs(startSec) > EPS || Math.abs(endSec - content) > EPS;
    const laps = consumption.laps;
    const ratio =
        consumption.passProjectSec > EPS
            ? consumption.projectLengthSec / consumption.passProjectSec
            : 1;
    return {
        startSec,
        endSec,
        laps,
        lapLabel: laps > 1 ? roundLaps(ratio) : null,
        showBand: differs || laps > 1,
        /*
         * 洗色只在"有内容落在窗口之外"时出现。窗口比内容还宽（rate > 1）时，
         * 窗口之外只有空白，没有内容可洗 —— 只画范围带。
         */
        showWash: startSec > EPS || endSec < content - EPS,
    };
}
