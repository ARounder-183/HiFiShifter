/**
 * 一条片段**怎么消费**它那份 take —— 全仓唯一的源域 ↔ 工程域换算。
 *
 * # 为什么必须只有一个实现
 *
 * "这个工程秒对应 take 的哪一秒"曾经有三份答案：
 *
 * | 谁 | 周期从哪来 |
 * |---|---|
 * | 引擎 `state/model.rs::clip_playback_window_sec` | take 内容长度（`effective_length_sec`） |
 * | 时间轴 `utils/loopRender` + `pitchCurve` | 同上 |
 * | MIDI 卷帘 `features/midiEditor/itemWindow` | 存储的源窗口跨度 |
 *
 * 前两份读了内容长度，第三份没读 —— 于是"改完 take 的内容长度之后，卷帘的播放头
 * 还按旧周期映射"。那不是三个模块各自的 bug，那是**三个实现**这个事实本身。
 *
 * 现在只剩这一份：卷帘、时间轴、鬼影、音高曲线全部从这里取周期与锚点。
 *
 * # 三个约定（每个都对应一条不变式）
 *
 * 1. **周期 = take 的内容长度**（I201）。宿主给了 SECTION（`loopPeriodSec`）时
 *    用宿主的；都没有时才退回存储窗口跨度 —— 与引擎 `clip_loop_period_sec`
 *    的取值顺序逐字段一致。
 * 2. **换算不钳制**（I202）。工程域与源域之间是线性（Loop 取模）关系，片段之外
 *    的输入给出片段之外的输出；"在不在片段里"是**另一个问题**（`inClip`），
 *    由调用方各自决定要不要在意。钳制会让 `画(点(x)) ≠ x` —— 用户点 6 秒、
 *    光标画在 4 秒。
 * 3. **一遍取用跨度**（`spanSec`）回答"这条片段播了 take 的哪一段"。非 Loop 是
 *    `放置长度 × 速率`；Loop 是**一个周期**（不是放置长度 —— 放置 8 秒、周期
 *    4 秒的片段播了两圈，不是一遍 8 秒）。
 *
 * # 与引擎的字段级对应
 *
 * | 本模块 | 引擎 |
 * |---|---|
 * | `rate` | `clip_playback_window_sec` 的 rate 夹取（`finite && > 1e-6`，否则 1） |
 * | `storedWindowStartSec/EndSec` | `(clip.source_start_sec, clip.source_end_sec)` |
 * | `passStartSec/passEndSec`（非 Loop） | `clip_playback_window_sec` |
 * | `cycleSec` | `clip_loop_period_sec` → `clip_loop_wrap_total_sec` |
 * | `forwardAnchorSec` | `clip_loop_cycle_span_sec` 的正放锚点 |
 * | `reverseAnchorSec` | 同上的倒放锚点末端（只钳内容长度上界，不做 max(0)） |
 *
 * 【为什么 rate 不再夹到 [0.1, 10]】旧 `itemWindow` 另加了这一层夹取，而引擎与
 * 时间轴都没有。同一个片段在卷帘里按 0.1 映射、在时间轴上按 0.05 映射，就是本文
 * 开头那类偏移的同一个成因。夹取应当只有一处，且那一处是引擎。
 */
import { floorMod } from "../../utils/floorMod";

/** 解析消费所需的全部事实（结构上兼容 `ClipInfo`，便于纯函数单测）。 */
export interface ClipConsumptionFacts {
    /** 片段在工程域的起点（秒）。 */
    readonly startSec: number;
    /** 片段在工程域的**放置**长度（秒）。 */
    readonly lengthSec: number;
    readonly sourceStartSec: number;
    readonly sourceEndSec: number;
    readonly playbackRate: number;
    readonly reversed: boolean;
    readonly loopEnabled: boolean;
    /** 宿主给的循环周期（REAPER 的 SOURCE SECTION）。null = 用内容长度。 */
    readonly loopPeriodSec?: number | null;
    /** take 的内容长度 = `effective_length_sec`（后端唯一权威）。 */
    readonly contentLengthSec?: number | null;
}

/**
 * `ClipInfo` 形状的片段事实。
 *
 * 与 {@link ClipConsumptionFacts} 的唯一差别：这里的窗口字段是可缺省的，因为
 * lite 载荷里的纯 MIDI 片段**可以不带** `sourceEndSec`（见
 * `features/session/clipSourceWindow` 的说明）。缺省值由本模块派生，不由调用方拼。
 */
export interface ClipConsumptionSource {
    readonly startSec: number;
    readonly lengthSec: number;
    readonly sourceStartSec?: number | null;
    readonly sourceEndSec?: number | null;
    readonly playbackRate?: number | null;
    readonly reversed?: boolean | null;
    readonly loopEnabled?: boolean | null;
    readonly loopPeriodSec?: number | null;
    readonly midiTakeLengthSec?: number | null;
}

/** 一份片段的完整消费描述（纯数据，可序列化比较）。 */
export interface ClipConsumption {
    /** 播放速率（与引擎同一夹取）。 */
    readonly rate: number;
    readonly reversed: boolean;
    readonly loop: boolean;
    readonly projectStartSec: number;
    readonly projectLengthSec: number;
    /** 存储的源窗口（Loop 的锚点相位就在这一对里；非 Loop 只有显示意义）。 */
    readonly storedWindowStartSec: number;
    readonly storedWindowEndSec: number;
    /** take 的内容长度（0 = 未知）。标尺的循环点用它判断"要不要多画一条线"。 */
    readonly contentLengthSec: number;
    /** 一遍取用跨度的起点（源域）。正放 / Loop = 锚点起点；倒放 = 锚点末端 − span。 */
    readonly passStartSec: number;
    readonly passEndSec: number;
    /** 一遍取用跨度（源域秒）：非 Loop = `放置长度 × 速率`；Loop = 一个周期。 */
    readonly spanSec: number;
    /**
     * 循环周期（源域秒）：Loop = 宿主 SECTION ?? 内容长度 ?? 存储窗口跨度；
     * 非 Loop = `spanSec`（没有周期这个概念，但保持字段恒有值）。
     */
    readonly cycleSec: number;
    /** 周期是否来自真实内容（而不是退化的存储窗口跨度）。 */
    readonly cycleFromContent: boolean;
    /** 正放锚点（与引擎 `floor_mod` 同一约定）。 */
    readonly forwardAnchorSec: number;
    /** 倒放锚点末端（只钳内容长度上界，**不做** max(0)）。 */
    readonly reverseAnchorSec: number;
    /** 工程域一遍的长度（秒）= `spanSec / rate`。 */
    readonly passProjectSec: number;
    /** 圈数（非 Loop 恒 1）。 */
    readonly laps: number;
}

/** 工程秒 → 源域秒的结果。 */
export interface SourceAtProject {
    readonly sourceSec: number;
    /** 这个工程秒落在第几圈（**0 基**；非 Loop 恒 0）。 */
    readonly lap: number;
    /** 这个工程秒在不在片段的放置范围里（`inClip === false` 不代表 sourceSec 无意义）。 */
    readonly inClip: boolean;
}

/** 源域秒 → 工程秒的结果。 */
export interface ProjectAtSource {
    readonly projectSec: number;
    readonly lap: number;
}

/** 浮点比较的容差（秒）：与内核 `1e-9` 同一把尺子。 */
const EPS = 1e-9;

/**
 * 取一个有限数；非法值用兜底，并把 `-0` 归一成 `0`。
 *
 * 【为什么归一 -0】它在数学上与 0 没有区别，但在 `Object.is` / `toBe` /
 * JSON 里是另一个值。窗口字段里出现 `-0` 的唯一后果是让某条断言莫名其妙地红。
 */
function num(value: unknown, fallback: number): number {
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) return fallback;
    return numeric === 0 ? 0 : numeric;
}

/**
 * 播放速率的夹取 —— 与引擎 `clip_playback_window_sec` **逐字一致**。
 *
 * 见文件头"为什么 rate 不再夹到 [0.1, 10]"。
 */
function safeRate(value: unknown): number {
    const rate = Number(value);
    return Number.isFinite(rate) && rate > 1e-6 ? rate : 1;
}

/**
 * 解析一条片段的消费描述。
 *
 * 取值顺序即语义（每一步都对应一条实测过的缺陷，改动前先读文件头）：
 *
 * 1. 速率与长度先归一（非法值不传播）；
 * 2. 周期 = 宿主 SECTION → 内容长度 → 存储窗口跨度；
 * 3. 一遍跨度 = Loop ? 周期 : `放置长度 × 速率`；
 * 4. 倒放锚点 = `min(存储末端, 内容长度)`（内容未知时用存储末端）。
 */
export function resolveClipConsumption(facts: ClipConsumptionFacts): ClipConsumption {
    const rate = safeRate(facts.playbackRate);
    const projectStartSec = Math.max(0, num(facts.startSec, 0));
    const projectLengthSec = Math.max(0, num(facts.lengthSec, 0));
    const storedStart = num(facts.sourceStartSec, 0);
    const storedEnd = num(facts.sourceEndSec, storedStart);
    const reversed = Boolean(facts.reversed);
    const loop = Boolean(facts.loopEnabled);

    const contentLengthSec = num(facts.contentLengthSec, 0);
    const contentKnown = contentLengthSec > EPS;
    const hostPeriodSec = num(facts.loopPeriodSec, 0);
    const hostPeriodKnown = hostPeriodSec > EPS;
    const storedSpanSec = Math.abs(storedEnd - storedStart);

    /*
     * 周期。三者都不是时退化到存储窗口跨度 —— 那是**退化**，不是正解：
     * `cycleFromContent` 把它标出来，调用方据此决定"回绕点要不要算头部进入段"。
     */
    const cycleSec = !loop
        ? Math.max(0, projectLengthSec * rate)
        : hostPeriodKnown
          ? hostPeriodSec
          : contentKnown
            ? contentLengthSec
            : storedSpanSec;

    // 一遍跨度：Loop 只播一个周期，不是整个放置长度。
    const spanSec = loop ? cycleSec : Math.max(0, projectLengthSec * rate);

    const forwardAnchorSec = storedStart;
    /*
     * 倒放锚点末端：与后端 `midi_remap_context` / `resolveLoopCycleDescriptor`
     * 同约定 —— 只 clamp 到内容长度上界，**不做 max(0)**。负的存储末端（slip /
     * 左延伸可达）由 `floorMod` 统一环绕；这里若钳到 0，曲线与音频会出现恒定相位差。
     */
    const reverseAnchorSec =
        loop && contentKnown ? Math.min(storedEnd, contentLengthSec) : storedEnd;

    let passStartSec: number;
    let passEndSec: number;
    if (reversed) {
        passEndSec = loop ? reverseAnchorSec : storedEnd;
        passStartSec = passEndSec - spanSec;
    } else {
        passStartSec = forwardAnchorSec;
        passEndSec = passStartSec + spanSec;
    }

    const passProjectSec = rate > 0 ? spanSec / rate : spanSec;
    const laps =
        loop && passProjectSec > EPS
            ? Math.max(1, Math.ceil(projectLengthSec / passProjectSec - EPS))
            : 1;

    return {
        rate,
        reversed,
        loop,
        projectStartSec,
        projectLengthSec,
        storedWindowStartSec: storedStart,
        storedWindowEndSec: storedEnd,
        contentLengthSec: contentKnown ? contentLengthSec : 0,
        passStartSec,
        passEndSec,
        spanSec,
        cycleSec,
        cycleFromContent: loop && (hostPeriodKnown || contentKnown),
        forwardAnchorSec,
        reverseAnchorSec,
        passProjectSec,
        laps,
    };
}

/**
 * 从 `ClipInfo` 形状的片段解析消费描述。
 *
 * 【为什么 `sourceEndSec` 要派生】lite 载荷里的纯 MIDI 片段可以不带它（读成
 * `NaN` / `undefined`）。正放非 Loop 的终点本来就等于
 * `起点 + 放置长度 × 速率`，而 Loop / 倒放的终点是锚点 —— 一个**缺失的锚点**
 * 唯一可解释的值就是"从起点铺满一遍"。把它读成 0 会让整条片段塌成零宽窗口。
 */
export function resolveClipConsumptionFromClip(clip: ClipConsumptionSource): ClipConsumption {
    const rate = safeRate(clip.playbackRate);
    const sourceStartSec = num(clip.sourceStartSec, 0);
    const derivedEndSec = sourceStartSec + Math.max(0, num(clip.lengthSec, 0)) * rate;
    return resolveClipConsumption({
        startSec: num(clip.startSec, 0),
        lengthSec: num(clip.lengthSec, 0),
        sourceStartSec,
        sourceEndSec: num(clip.sourceEndSec, derivedEndSec),
        playbackRate: rate,
        reversed: Boolean(clip.reversed),
        loopEnabled: Boolean(clip.loopEnabled),
        loopPeriodSec: clip.loopPeriodSec ?? null,
        contentLengthSec: clip.midiTakeLengthSec ?? null,
    });
}

/**
 * 草稿 take 的消费描述：源域与工程域同起点、无速率、无倒放、无 Loop。
 *
 * 草稿还没有片段，所以"这条 take 被谁消费"的答案是"它就是整段工程域"。
 * 把它也写成 `ClipConsumption` 而不是 `null`，是为了让下游不必写两种分支 ——
 * 旧实现里 `window == null` 这条分支只在草稿上走，于是它从来没有被真实数据验证过。
 */
export function resolveDraftConsumption(lengthSec: number): ClipConsumption {
    const length = Math.max(0, num(lengthSec, 0));
    return {
        rate: 1,
        reversed: false,
        loop: false,
        projectStartSec: 0,
        projectLengthSec: length,
        storedWindowStartSec: 0,
        storedWindowEndSec: length,
        contentLengthSec: length,
        passStartSec: 0,
        passEndSec: length,
        spanSec: length,
        cycleSec: length,
        cycleFromContent: false,
        forwardAnchorSec: 0,
        reverseAnchorSec: length,
        passProjectSec: length,
        laps: 1,
    };
}

/**
 * 这个工程秒落在第几圈（**0 基**；非 Loop 恒 0）。
 *
 * 【为什么单独导出】"保留当前圈"的定位策略与 `projectToSource` 必须用**同一个**
 * 圈号，否则两者会在周期边界上各说一套（一个说第 2 圈、一个说第 1 圈）。
 */
export function lapAtProject(consumption: ClipConsumption, projectSec: number): number {
    if (!consumption.loop) return 0;
    if (!Number.isFinite(projectSec)) return 0;
    const travelled = (projectSec - consumption.projectStartSec) * consumption.rate;
    return Math.max(0, Math.floor(travelled / consumption.cycleSec + EPS));
}

/**
 * 工程秒 → 源域秒（Loop 取模）。
 *
 * 【为什么不钳制】见文件头第 2 条约定。片段之外的工程秒给出**片段之外**的源位置，
 * 由 `inClip` 说明"它在不在片段里"。钳制会让定位往返不闭合。
 *
 * @returns `null` 只在片段没有可用的取用跨度（零长片段）或输入非有限时。
 */
export function projectToSource(
    consumption: ClipConsumption,
    projectSec: number,
): SourceAtProject | null {
    if (!Number.isFinite(projectSec)) return null;
    if (!(consumption.spanSec > EPS)) return null;
    const local = projectSec - consumption.projectStartSec;
    const travelled = local * consumption.rate;
    const inClip = local >= -EPS && local <= consumption.projectLengthSec + EPS;
    if (consumption.loop) {
        const offset = floorMod(travelled, consumption.cycleSec);
        return {
            sourceSec: consumption.reversed
                ? consumption.reverseAnchorSec - offset
                : consumption.forwardAnchorSec + offset,
            lap: lapAtProject(consumption, projectSec),
            inClip,
        };
    }
    return {
        sourceSec: consumption.reversed
            ? consumption.passEndSec - travelled
            : consumption.passStartSec + travelled,
        lap: 0,
        inClip,
    };
}

/**
 * 源域秒 → 工程秒（{@link projectToSource} 的逆）。
 *
 * Loop 上同一个源位置有 N 个原像（一圈一个）；`lap` 选哪一个，缺省第 1 圈。
 * 非 Loop 是全域线性的 —— 片段之外的源位置给出片段之外的工程位置。
 */
export function sourceToProject(
    consumption: ClipConsumption,
    sourceSec: number,
    lap = 0,
): ProjectAtSource {
    const safeSource = num(sourceSec, 0);
    const safeLap = Number.isFinite(lap) ? Math.max(0, Math.floor(lap)) : 0;
    if (consumption.loop) {
        const offset = consumption.reversed
            ? floorMod(consumption.reverseAnchorSec - safeSource, consumption.cycleSec)
            : floorMod(safeSource - consumption.forwardAnchorSec, consumption.cycleSec);
        return {
            projectSec:
                consumption.projectStartSec +
                (safeLap * consumption.cycleSec + offset) / consumption.rate,
            lap: safeLap,
        };
    }
    const offset = consumption.reversed
        ? consumption.passEndSec - safeSource
        : safeSource - consumption.passStartSec;
    return { projectSec: consumption.projectStartSec + offset / consumption.rate, lap: 0 };
}

/**
 * 一次点击该落到哪个工程秒。
 *
 * # 为什么"保留当前圈"
 *
 * Loop 片段里同一段内容会响 N 次。播放头在第 2 圈时点第 2 圈里的某个音，光标
 * 不该跳回第 1 圈 —— 那是"我点哪儿、光标去哪儿"唯一能成立的前提。播放头**不在**
 * 片段里（或从未进过片段）时没有"当前圈"，此时第 1 圈是唯一可解释的答案。
 *
 * # 为什么**不**钳制到片段两端
 *
 * 旧实现把落点钳进"片段放置范围"，于是"点源域 6 秒"在一条放置 4 秒的片段上
 * 得到工程 24 秒（片段末端），而标尺线按 6 秒画 —— 用户点的地方和光标出现的地方
 * 是两个位置，界面上没有任何东西能解释这件事。
 *
 * @param playheadProjectSec 播放头此刻的工程秒（缺省 0 = 不在片段里）。
 */
export function seekTargetForSource(
    consumption: ClipConsumption,
    sourceSec: number,
    playheadProjectSec: number,
): number {
    let lap = 0;
    if (consumption.loop) {
        const atPlayhead = projectToSource(consumption, playheadProjectSec);
        if (atPlayhead?.inClip) lap = atPlayhead.lap;
    }
    return sourceToProject(consumption, sourceSec, lap).projectSec;
}
