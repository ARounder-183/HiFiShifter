/**
 * 片段事实：**音域 / 音符数 / 内容时长**的唯一来源。
 *
 * # 它解决什么
 *
 * 这三件事此前由三个模块各自从音符数组现算，而音符数组本身在每次快照时换新
 * （Immer 每次 `applyTimelineState` 都会重建 clip 对象）。算出来的值因此**不稳定**，
 * 缓存也永远命中不了 —— 于是"记住上一份音域"这件事实际上从未发生过。
 *
 * 报告 3 的完整链条就是这样：`stablePitchRange` 把上一份音域存进一个以 clip 对象
 * 为键的 `WeakMap`；下一次快照换了一个对象 ⇒ 读不到上一份 ⇒ 迟滞退化成"每次都
 * 取原始范围" ⇒ 一条只有一枚音符的 take 的音域从 ~82 个半音塌成 2 个半音 ⇒
 * 行高从 ~1px 涨到 ~35px ⇒ 块高撞上 28px 上限。用户看到的是"细线变成了厚块"。
 *
 * # 两条纪律
 *
 * 1. **键是 `clipId`**，不是对象引用。同一个片段换了一百次对象，事实只有一份。
 * 2. **代次是 `generation`**（内容哈希优先，缺省用音符签名）。代次不变 ⇒ 事实
 *    原样返回（连迟滞一起）；代次变了 ⇒ 重算，但**迟滞仍然生效**（旧范围作为
 *    `previous` 传进去）。
 *
 * 本模块是**纯数据 + 纯函数**：不依赖 React / Redux，因此可以在渲染热路径上调用，
 * 也可以被单测逐条钉住。
 */
import { MIDI_PITCH_MAX, MIDI_PITCH_MIN } from "./clamps";
import type { MidiNoteLike } from "../../components/layout/timeline/runtime/midiNoteGeometry";

/**
 * 最小音域跨度（半音）。
 *
 * 【为什么是 12】一个半音 = 一行；12 行是一个八度 —— **音乐上最小可读的音高范围**。
 * 一枚音符的 take 若按"它自己的范围"铺满整块高度，等于宣称"这条片段只有一个音，
 * 所以这个音占了整个音域"，那是把退化的输入放大成夸张的输出。12 个半音在 60px 的
 * body 上是 5px/行、块高 ≈ 4px：一条**细带**，与"24 个音符跨 2 个八度"的片段在
 * 同一标尺下可比。
 */
export const MIN_PITCH_SPAN_SEMITONES = 12;

/** 事实缓存容量（LRU）。超出时丢最久未读的一条。 */
export const MIDI_CLIP_FACTS_CAPACITY = 512;

/** 头部读数在这么多像素宽以下整段隐藏（让位给名字）。 */
export const MIDI_FACTS_MIN_WIDTH_PX = 120;
/** 到这么多像素宽才加上音符数（再窄只有音域）。 */

/** 没有任何音符、也没有历史音域时的兜底：一个八度的中央区。 */
const FALLBACK_PITCH_RANGE = { min: 48, max: 48 + MIN_PITCH_SPAN_SEMITONES } as const;

export interface MidiClipFacts {
    /** 纵向**绘制**音域（整数对齐，已应用迟滞与最小跨度）。 */
    readonly pitchRange: { readonly min: number; readonly max: number };
    /**
     * **内容**音域（整数对齐，无留白、无最小跨度）。
     *
     * 【为什么两个都要】`pitchRange` 是画布上的标尺（留白 + 最小跨度，为了让一枚
     * 音符不至于铺满整块高度）；而"这条片段里到底有哪些音"是另一件事 —— 头部
     * 读数要报 C3–C5，"适配音域"要按真实内容取景。用绘制音域回答内容问题，会
     * 凭空多报两个半音、并在单音符 take 上报出一个八度。
     *
     * `null` = 没有任何音符（空 take）。
     */
    readonly contentRange: { readonly min: number; readonly max: number } | null;
    /** 音符数（用于头部读数与"空片段"判定）。 */
    readonly noteCount: number;
    /** 内容时长（秒）；与 `resolveClipContentDurationSec` 同口径。 */
    readonly contentDurSec: number | null;
    /** 这份事实是由哪一代内容算出来的。 */
    readonly generation: string;
}

/**
 * LRU 存储。
 *
 * 【为什么用 `Map` 的插入顺序当 LRU】`Map` 保证按插入顺序迭代，而"删掉再插回去"
 * 就是一次 O(1) 的"标记为最近使用"。手写双向链表在这里只会多一份要维护的指针。
 */
const factsStore = new Map<string, MidiClipFacts>();

/**
 * 手势期间的**音域快照**（I47）。
 *
 * 【为什么需要冻结】音域来自"当前有哪些音符"。手势期间窗口逐帧变化 ⇒ 可见音符
 * 逐帧变化 ⇒ 音域跟着变 ⇒ 整块预览**上下呼吸**。它与行格栅的取整误差叠加，
 * 就是用户描述的"线在跳、粗细不一"。冻结之后纵向标尺在手势期间是常量，
 * 松手即更新。
 *
 * 【为什么放在事实层而不是手势层】"音域是多少"这个问题的答案只在这里；冻结只是
 * 给它加一个时间维度。放到手势层就意味着手势层要知道音域怎么算 —— 那是第二份真值。
 */
const frozenPitchRanges = new Map<string, { readonly min: number; readonly max: number }>();

/**
 * 冻结一条片段的音域（捕获当前事实）。
 *
 * 幂等：手势期间的每一帧都可以调用，只有第一次真正捕获 —— 否则"每帧重新捕获"
 * 等于没有冻结（捕获到的永远是最新值）。
 */
export function freezeMidiClipPitchRange(clipId: string): void {
    if (frozenPitchRanges.has(clipId)) return;
    const facts = factsStore.get(clipId);
    // 还没有事实时什么都不做：第一份事实本身就是这一帧的快照。
    if (facts === undefined) return;
    frozenPitchRanges.set(clipId, facts.pitchRange);
}

/** 解除冻结（手势结束）。重复调用安全。 */
export function releaseMidiClipPitchRange(clipId: string): void {
    frozenPitchRanges.delete(clipId);
}

/** 当前冻结的音域（`null` = 未冻结）。 */
export function frozenMidiClipPitchRange(
    clipId: string,
): { readonly min: number; readonly max: number } | null {
    return frozenPitchRanges.get(clipId) ?? null;
}

/** 仅测试用：清空事实层（模块级状态必须在用例之间归零）。 */
export function resetMidiClipFactsForTests(): void {
    factsStore.clear();
    frozenPitchRanges.clear();
}

/** 当前存活的条目数（测试用；也用来验证 LRU 容量）。 */
export function midiClipFactsSize(): number {
    return factsStore.size;
}

/**
 * 音符签名：内容哈希缺失时的代次来源。
 *
 * 取"数量 + 首尾 + 静音掩码"而不是完整序列化：它与像素强相关（音域由首尾决定、
 * 密度由数量决定、静音影响颜色），但代价是 O(n/32)。
 */
export function midiNoteSignature(notes: readonly MidiNoteLike[]): string {
    const first = notes[0];
    const last = notes[notes.length - 1];
    return [
        notes.length,
        first ? `${first.startSec}:${first.note}` : "",
        last ? `${last.endSec}:${last.note}` : "",
        midiMutedMask(notes),
    ].join("|");
}

/**
 * 静音掩码：每 32 枚一个 bit 的十六进制串。
 *
 * 【为什么它要单独导出】内容哈希**理论上**包含静音位（后端把整个 notes 序列化
 * 进去），但前端在"本地乐观切换静音"与"后端哈希回流"之间有一段窗口，窗口期内
 * 哈希还是旧的 —— 预览会停在旧画面上。掩码是本地立刻可得的，因此它进的是
 * **预览缓存键**，不只是代次。
 */
export function midiMutedMask(notes: readonly MidiNoteLike[]): string {
    let out = "";
    for (let index = 0; index < notes.length; index += 32) {
        let word = 0;
        for (let bit = 0; bit < 32 && index + bit < notes.length; bit += 1) {
            if (notes[index + bit]!.muted) word |= 1 << bit;
        }
        out += word.toString(16).padStart(8, "0");
    }
    return out;
}

/**
 * 片段的**内容代次**。
 *
 * 【为什么内容哈希优先】后端在每次 take 内容变化时刷新 `midiTakeContentHash`，它是
 * 唯一权威的"内容变了"信号。前端在"本地乐观编辑"与"后端哈希回流"之间有一段窗口，
 * 窗口期内哈希还是旧的 —— 此时音符签名兜底，保证预览不会停在旧画面上。
 */
export function midiClipGeneration(
    clip: {
        readonly midiTakeContentHash?: string | null;
        readonly midiTakeNoteCount?: number | null;
    },
    notes: readonly MidiNoteLike[],
): string {
    const hash = typeof clip.midiTakeContentHash === "string" ? clip.midiTakeContentHash : "";
    const count = clip.midiTakeNoteCount;
    return hash.length > 0
        ? `${hash}|${notes.length}|${typeof count === "number" ? count : ""}`
        : `sig|${midiNoteSignature(notes)}`;
}

/**
 * 原始音域：**整数对齐**，上下各留一个半音。
 *
 * 【为什么整数对齐】行 = 半音。音域边界落在半音中间时，同一行会被切成两半，
 * 相邻片段的"行"就错开了。
 *
 * 【为什么上下各留一格】音符块的块心在行心；不留白时最高音与最低音的块会各被
 * body 边缘切掉一半。
 */
function rawPitchRange(notes: readonly MidiNoteLike[]): { min: number; max: number } | null {
    let low = Number.POSITIVE_INFINITY;
    let high = Number.NEGATIVE_INFINITY;
    for (const note of notes) {
        const pitch = Number(note.note);
        if (!Number.isFinite(pitch)) continue;
        if (pitch < low) low = pitch;
        if (pitch > high) high = pitch;
    }
    if (!Number.isFinite(low) || !Number.isFinite(high)) return null;
    return { min: Math.floor(low) - 1, max: Math.ceil(high) + 1 };
}

/**
 * 迟滞：新范围必须**窄 2 个半音以上**或**宽出 2 个半音以上**才替换旧范围。
 *
 * 【为什么要迟滞】音域来自"当前有哪些音符"。每编辑一枚音符就重算，会让整块预览
 * 上下跳一次 —— 用户移动一个音，看到的却是整条片段在动。
 *
 * 【为什么 `previous` 是入参而不是模块里的隐藏状态】这条规则的输入必须**显式**。
 * 藏在缓存里时，"缓存没命中"与"没有上一份"在调用点看起来一模一样 —— 而那正是
 * 报告 3 的成因（对象键的缓存从来没命中过，迟滞形同虚设）。
 */
export function stablePitchRangeFor(
    notes: readonly MidiNoteLike[],
    previous: { readonly min: number; readonly max: number } | null,
): { readonly min: number; readonly max: number } | null {
    const raw = rawPitchRange(notes);
    if (raw === null) return previous;
    if (previous == null) return raw;
    const shrunk = raw.min > previous.min + 1 && raw.max < previous.max - 1;
    const grown = raw.min < previous.min - 1 || raw.max > previous.max + 1;
    return shrunk || grown ? raw : previous;
}

/**
 * 整数对齐 + **最小跨度 12**。
 *
 * 跨度已经够宽时原样返回（不放大真实音域）；不够宽时以 `(min+max)/2` 为中心
 * 向两侧撑开 —— 与 `projection/pitchLattice` 的归一化轴同源，因此"音域中心"在
 * 两种缩放下都落在 body 中央。
 */
export function normalizePitchRange(range: { readonly min: number; readonly max: number }): {
    readonly min: number;
    readonly max: number;
} {
    const lo = Math.floor(Number.isFinite(range.min) ? range.min : 0);
    const hi = Math.ceil(Number.isFinite(range.max) ? range.max : 0);
    if (hi - lo >= MIN_PITCH_SPAN_SEMITONES) return { min: lo, max: hi };
    const center = (lo + hi) / 2;
    const half = MIN_PITCH_SPAN_SEMITONES / 2;
    // 夹到 MIDI 的合法值域内；0..127 比任何真实 take 都宽，因此夹取不会截断内容。
    // 业务范围（不是物理域）：窗口的**上界**要留出整段跨度，因此下界的上限是 127 − span。
    const min = Math.max(
        MIDI_PITCH_MIN,
        Math.min(MIDI_PITCH_MAX - MIN_PITCH_SPAN_SEMITONES, Math.round(center - half)),
    );
    return { min, max: min + MIN_PITCH_SPAN_SEMITONES };
}

/**
 * 读取（必要时计算并缓存）一条片段的事实。
 *
 * @param args.clipId 片段 id（**不是**对象引用 —— 见文件头）。
 * @param args.generation 内容代次（`midiClipGeneration` 的输出）。
 * @param args.notes 源域音符。
 * @param args.contentDurSec 内容时长；传 `null` 表示"这次调用不知道"。已知值不会被
 *        一次未知调用抹掉 —— 否则头部读数（只知道音域）会把预览算出的时长清成 null。
 */
export function readMidiClipFacts(args: {
    readonly clipId: string;
    readonly generation: string;
    readonly notes: readonly MidiNoteLike[];
    readonly contentDurSec?: number | null;
}): MidiClipFacts {
    const cached = factsStore.get(args.clipId);
    const frozen = frozenPitchRanges.get(args.clipId) ?? null;
    if (cached !== undefined && cached.generation === args.generation) {
        // LRU 触摸：删掉再插回去 = "标记为最近使用"。
        factsStore.delete(args.clipId);
        const live =
            frozen === null ||
            (frozen.min === cached.pitchRange.min && frozen.max === cached.pitchRange.max)
                ? cached
                : { ...cached, pitchRange: frozen };
        factsStore.set(args.clipId, live);
        return live;
    }
    const stabilized = stablePitchRangeFor(args.notes, cached?.pitchRange ?? null);
    const facts: MidiClipFacts = {
        pitchRange: frozen ?? normalizePitchRange(stabilized ?? FALLBACK_PITCH_RANGE),
        contentRange: contentPitchRange(args.notes),
        noteCount: args.notes.length,
        contentDurSec: args.contentDurSec ?? cached?.contentDurSec ?? null,
        generation: args.generation,
    };
    factsStore.delete(args.clipId);
    factsStore.set(args.clipId, facts);
    while (factsStore.size > MIDI_CLIP_FACTS_CAPACITY) {
        const oldest = factsStore.keys().next();
        if (oldest.done === true) break;
        factsStore.delete(oldest.value);
    }
    return facts;
}

/**
 * 回收已删除的片段。
 *
 * 【为什么由 `applyTimelineState` 调】片段被删掉之后没人会再读它的事实；不回收的话
 * 一个长会话会留下几百条死条目（LRU 只是"最终"会淘汰，不是"及时"）。
 */
export function pruneMidiClipFacts(liveClipIds: ReadonlySet<string>): void {
    /*
     * 多 Take lane 的预览用 `clipId::take::takeId` 作为缓存键（同一 Clip 的
     * 每一条 MIDI Take 各有独立事实）；存活判据要回到所属 Clip，否则每次
     * 时间线快照都会把 lane 的缓存全删掉，滚动时反复重算。
     */
    const isLive = (clipId: string): boolean =>
        liveClipIds.has(clipId) || liveClipIds.has(clipId.split("::take::")[0] ?? clipId);
    for (const clipId of [...factsStore.keys()]) {
        if (!isLive(clipId)) factsStore.delete(clipId);
    }
    for (const clipId of [...frozenPitchRanges.keys()]) {
        if (!isLive(clipId)) frozenPitchRanges.delete(clipId);
    }
}

/**
 * **内容**音域：整数对齐、无留白、无最小跨度。
 *
 * 【为什么与 `rawPitchRange` 分开】后者上下各留一格，是给**绘制**用的（不留白时
 * 最高音与最低音的块会被 body 边缘各切掉一半）。头部读数要回答"这条片段里有
 * 哪些音"，留白会把 C3–C5 报成 B2–C#5。
 */
function contentPitchRange(
    notes: readonly MidiNoteLike[],
): { readonly min: number; readonly max: number } | null {
    let low = Number.POSITIVE_INFINITY;
    let high = Number.NEGATIVE_INFINITY;
    for (const note of notes) {
        const pitch = Number(note.note);
        if (!Number.isFinite(pitch)) continue;
        if (pitch < low) low = pitch;
        if (pitch > high) high = pitch;
    }
    if (!Number.isFinite(low) || !Number.isFinite(high)) return null;
    return { min: Math.round(low), max: Math.round(high) };
}

/**
 * 时间轴 MIDI 片段头部的读数：**只显示音域**（F-5）。
 *
 * 音符数是统计，不是 DAW 片段头部的标准信息；音域是"这条内容大概在哪个音区"
 * 的一眼信息。宽度 < 120px 整段隐藏；空片段显示破折号。
 *
 * @returns `null` = 这一宽度下不显示。
 */
export function formatMidiClipFactsLabel(args: {
    readonly facts: MidiClipFacts;
    readonly widthPx: number;
    readonly noteName: (pitch: number) => string;
}): string | null {
    const width = Number.isFinite(args.widthPx) ? args.widthPx : 0;
    if (width < MIDI_FACTS_MIN_WIDTH_PX) return null;
    const range = args.facts.contentRange;
    if (range === null || args.facts.noteCount === 0) return "—";
    return range.min === range.max
        ? args.noteName(range.min)
        : `${args.noteName(range.min)}–${args.noteName(range.max)}`;
}
