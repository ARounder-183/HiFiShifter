/**
 * 音高 → y 的**唯一**实现：设备像素行格栅（I41 / I42 / I43 / I50）。
 *
 * # 它取代了什么
 *
 * 旧实现的 `pitchRows()` 返回一个 `topOf(pitch)`，而它在两个分支里是**两种语义**：
 *
 * | 分支 | `topOf(p)` 的实测值 | 语义 |
 * |---|---|---|
 * | 绝对（参数编辑器） | `pitchValueToY(p + 1)` | 行 p 的**上缘** |
 * | 归一化（时间轴） | `pad + (1 - (p - min)/span) * usable` | 行 p 的**下缘** |
 *
 * 两个消费者各对一半：`planGrid` 传 `topOf(p + 1)`（归一化对、绝对错），
 * `planProfileColumns` 传 `topOf(p)`（绝对对、归一化错）。误差恒为**一个半音**，
 * 方向相反 —— 于是"缩小后整块往上跳一个音、放大却是准的"。
 *
 * 现在只有一个名字、一种语义：`edgePx(pitch)` 是**行 pitch 的上边界**。
 * 行 `p` 占据 `[edgePx(p), edgePx(p - 1)]`（y 向下为正、音高向上为大）。
 * 于是 `edgePx(p) === edgePx(p)` 在两种模式下含义相同，这是 E-01 的正解。
 *
 * # 为什么块高是**整份格栅同一个值**
 *
 * 行边界必须共享（相邻行不能重叠、也不能有缝），而共享边界的差是
 * `floor(rowPitch)` 与 `ceil(rowPitch)` 的交替值 —— 若块高取"各自两条边界之差"，
 * 低缩放下块的物理高度就会在 1 与 2 之间交替，屏幕上读作**粗细不一**
 * （用户报告的"按住 Alt 拖时一排粗细不均的横线"正是它，叠加在 DPI 上更明显）。
 *
 * 因此：
 *
 * 1. **边界**共享且落在物理像素上（`Math.round(raw * dpr)`）；
 * 2. **块高**是格栅级常量 = `min(行跨度) - 行缝`，于是同一预览里每一块一样高；
 * 3. 块**居中**在行心上（取整到物理像素），块与钢琴键的偏差 ≤ 0.5 物理像素。
 *
 * 相邻块不可能重叠：`块高 <= 行跨度 - 行缝 <= 行跨度`。
 *
 * # 压缩模式
 *
 * 行跨度 < 3 物理像素时不画行缝、块高取 `round(名义行高 * dpr)`：那时块会比行略高、
 * 相邻行连成一条**均匀**的带。这比"有的行贴着、有的行分开"正确得多，也是
 * `MIDI_NOTE_MIN_HEIGHT_PX = 3` 想表达却做不到的事（它让块高于行，于是重叠量与
 * 行距的小数部分挂钩）。
 *
 * # 三条不变量
 *
 * - I41：行上边界只有一个定义（`edgePx`），`centerPx(p) === (edgePx(p) + edgePx(p-1)) / 2`；
 * - I42：`edgePx(p) * dpr` 是整数，`topPx(p) * dpr` 也是整数；
 * - I43：`bottomPx(p) - topPx(p) === blockHeightPx`，且块不越出行。
 *
 * @see midiNotePreview —— 唯一的预览几何消费者。
 * @see midiViewport —— 卷帘的音符矩形同样由这里派生（I50）。
 */
import { MIDI_PITCH_MAX, MIDI_PITCH_MIN } from "../clamps";
import { normalizePitchRange, MIN_PITCH_SPAN_SEMITONES } from "../clipFacts";
import { pitchValueToY } from "../previewProjection";
import { ROW_GAP_PHYSICAL_PX } from "../../../utils/devicePixelLine";

/** 音高轴的两种参数化。 */
export type PitchAxisMode = "normalized" | "absolute";

/**
 * 音高轴的**参数**（纯数据，可进缓存键）。
 *
 * 【为什么不是 lattice 对象本身】lattice 带闭包，进不了缓存键；而"影响像素的全部
 * 输入"必须显式写进键里。参数是数据，lattice 是它的纯函数结果。
 */
export type PitchAxisSpec =
    | {
          /** 参数编辑器：当前钢琴轴（与 `pitchValueToY` 同一对入参）。 */
          readonly mode: "absolute";
          readonly valueCenter: number;
          readonly valueSpan: number;
      }
    | {
          /** 时间轴 / 卷帘：片段自身音域（整数对齐、可含留白）。 */
          readonly mode: "normalized";
          readonly pitchRange: { readonly min: number; readonly max: number };
      };

/** 行格栅。所有纵向几何都从这里取，不允许任何调用方再写一条公式。 */
export interface PitchLattice {
    readonly mode: PitchAxisMode;
    readonly heightPx: number;
    readonly dpr: number;
    /** 名义行高（CSS px，连续值）：只用于读数与"要不要写音名"这类阈值。 */
    readonly rowHeightPx: number;
    /** 一个半音占多少**物理**像素（>= 1 的整数）：压缩模式判据。 */
    readonly rowDevicePx: number;
    /** 行 `pitch` 的**上边界**（CSS px，落在物理像素上）。唯一语义。 */
    readonly edgePx: (pitch: number) => number;
    /** 行 `pitch` 的音符块上缘（CSS px，落在物理像素上）。 */
    readonly topPx: (pitch: number) => number;
    /** 行 `pitch` 的音符块下缘（CSS px）。 */
    readonly bottomPx: (pitch: number) => number;
    /** 行 `pitch` 的中心（= 两条边界的算术中点，可能落在半像素上）。 */
    readonly centerPx: (pitch: number) => number;
    /**
     * **连续**音高 → y（不做设备像素取整）。
     *
     * 【为什么它也存在】逐帧音高曲线是**连续值**（后端按 5 ms 采样给出小数音高）。
     * 用 `centerPx` 画它会把曲线变成一级级的台阶 —— 那是一条"看得见的量化误差"。
     * 本函数就是 `centerPx` 的未取整版本（`(rawEdge(p) + rawEdge(p-1)) / 2`），
     * 因此它不是第二份投影，而是同一份投影的连续采样。
     *
     * 离散行（音符块、栅格、轮廓）**必须**用 `topPx` / `centerPx`：它们要落在
     * 物理像素上，才能做到"相邻行不重叠、块高恒定"。
     */
    readonly centerRawPx: (pitch: number) => number;
    /** 音符块高（CSS px，**整份格栅同一个值**）。 */
    readonly blockHeightPx: number;
    /** 整行高度（CSS px）= 两条共享边界之差。黑键带、音阶带、控制器行基线读它。 */
    readonly rowSpanPx: (pitch: number) => number;
    /** 枚举到的第一行 / 最后一行（含端点）。 */
    readonly firstPitch: number;
    readonly lastPitch: number;
    /** 枚举的半音行数（= `lastPitch - firstPitch + 1`，>= 1）。 */
    readonly rows: number;
    /** 是否处于压缩模式（行跨度 < 3 物理像素：不画行缝）。 */
    readonly compressed: boolean;
}

function safeRatio(dpr: number): number {
    return Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
}

function safeHeight(heightPx: number): number {
    return Math.max(1, Number.isFinite(heightPx) ? heightPx : 1);
}

/**
 * 绝对模式覆盖的音高范围。
 *
 * 【为什么由 lattice 自己算】`MidiNotePreviewCanvas` 此前用 `valueCenter / valueSpan`
 * 自己算一遍 `min / max` 再传给预览层，而主画布用 `pitchViewRef`。两者只在
 * "夹取完全一致"时相等 —— 那是一条**约定**，不是同一性（D-18）。
 * 现在夹取只有一份，就住在 `pitchValueToY` 里，这里逐字复刻它。
 */
export function absolutePitchRange(
    valueCenter: number,
    valueSpan: number,
): {
    readonly min: number;
    readonly max: number;
} {
    const span = Math.max(1e-6, Math.min(127, Number.isFinite(valueSpan) ? valueSpan : 1));
    const center = Number.isFinite(valueCenter) ? valueCenter : 60;
    // 业务范围（不是物理域）：窗口的**上界**要留出整段跨度，因此下界的上限是 127 − span。
    const min = Math.max(MIDI_PITCH_MIN, Math.min(MIDI_PITCH_MAX - span, center - span / 2));
    return { min, max: min + span };
}

interface LatticeInput {
    readonly mode: PitchAxisMode;
    readonly heightPx: number;
    readonly dpr: number;
    /** 连续音高 → y（`pitch + 1` 给出的是行 `pitch` 的**上边界**）。 */
    readonly rawEdgePx: (pitch: number) => number;
    readonly rowHeightPx: number;
    readonly firstPitch: number;
    readonly lastPitch: number;
}

/**
 * 格栅的**唯一构造点**。
 *
 * 三种参数化（绝对 / 归一化 / 卷帘线性）都只是"给一个连续投影 + 行枚举范围"，
 * 取整、行缝、块高、压缩模式全部在这里一次决定 —— 这是"一个几何一个实现"的落点。
 */
function buildLattice(input: LatticeInput): PitchLattice {
    const dpr = safeRatio(input.dpr);
    /*
     * 【为什么保留"请求的高度"而不是夹到 1】0 高意味着"这块画布不存在"，调用方据此
     * 直接跳过整次规划。几何内部仍按 1px 兜底（否则除零会产出 NaN），但对外报告
     * 的是真实请求值 —— 把 0 悄悄改成 1 会让"画布还没量到尺寸"变成"画一条 1px 的带"。
     */
    const requestedHeightPx =
        Number.isFinite(input.heightPx) && input.heightPx > 0 ? input.heightPx : 0;
    const rowHeightPx =
        Number.isFinite(input.rowHeightPx) && input.rowHeightPx > 0 ? input.rowHeightPx : 1;
    const rowDevicePx = Math.max(1, Math.round(rowHeightPx * dpr));

    const firstPitch = Math.round(Number.isFinite(input.firstPitch) ? input.firstPitch : 0);
    const lastPitchRaw = Math.round(
        Number.isFinite(input.lastPitch) ? input.lastPitch : firstPitch,
    );
    const lastPitch = Math.max(firstPitch, lastPitchRaw);
    const rows = lastPitch - firstPitch + 1;

    const edgeDevice = (pitch: number): number => {
        const raw = input.rawEdgePx(pitch);
        return Math.round((Number.isFinite(raw) ? raw : 0) * dpr);
    };

    /*
     * 最小行跨度：决定块高。只统计**非退化**的行（跨度为 0 的行是夹取到边界的那一行，
     * 例如音高 127 之上没有第 128 行）。一行都没有时退回名义行高 —— 那时"块有多高"
     * 本来就没有行可参考。
     */
    let minSpan = Number.POSITIVE_INFINITY;
    for (let pitch = firstPitch; pitch <= lastPitch; pitch += 1) {
        const span = edgeDevice(pitch - 1) - edgeDevice(pitch);
        if (span > 0 && span < minSpan) minSpan = span;
    }
    if (!Number.isFinite(minSpan)) minSpan = rowDevicePx;

    const compressed = minSpan < 3;
    const blockDevicePx = compressed
        ? Math.max(1, rowDevicePx)
        : Math.max(1, minSpan - ROW_GAP_PHYSICAL_PX);

    const edgePx = (pitch: number): number => edgeDevice(pitch) / dpr;

    const centerDevice = (pitch: number): number => (edgeDevice(pitch) + edgeDevice(pitch - 1)) / 2;

    /*
     * 块上缘 = 行心 - 半个块高，取整到物理像素。
     *
     * 【为什么居中而不是顶对齐】块心必须落在行心上（与钢琴键、派生线、框选锚点同一
     * 个约定）。顶对齐会让高缩放下块与键错开半行；居中的代价只是 ≤ 0.5 物理像素的
     * 取整误差，而 I42 已经保证它不会累积。
     */
    const topDevice = (pitch: number): number =>
        Math.round(centerDevice(pitch) - blockDevicePx / 2);

    return {
        mode: input.mode,
        heightPx: requestedHeightPx,
        dpr,
        rowHeightPx,
        rowDevicePx,
        edgePx,
        topPx: (pitch) => topDevice(pitch) / dpr,
        bottomPx: (pitch) => (topDevice(pitch) + blockDevicePx) / dpr,
        centerPx: (pitch) => centerDevice(pitch) / dpr,
        centerRawPx: (pitch) => (input.rawEdgePx(pitch) + input.rawEdgePx(pitch - 1)) / 2,
        rowSpanPx: (pitch) => (edgeDevice(pitch - 1) - edgeDevice(pitch)) / dpr,
        blockHeightPx: blockDevicePx / dpr,
        firstPitch,
        lastPitch,
        rows,
        compressed,
    };
}

/**
 * 预览用的音高格栅（两种模式，语义相同）。
 *
 * @param args.axis 音高轴参数（绝对 / 归一化）。
 * @param args.heightPx 画布高度（body 高，不含头部）。
 * @param args.dpr 设备像素比。
 */
export function resolvePitchLattice(args: {
    readonly axis: PitchAxisSpec;
    readonly heightPx: number;
    readonly dpr: number;
}): PitchLattice {
    const heightPx = safeHeight(args.heightPx);
    const dpr = safeRatio(args.dpr);
    if (args.axis.mode === "absolute") {
        const range = absolutePitchRange(args.axis.valueCenter, args.axis.valueSpan);
        const span = Math.max(1e-6, range.max - range.min);
        const center = (range.min + range.max) / 2;
        return buildLattice({
            mode: "absolute",
            // 传**请求值**：0 表示"画布不存在"，由 buildLattice 统一决定兜底与对外报告。
            heightPx: args.heightPx,
            dpr,
            // 与钢琴键**同一函数、同一入参**：这一行是"块与键对齐"的全部保证。
            rawEdgePx: (pitch) => pitchValueToY(pitch + 1, center, span, heightPx),
            rowHeightPx: heightPx / span,
            firstPitch: Math.ceil(range.min),
            lastPitch: Math.floor(range.max),
        });
    }
    /*
     * 最小跨度在这里**重新居中**，而不是只把分母夹到 12：只夹分母会让一个"只有 C4"
     * 的音域落到 body 底部（min 仍是 60），上方 11/12 全空。
     */
    const normalized = normalizePitchRange(args.axis.pitchRange);
    const span = Math.max(MIN_PITCH_SPAN_SEMITONES, normalized.max - normalized.min);
    const pad = Math.min(heightPx * 0.25, Math.max(1, heightPx * 0.06));
    const usable = Math.max(1, heightPx - pad * 2);
    return buildLattice({
        mode: "normalized",
        heightPx: args.heightPx,
        dpr,
        // 上边界统一为 `pitch + 1`（旧实现在这里少加了一个 1）。
        rawEdgePx: (pitch) => pad + (1 - (pitch + 1 - normalized.min) / span) * usable,
        rowHeightPx: usable / span,
        firstPitch: Math.ceil(normalized.min),
        lastPitch: Math.floor(normalized.max),
    });
}

/**
 * 卷帘的音高格栅（**线性**轴，由滚动位置与行高决定）。
 *
 * 【为什么卷帘需要它而不是自己算 `noteRect`】卷帘的纵向几何此前是
 * `max(3, rowHeightPx - 1)` + 行心居中 —— 与预览层两套公式，两套行缝常量
 * （1 CSS px vs `1/dpr`），于是同一份内容在两个表面上行缝不同（D-11）。
 * 现在它和预览层走同一个 `buildLattice`，差别只剩"连续投影怎么来"。
 *
 * @param args.scrollTopPx 竖直滚动量（CSS px）。
 * @param args.rowHeightPx 每半音行高（CSS px，纵向缩放值）。
 * @param args.heightPx 卷帘高度（CSS px）。
 * @param args.dpr 设备像素比。
 * @param args.firstPitch / args.lastPitch 需要枚举的音高范围（通常是可见范围）。
 */
export function resolveViewportPitchLattice(args: {
    readonly scrollTopPx: number;
    readonly rowHeightPx: number;
    readonly heightPx: number;
    readonly dpr: number;
    readonly firstPitch: number;
    readonly lastPitch: number;
    readonly pitchCount?: number;
}): PitchLattice {
    const dpr = safeRatio(args.dpr);
    const rowHeightPx =
        Number.isFinite(args.rowHeightPx) && args.rowHeightPx > 0 ? args.rowHeightPx : 1;
    const pitchCount = Math.max(1, args.pitchCount ?? 128);
    const scrollTopPx = Number.isFinite(args.scrollTopPx) ? args.scrollTopPx : 0;
    const topPitch = pitchCount - scrollTopPx / rowHeightPx;
    return buildLattice({
        mode: "normalized",
        heightPx: args.heightPx,
        dpr,
        // 与 `midiViewport.yOfPitch` 同一公式：行 p 的上边界 = `(topPitch - (p + 1)) * row`。
        rawEdgePx: (pitch) => (topPitch - (pitch + 1)) * rowHeightPx,
        rowHeightPx,
        firstPitch: args.firstPitch,
        lastPitch: args.lastPitch,
    });
}
