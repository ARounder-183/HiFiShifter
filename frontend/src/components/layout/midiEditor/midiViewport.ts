import { resolveTimelineScrollRange } from "../timeline/runtime/timelineScrollRange";
import { resolveTimelineMinPxPerSec } from "../timeline/runtime/timelineZoomBounds";
import { readDevicePixelRatio } from "../../../utils/devicePixelLine";
import {
    resolveViewportPitchLattice,
    type PitchLattice,
} from "../../../features/midiEditor/projection/pitchLattice";

/** 一个音符的几何形状（只取投影需要的字段，便于纯函数单测）。 */
export interface MidiNoteLike {
    /** 通道（可见性过滤用；缺省按 0 处理）。 */
    readonly channel?: number;
    readonly startSec: number;
    readonly endSec: number;
    readonly note: number;
}

/** 视口坐标下的矩形（CSS px，原点在卷帘左上角）。 */
export interface MidiRect {
    readonly left: number;
    readonly top: number;
    readonly width: number;
    readonly height: number;
}

/**
 * 一个 MIDI 卷帘的视口。
 *
 * 【为什么把 `contentWidthPx` 也放进来】横向滚动条与 spacer 需要它，而它是
 * `pxPerSec × 片段长度 + 尾部留白` 的派生值 —— 若由每个消费方各算一遍，
 * 滚动条长度与可滚动范围就会在缩放时短暂分叉（表现为拇指长度跳动）。
 */
export interface MidiViewport {
    /** 时间轴横向缩放（CSS px / 秒）。 */
    readonly pxPerSec: number;
    /** 内容坐标的水平滚动量（= 原生 scrollLeft）。 */
    readonly scrollLeftPx: number;
    /** 内容坐标的竖直滚动量（= 原生 scrollTop）。 */
    readonly scrollTopPx: number;
    /**
     * **文档宽**（= 片段内容长度 × 缩放）。
     *
     * 它是"这份文档有多长"的**唯一**答案：自绘水平滚动条的 thumb 长度、文档边界、
     * Home/End、网格的可见范围全部读它。
     *
     * 【为什么必须与 `contentWidthPx` 分开】手势期间可滚上限会被临时推远
     * （见 `MidiEditorViewportApi.extendContentTo`）。只要滚动条读的是"可滚上限"，
     * 每一次拖动都会让 thumb 长度跟着手势变 —— 用户看到的是"拖一下，总长度就变了"。
     */
    readonly documentWidthPx: number;
    /**
     * **可滚上限**（CSS px）。
     *
     * 平时等于 `documentWidthPx`；手势期间可以**大于**它（边缘自动滚屏需要把右界
     * 推到指针所在的那一秒之外）。它回答的是"能滚多远"，不是"文档有多长"。
     *
     * 与轨道时间轴、参数编辑器同一口径（见 `midiScrollRange`）。
     */
    readonly contentWidthPx: number;
    /**
     * **内容外层宽**（= 内容宽 + 视口宽）：spacer 与滚动条用它。
     *
     * 【为什么两个宽度都要有】它们回答两个不同的问题："能滚多远"与"内容盒多宽"。
     * 旧实现只有一个字段，被两处各按各的理解使用 —— 这正是右侧留白、滚动条几何、
     * End 键、边缘自动滚屏四处口径分叉的源头（见 `midiScrollRange`）。
     */
    readonly paddedContentWidthPx: number;
    /** 每半音行高（CSS px）—— **它本身就是纵向缩放值**。 */
    readonly rowHeightPx: number;
    /** 卷帘视口宽高（**不含**左列与标尺）。 */
    readonly viewportWidthPx: number;
    readonly viewportHeightPx: number;
}

/** 半音总数（MIDI 音高域是离散有限的 128 行）。 */
export const MIDI_PITCH_COUNT = 128;

/** 最高音高编号。 */
export const MIDI_PITCH_MAX = MIDI_PITCH_COUNT - 1;

/** 音符最小绘制宽度（CSS px）：极短音符也要留一个可点的目标。 */
export const MIDI_NOTE_MIN_WIDTH_PX = 2;

/*
 * 【这里曾经有两个纵向常量】`MIDI_NOTE_MIN_HEIGHT_PX = 3` 与 `MIDI_ROW_GAP_PX = 1`。
 *
 * 前者让音符矩形**高于**行：行高被压到 3px 以下时相邻矩形互相覆盖，看起来是一条
 * 连续色带，而"点击哪一行"与"看到哪一行"不一致（命中用整行高）。后者是 **CSS**
 * 像素的缝，而预览层的缝是 `1/dpr` 的物理像素意图 —— 同一份内容在两个表面上
 * 行缝不同（dpr 1.25 时分别是 1.25 与 1 个物理像素）。
 *
 * 现在两者都由 `features/midiEditor/projection/pitchLattice` 决定：行边界共享、
 * 块高恒定、缝来自 `ROW_GAP_PHYSICAL_PX`（物理像素）。压缩模式（行跨度 < 3 物理
 * 像素）不画缝、块与行等宽 —— 那时"连续色带"是对的，只是它**均匀**。
 */

/** 纵向缩放范围（每半音 CSS px）。 */
export const MIDI_MIN_ROW_HEIGHT_PX = 6;

export const MIDI_MAX_ROW_HEIGHT_PX = 40;

/** 默认行高：36 个半音 ≈ 432px，与旧面板的"看到 3 个八度"观感一致。 */
export const MIDI_DEFAULT_ROW_HEIGHT_PX = 12;

/**
 * 横向缩放的**绝对**范围（CSS px / 秒）。
 *
 * 【为什么下限从 8 降到 1】8px/s 是"一个音符一秒宽"的量级 —— 一段 10 分钟的
 * 片段在那个下限下仍有 4800px，永远看不全。时间轴的绝对下限是 4，MIDI 片段通常
 * 短得多，取 1 让"缩到看得全"在任何长度上都可达（见 `midiMinPxPerSec`）。
 *
 * 【为什么上限从 800 提到 2000】逐 tick 编辑需要看清 1/64 音符之间的缝隙；
 * 800px/s 时一个 1/64 音符只有 2px。
 */
export const MIDI_MIN_PX_PER_SEC = 1;

export const MIDI_MAX_PX_PER_SEC = 2000;

export const MIDI_DEFAULT_PX_PER_SEC = 64;

/** 把任意输入夹进行高范围；非有限值退回默认。 */
export function clampRowHeightPx(value: number): number {
    if (!Number.isFinite(value)) return MIDI_DEFAULT_ROW_HEIGHT_PX;
    return Math.max(MIDI_MIN_ROW_HEIGHT_PX, Math.min(MIDI_MAX_ROW_HEIGHT_PX, value));
}

/**
 * 把任意输入夹进横向缩放范围；非有限值退回默认。
 *
 * @param minPxPerSec 下限。默认是绝对下限；调用方传 `midiMinPxPerSec` 时才是
 *   "这一段片段此刻能缩到多小"。**两者必须同时用**：规划层按动态下限算，
 *   内核写入也按同一个下限夹，否则规划出来的值会被内核抬高，
 *   于是"写进内核的缩放"与"React 提交的缩放"不再相等（混合帧）。
 */
export function clampPxPerSec(value: number, minPxPerSec: number = MIDI_MIN_PX_PER_SEC): number {
    if (!Number.isFinite(value)) return MIDI_DEFAULT_PX_PER_SEC;
    const floor = Number.isFinite(minPxPerSec) ? Math.max(1e-6, minPxPerSec) : MIDI_MIN_PX_PER_SEC;
    return Math.max(floor, Math.min(MIDI_MAX_PX_PER_SEC, value));
}

/**
 * 这一份片段**此刻**的缩放下限：永远能缩到"整段可见"。
 *
 * 两个约束取更小的那个：
 *
 * 1. `resolveTimelineMinPxPerSec`（与时间轴同一个函数）：短片段允许再缩小一档；
 * 2. `视口宽 / 片段长`：再长也要能一次看全 —— 8 分钟以上、或窄窗口里，
 *    绝对下限 1px/s 仍然看不全（4800px 的内容塞进 800px 的视口）。
 *
 * 少任何一条都会得到"缩到底也看不全"，而 DAW 的"缩放到工程"必须永远可达。
 */
export function midiMinPxPerSec(itemLengthSec: number, viewportWidthPx: number): number {
    const length = Number.isFinite(itemLengthSec) && itemLengthSec > 0 ? itemLengthSec : 0.1;
    const viewport = Math.max(1, viewportWidthPx);
    const fitsEntireItem = viewport / length;
    return Math.min(
        resolveTimelineMinPxPerSec({
            baseMinPxPerSec: MIDI_MIN_PX_PER_SEC,
            projectSec: length,
            viewportWidthPx: viewport,
        }),
        fitsEntireItem,
    );
}

/**
 * 内容总高度：**全部 128 个半音**。
 *
 * 【为什么不用"固定虚拟范围"（例如 2048px）】音高域是离散有限的 128 行，
 * 用虚拟范围会让滚动条长度与"还剩多少音域"彻底脱钩 —— 滚到底时拇指停在
 * 半路，用户以为还有内容。参数编辑器用虚拟范围是因为它的值域是连续且
 * 可变的（0..1 归一化），MIDI 不是。
 */
export function contentHeightPx(v: MidiViewport): number {
    return MIDI_PITCH_COUNT * v.rowHeightPx;
}

/** 竖直滚动的最大值（内容比视口矮时为 0）。 */
export function maxScrollTopPx(v: MidiViewport): number {
    return Math.max(0, contentHeightPx(v) - v.viewportHeightPx);
}

/** 把 scrollTop 夹进合法范围。 */
export function clampScrollTopPx(v: MidiViewport, value: number): number {
    if (!Number.isFinite(value)) return 0;
    return Math.max(0, Math.min(maxScrollTopPx(v), value));
}

/**
 * 视口**上缘**的音高（**竖向真值**）。
 *
 * 它是连续值：`scrollTopPx = 0` 时为 128（音高 127 的行从 y=0 开始），
 * 滚到底时为 `viewportHeightPx / rowHeightPx`（下缘恰好是音高 0）。
 *
 * 【为什么它是真值、scrollTop 是派生量】用户看到的"钢琴窗上下漂"本质是
 * "视口上缘的音高变了"。存像素时，任何一次视口高度变化都要经过夹取/浏览器
 * 滚动锚定，误差就发生在那里；存音高时，高度变化根本不参与运算 —— 只是
 * 多看见或少看见下方几行。这与参数编辑器存"归一化值锚点"是同一个思路。
 */
export function topPitchOf(view: {
    readonly scrollTopPx: number;
    readonly rowHeightPx: number;
}): number {
    if (!(view.rowHeightPx > 0)) return MIDI_PITCH_COUNT;
    const scrollTopPx = Number.isFinite(view.scrollTopPx) ? view.scrollTopPx : 0;
    return MIDI_PITCH_COUNT - scrollTopPx / view.rowHeightPx;
}

/** `topPitchOf` 在完整视口上的别名（读数与命中路径读它）。 */
export function pitchTopAt(v: MidiViewport): number {
    return topPitchOf(v);
}

/**
 * 让**视口上缘**停在某个音高所需的 `scrollTop`。
 *
 * 与 `topPitchOf` 互为逆函数（在可滚动范围内），因此"高度变了但上缘音高不变"
 * 可以写成一次纯算术：`scrollTop' = scrollTopForTopPitch(topPitch, row, h')`。
 *
 * 夹取只在**物理必然**处发生：内容比视口矮、或已经贴到最底部。那时上缘音高
 * 本来就不可能保持（下方没有内容了），是正确行为。
 *
 * @param topPitch 视口上缘的连续音高（128 = 顶部）。
 * @param rowHeightPx 每半音行高。
 * @param viewportHeightPx 视口高度（CSS px）。
 */
export function scrollTopForTopPitch(
    topPitch: number,
    rowHeightPx: number,
    viewportHeightPx: number,
): number {
    const row = Math.max(1e-9, Number.isFinite(rowHeightPx) ? rowHeightPx : 0);
    const pitch = Number.isFinite(topPitch) ? topPitch : MIDI_PITCH_COUNT;
    const raw = (MIDI_PITCH_COUNT - pitch) * row;
    const max = Math.max(0, MIDI_PITCH_COUNT * row - Math.max(1, viewportHeightPx));
    return Math.max(0, Math.min(max, raw));
}

/** 秒 → 卷帘内 x（0 = 卷帘左缘）。 */
export function secToX(v: MidiViewport, sec: number): number {
    const value = Number.isFinite(sec) ? sec : 0;
    return value * v.pxPerSec - v.scrollLeftPx;
}

/** 卷帘内 x → 秒。 */
export function xToSec(v: MidiViewport, x: number): number {
    const value = Number.isFinite(x) ? x : 0;
    return (value + v.scrollLeftPx) / v.pxPerSec;
}

/**
 * 音高 → 卷帘内 y（**连续投影**，不是行中心）。
 *
 * 【方向与边界】y 向下为正、音高越大 y 越小，于是行 `p` 占
 * `[yOfPitch(v, p + 1), yOfPitch(v, p)]`：
 *
 * | 量 | 表达式 |
 * |---|---|
 * | 行 `p` 的**上缘** | `yOfPitch(v, p + 1)`（= `rowTopAtPitch`） |
 * | 行 `p` 的**下缘** | `yOfPitch(v, p)` |
 * | 行 `p` 的**中心** | `yOfPitch(v, p + 0.5)`（= `pitchToY`） |
 *
 * 【这段注释曾经写反】它说 `yOfPitch(p)` 是上缘、`p + 1` 是下缘。派生线按那句
 * 话用了 `yOfPitch(p)` 当行中心，于是整条线画在音符矩形的下缘外半个像素 ——
 * 用户看到的是"线贴在音符底下"。**画线一律用 `pitchToY`。**
 */
export function yOfPitch(v: MidiViewport, pitch: number): number {
    const value = Number.isFinite(pitch) ? pitch : 0;
    return (pitchTopAt(v) - value) * v.rowHeightPx;
}

/** 卷帘内 y → 音高（**连续值**；整数化只发生在写入路径）。 */
export function pitchAtY(v: MidiViewport, y: number): number {
    const value = Number.isFinite(y) ? y : 0;
    if (!(v.rowHeightPx > 0)) return 0;
    return pitchTopAt(v) - value / v.rowHeightPx;
}

/**
 * 音高 → 卷帘内 y 的**行中心**。
 *
 * 这是绘制与命中共同使用的纵向锚点：`noteRect` 以它为中心向上下各展开
 * 半个矩形高度，于是"音符画在行中间"与"点行中间选中该音符"是同一件事。
 */
export function pitchToY(v: MidiViewport, pitch: number): number {
    return yOfPitch(v, pitch + 0.5);
}

/** 音高所在行的**上缘** y（整行命中判定用，见 midiHitTest）。 */
export function rowTopAtPitch(v: MidiViewport, pitch: number): number {
    return yOfPitch(v, pitch + 1);
}

/**
 * 卷帘的音高格栅（**每次视口变化算一次**）。
 *
 * 【为什么需要记忆】格栅要枚举可见行才能求出"最小行跨度"（块高由它决定），
 * 而那是一次至多 128 次的循环。`noteRect` 在绘制与命中里被调用上千次，逐次
 * 重算就是每帧十几万次迭代。单槽记忆足够：一帧里所有消费者用的是同一个视口。
 */
let latticeMemo: { readonly key: string; readonly lattice: PitchLattice } | null = null;

/**
 * 当前视口的音高格栅。
 *
 * @param v 卷帘视口。
 * @returns 与预览层**同一个实现**的行格栅（I50）。
 */
export function midiNoteLattice(v: MidiViewport): PitchLattice {
    const bounds = visiblePitchBounds(v);
    const dpr = readDevicePixelRatio();
    const key =
        v.scrollTopPx +
        "|" +
        v.rowHeightPx +
        "|" +
        v.viewportHeightPx +
        "|" +
        dpr +
        "|" +
        bounds.low +
        "|" +
        bounds.high;
    if (latticeMemo !== null && latticeMemo.key === key) return latticeMemo.lattice;
    const lattice = resolveViewportPitchLattice({
        scrollTopPx: v.scrollTopPx,
        rowHeightPx: v.rowHeightPx,
        heightPx: Math.max(1, v.viewportHeightPx),
        dpr,
        firstPitch: bounds.low,
        lastPitch: bounds.high,
    });
    latticeMemo = { key, lattice };
    return lattice;
}

/**
 * 音符的绘制矩形 —— **与命中判定同一个函数**。
 *
 * 【纵向几何全部来自格栅】上缘与块高都由 `midiNoteLattice` 给出：行边界共享、
 * 块高恒定、缝是 1 个物理像素。旧实现是 `max(3, rowHeightPx - 1)` —— 一个 CSS
 * 像素常数，与设备像素无关，且下限 3 会让矩形**高于**行从而互相覆盖。
 *
 * **命中**判定仍用整行高（见 `midiHitTest.hitNote`），所以行缝不是死区。
 */
export function noteRect(v: MidiViewport, note: MidiNoteLike): MidiRect {
    const left = secToX(v, note.startSec);
    const right = secToX(v, note.endSec);
    const width = Math.max(MIDI_NOTE_MIN_WIDTH_PX, right - left);
    const lattice = midiNoteLattice(v);
    return {
        left,
        top: lattice.topPx(note.note),
        width,
        height: lattice.blockHeightPx,
    };
}

/** 可见音高范围（含端点，已夹到 0..127）。 */
export function visiblePitchBounds(v: MidiViewport): { low: number; high: number } {
    const top = pitchTopAt(v);
    const bottom = top - v.viewportHeightPx / Math.max(1e-9, v.rowHeightPx);
    return {
        low: Math.max(0, Math.floor(bottom)),
        high: Math.min(MIDI_PITCH_MAX, Math.ceil(top)),
    };
}

/**
 * 让某个音高落在视口中心的 `scrollTop`。
 *
 * 初始视图与"双击琴键列空白 → 适配"都用它：片段没有音符时落 C4（60）。
 */
export function scrollTopForCenterPitch(v: MidiViewport, pitch: number): number {
    const clamped = Math.max(0, Math.min(MIDI_PITCH_MAX, pitch));
    const center = yOfPitch({ ...v, scrollTopPx: 0 }, clamped + 0.5);
    return clampScrollTopPx(v, center - v.viewportHeightPx / 2);
}

/** 两个矩形是否相交（框选用；接触边也算相交，与参数编辑器同语义）。 */
export function rectsIntersect(a: MidiRect, b: MidiRect): boolean {
    return (
        a.left + a.width >= b.left &&
        a.left <= b.left + b.width &&
        a.top + a.height >= b.top &&
        a.top <= b.top + b.height
    );
}

/**
 * **内容宽**（= 片段长度 × 缩放，向上取整到整像素）。
 *
 * 【为什么不再有 +32 的尾部留白】那 32px 是为了让最后一个音符不贴边。右侧多出
 * **一整屏**之后它已经被更好地做到了（而且做得与时间轴一致），留着它只是让
 * "滚到最右"的位置与时间轴差 32px。
 */
export function midiContentWidthPx(pxPerSec: number, itemLengthSec: number): number {
    const length = Number.isFinite(itemLengthSec) && itemLengthSec > 0 ? itemLengthSec : 0;
    const scale = Number.isFinite(pxPerSec) && pxPerSec > 0 ? pxPerSec : MIDI_MIN_PX_PER_SEC;
    return Math.max(1, Math.ceil(length * scale));
}

/**
 * 水平范围：**与轨道时间轴、参数编辑器同一个函数、同一个语义**。
 *
 * `maxScrollLeft = contentWidth`（不是 `contentWidth - viewport`）是承重的一条：
 * 它让"滚到最右"在任何缩放下都等于"片段末端贴在视口左缘"，并且随缩放**连续**
 * 变化 —— 跨过"内容宽 = 视口宽"时不会突然跳一下。
 *
 * @see timelineScrollRange —— 共享口径的唯一实现。
 */
export function midiScrollRange(
    pxPerSec: number,
    itemLengthSec: number,
    viewportWidthPx: number,
): { minScrollLeft: number; maxScrollLeft: number; paddedContentWidth: number } {
    return resolveTimelineScrollRange({
        contentWidth: midiContentWidthPx(pxPerSec, itemLengthSec),
        viewportWidth: Math.max(1, viewportWidthPx),
    });
}

/*
 * 变更计划住在 `midiViewportPlans`，但**对外仍然是 `midiViewport` 的一部分**：
 * 调用点与单测都按这个名字 import。re-export 让拆分对它们不可见。
 */
export {
    applyCommitToView,
    clampScrollLeftPx,
    clampScrollLeftToPx,
    maxScrollLeftPx,
    mergeCommit,
    planFitRange,
    planScrollBy,
    planScrollTo,
    planZoom,
    planZoomVertical,
} from "./midiViewportPlans";
export type {
    MidiViewportCommit,
    MidiViewportPlanInput,
    MidiViewportReason,
    MidiZoomAnchorOptions,
} from "./midiViewportPlans";
