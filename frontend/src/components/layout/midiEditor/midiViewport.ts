/**
 * MIDI 音符编辑器的**唯一坐标真值**。
 *
 * # 为什么必须只有这一处
 *
 * 旧面板在三处各算一份"秒 ↔ x""音高 ↔ y"：画布（绘制）、面板（命中）、
 * lane（力度柱）、标尺（网格）。任何一处漏了同一次换算，就会得到"画在这里、
 * 点在那里"——用户报告的"左键选择有偏移"正是这么来的：
 * 画布 CSS 高度是 `size.h`，绘制高度却是 `size.h - 72`（把力度 lane 减掉了），
 * 于是纵向被拉伸 `k = size.h / (size.h - 72)` 倍（520px 面板 k≈1.161），
 * 而命中判定拿 CSS 坐标当绘制坐标用。rowHeight 11.8px 时，卷帘下缘的
 * 判定行号比真实行号低约 4.7 行（≈5 个半音）。
 *
 * 本模块把换算收进纯函数，绘制、命中、气泡、吸附线、lane 全部调它；
 * 任何组件都不许自己写 `+ KEYBOARD_WIDTH` 或 `* rowHeight`。
 *
 * # 两条约定（都有单测钉住）
 *
 * 1. **行中心 = 音高中心**。音高 `p` 的整行在连续坐标里占 `[p, p + 1)`，
 *    行中心落在 `p + 0.5`；`pitchToY(v, p)` 返回的就是这个行中心的 y。
 *    因此 `noteRect` 的纵向中心恒等于 `pitchToY(v, note.note)`，
 *    而 `pitchAtY` 是 `yOfPitch`（连续投影）的逆 —— 它返回**小数**音高，
 *    整数化只允许发生在**写入路径**（创建 / 拖动提交），
 *    读取侧一律保留连续值，否则缩放时音符会"跳格子"。
 *
 * 2. **视口尺寸来自画布自己**（`canvas.getBoundingClientRect()`），不是父容器。
 *    这条从结构上消灭了上面那类"减掉别的节点高度"的错误：画布画多大就是多大，
 *    `k ≡ 1` 不再依赖任何人记得同步。
 *
 * # 坐标方向
 *
 * y 向下为正，音高向上为大。视口上缘的音高边界是
 * `pitchTop = 128 - scrollTopPx / rowHeightPx`（注意它是**边界**，
 * 不是某个音符编号：音高 127 的行占 `[0, rowHeightPx)`）。
 *
 * @see midiHitTest —— 唯一允许回答"点到谁"的模块，它只消费本模块的投影。
 */

import {
    resolveHorizontalWheelZoom,
    resolveTimelineScrollRange,
} from "../timeline/runtime/timelineScrollRange";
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

// ── 视口事务的**策略**层 ──────────────────────────────────────────────
//
// 这一节只回答一个问题：**目标帧是什么**。它不读 DOM、不写内核、不认识
// `HTMLDivElement` —— 因此可以在 node 环境里逐条断言（见 midiViewport.test.ts）。
//
// 【为什么要与内核分开】旧实现把"算多少"与"写进去"长在同一个方法里
// （`kernel.zoomBy(factor)` 既算又写），于是**唯一能改缩放的地方**是内核本身。
// 那样一来"先让 React 提交、再动内核"这条事务就写不出来 —— 事件里一调用，内核
// 就已经是新缩放了，而刻度几何还要等下一次 React 提交。
// 分开之后：策略是纯函数，事务在 hook 里，内核只剩一个 `commit`。

/** 一次视口写入的**原因**（诊断与门禁用；生产逻辑不依赖它）。 */
export type MidiViewportReason =
    "zoom" | "zoom-vertical" | "scroll" | "fit" | "restore" | "autoscroll" | "resize";

/**
 * 一次视口写入的完整目标。**省略的字段表示保持不变**。
 *
 * 【为什么 `scrollLeftPx` / `scrollTopPx` 是必填的】位置没有"保持不变"这种语义：
 * 一次写入必然把视口放在某个位置。要求调用方显式给出，才能让"缩放锚定在指针下"
 * 这件事在类型上就写全（它同时改变缩放与位置）。
 */
export interface MidiViewportCommit {
    readonly pxPerSec?: number;
    readonly rowHeightPx?: number;
    readonly scrollLeftPx: number;
    readonly scrollTopPx: number;
    readonly reason: MidiViewportReason;
}

/** 规划一次视口写入所需的输入（纯数据）。 */
export interface MidiViewportPlanInput {
    readonly view: MidiViewport;
    /** 片段长度（源域秒）：内容宽度由它派生。 */
    readonly lengthSec: number;
}

/**
 * 水平滚动的合法上限。
 *
 * 【为什么不再减视口宽】上限 = 内容宽（共享口径）。减去视口宽会让"滚到最右"
 * 在内容比视口窄时变成 0、在内容比视口宽时变成 content-viewport —— 跨过那一点
 * 上限跳变一次，用户看到的是"滚到底之后又弹回来"。
 */
export function maxScrollLeftPx(
    pxPerSec: number,
    lengthSec: number,
    viewportWidthPx: number,
): number {
    return midiScrollRange(pxPerSec, lengthSec, viewportWidthPx).maxScrollLeft;
}

/**
 * 把水平位置夹进**一个已知的可滚上限**。
 *
 * 【为什么这个重载是承重的】运行时的上限是 `view.contentWidthPx`（手势期间可能比
 * 文档更远），而"按长度重算一遍上限"的旧写法永远只能得到文档宽度 —— 于是边缘自动
 * 滚屏被死死钉在拖动**之前**的文档末端，扩展形同虚设。
 */
export function clampScrollLeftToPx(maxScrollLeft: number, value: number): number {
    if (!Number.isFinite(value)) return 0;
    const max = Number.isFinite(maxScrollLeft) ? Math.max(0, maxScrollLeft) : 0;
    return Math.max(0, Math.min(max, value));
}

/**
 * 把水平位置夹进**文档**给出的合法范围（不含手势扩展）。
 *
 * 只用于"这次写入本身就代表文档"的路径（缩放到范围）。运行时的滚动一律走
 * `clampScrollLeftToPx(view.contentWidthPx, …)`。
 */
export function clampScrollLeftPx(
    pxPerSec: number,
    lengthSec: number,
    viewportWidthPx: number,
    value: number,
): number {
    return clampScrollLeftToPx(
        maxScrollLeftPx(pxPerSec, lengthSec, viewportWidthPx),
        value,
    );
}

/** 缩放锚点的两种策略（与轨道时间轴 / 参数编辑器同一套开关）。 */
export interface MidiZoomAnchorOptions {
    /** 会话里的「基于播放光标缩放」。 */
    readonly playheadZoomEnabled: boolean;
    /**
     * 播放头在**源域**的位置；null = 播放头不在片段内。
     *
     * 【为什么不在片段内就退化为指针】把播放头钳到片段内会把缩放中心钉在末端，
     * 于是"以播放光标为中心"永远到不了允许的右端 —— 时间轴已经踩过这个坑
     * （见 `timelineScrollRange` 里那段注释），这里照搬同一条结论。
     */
    readonly playheadSourceSec: number | null;
}

/**
 * 缩放：锚定指针下的**内容秒**，或（开关打开时）播放头。
 *
 * 顺序不能反 —— 先把指针位置换算成"内容里的哪一秒"（用**旧**缩放），再换缩放、
 * 再反算滚动量。反过来做会得到"指针下的那一秒变了"，也就是用户报告的"缩放时画面
 * 往一边跑"。
 *
 * 【为什么委托给 `resolveHorizontalWheelZoom`】锚点策略、播放头在画面外的校正、
 * 以及"只向右延长"的范围约束，是**同一个问题**。MIDI 自己写一份就意味着工具条上
 * 那个开关在 MIDI 面板里没有任何效果 —— 用户改了设置，只有时间轴听话。
 *
 * @returns `null` = 已经在缩放边界上，不需要写入（调用方据此跳过整次事务）。
 */
export function planZoom(
    input: MidiViewportPlanInput,
    factor: number,
    anchorLocalX: number,
    options: MidiZoomAnchorOptions = { playheadZoomEnabled: false, playheadSourceSec: null },
): MidiViewportCommit | null {
    const { view, lengthSec } = input;
    const zoom = resolveHorizontalWheelZoom({
        factor,
        basePxPerSec: view.pxPerSec,
        baseScrollLeft: view.scrollLeftPx,
        totalSec: lengthSec,
        viewportWidth: view.viewportWidthPx,
        playheadZoomEnabled: options.playheadZoomEnabled,
        playheadSec: options.playheadSourceSec,
        anchorScreenX: anchorLocalX,
        minPxPerSec: midiMinPxPerSec(lengthSec, view.viewportWidthPx),
        maxPxPerSec: MIDI_MAX_PX_PER_SEC,
    });
    if (!zoom) return null;
    return {
        pxPerSec: zoom.nextPxPerSec,
        scrollLeftPx: zoom.nextScrollLeft,
        scrollTopPx: view.scrollTopPx,
        reason: "zoom",
    };
}

/**
 * 纵向缩放：锚定指针下的**音高**（连续值，不取整）。
 *
 * 纵向几何全部读内核（琴键 / 音符 / lane 都不依赖 React 的 `rowHeightPx`），因此它
 * 天然满足"同一帧只有一个缩放"。仍然走同一条事务，是因为 `zoomToPitchRange` 要
 * 同时改行高与纵向位置 —— 一次写入比两次写入少一个中间态。
 */
export function planZoomVertical(
    input: MidiViewportPlanInput,
    factor: number,
    anchorLocalY: number,
): MidiViewportCommit | null {
    const { view } = input;
    const next = clampRowHeightPx(view.rowHeightPx * factor);
    if (!(Math.abs(next - view.rowHeightPx) > 1e-9)) return null;
    const anchorPitch = pitchAtY(view, anchorLocalY);
    const top = (MIDI_PITCH_COUNT - anchorPitch) * next - anchorLocalY;
    return {
        rowHeightPx: next,
        scrollLeftPx: view.scrollLeftPx,
        scrollTopPx: clampScrollTopPx({ ...view, rowHeightPx: next }, top),
        reason: "zoom-vertical",
    };
}

/**
 * 绝对滚动（纯位置，不碰缩放）。
 *
 * 【上限读 `view.contentWidthPx`，不按长度重算】它是**当前**可滚上限：平时等于
 * 文档宽，手势期间是手势推远后的值。按 `lengthSec` 重算会让边缘自动滚屏永远撞在
 * "拖动之前"的文档末端 —— 扩展只改了滚动条几何，没真正放开可滚范围。
 */
export function planScrollTo(
    input: MidiViewportPlanInput,
    leftPx: number,
    topPx: number,
): MidiViewportCommit {
    const { view } = input;
    return {
        scrollLeftPx: clampScrollLeftToPx(view.contentWidthPx, leftPx),
        scrollTopPx: clampScrollTopPx(view, topPx),
        reason: "scroll",
    };
}

/** 相对滚动（纯位置）。 */
export function planScrollBy(
    input: MidiViewportPlanInput,
    deltaLeftPx: number,
    deltaTopPx: number,
): MidiViewportCommit {
    return planScrollTo(
        input,
        input.view.scrollLeftPx + deltaLeftPx,
        input.view.scrollTopPx + deltaTopPx,
    );
}

/**
 * 把一段时间范围铺满视口（"缩放至片段" / "缩放至选区"）。
 *
 * `paddingRatio` 是两侧各留的视口比例（0.05 = 各留 5%）。留白是刻意的：贴边时用户
 * 看不到第一个音符的左侧边缘，也就拖不动它的起点。
 */
export function planFitRange(
    input: MidiViewportPlanInput,
    startSec: number,
    endSec: number,
    paddingRatio = 0.05,
): MidiViewportCommit | null {
    const { view, lengthSec } = input;
    const span = Math.max(0.05, Math.abs(endSec - startSec));
    const usable = Math.max(1, view.viewportWidthPx * (1 - paddingRatio * 2));
    const next = clampPxPerSec(usable / span, midiMinPxPerSec(lengthSec, view.viewportWidthPx));
    const left = startSec * next - view.viewportWidthPx * paddingRatio;
    return {
        pxPerSec: next,
        scrollLeftPx: clampScrollLeftPx(next, lengthSec, view.viewportWidthPx, left),
        scrollTopPx: view.scrollTopPx,
        reason: "fit",
    };
}

/**
 * 把一次写入"套"到一个视口上 —— 事务用它把尚未落地的写入当作新的基准。
 *
 * 【为什么需要】一帧里连续两个滚轮事件时，第二个事件的锚点必须按**第一个已经决定的**
 * 缩放来算。否则两次缩放各自锚定在旧缩放上，指针下的那一秒会在第二帧跳一下。
 */
export function applyCommitToView(
    view: MidiViewport,
    commit: MidiViewportCommit | null | undefined,
    lengthSec: number,
): MidiViewport {
    if (!commit) return view;
    const pxPerSec = clampPxPerSec(
        commit.pxPerSec ?? view.pxPerSec,
        midiMinPxPerSec(lengthSec, view.viewportWidthPx),
    );
    const rowHeightPx = clampRowHeightPx(commit.rowHeightPx ?? view.rowHeightPx);
    const documentWidthPx = midiContentWidthPx(pxPerSec, lengthSec);
    /*
     * 手势期间可滚上限比文档更远。缩放事务既不该把它抹掉（那会让拖动中的边缘滚屏
     * 撞回旧文档末端），也不能原样搬运 —— 它是像素量，换缩放要按比例换算。
     */
    const ratio = pxPerSec / Math.max(1e-9, view.pxPerSec);
    const gestureExtraPx = Math.max(0, view.contentWidthPx - view.documentWidthPx) * ratio;
    const contentWidthPx = documentWidthPx + gestureExtraPx;
    const viewportWidthPx = view.viewportWidthPx;
    return {
        pxPerSec,
        rowHeightPx,
        scrollLeftPx: clampScrollLeftToPx(contentWidthPx, commit.scrollLeftPx),
        scrollTopPx: clampScrollTopPx({ ...view, rowHeightPx }, commit.scrollTopPx),
        documentWidthPx,
        contentWidthPx,
        paddedContentWidthPx: contentWidthPx + Math.max(1, viewportWidthPx),
        viewportWidthPx,
        viewportHeightPx: view.viewportHeightPx,
    };
}

/**
 * 合并同一帧内的多次写入：**位置取最后一次，缩放取最后一次显式给出的**。
 *
 * 三条规则各有理由：
 * - 位置：后一个事件是用户最后想去的地方；
 * - 缩放：纯滚动提交不带缩放，若按"后者覆盖"就会把同一帧里刚决定的缩放抹掉；
 * - 原因：`scroll` 是最弱的原因，被更强的原因覆盖，帧日志与门禁才能按 `reason`
 *   断言"这一帧是不是一次缩放事务"。
 */
export function mergeCommit(
    previous: MidiViewportCommit | null,
    next: MidiViewportCommit,
): MidiViewportCommit {
    if (previous == null) return next;
    return {
        pxPerSec: next.pxPerSec ?? previous.pxPerSec,
        rowHeightPx: next.rowHeightPx ?? previous.rowHeightPx,
        scrollLeftPx: next.scrollLeftPx,
        scrollTopPx: next.scrollTopPx,
        reason: next.reason === "scroll" ? previous.reason : next.reason,
    };
}
