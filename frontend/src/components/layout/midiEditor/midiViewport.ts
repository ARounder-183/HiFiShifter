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

/** 一个音符的几何形状（只取投影需要的字段，便于纯函数单测）。 */
export interface MidiNoteLike {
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
    /** 内容宽度（秒 × pxPerSec，含尾部留白）。 */
    readonly contentWidthPx: number;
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

/** 音符最小绘制高度（CSS px）：行高被压到 6px 时仍要看得见一条线。 */
export const MIDI_NOTE_MIN_HEIGHT_PX = 3;
/** 音符最小绘制宽度（CSS px）：极短音符也要留一个可点的目标。 */
export const MIDI_NOTE_MIN_WIDTH_PX = 2;
/** 行内视觉缝隙：行高减去它才是音符矩形高度（整行仍是命中区）。 */
export const MIDI_ROW_GAP_PX = 1;

/** 纵向缩放范围（每半音 CSS px）。 */
export const MIDI_MIN_ROW_HEIGHT_PX = 6;
export const MIDI_MAX_ROW_HEIGHT_PX = 40;
/** 默认行高：36 个半音 ≈ 432px，与旧面板的"看到 3 个八度"观感一致。 */
export const MIDI_DEFAULT_ROW_HEIGHT_PX = 12;

/** 横向缩放范围（CSS px / 秒）。 */
export const MIDI_MIN_PX_PER_SEC = 8;
export const MIDI_MAX_PX_PER_SEC = 800;
export const MIDI_DEFAULT_PX_PER_SEC = 64;

/** 把任意输入夹进行高范围；非有限值退回默认。 */
export function clampRowHeightPx(value: number): number {
    if (!Number.isFinite(value)) return MIDI_DEFAULT_ROW_HEIGHT_PX;
    return Math.max(MIDI_MIN_ROW_HEIGHT_PX, Math.min(MIDI_MAX_ROW_HEIGHT_PX, value));
}

/** 把任意输入夹进横向缩放范围；非有限值退回默认。 */
export function clampPxPerSec(value: number): number {
    if (!Number.isFinite(value)) return MIDI_DEFAULT_PX_PER_SEC;
    return Math.max(MIDI_MIN_PX_PER_SEC, Math.min(MIDI_MAX_PX_PER_SEC, value));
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
 * 视口**上缘**的音高边界。
 *
 * 它是连续值：`scrollTopPx = 0` 时为 128（音高 127 的行从 y=0 开始），
 * 滚到底时为 `viewportHeightPx / rowHeightPx`（下缘恰好是音高 0）。
 */
export function pitchTopAt(v: MidiViewport): number {
    if (!(v.rowHeightPx > 0)) return MIDI_PITCH_COUNT;
    return MIDI_PITCH_COUNT - v.scrollTopPx / v.rowHeightPx;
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
 * `yOfPitch(v, p)` 是音高 `p` 所在行的**上缘**；`p + 1` 给出下缘。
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
 * 音符的绘制矩形 —— **与命中判定同一个函数**。
 *
 * 高度取 `max(3, rowHeightPx - 1)`：留 1px 视觉缝让相邻半音分得开，
 * 但**命中**判定用整行高（见 `midiHitTest.hitNote`），所以那 1px 不是死区。
 */
export function noteRect(v: MidiViewport, note: MidiNoteLike): MidiRect {
    const left = secToX(v, note.startSec);
    const right = secToX(v, note.endSec);
    const width = Math.max(MIDI_NOTE_MIN_WIDTH_PX, right - left);
    const height = Math.max(MIDI_NOTE_MIN_HEIGHT_PX, v.rowHeightPx - MIDI_ROW_GAP_PX);
    const center = pitchToY(v, note.note);
    return { left, top: center - height / 2, width, height };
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
 * 给定视口高度与想看到的半音数，反算行高。
 *
 * 「缩放至片段」按"音符实际占用的音域 + 2 个半音留白"调用它，
 * 因此面板越高看到的八度越多 —— 而不是把每个音放大。
 */
export function rowHeightForSemitones(viewportHeightPx: number, semitones: number): number {
    const span = Math.max(1, semitones);
    if (!(viewportHeightPx > 0)) return MIDI_DEFAULT_ROW_HEIGHT_PX;
    return clampRowHeightPx(viewportHeightPx / span);
}

/** 内容宽度：片段长度 × 缩放 + 尾部留白（留白让最后一个音符不贴边）。 */
export function contentWidthFor(pxPerSec: number, lengthSec: number): number {
    const length = Number.isFinite(lengthSec) && lengthSec > 0 ? lengthSec : 1;
    return Math.max(64, length * pxPerSec + 32);
}
