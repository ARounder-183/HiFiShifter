/**
 * 音符画布：网格之上、播放头之下的**全部内容层**。
 *
 * # 层序（从下到上，与设计文档 §6.9 一致）
 *
 * 1. 黑键行背景带（复刻钢琴黑白交替）
 * 1b. 音阶行高亮（按 Tempo Map 分段）
 * 2. 鬼影音符（同片段的其他 take）
 * 3. 可编辑区遮罩（`resolveLoopRegion` 之外压暗）
 * 3b. 派生音高线（音高来源压平后的曲线；**帧曲线**，不是逐段几何）
 * 4. 音符（通道色填充 + 状态描边）
 * 5. 框选矩形 / 吸附提示线 / 时间范围带
 *
 * # 这里曾经有"循环重复"层（已删除）
 *
 * 旧实现的 §3c 按周期把同一份音符平移重画，并为每圈画一条虚线。于是一个 5 圈的
 * 片段在编辑器里看起来像 **5 条不同的内容**，而它们完全一样 —— 用户点第 3 圈改
 * 一个音符，第 1/2/4/5 圈同时变（因为它们本来就是同一份数据）。这在任何 DAW 里
 * 都是不该出现的错觉。
 *
 * 现在编辑器**只编辑内容**（一份，无重复）：循环由标尺上的括号、`×K` 读数与
 * 区外遮罩表达。时间轴仍然画播放结果 —— 那是它的职责（"这一段时间会响什么"）。
 * 这条分工由门禁 `G-NO-LOOP-TILING` 钉住。
 *
 * 【这里曾经有"参考波形"层】MIDI 片段的 `sourcePath` 恒为空（`create_midi_clip` 与
 * `read_midi_take` 都不设它），于是那一层从来没有画出过任何东西 —— 它只是让
 * 每块 MIDI 画布都挂着一个读不存在的波形的 effect。要"对着音频排 MIDI"是另一个
 * 功能（需要一个真正的音频参考源），不在音符编辑器的边界内。
 *
 * 播放头**不在这里**：它由 `MidiPlayheadOverlay` 单独一层逐帧绘制（见该模块头注）。
 * 画在一起意味着播放时每帧重画 1000 个音符；画在这里还会让 `ctx.strokeStyle`
 * 拿到 `var(--qt-playhead)`（Canvas2D 不解析 CSS 变量，赋值被静默忽略）。
 *
 * 网格由 `BackgroundGrid`（SVG）画在本画布**下面**，因此这里不画竖线 ——
 * 网格与标尺必须同源，画两遍必然分叉。
 *
 * # 为什么尺寸来自画布自己
 *
 * `getBoundingClientRect()` 量的是**这块画布**，不是父容器。旧实现的
 * `view.height = size.h - 72` 把力度 lane 的高度从画布高度里减掉，而 CSS 仍按
 * `size.h` 拉伸，于是纵向被放大约 16–25%，命中判定却按未缩放坐标解释指针 ——
 * 这就是"左键选择有偏移"的全部来源。这里画布画多大就是多大（`k ≡ 1`）。
 *
 * # 为什么绘制由订阅驱动而不是 React 渲染驱动
 *
 * 滚动、缩放、拖动都只改 ref。React 重渲染只发生在"选区 / 工具 / 快照"变化时，
 * 因此拖动 1000 个音符里的 3 个不会重渲染整棵面板。
 */

import React from "react";

import { FRAME_PERIOD_MS, getCachedMidiCurve } from "../../../features/midiEditor/pitchCurve";
import { planPitchLine } from "../../../features/midiEditor/pitchLinePath";
import {
    bakePitchBends,
    derivePitchRow,
    pitchSourceParticipation,
    type MidiPitchParticipation,
} from "../../../features/midiEditor/pitchRow";
import type { MidiPitchSourceOptions } from "../../../features/midiEditor/pitchSource";
import { readMidiTimeRange } from "../../../features/midiEditor/timeRange";
import { MIDI_TIME_RANGE_BAND_PX } from "../pianoRoll/constants";
import { frontendLog } from "../../../services/frontendLog";
import { noteName } from "../../../features/midiEditor/types";
import { CANVAS_TEXT_SIZE_PX, canvasFont, ellipsizeCanvasText } from "../shared/canvasText";
import { useCanvasLayer, type CanvasFrame } from "../shared/canvasLayer";
import type { MidiExpressionEvent, MidiNote } from "../../../features/midiEditor/types";
import type { MidiEditorColors } from "./midiEditorColors";
import {
    isChannelAudible,
    type MidiChannelPaint,
} from "../../../features/midiEditor/channelIdentity";
import type { MidiSnapGuide } from "./midiSnapLatch";
import { isBeyondRegion } from "../../../features/midiEditor/loopRegion";
import { takeDiffKey } from "../../../features/midiEditor/takeDiff";
import { deviceColumnLeftPx, horizontalHairlineGeometry } from "../../../utils/devicePixelLine";
import { deviceSpan } from "../../../utils/devicePixelRect";
import {
    midiNoteLattice,
    noteRect,
    secToX,
    yOfPitch,
    visiblePitchBounds,
    type MidiViewport,
} from "./midiViewport";

export interface MidiNotesCanvasData {
    readonly readNotes: () => readonly MidiNote[];
    /**
     * 选中音符的**下标**（升序集合）。
     *
     * 【为什么是下标，不是身份键】画布本来就按下标循环；让它自己去拼身份字符串，
     * 就必然出现「状态里存一种键、绘制里查另一种键」的分叉 —— 那正是选中态从来
     * 没有上过屏的原因。身份（handle）在模型里换成下标，画布只查 O(1) 的集合。
     */
    readonly readSelected: () => ReadonlySet<number>;
    /**
     * 框选**预览**命中的下标（手势期间）。非空时以它为准。
     *
     * 【为什么是下标集合】手势期间不能 `setSelection`（每个 pointermove 一次全树
     * 重渲染），但用户必须看见"框到的音符已经高亮"。下标是命中循环本来就算出来的
     * 东西，转成 key 只会多一次字符串分配。
     */
    readonly readSelectionPreview: () => ReadonlySet<number> | null;
    readonly ghostNotes: readonly MidiNote[];
    /** 试听通道掩码：bit i 置位 = 通道 i 可听（不可听音符整体降 alpha）。 */
    readonly audibleChannels: number;
    readonly colors: MidiEditorColors;
    /**
     * 用户选择的字体族（`useAppTheme().fontFamily`）。
     *
     * 【为什么由调用方注入】画布不读主题 hook：主题一变整块面板重渲染，而画布只
     * 需要"这一次用哪个字体"。注入之后"用户换字体、MIDI 跟着换"是一条数据流。
     */
    readonly fontFamily: string;
    readonly showGhosts: boolean;
    /**
     * **可编辑区**（源域秒，`resolveLoopRegion` 的输出）—— **读取器，不是值**。
     *
     * 【为什么不是"消费区间"】后者是"播放到哪儿"（Loop 时是重复末端），而编辑器
     * 编辑的是**内容**。用播放区当遮罩范围会让"区外"永远为空 —— 于是遮罩什么都不
     * 表达，第 2 圈之后的内容看起来仍然属于这条片段（这正是旧 §3c 存在的理由）。
     *
     * `null` = 没有窗口（草稿尚未物化）：那时不压暗任何区域。
     *
     * 【为什么是读取器】拖末端手柄时草稿只写 ref、只 `requestFrame()`（手势期间不碰
     * React）。作为**值**传进来的话，遮罩会停在松手前的那一刻，而边界线（读同一个 ref）
     * 已经在动 —— 两层不一致。画布本来就从 `readNotes()` / `readMarquee()` 这类读取器
     * 取瞬态，这一项没有理由例外。
     */
    readonly readRegion: () => { readonly startSec: number; readonly endSec: number } | null;
    /**
     * 框选：**内容坐标**。
     *
     * 【为什么不是像素】锚点属于内容：滚动只改变它的屏幕投影。旧实现存视口坐标，
     * 于是“拖到边缘自动滚屏”时锚点留在屏幕上不动，框看起来不跟时间轴走。
     */
    readonly readMarquee: () => {
        readonly anchor: { readonly sec: number; readonly pitch: number };
        readonly current: { readonly sec: number; readonly pitch: number };
    } | null;
    readonly readSnapGuide: () => MidiSnapGuide | null;
    /**
     * 按 Tempo Map / 调号分段的音阶行带（**唯一**的音阶真值）。
     *
     * 【为什么没有"整宽一条"的兜底】分段表在"没有任何分段"时由派生层给出一段
     * 覆盖整个窗口的工程音阶（见 `useMidiEditorDerived`）；再留一条 `scaleNotes`
     * 整宽路径，就等于允许画布画出一份与吸附 / 量化不同的音阶（F-12）。
     */
    readonly scaleSegments: readonly {
        readonly startSec: number;
        readonly endSec: number;
        readonly pitchClasses: readonly number[];
    }[];
    /**
     * 通道身份色（16 色身份调色板，跟随主题）。
     *
     * 【为什么由调用方注入】调色板依赖 isDark（两套主题同色相、只差明度），
     * 而"当前是哪套主题"是面板的知识。注入之后画布只消费，不自己判断主题 ——
     * 也就不可能出现"画布按深色取色、面板按浅色渲染"的分叉。
     */
    readonly channelPaint: (channel: number) => MidiChannelPaint;
    /**
     * 一枚音符的**填充色**（F-06）。
     *
     * 【为什么是回调而不是一个模式枚举】"通道 / 力度 / 音高"三选一的**判定**与
     * 主题明暗、身份调色板都在面板层（`noteColorFor`）。画布只问"这一枚是什么颜色"，
     * 于是"切模式"不需要画布知道有几种模式 —— 也就不会出现第二份模式表。
     */
    readonly noteColor: (note: MidiNote) => {
        readonly fill: string;
        readonly selectedFill: string;
        readonly text: string;
    };
    /**
     * 音符时值的可读标签（`1/16`）；返回空串 = 不写（F-05）。
     *
     * 【为什么由调用方决定"写不写"】"高缩放才写、放不下不写"是布局判断，而
     * "1/16 还是 0.125 s"是格式化判断。前者在画布（它知道块宽），后者在面板
     * （它知道 BPM 与设置）。合成一个 `showNoteLength` 布尔会让画布自己拼
     * 时值字符串 —— 而那是 i18n 与乐理的事。
     */
    readonly formatNoteLength: (lengthSec: number) => string;
    /**
     * 量化**落点预览**（F-02）：`null` = 没有在量化。
     *
     * 【为什么画在音符之后、框选之前】它是"如果我按确定，会变成这样"的一层**预言**，
     * 必须压在音符之上才看得见，又必须压在框选之下（框选是用户此刻真的在拖的东西）。
     */
    readonly quantizePreview:
        | readonly {
              readonly startSec: number;
              readonly endSec: number;
              readonly note: number;
              readonly fromStartSec: number;
          }[]
        | null;
    /**
     * 与**其他 take** 的差异（F-07）：`null` = 没有开差异高亮。
     *
     * 【为什么是键集合】画布在循环里对每一枚音符做 O(1) 查询（见 `takeDiff` 头注）。
     */
    readonly takeDiff: {
        readonly added: ReadonlySet<string>;
        readonly removed: ReadonlySet<string>;
    } | null;
    /** 是否在宽音符右端写通道号（色觉障碍的唯一冗余编码）。 */
    readonly showChannelBadge: boolean;
    /**
     * 当前悬停音符的**下标**（-1 = 没有）。
     *
     * 【为什么是下标】与 `readSelected` 同一条：画布本来就按下标循环，
     * 悬停只是"这一枚加一道外描边"，不该为此在每帧拼一次身份字符串。
     */
    readonly readHoverIndex: () => number;
    /**
     * 这条 take 的音高来源规则 + 烘焙弯音所需的输入；`null` = 不是来源。
     *
     * 【为什么给的是"规则 + 表达式"而不是压平好的派生行】派生线必须在**手势期间**
     * 跟着草稿走（拖一枚音符，线在同一帧内改 y），而手势期间不可能等一次 IPC。
     * 因此画布每帧从 `readNotes()`（= 草稿优先的显示音符）现烘、现压平、现投影。
     * 规则本身与音频侧**同一套**（`derivePitchRow` 与内核 `flatten_with` 由共享
     * 夹具钉住），所以"实时"不等于"第二份行为"。
     */
    readonly readPitchSource: () => {
        readonly options: MidiPitchSourceOptions;
        readonly expression: readonly MidiExpressionEvent[];
        readonly pitchBendRanges: readonly number[];
    } | null;
    /**
     * 可见通道掩码（bit i = 通道 i 可见）。
     *
     * 【为什么隐藏是"不画"而不是"画淡"】变淡会让整块画布变成一片灰，用户仍然看得见
     * 却分不清哪条能点。隐藏必须与"不可交互"同形，否则就是"看不见地改到它们"。
     */
    readonly visibleChannels: number;
}

/** 通道徽标的最小音符宽度（CSS px）：再窄放不下两位数字。 */
const CHANNEL_BADGE_MIN_WIDTH_PX = 44;

/** 通道徽标要求的最小行高（CSS px）：12px 行高里放不下第二行小字。 */
const CHANNEL_BADGE_MIN_ROW_PX = 14;

/** 越界音符的整体 alpha。 */
const BEYOND_ITEM_ALPHA = 0.45;

/**
 * 通道不在音高来源掩码内的音符的 alpha。
 *
 * 比"不可听"（`noteInaudibleAlpha`）更淡一点：那个是"你现在听不到"，这个是
 * "它根本不参与派生"—— 后者离声音更远。但两者都远高于"看不见"，因为音符仍然
 * 在内容里、仍然可编辑、仍然会导出。
 */
const PITCH_MASKED_ALPHA = 0.35;

/** 越界音符斜线间距（CSS px）：比静音更稀，避免两套 hatch 混淆。 */
const BEYOND_ITEM_HATCH_STEP_PX = 10;

export function MidiEditorNotesCanvas({
    data,
    readViewport,
    subscribePaint,
    onPointerDown,
    onPointerMove,
    onPointerLeave,
    onDoubleClick,
    onContextMenu,
}: {
    data: MidiNotesCanvasData;
    readViewport: () => MidiViewport;
    subscribePaint: (listener: () => void) => () => void;
    onPointerDown: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    onPointerMove: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    onPointerLeave: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    onDoubleClick: (event: React.MouseEvent<HTMLCanvasElement>) => void;
    onContextMenu: (event: React.MouseEvent<HTMLCanvasElement>) => void;
}) {
    const paint = React.useCallback(
        (frame: CanvasFrame, data: MidiNotesCanvasData) => {
            const { ctx, width, height, dpr } = frame;

            const view: MidiViewport = {
                ...readViewport(),
                viewportWidthPx: width,
                viewportHeightPx: height,
            };
            const d = data;
            const colors = d.colors;
            /*
             * 音高来源规则**一次读清**：3b 的派生线与 4 的参与状态必须读同一份，
             * 否则"线跳了但音符没变"这种自相矛盾的帧是可能的。
             */
            const pitchSource = d.readPitchSource();
            /**
             * 一枚音符在派生里的参与状态（I31）。
             *
             * 不是来源时 `channel` 不存在（没有掩码可违），只剩静音/正常两态 ——
             * 于是"隐藏通道"与"从来源里排除通道"在画布上不会混为一谈。
             */
            const participationOf = (note: MidiNote): MidiPitchParticipation =>
                pitchSource === null
                    ? note.muted
                        ? "muted"
                        : "in"
                    : pitchSourceParticipation(note, pitchSource.options);

            // ── 1. 黑键行背景带 ────────────────────────────────────────
            /*
             * 【为什么行带也读格栅】黑键带的上下边界必须与音符行的边界**重合**：
             * 读 `yOfPitch` 再画 `rowHeightPx` 高，会让带子与音符块各差半个像素，
             * 低缩放下看起来像"黑键带压到了下一行"。格栅给出的是一对共享边界，
             * 结构上不可能错开。
             */
            const lattice = midiNoteLattice(view);
            const bounds = visiblePitchBounds(view);
            ctx.fillStyle = colors.blackKeyRowBand;
            for (let pitch = bounds.low; pitch <= bounds.high; pitch += 1) {
                const isBlack = [1, 3, 6, 8, 10].includes(((pitch % 12) + 12) % 12);
                if (!isBlack) continue;
                const top = lattice.edgePx(pitch);
                const span = lattice.rowSpanPx(pitch);
                if (top > height || top + span < 0) continue;
                const row = deviceSpan(top, span, dpr);
                ctx.fillRect(0, row.left, width, row.width);
            }

            /*
             * ── 1b. 音阶行高亮 ───────────────────────────────────────
             *
             * 与参数编辑器**同一个**音级集合，但按段裁剪 x 范围：一份带转调的 MIDI
             * 在第 4 秒换了调，行带必须跟着换（F-12）。只画属于该段音阶的音高行，
             * 压在黑键带之上、音符之下 —— 它是背景信息，不该盖住任何可交互对象。
             */
            const scaleSegments = d.scaleSegments;
            if (scaleSegments.length > 0) {
                ctx.fillStyle = colors.scaleRowBand;
                for (const segment of scaleSegments) {
                    const left = Math.max(0, secToX(view, segment.startSec));
                    const right = Math.min(width, secToX(view, segment.endSec));
                    if (right <= left) continue;
                    const pitchClasses = new Set(segment.pitchClasses);
                    for (let pitch = bounds.low; pitch <= bounds.high; pitch += 1) {
                        if (!pitchClasses.has(((pitch % 12) + 12) % 12)) continue;
                        const top = lattice.edgePx(pitch);
                        const span = lattice.rowSpanPx(pitch);
                        if (top > height || top + span < 0) continue;
                        const x = deviceSpan(left, right - left, dpr);
                        const y = deviceSpan(top, span, dpr);
                        ctx.fillRect(x.left, y.left, x.width, y.width);
                    }
                }
            }

            // ── 2. 鬼影音符 ───────────────────────────────────────────
            const diff = d.takeDiff;
            if (d.showGhosts) {
                ctx.globalAlpha = colors.ghostAlpha;
                ctx.fillStyle = colors.ghostFill;
                for (const note of d.ghostNotes) {
                    /*
                     * 【为什么鬼影也要过通道掩码】隐藏一个通道之后，鬼影层仍然画它 ——
                     * 用户看到"藏起来了却还在"，而且点不到（命中判定按掩码过滤）。
                     * 旧实现里反而只有已删除的循环重复层做了这个过滤，可见漏的不是
                     * "一处判断"，而是"一处共享判据"。
                     */
                    if ((d.visibleChannels & (1 << Math.round(note.channel))) === 0) continue;
                    const box = noteRect(view, note);
                    if (box.left > width || box.left + box.width < 0) continue;
                    const x = deviceSpan(box.left, box.width, dpr);
                    const y = deviceSpan(box.top, box.height, dpr);
                    ctx.fillRect(x.left, y.left, x.width, y.width);
                    /*
                     * 差异高亮（F-07）：**只有对照 take 才有的**音符描一圈边。
                     *
                     * 【为什么描边而不是换色】鬼影的填充已经是"参考"的灰；换色会
                     * 让"参考"与"差异"两个语义抢同一个通道。边是叠加的、不冲突的。
                     */
                    if (diff !== null && diff.added.has(takeDiffKey(note))) {
                        ctx.globalAlpha = 0.9;
                        ctx.strokeStyle = colors.noteHoverBorder;
                        ctx.lineWidth = 1 / dpr;
                        ctx.strokeRect(
                            (Math.round(x.left * dpr) + 0.5) / dpr,
                            (Math.round(y.left * dpr) + 0.5) / dpr,
                            Math.max(1 / dpr, x.width - 1 / dpr),
                            Math.max(1 / dpr, y.width - 1 / dpr),
                        );
                        ctx.globalAlpha = colors.ghostAlpha;
                    }
                }
                ctx.globalAlpha = 1;
            }

            // ── 3. 可编辑区遮罩 ───────────────────────────────────────
            const region = d.readRegion();
            if (region) {
                const startX = secToX(view, region.startSec);
                const endX = secToX(view, region.endSec);
                ctx.fillStyle = colors.consumeMask;
                if (startX > 0) ctx.fillRect(0, 0, Math.min(startX, width), height);
                if (endX < width)
                    ctx.fillRect(Math.max(0, endX), 0, width - Math.max(0, endX), height);
            }

            /*
             * ── 3b. 派生音高线 ───────────────────────────────────────
             *
             * 画在音符**之下**：它是"这些音符派生出了什么"的答案，不是可交互对象。
             * 越界段用 1px 虚线：那些音符在窗口外，时间轴不会装配它们 —— 与音符层
             * 的越界斜线是同一条语义。
             */
            if (pitchSource !== null) {
                /*
                 * 四步，每一层都只有一个实现：
                 * 显示音符 --bakePitchBends--> 已烘焙 --derivePitchRow--> 派生行
                 *          --getCachedMidiCurve--> 帧曲线 --planPitchLine--> 折线
                 *
                 * 【为什么不再有"越界段虚线"】派生线的窗口语义与**装配**同一条
                 * （内核按窗口裁剪后照常发声）。"整枚在窗口内才算数"是旧的第二套
                 * 判定，它与装配不符 —— 少一个概念，也少一处说谎的机会。窗口之外
                 * 的区域由 3. 消费窗口遮罩压暗，那是它本来该表达的事。
                 */
                const baked = bakePitchBends(
                    d.readNotes(),
                    pitchSource.expression,
                    pitchSource.pitchBendRanges,
                );
                const row = derivePitchRow(baked, pitchSource.options);
                if (row.length > 0) {
                    // 卷帘画的是**源域**：帧曲线直接铺在源域秒上（不做窗口/倒放/
                    // Loop 变换 —— 那些是片段在工程里的播放方式，不是内容）。
                    const spanSec = Math.max(row[row.length - 1]!.endSec, 1e-3);
                    const curve = getCachedMidiCurve(
                        row,
                        spanSec,
                        0,
                        spanSec,
                        1,
                        false,
                        pitchSource.options.fillGaps,
                        null,
                    );
                    const lines = planPitchLine({
                        view,
                        curve,
                        curveStartSec: 0,
                        framePeriodMs: FRAME_PERIOD_MS,
                    });
                    ctx.strokeStyle = colors.pitchSourceLine;
                    ctx.lineWidth = 2;
                    ctx.beginPath();
                    for (const line of lines) {
                        for (let index = 1; index < line.length; index += 1) {
                            const previous = line[index - 1]!;
                            const point = line[index]!;
                            ctx.moveTo(previous.x, previous.y);
                            ctx.lineTo(point.x, point.y);
                        }
                    }
                    ctx.stroke();
                }
            }

            // ── 4. 音符 ───────────────────────────────────────────────
            const notes = d.readNotes();
            const preview = d.readSelectionPreview();
            // 框选预览（手势期间的下标集合）优先；否则读模型算好的选中下标。
            const selectedIndices = preview ?? d.readSelected();
            const hoverIndex = d.readHoverIndex();
            // 越界判据 = 可编辑区（与遮罩、画布长度、适配**同一个**答案，I49）。

            /**
             * 画一枚音符。
             *
             * 【为什么通道色进**填充**】旧实现把通道压成 2px 左缘竖条，且宽度 ≥ 4px 才画：
             * 常见 16 分音符只有 8px 宽，用户看到的是"一条彩边 + 一整块蓝"。通道是音符
             * **身份**，必须占据主体；选中/静音/不可听/越界都是在身份之上的**状态叠加**。
             */
            const drawNote = (index: number) => {
                const note = notes[index]!;
                // 被隐藏的通道既不画也不参与命中（见 `visibleChannels` 的说明）。
                if ((d.visibleChannels & (1 << Math.round(note.channel))) === 0) return;
                const box = noteRect(view, note);
                if (box.left > width || box.left + box.width < 0) return;
                if (box.top > height || box.top + box.height < 0) return;
                const selected = selectedIndices.has(index);
                const hovered = index === hoverIndex;
                const audible = isChannelAudible(d.audibleChannels, note.channel);
                const spec = d.channelPaint(note.channel);
                const paint = d.noteColor(note);
                const beyondState = region === null ? null : isBeyondRegion(note, region);
                const beyond = beyondState !== null && (beyondState.start || beyondState.end);
                const participation = participationOf(note);
                /*
                 * 不可听（试听通道过滤）/ 越界 / **通道不在来源掩码内**都是"整体
                 * 降透明"，三者相乘。
                 *
                 * 【为什么掩码要降透明而不是不画】"这条通道不驱动声音"是一个**状态**，
                 * 不是"不存在"：音符仍然在内容里、仍然可编辑、仍然会导出。用户勾掉
                 * 通道 3 之后派生线变了而音符没变，他就没有任何证据说明发生了什么
                 * （M-01）。35% 足够读得出"它在那里但不参与"。
                 */
                const alpha =
                    (audible ? 1 : colors.noteInaudibleAlpha) *
                    (beyond ? BEYOND_ITEM_ALPHA : 1) *
                    (participation === "channel" ? PITCH_MASKED_ALPHA : 1);
                ctx.globalAlpha = alpha;
                ctx.fillStyle = note.muted
                    ? colors.noteMutedFill
                    : selected
                      ? paint.selectedFill
                      : paint.fill;
                const noteX = deviceSpan(box.left, box.width, dpr);
                const noteY = deviceSpan(box.top, box.height, dpr);
                ctx.fillRect(noteX.left, noteY.left, noteX.width, noteY.width);

                /** 在矩形内画斜线（clip 到框内，超出部分不画）。 */
                const hatch = (stepPx: number, color: string) => {
                    ctx.save();
                    ctx.beginPath();
                    ctx.rect(box.left, box.top, box.width, box.height);
                    ctx.clip();
                    ctx.beginPath();
                    for (let offset = -box.height; offset < box.width; offset += stepPx) {
                        ctx.moveTo(box.left + offset, box.top + box.height);
                        ctx.lineTo(box.left + offset + box.height, box.top);
                    }
                    ctx.strokeStyle = color;
                    ctx.lineWidth = 1 / dpr;
                    ctx.stroke();
                    ctx.restore();
                };

                // 静音：斜线（与时间轴的静音片段同一语义）。
                if (note.muted) {
                    ctx.globalAlpha = 0.55;
                    hatch(6, colors.noteBorder);
                }
                // 越界：更稀的斜线 + 降透明（见 §4.5，不删除、不改写）。
                if (beyond) {
                    ctx.globalAlpha = 1;
                    hatch(BEYOND_ITEM_HATCH_STEP_PX, colors.beyondItemHatch);
                }

                /*
                 * 描边：选中 = 1.5 物理像素级别的高对比边；悬停 = 1 物理像素的强调边。
                 * 两者不叠加（否则行高 12px 时相邻音符会把边盖掉一半）。
                 */
                if (selected || hovered) {
                    ctx.globalAlpha = 1;
                    const physical = selected ? 2 : 1;
                    /*
                     * 【为什么先量化到物理像素再描边】stroke 的中心线落在**物理像素边界**
                     * 上时，一条 1 物理像素的边会被两列各分一半，颜色于是变成"边 × 填充"
                     * 的混合：悬停边看起来发灰，且在 125% / 150% 缩放下随滚动位置忽浓忽淡。
                     * 量化到整数物理坐标、再把中心线放到半像素上，边才真的只占一列。
                     */
                    const left = Math.round(box.left * dpr);
                    const top = Math.round(box.top * dpr);
                    const right = Math.round((box.left + box.width) * dpr);
                    const bottom = Math.round((box.top + box.height) * dpr);
                    const width = Math.max(physical, right - left);
                    const height = Math.max(physical, bottom - top);
                    ctx.strokeStyle = selected ? spec.selectedBorder : colors.noteHoverBorder;
                    if (right - left <= physical || bottom - top <= physical) {
                        // 比一条边还窄的音符：整格涂成边色，否则 stroke 只剩一条线。
                        ctx.fillStyle = ctx.strokeStyle;
                        ctx.fillRect(left / dpr, top / dpr, width / dpr, height / dpr);
                    } else {
                        ctx.lineWidth = physical / dpr;
                        ctx.strokeRect(
                            (left + physical / 2) / dpr,
                            (top + physical / 2) / dpr,
                            (width - physical) / dpr,
                            (height - physical) / dpr,
                        );
                    }
                }
                /*
                 * 差异高亮（F-07）：**只在当前 take 才有的**音符，在右上角点一个
                 * 小方块。它表示"对照 take 里没有这一枚"，而不是"这枚有问题"——
                 * 因此用中性描边色，不用警告色。
                 */
                if (diff !== null && diff.removed.has(takeDiffKey(note))) {
                    ctx.globalAlpha = 0.9;
                    ctx.fillStyle = colors.noteBorder;
                    const size = Math.max(2, Math.min(4, box.height * 0.4));
                    ctx.fillRect(
                        Math.round((box.left + box.width - size - 1) * dpr) / dpr,
                        Math.round((box.top + 1) * dpr) / dpr,
                        size,
                        size,
                    );
                }
                ctx.globalAlpha = 1;
            };

            /*
             * 【两趟】先画未选中的，再画选中与悬停的。
             * 行高 12px、行缝 1px 时，相邻音符的填充一定会盖掉邻居的外描边 —— 只有把
             * "被强调的那些"放到最后，用户才真的看得见自己选/指的那一枚。
             */
            for (let index = 0; index < notes.length; index += 1) {
                if (selectedIndices.has(index)) continue;
                if (index === hoverIndex) continue;
                drawNote(index);
            }
            for (let index = 0; index < notes.length; index += 1) {
                if (!selectedIndices.has(index) && index !== hoverIndex) continue;
                drawNote(index);
            }

            // 高缩放时给音符写音名（行高够大才有意义）
            if (view.rowHeightPx >= 18) {
                ctx.font = canvasFont(d.fontFamily, CANVAS_TEXT_SIZE_PX);
                ctx.textBaseline = "middle";
                ctx.textAlign = "left";
                ctx.globalAlpha = 0.85;
                for (let index = 0; index < notes.length; index += 1) {
                    const note = notes[index]!;
                    const box = noteRect(view, note);
                    if (box.left > width || box.left + box.width < 0) continue;
                    if (box.width < 28) continue;
                    // 静音音符的底色是中性灰：填充文字色在灰底上读不出。
                    ctx.fillStyle = note.muted ? colors.noteMutedText : d.noteColor(note).text;
                    /*
                     * 时值标签与音名**抢同一条基线**：先量时值，再让音名按剩下的宽度
                     * 省略。反过来（先画音名再挤时值）会让两段文字在块边缘重叠 ——
                     * 而重叠的文字比没有文字更难读。
                     */
                    const duration = d.formatNoteLength(note.endSec - note.startSec);
                    const durationWidth = duration ? ctx.measureText(duration).width : 0;
                    const nameBudget = box.width - 10 - (duration ? durationWidth + 6 : 0);
                    const label = ellipsizeCanvasText(
                        noteName(note.note),
                        nameBudget,
                        d.fontFamily,
                    );
                    if (!label) continue;
                    ctx.fillText(label, box.left + 5, box.top + box.height / 2);
                    if (duration && nameBudget >= 14) {
                        const nameWidth = ctx.measureText(label).width;
                        ctx.globalAlpha = 0.62;
                        ctx.fillText(
                            duration,
                            box.left + 5 + nameWidth + 6,
                            box.top + box.height / 2,
                        );
                        ctx.globalAlpha = 0.85;
                    }
                }
                ctx.globalAlpha = 1;
            }

            /*
             * 通道号徽标（右端，1..16）。
             *
             * 【为什么保留数字】16 个色相在色觉障碍用户眼里可能塌缩成 3–4 组；一个两位
             * 数字是**唯一**与色觉无关的冗余编码。只在放得下时画（宽 ≥ 44px、行高 ≥ 14px）。
             */
            if (d.showChannelBadge && view.rowHeightPx >= CHANNEL_BADGE_MIN_ROW_PX) {
                ctx.font = canvasFont(d.fontFamily, CANVAS_TEXT_SIZE_PX);
                ctx.textBaseline = "middle";
                ctx.textAlign = "right";
                for (let index = 0; index < notes.length; index += 1) {
                    const note = notes[index]!;
                    const box = noteRect(view, note);
                    if (box.left > width || box.left + box.width < 0) continue;
                    if (box.width < CHANNEL_BADGE_MIN_WIDTH_PX) continue;
                    // 静音音符只画音名：通道徽标在灰底上与"它现在不发声"这条信息打架。
                    if (note.muted) continue;
                    /*
                     * 通道不在来源掩码内：不画通道徽标。徽标是"我是第几路"的冗余编码，
                     * 而这条音符的身份此刻是"我不参与派生" —— 两个标签抢同一块 8px 的
                     * 地方，用户只会读到更响的那个（数字）。
                     */
                    if (participationOf(note) === "channel") continue;
                    const label = String((Math.round(note.channel) & 15) + 1);
                    const labelWidth = ctx.measureText(label).width;
                    // 音名已经占了左侧 5px + 宽度：两者会撞上时不画徽标。
                    if (box.width < labelWidth + 12 + 28) continue;
                    ctx.globalAlpha = 0.55;
                    // 徽标颜色跟着**填充**走：力度 / 音高模式下身份色可能很亮。
                    ctx.fillStyle = d.noteColor(note).text;
                    ctx.fillText(label, box.left + box.width - 5, box.top + box.height / 2);
                }
                ctx.globalAlpha = 1;
            }

            /*
             * ── 4b. 量化落点预览（F-02）───────────────────────────────
             *
             * 只画**会移动的那几枚**：一枚 1 物理像素的目标框 + 一条从原起点到
             * 新起点的连线。用户看到的不是"整段变了"，而是"这三枚各自往右挪了
             * 半格"—— 这正是按确定之前唯一需要知道的事。
             *
             * 【为什么不用虚线】虚线在本项目里表示"推断 / 草稿"（见 G-LINE-LANGUAGE），
             * 而这里表达的是"将要发生的编辑"。实线 + 目标框足够，且不会与草稿边界
             * 抢同一个视觉词。
             */
            const quantizeMoves = d.quantizePreview;
            if (quantizeMoves !== null && quantizeMoves.length > 0) {
                const physical = 1 / dpr;
                ctx.globalAlpha = 0.95;
                ctx.strokeStyle = colors.noteHoverBorder;
                ctx.lineWidth = physical;
                for (const move of quantizeMoves) {
                    const target = noteRect(view, {
                        startSec: move.startSec,
                        endSec: move.endSec,
                        note: move.note,
                    });
                    if (target.left > width || target.left + target.width < 0) continue;
                    if (target.top > height || target.top + target.height < 0) continue;
                    // 目标框：量化到物理像素，1 物理像素的边（与选中描边同一套算术）。
                    const left = Math.round(target.left * dpr);
                    const top = Math.round(target.top * dpr);
                    const right = Math.round((target.left + target.width) * dpr);
                    const bottom = Math.round((target.top + target.height) * dpr);
                    ctx.strokeRect(
                        (left + 0.5) / dpr,
                        (top + 0.5) / dpr,
                        Math.max(physical, (right - left - 1) / dpr),
                        Math.max(physical, (bottom - top - 1) / dpr),
                    );
                    // 连线：原起点 → 新起点（在同一行的垂直中心）。
                    const fromX = secToX(view, move.fromStartSec);
                    const toX = secToX(view, move.startSec);
                    if (Math.abs(toX - fromX) < physical * 2) continue;
                    const midY = Math.round((target.top + target.height / 2) * dpr) / dpr;
                    ctx.beginPath();
                    ctx.moveTo(fromX, midY);
                    ctx.lineTo(toX, midY);
                    ctx.stroke();
                    // 落点端一个小竖钩，标明"方向到此为止"。
                    ctx.beginPath();
                    ctx.moveTo(toX, midY - 2);
                    ctx.lineTo(toX, midY + 2);
                    ctx.stroke();
                }
                ctx.globalAlpha = 1;
            }

            // ── 5. 框选与吸附线 ───────────────────────────────────────
            const marquee = d.readMarquee();
            if (marquee) {
                // 内容坐标 → 视口投影。滚动 / 缩放后框会跟着内容伸/缩，而不是留在屏幕上。
                const x0 = secToX(view, marquee.anchor.sec);
                const x1 = secToX(view, marquee.current.sec);
                /*
                 * 框选锚点是**连续音高**（pitchAtY 的返回值），必须用 yOfPitch 投影。
                 * rowTopAtPitch 只接受整数行（内部再 +1）：把连续值传进去，
                 * `rowTopAtPitch(pitchAtY(y))` 恒等于 `y - rowHeight`，框会整体上移
                 * **整整一行** —— 用户看到的就是"实际选择范围比框往下一个半音"。
                 */
                const y0 = yOfPitch(view, marquee.anchor.pitch);
                const y1 = yOfPitch(view, marquee.current.pitch);
                const left = Math.min(x0, x1);
                const top = Math.min(y0, y1);
                const w = Math.abs(x1 - x0);
                const h = Math.abs(y1 - y0);
                ctx.fillStyle = colors.selectionBand;
                const bandX = deviceSpan(left, w, dpr);
                const bandY = deviceSpan(top, h, dpr);
                ctx.fillRect(bandX.left, bandY.left, bandX.width, bandY.width);
                /*
                 * 【为什么不用 strokeRect + 0.5】半格偏移只在 dpr=1 时等于"一物理像素
                 * 落在整格上"。dpr=1.5 时它落在 1.5 个物理像素上，被抗锯齿摊成两列
                 * 半透明的灰 —— 与卷帘网格（严格 1 物理像素）粗细不一致。四条边改用
                 * 同一套设备像素落笔（见 utils/devicePixelLine）。
                 */
                ctx.fillStyle = colors.selectionBorder;
                const hairline = 1 / dpr;
                const leftEdge = deviceColumnLeftPx(left, dpr, 1);
                const rightEdge = deviceColumnLeftPx(left + w, dpr, 1);
                ctx.fillRect(leftEdge, top, hairline, h);
                ctx.fillRect(rightEdge, top, hairline, h);
                const topEdge = horizontalHairlineGeometry(top, 1, dpr);
                const bottomEdge = horizontalHairlineGeometry(top + h, 1, dpr);
                const topSpan = deviceSpan(left, w, dpr);
                ctx.fillRect(topSpan.left, topEdge.top, topSpan.width, topEdge.height);
                ctx.fillRect(topSpan.left, bottomEdge.top, topSpan.width, bottomEdge.height);
            }
            const guide = d.readSnapGuide();
            if (guide) {
                const drawGuide = (sec: number, color: string) => {
                    // 与框选边同一条契约：1 物理像素，不落在半格上。
                    const x = secToX(view, sec);
                    ctx.fillStyle = color;
                    ctx.fillRect(deviceColumnLeftPx(x, dpr, 1), 0, 1 / dpr, height);
                    // 顶部 3px 小三角：锁定的那条更暗，实时的那条更亮。
                    const tip = deviceColumnLeftPx(x, dpr, 1);
                    ctx.beginPath();
                    ctx.moveTo(tip - 3, 0);
                    ctx.lineTo(tip + 3, 0);
                    ctx.lineTo(tip, 4);
                    ctx.closePath();
                    ctx.fill();
                };
                if (guide.startSec != null) drawGuide(guide.startSec, colors.snapGuideLocked);
                if (guide.endSec != null) drawGuide(guide.endSec, colors.snapGuide);
            }

            /*
             * 时间范围（M-02）：顶部 6px band + 两条 1px 竖线。
             *
             * 【为什么最后画】它是**作用域**提示，必须盖在音符与选区之上 —— 否则一段
             * 密集音符会把边线吃掉，用户看不出命令会作用到哪里。
             */
            const timeRange = readMidiTimeRange();
            if (timeRange !== null) {
                const startX = secToX(view, timeRange.startSec);
                const endX = secToX(view, timeRange.endSec);
                const bandLeft = Math.max(0, Math.min(startX, endX));
                const bandRight = Math.min(width, Math.max(startX, endX));
                if (bandRight > bandLeft) {
                    const band = deviceSpan(bandLeft, bandRight - bandLeft, dpr);
                    ctx.fillStyle = colors.selectionBand;
                    ctx.fillRect(band.left, 0, band.width, MIDI_TIME_RANGE_BAND_PX);
                }
                ctx.fillStyle = colors.selectionBorder;
                for (const edgeX of [startX, endX]) {
                    if (edgeX < 0 || edgeX > width) continue;
                    ctx.fillRect(deviceColumnLeftPx(edgeX, dpr, 1), 0, 1 / dpr, height);
                }
            }

            // 不变式断言：画布 CSS 高度必须等于绘制高度（k ≡ 1）。
            //
            // 【为什么这里必须留一条运行期检查】k ≠ 1 正是旧实现"左键选择偏移"的根因，
            // 而它只在真实布局里才暴露 —— 单元测试量的是投影函数，量不到浏览器给出的
            // 画布矩形。一旦某次重构又把"减去 lane 高度"之类的算式塞回绘制路径，这条
            // 日志会在第一次绘制就点名两个数字，而不是等用户报"点不准"。
            //
            // 走 frontendLog 而不是 console：全仓唯一日志出口，按用户档位过滤、
            // 60s 去重（每帧调用也只留一条），并且会进文件日志。
            if (Math.abs(height - view.viewportHeightPx) > 1) {
                frontendLog("error", "MIDI 画布尺寸与绘制高度不一致（k != 1）", {
                    canvasHeight: height,
                    drawHeight: view.viewportHeightPx,
                });
            }
        },
        [readViewport],
    );

    /*
     * 内容层：**每次提交都画**。任何一次提交都可能改了它读的那份数据（音符、选区、
     * 主题、鬼影、可听通道），而"改没改"的判据要比对一千枚音符 —— 比画一帧贵得多。
     * 视口滚动 / 缩放走订阅（不经过 React）。
     */
    const { canvasRef } = useCanvasLayer({ data, paint, subscribe: subscribePaint });

    return (
        <canvas
            ref={canvasRef}
            data-hs-midi-canvas
            data-midi-hover-border={data.colors.noteHoverBorder}
            data-midi-inaudible-alpha={data.colors.noteInaudibleAlpha}
            data-midi-audible-channels={data.audibleChannels}
            className="absolute inset-0 h-full w-full"
            style={{ touchAction: "none" }}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerLeave={onPointerLeave}
            onDoubleClick={onDoubleClick}
            onContextMenu={onContextMenu}
        />
    );
}
