/**
 * 画布的**非音符图层**：鬼影、派生音高线、量化预览、吸附线。
 *
 * # 为什么从 `MidiEditorNotesCanvas` 拆出来
 *
 * 音符那一层要回答"这一枚是什么颜色、选中没有、参不参与派生"，因此它必须看得见
 * 选区、主题、通道身份与来源规则；而这四层只看得见"一份数据 + 一个投影"。放在一起
 * 时，改鬼影的过滤条件要先翻过三百行音符着色代码 —— 而两份代码没有任何共享状态。
 *
 * 每个函数都是**纯绘制**：只读参数、只写 ctx。没有 hook、没有 ref、没有 DOM 查询。
 */
import { FRAME_PERIOD_MS, getCachedMidiCurve } from "../../../features/midiEditor/pitchCurve";
import { planPitchLine } from "../../../features/midiEditor/pitchLinePath";
import { bakePitchBends, derivePitchRow } from "../../../features/midiEditor/pitchRow";
import type { MidiExpressionEvent, MidiNote } from "../../../features/midiEditor/types";
import { takeDiffKey } from "../../../features/midiEditor/takeDiff";
import { deviceColumnLeftPx } from "../../../utils/devicePixelLine";
import { deviceSpan } from "../../../utils/devicePixelRect";
import { noteRect, secToX, type MidiViewport } from "./midiViewport";
import type { MidiEditorColors } from "./midiEditorColors";
import type { MidiSnapGuide } from "./midiSnapLatch";

/** 一帧的绘制目标（与 `CanvasFrame` 同形，但只取这四层用到的那几个字段）。 */
export interface MidiCanvasFrame {
    readonly ctx: CanvasRenderingContext2D;
    readonly width: number;
    readonly height: number;
    readonly dpr: number;
}

/**
 * 鬼影音符（同片段的其他 take）。
 *
 * 【为什么鬼影也要过通道掩码】隐藏一个通道之后，鬼影层仍然画它 —— 用户看到"藏起来了
 * 却还在"，而且点不到。旧实现里反而只有已删除的循环重复层做了这个过滤，可见漏的不是
 * "一处判断"，而是"一处共享判据"。
 */
export function paintGhostLayer(
    frame: MidiCanvasFrame,
    view: MidiViewport,
    args: {
        readonly colors: MidiEditorColors;
        readonly showGhosts: boolean;
        readonly ghostNotes: readonly MidiNote[];
        readonly visibleChannels: number;
        readonly takeDiff: {
            readonly added: ReadonlySet<string>;
            readonly removed: ReadonlySet<string>;
        } | null;
    },
): void {
    const { ctx, width, dpr } = frame;
    if (!args.showGhosts) return;
    const { colors, takeDiff: diff } = args;
    ctx.globalAlpha = colors.ghostAlpha;
    ctx.fillStyle = colors.ghostFill;
    for (const note of args.ghostNotes) {
        if ((args.visibleChannels & (1 << Math.round(note.channel))) === 0) continue;
        const box = noteRect(view, note);
        if (box.left > width || box.left + box.width < 0) continue;
        const x = deviceSpan(box.left, box.width, dpr);
        const y = deviceSpan(box.top, box.height, dpr);
        ctx.fillRect(x.left, y.left, x.width, y.width);
        /*
         * 差异高亮（F-07）：**只有对照 take 才有的**音符描一圈边。
         *
         * 【为什么描边而不是换色】鬼影的填充已经是"参考"的灰；换色会让"参考"与"差异"
         * 两个语义抢同一个通道。边是叠加的、不冲突的。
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

/**
 * 派生音高线（音高来源压平之后的曲线）。
 *
 * 四步，每一层都只有一个实现：
 * 显示音符 --bakePitchBends--> 已烘焙 --derivePitchRow--> 派生行
 *          --getCachedMidiCurve--> 帧曲线 --planPitchLine--> 折线
 *
 * 【为什么没有"越界段虚线"】派生线的窗口语义与**装配**同一条（内核按窗口裁剪后照常
 * 发声）。"整枚在窗口内才算数"是旧的第二套判定，它与装配不符。
 */
export function paintPitchSourceLine(
    frame: MidiCanvasFrame,
    view: MidiViewport,
    args: {
        readonly colors: MidiEditorColors;
        readonly notes: readonly MidiNote[];
        readonly pitchSource: {
            readonly options: Parameters<typeof derivePitchRow>[1];
            readonly expression: readonly MidiExpressionEvent[];
            readonly pitchBendRanges: readonly number[];
        } | null;
    },
): void {
    const { ctx } = frame;
    const pitchSource = args.pitchSource;
    if (pitchSource === null) return;
    const baked = bakePitchBends(args.notes, pitchSource.expression, pitchSource.pitchBendRanges);
    const row = derivePitchRow(baked, pitchSource.options);
    if (row.length === 0) return;
    // 卷帘画的是**源域**：帧曲线直接铺在源域秒上（不做窗口 / 倒放 / Loop 变换）。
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
    ctx.strokeStyle = args.colors.pitchSourceLine;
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

/**
 * 量化落点预览（F-02）：只画**会移动的那几枚**。
 *
 * 一枚 1 物理像素的目标框 + 一条从原起点到新起点的连线。用户看到的不是"整段变了"，
 * 而是"这三枚各自往右挪了半格"。
 *
 * 【为什么不用虚线】虚线在本项目里表示"推断 / 草稿"（见 G-LINE-LANGUAGE），而这里
 * 表达的是"将要发生的编辑"。实线 + 目标框足够，且不会与草稿边界抢同一个视觉词。
 */
export function paintQuantizePreview(
    frame: MidiCanvasFrame,
    view: MidiViewport,
    args: {
        readonly colors: MidiEditorColors;
        readonly moves:
            | readonly {
                  readonly startSec: number;
                  readonly endSec: number;
                  readonly note: number;
                  readonly fromStartSec: number;
              }[]
            | null;
    },
): void {
    const { ctx, width, height, dpr } = frame;
    const moves = args.moves;
    if (moves === null || moves.length === 0) return;
    const physical = 1 / dpr;
    ctx.globalAlpha = 0.95;
    ctx.strokeStyle = args.colors.noteHoverBorder;
    ctx.lineWidth = physical;
    for (const move of moves) {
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

/**
 * 吸附提示线：1 物理像素竖线 + 顶部小三角。
 *
 * 锁定的那条（按下时的落点）更暗，实时的那条更亮 —— 两个时刻不能共用一个亮度。
 */
export function paintSnapGuide(
    frame: MidiCanvasFrame,
    view: MidiViewport,
    args: { readonly colors: MidiEditorColors; readonly guide: MidiSnapGuide | null },
): void {
    const { ctx, height, dpr } = frame;
    const guide = args.guide;
    if (!guide) return;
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
    if (guide.startSec != null) drawGuide(guide.startSec, args.colors.snapGuideLocked);
    if (guide.endSec != null) drawGuide(guide.endSec, args.colors.snapGuide);
}
