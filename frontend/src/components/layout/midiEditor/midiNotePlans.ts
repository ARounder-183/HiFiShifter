/**
 * 音符手势的**计划器**：给定起点快照与指针位移，算出"这一帧的音符表"。
 *
 * # 为什么从 `midiEditorState` 拆出来
 *
 * 这一组回答的是"拖动之后音符在哪"（移动 / 拉伸 / 绘制 / 力度），与"提交、差异、
 * 选择"那一组（`midiEditorState`）没有共享状态，只共享几条小工具。拆开之后
 * 计划器可以单独被读、被改、被单测，而不用翻过撤销与 ops 的形状。
 *
 * # 三条语义（都有单测）
 *
 * 1. **吸附作用在主音符上**。多选拖动时若每个音符各自吸附，和弦会被压扁
 *    （不同起点吸附到不同格点）。这里只对**主音符**求吸附后的位移，其余音符沿用
 *    同一个位移。
 * 2. **边界是"整组停"**。任一音符越界时整组停在该方向上，而不是逐个夹到边上 ——
 *    后者会让和弦变形，且用户无法理解"为什么这个音没动"。
 * 3. **写入路径整数化**。`note` 只在这里被 `Math.round`，读取侧一律保留连续值。
 */
import { clampPitch, type MidiNote } from "../../../features/midiEditor/types";
import type { MidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import { MIDI_TIME_MAX_SEC } from "../../../features/midiEditor/takeLength";
import { clampNoteVelocity } from "../../../features/midiEditor/clamps";
import { snapWithLatch, type MidiSnapLatch } from "./midiSnapLatch";

/**
 * 浮点容差：1ms 以下视为同一点（与内核取整口径一致）。
 *
 * 【为什么导出】它服务两半：计划器判断"整组停"，状态层判断"已经贴着边界了吗"。
 * 两边各写一个 1e-6 就是两个"算不算到了"的答案 —— 而边界只有
 * [0, `MIDI_TIME_MAX_SEC`] 这一处。
 */
export const MIDI_TIME_EPS_SEC = 1e-6;

/** lane 类型：**同一时刻只有一条**（三条叠起来正是"吃掉半个面板"的来源之一）。 */

/** lane 清单（运行时常量）。 */

/** 一次拖动要改哪些字段：时间位移与音高位移。 */
export interface MidiDragPlan {
    readonly notes: MidiNote[];
    readonly deltaSec: number;
    readonly deltaPitch: number;
}

/**
 * 音符的最小长度。
 *
 * `max(5ms, gridSec / 8)`：5ms 保证 1px 也能拖出可见长度，`gridSec / 8`
 * 保证在高缩放下细网格（1/64）不会因为浮点抖动而反复被判成"零长度"。
 */
export function minNoteLengthSec(gridSec: number): number {
    const grid = Number.isFinite(gridSec) && gridSec > 0 ? gridSec : 0;
    return Math.max(0.005, grid / 8);
}

/** 把一组下标归一为去重、升序、只含合法下标的数组。 */
export function normalizeIndices(indices: readonly number[], length: number): number[] {
    const out: number[] = [];
    const seen = new Set<number>();
    for (const index of indices) {
        if (!Number.isInteger(index) || index < 0 || index >= length) continue;
        if (seen.has(index)) continue;
        seen.add(index);
        out.push(index);
    }
    out.sort((a, b) => a - b);
    return out;
}

/** 一组音符的纵向范围（用于"整组停"的边界夹紧）。 */
function pitchRange(
    notes: readonly MidiNote[],
    indices: readonly number[],
): { min: number; max: number } {
    let min = Infinity;
    let max = -Infinity;
    for (const index of indices) {
        const note = notes[index];
        if (!note) continue;
        min = Math.min(min, note.note);
        max = Math.max(max, note.note);
    }
    return { min: Number.isFinite(min) ? min : 0, max: Number.isFinite(max) ? max : 0 };
}

/**
 * 一组音符里最早的**合法**起点（用于"整组停"的左边夹紧）。
 *
 * 【为什么要跳过已经在 0 之前的音符】导入的素材可能本来就越界（有些 SMF 的
 * 第一个事件在负时间）。它们不参与夹取，否则"移动一枚合法音符"会顺手把一枚
 * 越界音符拽回来 —— 那是改写用户数据。
 */
function earliestStart(notes: readonly MidiNote[], indices: readonly number[]): number {
    let min = Infinity;
    for (const index of indices) {
        const note = notes[index];
        if (!note) continue;
        if (note.startSec < -MIDI_TIME_EPS_SEC) continue;
        min = Math.min(min, note.startSec);
    }
    return Number.isFinite(min) ? min : 0;
}

/** 一组音符里最晚的**合法**终点（同上：已经超过物理上限的音符不参与夹取）。 */
function latestEndWithin(
    notes: readonly MidiNote[],
    indices: readonly number[],
    upperSec: number,
): number {
    let max = -Infinity;
    for (const index of indices) {
        const note = notes[index];
        if (!note) continue;
        if (note.endSec > upperSec + MIDI_TIME_EPS_SEC) continue;
        max = Math.max(max, note.endSec);
    }
    return max;
}

/**
 * 把一枚**已有**音符钉进合法时间范围 \`[0, MIDI_TIME_MAX_SEC]\`：夹取，但**永不丢弃**。
 *
 * 【为什么与插入是两条规则】两个函数回答两个不同的问题：
 *
 * - 插入（画 / 粘贴 / 导入）问"这些**新**音符里有哪些放得下" —— 起点在 0 之前
 *   就没有位置，丢弃是诚实的；
 * - 变换（微移 / 伸缩 / 量化 / 连奏…）问"这枚**已经在表里**的音符最多能走到哪里" ——
 *   丢弃等于"拖动把音符删了"，而用户按的是方向键。
 *
 * 【为什么上限要放过已经越界的音符】导入的素材可能有超出上限的音符（极端 SMF）。
 * 它们不参与夹取：一次与用户意图无关的改写比"它本来就超了"更糟（F-07 的"不做"）。
 */
export function pinNoteToTimeRange(note: MidiNote, minLengthSec: number): MidiNote {
    const min = Math.max(1e-6, Math.min(minLengthSec, MIDI_TIME_MAX_SEC));
    const startSec = Math.max(0, Math.min(note.startSec, MIDI_TIME_MAX_SEC - min));
    const endSec = Math.min(MIDI_TIME_MAX_SEC, Math.max(note.endSec, startSec + min));
    if (startSec === note.startSec && endSec === note.endSec) return note;
    return { ...note, startSec, endSec };
}

/**
 * 只钉**本次写入触及**的那几枚（"夹取只作用于本次写入"）。
 *
 * 【为什么必须按下标而不是整表】导入的素材、宿主里已有的越界音符都是用户的素材。
 * 整表钉取会在"粘贴一枚音符"时把别的越界音符悄悄挪进范围 —— 一次与用户意图无关
 * 的改写。未触及的音符原样保留，连比较都不做。
 *
 * @returns 没有一枚被改动时返回**同一个数组引用**（调用方据此判断要不要提示）。
 */
export function pinNotesToTimeRange(
    notes: readonly MidiNote[],
    indices: readonly number[],
    minLengthSec: number,
): readonly MidiNote[] {
    let out: MidiNote[] | null = null;
    for (const index of indices) {
        const note = notes[index];
        if (!note) continue;
        const pinned = pinNoteToTimeRange(note, minLengthSec);
        if (pinned === note) continue;
        if (out === null) out = [...notes];
        out[index] = pinned;
    }
    return out ?? notes;
}

/**
 * 拖动（移动）的落点。
 *
 * @returns 新数组；没有可移动的音符时返回 `null`。
 */
export function planMoveNotes(args: {
    readonly base: readonly MidiNote[];
    readonly indices: readonly number[];
    readonly primaryIndex: number;
    readonly dxPx: number;
    readonly dyPx: number;
    readonly pxPerSec: number;
    readonly rowHeightPx: number;
    /** 音乐网格（I18）：吸附的**唯一**来源。 */
    readonly grid: MidiMusicalGrid;
    readonly snapEnabled: boolean;
    /**
     * 音高吸附（音阶）。给定则先算出主音符的目标音高，再按它修正整组的位移。
     *
     * 【为什么在**整组位移**上修正，而不是逐枚音符吸附】逐枚吸附会让和弦变形：
     * C-E-G 上移一个半音，三枚各自吸到最近的音级，音程就从大三度变成别的音程。
     * 这里只吸主音符，整组沿用同一个位移 —— 和弦形状永远不变。
     */
    readonly snapPitch?: (pitch: number, sec?: number) => number;
    /** 拖动中的方向约束（见 `midiGestureState.axisConstraint`）。 */
    readonly axis?: "free" | "x" | "y";
}): MidiDragPlan | null {
    const axis = args.axis ?? "free";
    const indices = normalizeIndices(args.indices, args.base.length);
    if (indices.length === 0) return null;
    const primary = args.base[args.primaryIndex] ?? args.base[indices[0]!]!;
    const pxPerSec = Number.isFinite(args.pxPerSec) && args.pxPerSec > 0 ? args.pxPerSec : 1;
    const rowHeight =
        Number.isFinite(args.rowHeightPx) && args.rowHeightPx > 0 ? args.rowHeightPx : 1;

    /*
     * 方向约束先于吸附（顺序是承重的）：先清零，再让网格去吸另一个轴。
     * 反过来会让"仅竖直"的拖动被水平格点拉走一格。
     */
    const rawSec = axis === "y" ? 0 : (Number.isFinite(args.dxPx) ? args.dxPx : 0) / pxPerSec;
    const targetStart = primary.startSec + rawSec;
    const snapped = args.snapEnabled ? args.grid.snapSec(targetStart) : targetStart;
    let deltaSec = snapped - primary.startSec;
    /*
     * 整组停：任一音符越界就整体停在边界上（不逐个夹紧）。
     *
     * 【边界只有两个】0 与 `MIDI_TIME_MAX_SEC`。**没有"内容长度"这条边** ——
     * 内容长度是 `max(显式, 内容末端)` 的**结果**，拖动让它变长，而不是撞上它
     * （见 takeLength 头注）。
     */
    const lower = 0;
    const minStart = earliestStart(args.base, indices);
    if (minStart + deltaSec < lower) deltaSec = lower - minStart;
    const latest = latestEndWithin(args.base, indices, MIDI_TIME_MAX_SEC);
    if (Number.isFinite(latest) && latest + deltaSec > MIDI_TIME_MAX_SEC) {
        deltaSec = MIDI_TIME_MAX_SEC - latest;
    }

    const rawPitch = axis === "x" ? 0 : -(Number.isFinite(args.dyPx) ? args.dyPx : 0) / rowHeight;
    let deltaPitch = Math.round(rawPitch);
    /*
     * 音阶吸附：只修正**整组位移**（见 `snapPitch` 的说明）。
     * 吸附函数自己保证"大跳不吸"（±1 半音之外原样返回），这里不重复判断。
     */
    if (args.snapPitch) {
        const rawTarget = clampPitch(Math.round(primary.note + deltaPitch));
        const snappedTarget = clampPitch(
            Math.round(args.snapPitch(rawTarget, primary.startSec + deltaSec)),
        );
        deltaPitch += snappedTarget - rawTarget;
    }
    const range = pitchRange(args.base, indices);
    if (range.max + deltaPitch > 127) deltaPitch = 127 - range.max;
    if (range.min + deltaPitch < 0) deltaPitch = -range.min;

    const selected = new Set(indices);
    const notes = args.base.map((note, index) => {
        if (!selected.has(index)) return note;
        const startSec = Math.max(lower, note.startSec + deltaSec);
        return {
            ...note,
            startSec,
            endSec: Math.max(startSec + 1e-4, note.endSec + deltaSec),
            note: clampPitch(Math.round(note.note + deltaPitch)),
        };
    });
    return { notes, deltaSec, deltaPitch };
}

/**
 * 边缘拉伸的落点。
 *
 * 多选时只按**主音符**的位移拉伸整组（批量"各自拉伸到不同长度"是另一个命令，
 * 不在 MVP 内）；每个音符各自夹到最小长度，避免负长度。
 */
export function planResizeNotes(args: {
    readonly base: readonly MidiNote[];
    readonly indices: readonly number[];
    readonly primaryIndex: number;
    readonly edge: "left" | "right";
    readonly dxPx: number;
    readonly pxPerSec: number;
    readonly grid: MidiMusicalGrid;
    readonly snapEnabled: boolean;
}): MidiDragPlan | null {
    const indices = normalizeIndices(args.indices, args.base.length);
    if (indices.length === 0) return null;
    const primary = args.base[args.primaryIndex] ?? args.base[indices[0]!]!;
    const pxPerSec = Number.isFinite(args.pxPerSec) && args.pxPerSec > 0 ? args.pxPerSec : 1;
    const rawSec = (Number.isFinite(args.dxPx) ? args.dxPx : 0) / pxPerSec;
    const edgeSec = args.edge === "left" ? primary.startSec : primary.endSec;
    const target = edgeSec + rawSec;
    const snapped = args.snapEnabled ? args.grid.snapSec(target) : target;
    const deltaSec = snapped - edgeSec;
    const gridStep = args.grid.minStepSecAt(target);
    const minLength = minNoteLengthSec(gridStep);
    const lower = 0;

    const selected = new Set(indices);
    const notes = args.base.map((note, index) => {
        if (!selected.has(index)) return note;
        if (args.edge === "left") {
            const startSec = Math.max(
                lower,
                Math.min(note.endSec - minLength, note.startSec + deltaSec),
            );
            return { ...note, startSec };
        }
        const endSec = Math.max(
            note.startSec + minLength,
            // 唯一的上界是物理上限（已超过它的音符不被拽回，见 pinNotesToTimeRange）。
            note.endSec > MIDI_TIME_MAX_SEC + MIDI_TIME_EPS_SEC
                ? note.endSec + deltaSec
                : Math.min(note.endSec + deltaSec, MIDI_TIME_MAX_SEC),
        );
        return { ...note, endSec };
    });
    return { notes, deltaSec, deltaPitch: 0 };
}

/**
 * 绘制工具的落点。
 *
 * 【长度从哪来】`lengthSec` 是用户在 MIDI 设置里选的"新音符默认长度"，缺省等于一个
 * 网格步长。它是**显式设置**，不是"记住上一次拖出来的长度"—— 后者是隐式状态，
 * 会让"我明明没改设置，画出来却变了"变成一个无法回答的问题。
 *
 * 【为什么 end 还要吸格】长度本身可能不是网格的整数倍（默认长度 1/16、当前网格 1/4）。
 * 不吸格时第二枚音符的起点就会落在半格上，视觉上像"没对齐"，而量化又会把它挪回去。
 */
export function planDrawNote(args: {
    /** 按下时的指针时间（**未吸附**；吸附由冻结的 latch 决定）。 */
    readonly anchorSec: number;
    /** 按下那一刻冻结的吸附判定（起点永不随后续修饰键变化）。 */
    readonly anchorLatch: MidiSnapLatch;
    /** 拖拽到的终点时间（`undefined` = 没有拖拽，用默认长度）。 */
    readonly endSec?: number;
    /** 终点用的实时吸附判定。 */
    readonly endLatch?: MidiSnapLatch;
    readonly pitch: number;
    /** 音乐网格（I18）：起点 / 终点吸附与默认长度的**唯一**来源。 */
    readonly grid: MidiMusicalGrid;
    /** 显式长度（秒）。给定时优先于 `lengthGrid`。 */
    readonly lengthSec?: number;
    /**
     * 默认长度的**时值网格**（`midiSettings.noteLength`）。
     *
     * 【为什么在这里换算】只有这个函数知道**吸附之后**的起点。默认长度是音乐时值，
     * 换算成秒必须用起点所在那一段的速度 —— 在 0 秒换算一次会让 Tempo Map 之后
     * 画出来的音符长度全错（F-04）。缺省 = 用编辑网格的一步。
     */
    readonly lengthGrid?: MidiMusicalGrid;
    readonly velocity: number;
    readonly channel: number;
    /** 音阶吸附（可选）：把音高吸到音阶音（±1 半音内才修正）。 */
    readonly snapPitch?: (pitch: number, sec?: number) => number;
}): MidiNote {
    let startSec = snapWithLatch(args.anchorLatch, args.anchorSec);
    /*
     * 【长度是**时长**，不是位置】设置里写 1/16，画出来就是 1/16，与当前网格是
     * 1/4 还是 1/64 无关。旧实现把 `start + length` 再吸一次格：grid=1/4、
     * noteLength=1/16 时它被吸回 start，再被最小长度兜底 ⇒ 画出来永远是**一格**，
     * 设置里的"默认长度"形同虚设。
     */
    const stepMin = args.grid.minStepSecAt(startSec);
    const length =
        Number.isFinite(args.lengthSec) && (args.lengthSec as number) > 0
            ? (args.lengthSec as number)
            : (args.lengthGrid ?? args.grid).stepSecAt(startSec);
    let endSec =
        args.endSec == null
            ? startSec + Math.max(minNoteLengthSec(stepMin), length)
            : Math.max(
                  startSec + minNoteLengthSec(stepMin),
                  snapWithLatch(args.endLatch ?? args.anchorLatch, args.endSec),
              );
    /*
     * 【边界只有物理上限】0 与 `MIDI_TIME_MAX_SEC`。
     *
     * 这里曾经有一条"片段末端"：画到窗口外时终点被截在 `itemEndSec` 上。而那个数
     * 是**画布长度**（max(内容, 工程, 4 小节) + 1 小节）—— 用户从没设过它，它还会
     * 跟着工程里别的片段变。于是"画一枚音符到内容之外"被一个派生的数拒绝了。
     */
    const shortest = Math.min(minNoteLengthSec(stepMin), MIDI_TIME_MAX_SEC);
    startSec = Math.max(0, Math.min(startSec, MIDI_TIME_MAX_SEC - shortest));
    endSec = Math.max(startSec + shortest, Math.min(endSec, MIDI_TIME_MAX_SEC));
    const rawPitch = Math.round(Number.isFinite(args.pitch) ? args.pitch : 60);
    const snappedPitch = args.snapPitch ? args.snapPitch(rawPitch, startSec) : rawPitch;
    return {
        startSec,
        endSec,
        note: clampPitch(Math.round(Number.isFinite(snappedPitch) ? snappedPitch : rawPitch)),
        velocity: clampNoteVelocity(args.velocity),
        channel: Math.max(0, Math.min(15, Math.round(args.channel))),
        muted: false,
        releaseVelocity: 0,
    };
}

/**
 * 一次力度改动：**位移**或**赋值**，二选一。
 *
 * 【为什么是联合而不是 `value` + `relative` 布尔】布尔让"相对"成为一个可选模式，
 * 而它其实是力度柱拖动**唯一**正确的语义（抓取点不编码值，见 `midiLaneGeometry`
 * 头注）。布尔形状下，默认值必然写成 `relative: false` —— 于是"覆盖"成了默认，
 * "保持差值"成了需要按修饰键才能拿到的特例。联合把两件事变成两个类型：读代码的人
 * 不可能把"批量覆盖"误当成"批量编辑"。
 *
 * 【为什么没有 `primaryIndex`】它唯一的用途是"用主音符算一个 delta 再分给全组"。
 * 增量现在由手势层直接给出（从按下点量起），因此不再需要选一个锚点音符 ——
 * 而"锚点"这个概念本身就是旧语义的残留：它让同一批音符的结果取决于你抓了哪一根。
 */
export type VelocityEdit =
    | { readonly kind: "delta"; readonly delta: number }
    | { readonly kind: "absolute"; readonly value: number };

/**
 * 力度改动：把 `indices` 指到的音符按同一次编辑写一遍。
 *
 * 增量模式（`delta`）：每一枚都加**同一个** `delta`，逐枚夹到 [0,127]。
 * 因此 100 / 80 / 60 向下 15 得到 85 / 65 / 45（差值保持），而"全选往上推"
 * 不会因为某一枚已经 127 就卡死其余（夹取发生在**逐枚**上）。
 *
 * 绝对模式（`absolute`）：每一枚都设成同一个值。这是"设为力度 0"这类**显式**
 * 命令的形状，不是拖动。
 */
export function planVelocity(args: {
    readonly base: readonly MidiNote[];
    readonly indices: readonly number[];
    readonly edit: VelocityEdit;
}): MidiNote[] {
    const indices = normalizeIndices(args.indices, args.base.length);
    if (indices.length === 0) return args.base.slice();
    const selected = new Set(indices);
    return args.base.map((note, index) => {
        if (!selected.has(index)) return note;
        const velocity =
            args.edit.kind === "delta"
                ? clampNoteVelocity(note.velocity + args.edit.delta)
                : clampNoteVelocity(args.edit.value);
        return note.velocity === velocity ? note : { ...note, velocity };
    });
}
