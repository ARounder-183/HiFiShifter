/**
 * MIDI 音符编辑器的手势状态机（纯逻辑，node 可测）。
 *
 * # 这一层为什么不碰 React
 *
 * "拖动 30 像素之后音符应该在哪"是一个**纯函数问题**：给定手势起点时的快照、
 * 选中的下标、指针位移与网格，答案唯一。把它写成纯函数之后：
 * - 手势中途的每一帧都只是重算一次，不需要维护增量状态（增量状态是"累积误差"
 *   与"取消后回不到原样"的根源）；
 * - 取消（Esc / pointercancel / 失焦）只需要丢弃 draft，不需要"撤销刚才那些增量"；
 * - 单测可以逐条钉住"和弦不变形""整组停而不是逐个夹紧"这类语义。
 *
 * # 三条语义（都有单测）
 *
 * 1. **吸附作用在主音符上**。多选拖动时若每个音符各自吸附，和弦会被压扁
 *    （不同起点吸附到不同格点）。这里只对**主音符**（选区里最早开始的那一枚）
 *    求吸附后的位移，其余音符沿用同一个位移。
 * 2. **边界是"整组停"**。任一音符越界时整组停在该方向上，而不是逐个夹到边上 ——
 *    后者会让和弦变形，且用户无法理解"为什么这个音没动"。
 * 3. **写入路径整数化**。`note` 只在这里被 `Math.round`，读取侧一律保留连续值
 *    （见 midiViewport 的说明）。
 */

import {
    clampPitch,
    fromBackendNote,
    toBackendNote,
    type MidiEditOp,
    type MidiNote,
} from "../../../features/midiEditor/types";
import { snapWithLatch, type MidiSnapLatch } from "./midiSnapLatch";
import type { MidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import { MIDI_TIME_MAX_SEC } from "../../../features/midiEditor/takeLength";

/**
 * 浮点容差：1ms 以下视为同一点（与内核取整口径一致）。
 *
 * 【为什么不导出】它只服务本文件里的"已经贴着边界了吗"这类比较。导出去就会有人
 * 用它去写第二套边界判断 —— 而边界只有 [0, `MIDI_TIME_MAX_SEC`] 这一处。
 */
const MIDI_TIME_EPS_SEC = 1e-6;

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

/** 主音符：选区里最早开始的那一枚（同起点时取下标最小者）。 */
export function primaryIndexOf(notes: readonly MidiNote[], indices: readonly number[]): number {
    let best = -1;
    for (const index of indices) {
        const note = notes[index];
        if (!note) continue;
        if (best < 0) {
            best = index;
            continue;
        }
        const current = notes[best]!;
        if (note.startSec < current.startSec - 1e-9) best = index;
    }
    return best >= 0 ? best : (indices[0] ?? -1);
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
 * 夹取一组**新**音符（插入路径）。
 *
 * 起点落在 0 之前（或夹完长度不足）的音符被丢弃 —— 那是"这些新音符里有哪些放得下"。
 */
export function clampNotesToTimeRange(
    notes: readonly MidiNote[],
    minLengthSec: number,
): MidiNote[] {
    const min = Math.max(1e-6, Math.min(minLengthSec, MIDI_TIME_MAX_SEC));
    const out: MidiNote[] = [];
    for (const note of notes) {
        if (!Number.isFinite(note.startSec)) continue;
        if (note.startSec < -MIDI_TIME_EPS_SEC) continue;
        if (note.startSec >= MIDI_TIME_MAX_SEC - 1e-9) continue;
        const startSec = Math.min(note.startSec, MIDI_TIME_MAX_SEC - min);
        const endSec = Math.min(MIDI_TIME_MAX_SEC, Math.max(note.endSec, startSec + min));
        out.push(endSec > startSec + 1e-9 ? { ...note, startSec, endSec } : note);
    }
    return out;
}

/** 两组音符是否因为夹取而不同（用来决定要不要给"已截断"提示）。 */
export function timeRangeChanged(before: readonly MidiNote[], after: readonly MidiNote[]): boolean {
    if (before.length !== after.length) return true;
    for (let index = 0; index < before.length; index += 1) {
        const a = before[index]!;
        const b = after[index]!;
        if (Math.abs(a.startSec - b.startSec) > MIDI_TIME_EPS_SEC) return true;
        if (Math.abs(a.endSec - b.endSec) > MIDI_TIME_EPS_SEC) return true;
    }
    return false;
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
}): MidiDragPlan | null {
    const indices = normalizeIndices(args.indices, args.base.length);
    if (indices.length === 0) return null;
    const primary = args.base[args.primaryIndex] ?? args.base[indices[0]!]!;
    const pxPerSec = Number.isFinite(args.pxPerSec) && args.pxPerSec > 0 ? args.pxPerSec : 1;
    const rowHeight =
        Number.isFinite(args.rowHeightPx) && args.rowHeightPx > 0 ? args.rowHeightPx : 1;

    const rawSec = (Number.isFinite(args.dxPx) ? args.dxPx : 0) / pxPerSec;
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

    const rawPitch = -(Number.isFinite(args.dyPx) ? args.dyPx : 0) / rowHeight;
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
        velocity: Math.max(0, Math.min(127, Math.round(args.velocity))),
        channel: Math.max(0, Math.min(15, Math.round(args.channel))),
        muted: false,
        releaseVelocity: 0,
    };
}

/** 力度是 0..127 的整数（**0 合法**：note_off 用的是 release velocity）。 */
function clampVelocity(value: number): number {
    return Math.max(0, Math.min(127, Math.round(Number.isFinite(value) ? value : 0)));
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
                ? clampVelocity(note.velocity + args.edit.delta)
                : clampVelocity(args.edit.value);
        return note.velocity === velocity ? note : { ...note, velocity };
    });
}

/**
 * 擦除：把一个下标加进"已删除"集合。
 *
 * 去重是必需的 —— 指针在同一个音符上抖动会连续触发多次 move，
 * 不去重就会把同一个下标塞进去好几次（提交时内核会拒绝重复删除）。
 *
 * @returns 集合是否发生变化（`false` = 已经删过，调用方可以跳过重绘）。
 */
export function addErasedIndex(target: Set<number>, index: number): boolean {
    if (!Number.isInteger(index) || index < 0) return false;
    if (target.has(index)) return false;
    target.add(index);
    return true;
}

/**
 * 框选矩形在**内容坐标**里的归一化。
 *
 * 【为什么不是像素】框选的锚点属于内容：滚动只改变它的屏幕投影，不改变它指向的
 * 那一刻。旧实现存视口坐标，于是“拖到边缘自动滚屏”时锚点留在屏幕上不动，框看
 * 起来不跟时间轴走（见计划 §1.6）。
 */
export function normalizeContentRect(
    a: { readonly sec: number; readonly pitch: number },
    b: { readonly sec: number; readonly pitch: number },
): { startSec: number; endSec: number; lowPitch: number; highPitch: number } {
    return {
        startSec: Math.min(a.sec, b.sec),
        endSec: Math.max(a.sec, b.sec),
        lowPitch: Math.min(a.pitch, b.pitch),
        highPitch: Math.max(a.pitch, b.pitch),
    };
}

/**
 * 把"改完之后的编辑补丁"在本地套用一遍（乐观层用）。
 *
 * 【为什么需要】手势松手到 IPC ack 之间，画布必须画**改完之后**的样子。若只有
 * ops、没有本地结果，就只能先清掉草稿回到旧快照 —— 用户看到的正是"先闪回原位、
 * 再跳到新位置"（见计划 §1.4）。
 *
 * 返回 null = 含未知 op（本地不敢猜）。调用方应当退回“等 ack 再重读”，
 * 而不是画一个猜出来的结果。
 */
export function applyMidiOpsLocally(
    base: readonly MidiNote[],
    ops: readonly MidiEditOp[],
): MidiNote[] | null {
    let notes: MidiNote[] = [...base];
    for (const op of ops) {
        switch (op.type) {
            case "replace_notes":
                notes = op.notes.map(fromBackendNote);
                break;
            case "update_notes": {
                const next = [...notes];
                for (const update of op.updates) {
                    if (update.index < 0 || update.index >= next.length) return null;
                    next[update.index] = fromBackendNote(update.note);
                }
                notes = next;
                break;
            }
            case "insert_notes":
                notes = [...notes, ...op.notes.map(fromBackendNote)];
                break;
            case "remove_notes": {
                const drop = new Set(op.indices);
                notes = notes.filter((_note, index) => !drop.has(index));
                break;
            }
            case "set_length":
                break;
            /*
             * 控制器事件整表替换：**不改变音符表**。
             *
             * 【为什么不是 default: null】乐观层要能接受这条 op —— 音符没动，
             * 但控制器行的草稿必须能立即上屏（草稿由 `expressionDraftRef` 持有，
             * 这里只需承认"这个补丁本地认识"）。返回 null 会让提交路径退回
             * "等 ack 再重读"，用户画完一笔会先看到曲线闪回。
             */
            case "set_expression":
                break;
            default:
                return null;
        }
    }
    return notes;
}

/** 两枚音符是否在"会写进后端"的字段上不同。 */
export function notesDiffer(a: MidiNote | undefined, b: MidiNote | undefined): boolean {
    if (!a || !b) return a !== b;
    return (
        Math.abs(a.startSec - b.startSec) > 1e-9 ||
        Math.abs(a.endSec - b.endSec) > 1e-9 ||
        Math.round(a.note) !== Math.round(b.note) ||
        Math.round(a.velocity) !== Math.round(b.velocity) ||
        Math.round(a.channel) !== Math.round(b.channel) ||
        a.muted !== b.muted ||
        Math.round(a.releaseVelocity) !== Math.round(b.releaseVelocity)
    );
}

/** 变更过的音符（`update_notes` 的载荷）。 */
export function diffNoteUpdates(
    base: readonly MidiNote[],
    next: readonly MidiNote[],
): Array<{ index: number; note: MidiNote }> {
    const updates: Array<{ index: number; note: MidiNote }> = [];
    const count = Math.min(base.length, next.length);
    for (let index = 0; index < count; index += 1) {
        if (notesDiffer(base[index], next[index])) {
            updates.push({ index, note: next[index]! });
        }
    }
    return updates;
}

// ── 选区命令（P2）────────────────────────────────────────────────────
/*
 * 三条选择命令共用同一条纪律：**纯函数只回答"哪些下标"**。
 *
 * handle 只在模型边界上转换一次（`handlesOfIndices`），因此这里不 import
 * `midiNoteIdentity` —— 否则"下标 → 值键"的转换会散到三个纯函数里，
 * 每加一条选择命令就多一处可能拼错的键。
 */

/** 选中集合里所有音高对应的全部音符（去重后的音高集合）。 */
export function indicesByPitch(notes: readonly MidiNote[], pitches: Iterable<number>): number[] {
    const wanted = new Set<number>();
    for (const pitch of pitches) {
        if (Number.isFinite(pitch)) wanted.add(Math.round(pitch));
    }
    if (wanted.size === 0) return [];
    const out: number[] = [];
    notes.forEach((note, index) => {
        if (wanted.has(Math.round(note.note))) out.push(index);
    });
    return out;
}

/**
 * 选中集合里所有力度对应的全部音符（"这一撮都是 96"）。
 *
 * 【为什么按整数比较】力度是 0..127 的整数；绘制路径上它可能以浮点出现
 * （斜坡插值），但用户看到的永远是整数 —— 按浮点相等匹配会漏掉一半。
 */
export function indicesByVelocity(
    notes: readonly MidiNote[],
    velocities: Iterable<number>,
): number[] {
    const wanted = new Set<number>();
    for (const velocity of velocities) {
        if (Number.isFinite(velocity)) wanted.add(Math.round(velocity));
    }
    if (wanted.size === 0) return [];
    const out: number[] = [];
    notes.forEach((note, index) => {
        if (wanted.has(Math.round(note.velocity))) out.push(index);
    });
    return out;
}

/**
 * 选中集合里所有**时长**对应的全部音符（"这一撮都是 1/16"）。
 *
 * 【为什么用容差而不是相等】时长是浮点秒（`endSec - startSec`），同一个 1/16
 * 在不同的网格换算下会差最后几位。按 1ms 容差匹配才与"看起来一样长"一致。
 */
export function indicesByLength(
    notes: readonly MidiNote[],
    lengths: Iterable<number>,
    toleranceSec = 1e-3,
): number[] {
    const wanted: number[] = [];
    for (const length of lengths) {
        if (Number.isFinite(length) && length >= 0) wanted.push(length);
    }
    if (wanted.length === 0) return [];
    const out: number[] = [];
    notes.forEach((note, index) => {
        const length = Math.max(0, note.endSec - note.startSec);
        if (wanted.some((target) => Math.abs(target - length) <= toleranceSec)) out.push(index);
    });
    return out;
}

/** 选中集合里所有通道对应的全部音符。 */
export function indicesByChannel(notes: readonly MidiNote[], channels: Iterable<number>): number[] {
    const wanted = new Set<number>();
    for (const channel of channels) {
        if (Number.isFinite(channel)) wanted.add(Math.round(channel) & 15);
    }
    if (wanted.size === 0) return [];
    const out: number[] = [];
    notes.forEach((note, index) => {
        if (wanted.has(Math.round(note.channel) & 15)) out.push(index);
    });
    return out;
}

// ── 长度工具（M-03）──────────────────────────────────────────────────
/*
 * DAW 里"一键到下一个 / 到末端"是两条独立命令，而不是"打开连奏对话框、选一个
 * 模式、点确定"。连奏对话框仍然存在（它一次能改整批，且能加重叠量），但最高频的
 * 那两个动作不该藏在一个模态里。
 *
 * 两条命令都**只改终点**：起点是用户排好的位置，改它等于移动音符。
 */

/**
 * 每枚音符的终点延到**同通道下一个音符的起点**（没有下一个则到**内容末端**）。
 *
 * 【为什么按通道找】不同通道是不同声部：让长笛的音符延到中提琴的起点，会在
 * 两条声部之间造出一个没人写过的长音。
 *
 * 【为什么收口是内容末端】"连奏到下一枚"在没有下一枚时需要一条终点线，而这里
 * 唯一有意义的终点线是**内容长度**：它既是用户设过的数，也是这条 take 的循环点。
 * 旧实现用的是画布长度（内容 + 1 小节）—— 又一个用户没设过的派生数。
 */
export function lengthToNextNote(args: {
    readonly notes: readonly MidiNote[];
    readonly indices: readonly number[];
    readonly minLengthSec: number;
    readonly contentEndSec: number;
}): MidiNote[] {
    const indices = normalizeIndices(args.indices, args.notes.length);
    if (indices.length === 0) return args.notes.slice();
    const minLength = Math.max(1e-3, Number(args.minLengthSec) || 1e-3);
    const contentEnd = Number.isFinite(args.contentEndSec)
        ? args.contentEndSec
        : Number.POSITIVE_INFINITY;
    // 每通道的起点表（升序）：一次排序换掉每枚音符一次全扫。
    const startsByChannel = new Map<number, number[]>();
    for (const note of args.notes) {
        const channel = Math.round(note.channel) & 15;
        const list = startsByChannel.get(channel) ?? [];
        list.push(note.startSec);
        startsByChannel.set(channel, list);
    }
    for (const list of startsByChannel.values()) list.sort((a, b) => a - b);
    const nextStartAfter = (channel: number, sec: number): number | null => {
        const list = startsByChannel.get(channel);
        if (!list) return null;
        for (const start of list) {
            if (start > sec + 1e-9) return start;
        }
        return null;
    };
    const selected = new Set(indices);
    return args.notes.map((note, index) => {
        if (!selected.has(index)) return note;
        const channel = Math.round(note.channel) & 15;
        const next = nextStartAfter(channel, note.startSec);
        const endSec = Math.min(next ?? contentEnd, contentEnd);
        return {
            ...note,
            endSec: Math.max(note.startSec + minLength, endSec),
        };
    });
}

// ── 变换（P2）────────────────────────────────────────────────────────
/*
 * 三个变换都只改"写进后端的字段"（起点 / 终点 / 力度），且都保持表长不变 ——
 * 于是调用方永远只需要一条 `update_notes`（一个手势一个撤销单元）。
 */

/**
 * 确定性噪声：同一个 `seed + index + salt` 永远得到同一个 [-1, 1) 值。
 *
 * 【为什么不用 Math.random】人性化必须是**可复现**的：同一批音符、同一个种子，
 * 结果必须逐位一致，否则单测只能断言"大概在范围内"，而"重复执行会累积漂移"
 * 这类真实缺陷就永远测不出来。
 */
function unitNoise(seed: number, index: number, salt: number): number {
    let value =
        (Math.imul(seed | 0, 0x9e3779b1) ^
            Math.imul(index + 1, 0x85ebca6b) ^
            Math.imul(salt, 0xc2b2ae35)) >>>
        0;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    const unit = ((value ^ (value >>> 14)) >>> 0) / 4294967296;
    return unit * 2 - 1;
}

/**
 * 人性化的固定种子。
 *
 * 【为什么是常量而不是随机数】见上：同一批音符重复执行必须得到同一组偏移，
 * 否则"人性化两次"会变成不可复现的漂移，用户也无法用撤销/重做比较结果。
 */
export const MIDI_HUMANIZE_SEED = 0x51ed270b;

/** 人性化：力度 ±velocityRange、时间 ±timingRangeSec（确定性种子）。 */
export function humanizeNotes(args: {
    readonly notes: readonly MidiNote[];
    readonly indices: readonly number[];
    /** 力度抖动半径（0..127）；0 = 不改力度。 */
    readonly velocityRange: number;
    /** 时间抖动半径（秒）；0 = 不改时间。 */
    readonly timingRangeSec: number;
    readonly seed: number;
}): MidiNote[] {
    const selected = new Set(normalizeIndices(args.indices, args.notes.length));
    const velocityRange = Number.isFinite(args.velocityRange)
        ? Math.max(0, Math.min(127, Math.round(Math.abs(args.velocityRange))))
        : 0;
    const timingRange = Number.isFinite(args.timingRangeSec) ? Math.max(0, args.timingRangeSec) : 0;
    const seed = Number.isFinite(args.seed) ? Math.round(args.seed) : 0;
    return args.notes.map((note, index) => {
        if (!selected.has(index)) return note;
        // 【为什么力度下限是 1】0 在 MIDI 里是 note-off，不是"很轻的音"。
        const velocity = Math.max(
            1,
            Math.min(127, Math.round(note.velocity + unitNoise(seed, index, 1) * velocityRange)),
        );
        const shift = timingRange > 0 ? unitNoise(seed, index, 2) * timingRange : 0;
        const start = Math.max(0, note.startSec + shift);
        return {
            ...note,
            velocity,
            startSec: start,
            endSec: Math.max(start + 1e-4, note.endSec + shift),
        };
    });
}

/**
 * 反向：在选区的时间范围内镜像每一枚音符的起止。
 *
 * `range` 由调用方从**选区本身**算出（最早起点 → 最晚终点），因此反向后的整组
 * 仍落在同一段时间里，不会跑到片段外面。
 */
export function reverseNotes(
    notes: readonly MidiNote[],
    indices: readonly number[],
    range: { readonly startSec: number; readonly endSec: number },
): MidiNote[] {
    const selected = new Set(normalizeIndices(indices, notes.length));
    const start = Math.min(range.startSec, range.endSec);
    const end = Math.max(range.startSec, range.endSec);
    const sum = start + end;
    return notes.map((note, index) => {
        if (!selected.has(index)) return note;
        const nextStart = Math.max(0, sum - note.endSec);
        return {
            ...note,
            startSec: nextStart,
            endSec: Math.max(nextStart + 1e-4, sum - note.startSec),
        };
    });
}

/**
 * 删除重叠：同音高、同通道的相邻音符，后一枚起点早于前一枚终点时收前一枚的终点。
 *
 * 【为什么只在**选中集合内部**比较】未选中的音符是用户没要求改的上下文；
 * 拿它们去裁选中音符会让"我只选了这三个"变成"我的和弦被旁边的音削掉了"。
 * 【为什么按 (音高, 通道) 分组】不同音高叠在一起是和弦，不是重叠。
 */
export function removeOverlaps(notes: readonly MidiNote[], indices: readonly number[]): MidiNote[] {
    const selected = normalizeIndices(indices, notes.length);
    const groups = new Map<string, number[]>();
    for (const index of selected) {
        const note = notes[index]!;
        const key = Math.round(note.note) + ":" + (Math.round(note.channel) & 15);
        const group = groups.get(key);
        if (group) group.push(index);
        else groups.set(key, [index]);
    }
    const trims = new Map<number, number>();
    for (const group of groups.values()) {
        group.sort((a, b) => {
            const diff = notes[a]!.startSec - notes[b]!.startSec;
            return diff !== 0 ? diff : notes[a]!.endSec - notes[b]!.endSec;
        });
        for (let position = 1; position < group.length; position += 1) {
            const previousIndex = group[position - 1]!;
            const current = notes[group[position]!]!;
            const previous = notes[previousIndex]!;
            if (current.startSec >= previous.endSec - 1e-9) continue;
            trims.set(
                previousIndex,
                Math.max(previous.startSec + 1e-4, Math.min(previous.endSec, current.startSec)),
            );
        }
    }
    if (trims.size === 0) return [...notes];
    return notes.map((note, index) => {
        const end = trims.get(index);
        return end == null ? note : { ...note, endSec: end };
    });
}

/**
 * `next` 是不是 `base` 的**原样前缀 + 追加**。
 *
 * 【为什么按"原样"而不是"相同"】追加之后 base 里的每一枚都应当**逐字段不变**；
 * 若某枚也变了，那就是"追加 + 改动"的混合写入，只能整表替换。
 */
function isAppend(base: readonly MidiNote[], next: readonly MidiNote[]): boolean {
    for (let index = 0; index < base.length; index += 1) {
        if (notesDiffer(base[index], next[index])) return false;
    }
    return true;
}

/**
 * 把"改完之后的整份音符表"翻译成**最小**编辑补丁。
 *
 * 【为什么不能一律 replace_notes】1000 个音符时一次提交要序列化 1000 个对象，
 * 而实际改动常常只有一两个。长度不变时只发改动过的 `update_notes`；
 * 只有长度真的变了（插入 / 删除 / 合并）才退回 `replace_notes`。
 */
export function buildOpsForNextNotes(
    base: readonly MidiNote[],
    next: readonly MidiNote[],
): MidiEditOp[] {
    if (next.length !== base.length) {
        /*
         * 末尾追加（画 / 粘贴 / 导入）：只发新增的那些。
         *
         * 【为什么值得单独认出来】一次粘贴 1000 枚音符进一份 1000 枚的 take，
         * `replace_notes` 要序列化 2000 个对象，而实际只多了 1000 个 —— 而且
         * 后端会把整表重写一遍（撤销记录、content hash 全部按整表算）。
         */
        if (next.length > base.length && isAppend(base, next)) {
            return [{ type: "insert_notes", notes: next.slice(base.length).map(toBackendNote) }];
        }
        return [{ type: "replace_notes", notes: next.map(toBackendNote) }];
    }
    const updates = diffNoteUpdates(base, next);
    if (updates.length === 0) return [];
    return [
        {
            type: "update_notes",
            updates: updates.map((entry) => ({
                index: entry.index,
                note: toBackendNote(entry.note),
            })),
        },
    ];
}
