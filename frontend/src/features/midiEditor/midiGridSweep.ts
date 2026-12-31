/**
 * 占用栅格的**扫描线**：把「每枚音符覆盖的列区间」压成「每行的一段段 run」。
 *
 * # 它解决什么
 *
 * 旧实现是 `for (note) for (column = start..end)`，即 O(音符数 × 音符跨列数)。
 * 一条 115 s 的片段在 300 px 宽下若每枚音符都跨满全宽，1 万音符就是 300 万次
 * 内层写入；5 万音符是 1500 万次 —— 而这一切发生在**每次窗口变化**（Slip 的
 * 每一帧）上。
 *
 * 扫描线把代价换成 O(音符数 + 行数 × 列数 + run×活动音符)：行数是半音数
 * （≤ 128），列数是像素宽（≤ 4096），两项都有编译期上界，与片段长度无关。
 *
 * # 语义（与旧实现逐条对齐）
 *
 * - **run** = 同一行里**连续被占用**的列区间；占用 = 至少有一枚音符覆盖该列。
 * - **channel** = 覆盖该 run 的通道里「覆盖列数最多」的那一个；并列取通道号小者。
 *   （旧实现先算每列的主导通道、再按列数投票；两者在单通道 run 上逐值相同，
 *   在多通道重叠段上只影响 run 的颜色，不影响任何几何。）
 * - **muted** = 覆盖该 run 的**全部**音符都静音（与旧实现的 `!anyUnmuted` 同义）。
 *
 * # 与其他模块的关系
 *
 * 上游：`midiNotePreview.planGrid`（唯一生产消费者）。
 * 下游：无（纯函数，不碰 DOM / React / Redux）。
 */

/** 扫描线的输入音符（clip 局部像素坐标，已裁剪到 `[0, widthPx]`）。 */
export interface SweepNote {
    readonly startPx: number;
    readonly endPx: number;
    readonly note: number;
    readonly channel: number;
    readonly muted: boolean;
}

/** 一行上一段连续被占用的列。 */
export interface RowRun {
    readonly row: number;
    /** 起始列（含）。 */
    readonly startColumn: number;
    /** 结束列（含）。 */
    readonly endColumn: number;
    readonly channel: number;
    readonly muted: boolean;
}

/** 迭代计数（测试用；生产路径不传）。 */
export interface SweepStats {
    iterations: number;
}

export interface SweepArgs {
    /** 音符（clip 局部像素坐标，已裁剪到窗口内）。 */
    readonly notes: readonly SweepNote[];
    readonly rowCount: number;
    readonly columns: number;
    readonly firstPitch: number;
    /** 窗口宽度（CSS px）。`columns / widthPx` 就是一列的倒数。 */
    readonly widthPx: number;
    /** 窗口左缘（clip 局部 CSS px）：列号以它为原点。 */
    readonly originPx: number;
    /** 可选：累计迭代次数（测试注入）。 */
    readonly stats?: SweepStats;
}

/**
 * 局部像素 → 列（**对称**分桶，I45）。
 *
 * 【为什么是 `Math.round` 而不是 `Math.floor`】`floor` 的偏置恒为负、均值半个列宽 ——
 * 在密集段落里读作"整块内容往左错了一点"，而且错多少取决于片段宽度。
 * `round` 的偏置对称、均值 0，最大误差半列（= 半个物理像素）。
 */
function columnOf(px: number, originPx: number, columnScale: number, columns: number): number {
    const raw = (px - originPx) * columnScale;
    if (!Number.isFinite(raw)) return 0;
    return Math.max(0, Math.min(columns - 1, Math.round(raw)));
}

function clampInt(value: number, low: number, high: number): number {
    if (!Number.isFinite(value)) return low;
    return Math.max(low, Math.min(high, Math.round(value)));
}

/**
 * 扫描全部行，产出 run 列表（行优先、列升序）。
 *
 * 【为什么用差分数组算 run 边界】「哪些列被占用」只关心覆盖计数是否 > 0，
 * 与覆盖了多少枚无关。差分数组让每枚音符只写两个位置（+1 / −1），
 * 一次前缀和就得到全部 run 边界 —— 与音符跨了多少列彻底无关。
 */
export function sweepRowRuns(args: SweepArgs): RowRun[] {
    const columns = Math.max(1, Math.floor(args.columns) || 1);
    const rowCount = Math.max(1, Math.floor(args.rowCount) || 1);
    const widthPx = Math.max(1e-6, Number(args.widthPx) || 1);
    const originPx = Number.isFinite(args.originPx) ? args.originPx : 0;
    const columnScale = columns / widthPx;
    const firstPitch = Number.isFinite(args.firstPitch) ? args.firstPitch : 0;
    const noteCount = args.notes.length;
    const stats = args.stats;

    // ── 每枚音符 → (row, startColumn, endColumn) ──────────────────
    const noteRow = new Int32Array(noteCount);
    const noteStart = new Int32Array(noteCount);
    const noteEnd = new Int32Array(noteCount);
    const rowCounts = new Int32Array(rowCount + 1);
    for (let index = 0; index < noteCount; index += 1) {
        const note = args.notes[index]!;
        const row = clampInt(Math.round(note.note) - firstPitch, 0, rowCount - 1);
        /*
         * 起点对称分桶、终点向外取整：一枚音符至少要覆盖它**真正压到**的那些列，
         * 否则极短音符会整列消失（`round` 两端都向内时，宽度 < 1 列的音符会变成空集）。
         */
        const startColumn = columnOf(note.startPx, originPx, columnScale, columns);
        const endColumn = Math.max(
            startColumn,
            Math.min(
                columns - 1,
                Math.max(startColumn, Math.ceil((note.endPx - originPx) * columnScale) - 1),
            ),
        );
        noteRow[index] = row;
        noteStart[index] = startColumn;
        noteEnd[index] = endColumn;
        rowCounts[row + 1] = rowCounts[row + 1]! + 1;
        if (stats) stats.iterations += 1;
    }

    // 计数排序：把音符按行分桶（O(n)，不产生 n 个小数组）。
    for (let row = 0; row < rowCount; row += 1) {
        rowCounts[row + 1] = rowCounts[row + 1]! + rowCounts[row]!;
    }
    const byRow = new Int32Array(noteCount);
    const cursor = new Int32Array(rowCount);
    for (let row = 0; row < rowCount; row += 1) cursor[row] = rowCounts[row]!;
    for (let index = 0; index < noteCount; index += 1) {
        const row = noteRow[index]!;
        byRow[cursor[row]!] = index;
        cursor[row] = cursor[row]! + 1;
    }

    const diff = new Int32Array(columns + 1);
    const runs: RowRun[] = [];
    const active: number[] = [];
    const rowNotes: number[] = [];
    const channelWeight = new Float64Array(16);

    for (let row = 0; row < rowCount; row += 1) {
        const from = rowCounts[row]!;
        const to = rowCounts[row + 1]!;
        if (to <= from) continue;

        // 本行音符按 startColumn 升序（同列时按原下标，保证确定性）。
        rowNotes.length = 0;
        for (let position = from; position < to; position += 1) rowNotes.push(byRow[position]!);
        rowNotes.sort((a, b) => noteStart[a]! - noteStart[b]! || a - b);

        // 差分数组求 run 边界。
        diff.fill(0);
        for (const index of rowNotes) {
            diff[noteStart[index]!] = diff[noteStart[index]!]! + 1;
            diff[noteEnd[index]! + 1] = diff[noteEnd[index]! + 1]! - 1;
        }

        active.length = 0;
        let coverage = 0;
        let runStart = -1;
        let next = 0;
        for (let column = 0; column < columns; column += 1) {
            coverage += diff[column]!;
            if (stats) stats.iterations += 1;
            /*
             * 每一列都要把「在这一列开始」的音符加入活动集 —— 不只是 run 起点。
             * 只在 run 起点加入会漏掉「run 中途才开始」的音符：它的通道权重与
             * 静音位都不进这一段的统计，run 会显示成错误的颜色 / 错误的灰。
             */
            while (next < rowNotes.length && noteStart[rowNotes[next]!]! <= column) {
                active.push(rowNotes[next]!);
                next += 1;
            }
            const occupied = coverage > 0;
            if (occupied && runStart < 0) runStart = column;
            if (!occupied && runStart >= 0) {
                emitRun(row, runStart, column - 1);
                runStart = -1;
            }
        }
        if (runStart >= 0) emitRun(row, runStart, columns - 1);
    }

    return runs;

    /** 把 `[start, end]` 列区间压成一条 run（通道取覆盖列数最多者）。 */
    function emitRun(row: number, start: number, end: number): void {
        // 丢掉已经结束的区间（活动集按 start 升序加入，end 无序）。
        let write = 0;
        for (let read = 0; read < active.length; read += 1) {
            const index = active[read]!;
            if (noteEnd[index]! >= start) active[write++] = index;
        }
        active.length = write;
        channelWeight.fill(0);
        let anyUnmuted = false;
        for (const index of active) {
            if (stats) stats.iterations += 1;
            const overlap = Math.min(noteEnd[index]!, end) - Math.max(noteStart[index]!, start) + 1;
            if (overlap <= 0) continue;
            const channel = clampInt(args.notes[index]!.channel, 0, 15);
            channelWeight[channel] = channelWeight[channel]! + overlap;
            if (!args.notes[index]!.muted) anyUnmuted = true;
        }
        let bestChannel = 0;
        let bestWeight = -1;
        for (let channel = 0; channel < 16; channel += 1) {
            if (channelWeight[channel]! > bestWeight) {
                bestChannel = channel;
                bestWeight = channelWeight[channel]!;
            }
        }
        runs.push({
            row,
            startColumn: start,
            endColumn: end,
            channel: bestChannel,
            muted: !anyUnmuted,
        });
    }
}
