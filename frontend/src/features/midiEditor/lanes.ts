import { clampControllerValue, clampMidiChannel } from "./clamps";
/**
 * 控制器**行栈**的模型（纯数据 + 纯函数，node 可测）。
 *
 * # 为什么行是一条"规格"而不是一个枚举
 *
 * 旧实现里 lane 是 `"velocity" | "expression"` 这一个字段，外加三个面板级的
 * `useState`（弯音 / CC 号 / 通道）。于是：
 *
 * - 同时只能看一条 —— 力度和 CC11 是**同一次编辑**的两面，来回切换等于反复丢失上下文；
 * - 切走再切回，CC 号与通道已经丢了（它们是 useState，不进设置）；
 * - "哪一条"与"多高"分散在两处，任何一方都能单独把行栈压成一条缝。
 *
 * 现在一条 lane 是一份 `MidiLaneSpec`：源（力度 / 弯音 / 某个 CC）、高度、通道过滤。
 * 行栈就是一个数组，0..4 条。持久化、增删改、高度预算都只作用于这个数组。
 *
 * # 为什么 id 是递增序号而不是内容的派生值
 *
 * 派生 id（比如 `cc:11`）在"把这条从 CC11 改成 CC1"时会换身份：手势、菜单上下文、
 * 行高拖拽的锚点全部指向一个已经不存在的 id。递增序号与内容无关，改源不换身份。
 */

/**
 * 控制器行的**源**。
 *
 * 与 `MidiExpressionSource` 的关系：后者是"能写进表达式事件的那两种"，是这里的
 * 子集。两者共用同一个形状，因此把 `MidiLaneSource` 收窄成 `MidiExpressionSource`
 * 是一次类型收窄而不是一次转换。
 */
export type MidiExpressionSource =
    | { readonly kind: "pitch_bend" }
    | { readonly kind: "control_change"; readonly controller: number };

export type MidiLaneSource = { readonly kind: "velocity" } | MidiExpressionSource;

/** 一条控制器行的完整规格。 */
export interface MidiLaneSpec {
    /** 稳定 id（`lane-1` / `lane-2` …）。改源不换 id。 */
    readonly id: string;
    readonly source: MidiLaneSource;
    /** 行高（CSS px，`MIDI_LANE_HEIGHT` 的区间）。 */
    readonly heightPx: number;
    /**
     * 通道。
     *
     * 【控制器行：**写入通道**，必须具体】一条 CC / 弯音曲线写进哪个通道是这一行的
     * 一部分，不是隐藏的默认值。允许 `null` 就等于允许"这条行画出来的点属于谁"
     * 由选区或某个默认值决定 —— 用户看到的是一条"全部通道"的曲线，画出来的点却
     * 只属于某一个通道，切一下过滤就"消失"了。
     *
     * 【力度行：**显示过滤**，可以是 `null`】力度属于音符，不写事件；`null` 表示
     * "所有音符的力度都画在一起"，那是真的。
     */
    readonly channel: number | null;
}

/**
 * 行栈最多几条。
 *
 * 【为什么是 4】行栈是"同一次编辑的几个侧面"（力度 + 弯音 + 两条 CC），不是
 * 一张任意长的清单。4 条是"一次能同时对照"的上限；再多就应该拆到参数编辑器，
 * 那里有整条轨道的曲线。
 */
export const MAX_MIDI_LANES = 4;

/**
 * 行带**头部**的高度（CSS px）：名字 + chevron。
 *
 * 【为什么是 24】它就是 `PanelToolbarTextButton` 的高度（`--qt-ctl-md`）。写小
 * 一点不会让按钮变矮 —— 那个高度是**内联样式**，className 压不过它，只会让按钮
 * 上下各溢出一像素。头部的职责是"装下那一个控件"，那它就等于那个控件。
 *
 * 名字从这一行的**整宽**开始，因此它不再与值轴、色条、刻度抢那 56px（旧实现在
 * 56px 列里把「力度」截成「力...」）。
 */
export const MIDI_LANE_HEADER_PX = 24;

/**
 * 行高约束。
 *
 * `min` = 50 = 头部 24 + 上边线 1 + 绘图区 25。绘图区的 25px 是**值轴能放下两端
 * 刻度**的下限（见 `laneAxis.LANE_AXIS_MIN_HEIGHT_PX`）；比这更矮的行带画不出一条
 * 可读的值轴，因此下限由"头部 + 轴"共同决定，而不是一个凭空的数。
 *
 * 【为什么没有"紧凑 / 高"两档】抓手能拖到 `[min, max]` 的任意高度。给同一条行
 * 再开一个只有三个取值的菜单入口，拖过一次之后三档一个都不亮 —— 菜单在说谎
 * （见 R-01）。
 */
export const MIDI_LANE_HEIGHT = {
    /** 抓手能拖到的下限，也是"读得出值轴"的下限（头部 24 + 上边线 1 + 轴列 25）。 */
    min: 50,
    /**
     * 面板**实在装不下**时的渲染下限：头部 24 + 上边线 1 + 5px 的绘图区（= 30）。
     *
     * 【为什么不是 min】50px 是"读得舒服"的下限，而 220px 高的面板放四条行只有
     * 132px 可用（chrome 占 88px）：4 × 46 = 184 > 132。此时若死守 min，行栈就会
     * 溢出面板、被父层的 overflow 裁掉 —— 用户看到最后一条行少一截，还拖不到它的
     * 抓手。宁可把每条行压到"还能画出一根线"的高度，也不要让行栈超出面板。
     *
     * 两个下限的分工：min = **拖动**的下限（用户不该把它拖成一条缝）；tight =
     * **渲染**的下限（面板太小是环境，不是用户的意图）。
     */
    tight: 30,
    /**
     * 出厂行高（**64**，不是 96）。
     *
     * 【为什么从 96 降下来】96 是为"三个刻度都能读"付的价（轴列要 56px 才排得下
     * 三个数字，加上头部 24 与上边线 1 ⇒ 81px 起）。而默认布局给 MIDI 面板 296px，
     * 一条 96px 的行占掉 43%，换来的只是"读得出中间那个刻度"—— 那件事在
     * "画音符"面前是次要的。
     *
     * 64px 的行 ⇒ 轴列 39px ⇒ 放得下**两端**两个数字（127 / 0），中间那条 64 的
     * 参考线仍然画（见 `laneAxis.laneReferenceLines`：线与数字已解耦），只是没有数字。
     * 想读三个刻度的人把行拉过 82px 即可 —— 那是一次显式偏好，不是默认值该替
     * 所有人做的决定。
     *
     * 【为什么是 64 而不是 60】64 是 4 个 16 的倍数，与 12px 行高的"看得见几行"、
     * 以及 32px 工具条的倍率关系都在整数上；60 会在 1.25 缩放的屏幕上落到
     * 半像素。
     */
    default: 64,
    max: 320,
} as const;

/** 出厂行栈：一条力度行。 */
export const DEFAULT_MIDI_LANES: MidiLaneSpec[] = [
    {
        id: "lane-1",
        source: { kind: "velocity" },
        heightPx: MIDI_LANE_HEIGHT.default,
        channel: null,
    },
];

/** 两个源是否指向同一条曲线（**不含通道**）。 */
export function midiLaneSourceEquals(a: MidiLaneSource, b: MidiLaneSource): boolean {
    if (a.kind !== b.kind) return false;
    if (a.kind === "control_change" && b.kind === "control_change") {
        return a.controller === b.controller;
    }
    return true;
}

/**
 * 两行的**身份**是否相同（源 + 通道）。
 *
 * 【为什么力度行只比源】力度行的 `channel` 是**显示过滤**：两条"力度 · CH 1"与
 * "力度 · CH 2"画的是同一份音符表的两个子集，同时开两条只会让人以为数据重复。
 * 控制器行不同：CC 11 · CH 1 与 CC 11 · CH 2 是**两条不同的曲线**，必须能同时存在。
 */
export function midiLaneTargetEquals(
    a: MidiLaneSpec,
    target: { readonly source: MidiLaneSource; readonly channel: number | null },
): boolean {
    if (!midiLaneSourceEquals(a.source, target.source)) return false;
    if (a.source.kind === "velocity") return true;
    return a.channel === target.channel;
}

/** 源的稳定字符串键（日志 / 测试 / data 属性用；**不是** lane 的身份）。 */
export function midiLaneSourceKey(source: MidiLaneSource): string {
    if (source.kind === "velocity") return "velocity";
    if (source.kind === "pitch_bend") return "pitch_bend";
    return "cc:" + String(source.controller);
}

function clampHeight(value: unknown, fallback: number): number {
    const n = Number(value);
    if (!Number.isFinite(n)) return fallback;
    return Math.max(MIDI_LANE_HEIGHT.min, Math.min(MIDI_LANE_HEIGHT.max, Math.round(n)));
}

function clampChannel(value: unknown): number | null {
    if (value == null) return null;
    const n = Number(value);
    if (!Number.isFinite(n)) return null;
    return clampMidiChannel(n);
}

/**
 * 控制器行的通道：**永远是一个具体值**（0..15，缺省 CH 1）。
 *
 * 见 `MidiLaneSpec.channel` 的说明 —— 控制器行没有"全部通道"这种状态。
 */
function concreteChannel(value: unknown): number {
    return clampChannel(value) ?? 0;
}

/** 这个源是不是"写事件"的那一类（需要具体通道）。 */
export function midiLaneWritesEvents(source: MidiLaneSource): boolean {
    return source.kind !== "velocity";
}

/** 源的归一化：坏值退回力度（行栈里唯一永远合法的源）。 */
function normalizeSource(value: unknown): MidiLaneSource {
    if (value == null || typeof value !== "object") return { kind: "velocity" };
    const record = value as { kind?: unknown; controller?: unknown };
    if (record.kind === "pitch_bend") return { kind: "pitch_bend" };
    if (record.kind === "control_change") {
        const controller = Number(record.controller);
        return {
            kind: "control_change",
            controller: Number.isFinite(controller) ? clampControllerValue(controller) : 1,
        };
    }
    return { kind: "velocity" };
}

/**
 * 行栈里下一个可用的 id。
 *
 * 【为什么按数字后缀推】`lane-3` 被删掉之后，下一次新增仍要拿到一个**没被用过**的
 * 序号：复用 `lane-3` 会让"上一轮那个 id 的手势"错误地命中新行。
 */
export function nextMidiLaneId(lanes: readonly MidiLaneSpec[]): string {
    let max = 0;
    for (const lane of lanes) {
        const match = /^lane-(\d+)$/.exec(lane.id);
        if (!match) continue;
        const value = Number(match[1]);
        if (Number.isFinite(value) && value > max) max = value;
    }
    return "lane-" + String(max + 1);
}

/** 造一条 lane（id 由调用方给，或按现有行栈推一个）。 */
export function createMidiLane(
    source: MidiLaneSource,
    options: {
        readonly id?: string;
        readonly heightPx?: number;
        readonly channel?: number | null;
    } = {},
): MidiLaneSpec {
    return {
        id: options.id ?? "lane-1",
        source,
        heightPx: clampHeight(
            options.heightPx ?? MIDI_LANE_HEIGHT.default,
            MIDI_LANE_HEIGHT.default,
        ),
        // 控制器行必须落到一个具体通道（缺省 CH 1）；力度行可以是"全部通道"。
        channel: midiLaneWritesEvents(source)
            ? concreteChannel(options.channel)
            : clampChannel(options.channel),
    };
}

/**
 * 归一化一份行栈（来自磁盘 / 旧版本 / 被手改过的 JSON）。
 *
 * 三条规则：
 * 1. 不是数组 ⇒ 用 `fallback`（旧设置迁移由 `migrateLegacyMidiLanes` 负责）；
 * 2. 逐条归一化：源 / 高度 / 通道；id 重复的丢弃后者（id 是身份，不能重）；
 * 3. 截到 `MAX_MIDI_LANES`。
 */
export function normalizeMidiLanes(
    value: unknown,
    fallback: readonly MidiLaneSpec[],
): MidiLaneSpec[] {
    if (!Array.isArray(value)) return [...fallback];
    const seen = new Set<string>();
    const lanes: MidiLaneSpec[] = [];
    for (const entry of value) {
        if (entry == null || typeof entry !== "object") continue;
        const record = entry as {
            id?: unknown;
            source?: unknown;
            heightPx?: unknown;
            channel?: unknown;
        };
        const id = typeof record.id === "string" && record.id.length > 0 ? record.id : null;
        if (id == null || seen.has(id)) continue;
        seen.add(id);
        const source = normalizeSource(record.source);
        lanes.push({
            id,
            source,
            heightPx: clampHeight(record.heightPx, MIDI_LANE_HEIGHT.default),
            /*
             * 旧设置里控制器行的 `channel` 可能缺失（那时它只是"显示过滤"）。
             * 迁移到"写入通道"之后，缺失 / null 一律落 CH 1：旧实现写事件本来就
             * 是隐藏的 CH 1，因此不丢任何事件，也不改变用户已经看到的曲线。
             */
            channel: midiLaneWritesEvents(source)
                ? concreteChannel(record.channel)
                : clampChannel(record.channel),
        });
        if (lanes.length >= MAX_MIDI_LANES) break;
    }
    return lanes;
}

/**
 * 旧设置迁移：`lane: "velocity" | "expression"` + `laneHeightPx` + 三个面板级 useState。
 *
 * 【为什么旧值可能全都缺失】`expressionKind / expressionController / expressionChannel`
 * 从来没落过盘（它们是 `useState`）。迁移只能还原"用户上次看的是力度还是控制器"，
 * 还原不了具体是哪一个 CC —— 那种情况下给弯音（旧代码的默认），并保留高度。
 */
export function migrateLegacyMidiLanes(input: {
    readonly lane?: unknown;
    readonly laneHeightPx?: unknown;
    readonly expressionKind?: unknown;
    readonly expressionController?: unknown;
    readonly expressionChannel?: unknown;
}): MidiLaneSpec[] {
    const heightPx = clampHeight(input.laneHeightPx, MIDI_LANE_HEIGHT.default);
    if (input.lane !== "expression") {
        return [createMidiLane({ kind: "velocity" }, { id: "lane-1", heightPx })];
    }
    const source: MidiLaneSource =
        input.expressionKind === "cc"
            ? {
                  kind: "control_change",
                  controller: Number.isFinite(Number(input.expressionController))
                      ? clampControllerValue(Number(input.expressionController))
                      : 1,
              }
            : { kind: "pitch_bend" };
    return [
        createMidiLane(source, {
            id: "lane-1",
            heightPx,
            channel: concreteChannel(input.expressionChannel),
        }),
    ];
}

/**
 * 行栈总高。
 *
 * 【为什么就是各行之和】每行的 `heightPx` 是**含**它自己那条 1px 上边线的
 * （border-box）。把分隔线算成额外高度，会让"设置里的高度之和"与"屏幕上的高度"
 * 差出 N 个像素，而两列里只要有一边按另一套算法写高度，第 N 行就错位。
 */
export function midiLaneStackHeightPx(lanes: readonly MidiLaneSpec[]): number {
    return lanes.reduce((sum, lane) => sum + lane.heightPx, 0);
}

/**
 * 高度预算：面板高度减去 chrome —— **就是全部可用高度**。
 *
 * 【为什么不再减一个"卷帘最小高"】旧实现扣掉 160px 留给卷帘，于是 220px 的面板
 * 只剩约 60px 给整栈控制器行：用户想把力度行拖高，手柄却在中途就停住，而屏幕上
 * 明明还有空间。那条 160px 是**产品限制**，不是布局事实。
 *
 * 现在唯一的限制是面板的物理高度：行栈总和不得超过它（否则左列标签与右列画布
 * 会错位）。卷帘被压到 0 也允许 —— 用户把行拖回去就恢复了。
 *
 * 【为什么仍然是一个函数】`maxStackPx` 同时被拖拽、归一化与门禁使用；写成三份
 * `height - 88` 时，任何一处改了常数，另外两处不会跟着变。
 */
export function midiLaneHeightBudget(panelHeightPx: number, chromePx: number): number {
    const panel = Number.isFinite(panelHeightPx) ? panelHeightPx : 0;
    const chrome = Number.isFinite(chromePx) ? chromePx : 0;
    return Math.max(0, Math.floor(panel - chrome));
}

/**
 * 把行栈塞进高度预算。
 *
 * 规则（与 §8.3 一一对应）：
 * 1. 每条先夹到 `[min, max]`；
 * 2. 总高不超预算 ⇒ 原样返回（**不改**用户设定的高度）；
 * 3. 超了 ⇒ 先压缩 `pinnedId` 之外的行走（按各自高出 `min` 的部分等比例），
 *    被拖的那一条保持不动 —— "拖高时不拒绝这一次拖动，优先压缩其它行"；
 * 4. 其它行全到 `min` 仍超 ⇒ 连被拖的那一条一起压（面板实在太小）。
 */
/**
 * 一条行在预算内的**最终高度**。
 *
 * 【为什么需要它】"存进去的高度 = 屏幕上的高度"这条不变量有三处消费者（拖拽提交、
 * 渲染、门禁）。三处各自写一遍 `fitMidiLaneHeights(...).find(...)` 就等于三份
 * 算术：只要有一处忘了传 `pinnedId`，被拖的那一行就会在松手时**回弹**，而设置里
 * 留下一个屏幕从未显示过的数。
 */
export function fittedLaneHeight(
    lanes: readonly MidiLaneSpec[],
    maxStackPx: number,
    id: string,
): number | null {
    const fitted = fitMidiLaneHeights(lanes, maxStackPx, id).find((lane) => lane.id === id);
    return fitted ? fitted.heightPx : null;
}

export function fitMidiLaneHeights(
    lanes: readonly MidiLaneSpec[],
    maxStackPx: number,
    pinnedId?: string | null,
): MidiLaneSpec[] {
    if (lanes.length === 0) return [];
    const clamped = lanes.map((lane) => ({
        ...lane,
        heightPx: clampHeight(lane.heightPx, MIDI_LANE_HEIGHT.default),
    }));
    const budget = Math.max(0, Math.floor(maxStackPx));
    const total = clamped.reduce((sum, lane) => sum + lane.heightPx, 0);
    if (total <= budget) return clamped;

    const min = MIDI_LANE_HEIGHT.min;

    const pinnedIndex = pinnedId == null ? -1 : clamped.findIndex((lane) => lane.id === pinnedId);
    const others = clamped.filter((_lane, index) => index !== pinnedIndex);
    const othersMin = others.length * min;
    const pinnedFloor = pinnedIndex >= 0 ? min : 0;
    // 被拖的那一条最多能占到的高度：预算减去其它行的下限。
    const pinnedCap = Math.max(pinnedFloor, budget - othersMin);

    const result = clamped.map((lane) => ({ ...lane }));
    if (pinnedIndex >= 0) {
        result[pinnedIndex]!.heightPx = Math.min(result[pinnedIndex]!.heightPx, pinnedCap);
    }

    let overflow = result.reduce((sum, lane) => sum + lane.heightPx, 0) - budget;
    if (overflow > 0) {
        const flexible = result
            .map((lane, index) => ({ lane, index }))
            .filter(({ index }) => index !== pinnedIndex);
        const capacity = flexible.reduce((sum, { lane }) => sum + (lane.heightPx - min), 0);
        if (capacity > 0) {
            const ratio = Math.min(1, overflow / capacity);
            for (const { lane } of flexible) {
                lane.heightPx = Math.max(
                    min,
                    Math.round(lane.heightPx - (lane.heightPx - min) * ratio),
                );
            }
            overflow = result.reduce((sum, lane) => sum + lane.heightPx, 0) - budget;
        }
    }
    if (overflow > 0) {
        /*
         * 所有行都到 min 了还超：继续往 `tight` 压（面板比 N × min 还矮）。
         *
         * 这一档存在的理由只有一个：**行栈不得溢出面板**。溢出会被父层裁掉，
         * 用户看到的是"最后一条行少一截，而且抓不到它的抓手"。
         */
        const tight = Math.min(MIDI_LANE_HEIGHT.tight, min);
        const capacity = result.reduce((sum, lane) => sum + Math.max(0, lane.heightPx - tight), 0);
        if (capacity > 0) {
            const ratio = Math.min(1, overflow / capacity);
            for (const lane of result) {
                lane.heightPx = Math.max(
                    tight,
                    Math.round(lane.heightPx - (lane.heightPx - tight) * ratio),
                );
            }
        }
    }
    return result;
}

/**
 * 新增一条行。
 *
 * 已满 / 源重复时**原样返回**（调用方据此禁用菜单项）。不抛异常：行栈来自设置，
 * 任何一次越界都应该是"没发生"，而不是让面板崩掉。
 */
export function addMidiLane(
    lanes: readonly MidiLaneSpec[],
    source: MidiLaneSource,
    options: { readonly heightPx?: number; readonly channel?: number | null } = {},
): MidiLaneSpec[] {
    if (lanes.length >= MAX_MIDI_LANES) return [...lanes];
    const channel = midiLaneWritesEvents(source)
        ? concreteChannel(options.channel)
        : (clampChannel(options.channel) ?? null);
    if (lanes.some((lane) => midiLaneTargetEquals(lane, { source, channel }))) return [...lanes];
    return [
        ...lanes,
        createMidiLane(source, {
            id: nextMidiLaneId(lanes),
            heightPx: options.heightPx ?? MIDI_LANE_HEIGHT.default,
            channel,
        }),
    ];
}

/** 删掉一条行（id 不存在时原样返回）。 */
export function removeMidiLane(lanes: readonly MidiLaneSpec[], id: string): MidiLaneSpec[] {
    return lanes.filter((lane) => lane.id !== id);
}

/** 改一条行（源 / 高度 / 通道）。改源不换 id。 */
export function updateMidiLane(
    lanes: readonly MidiLaneSpec[],
    id: string,
    patch: {
        readonly source?: MidiLaneSource;
        readonly heightPx?: number;
        readonly channel?: number | null;
    },
): MidiLaneSpec[] {
    let changed = false;
    const next = lanes.map((lane) => {
        if (lane.id !== id) return lane;
        changed = true;
        const source = patch.source == null ? lane.source : normalizeSource(patch.source);
        /*
         * 改源时通道也要跟着"具体化"：把一条力度行改成 CC 11 时，它原来的
         * `channel = null` 表示"全部通道"—— 那是显示过滤，不能当写入通道用。
         */
        const rawChannel = patch.channel === undefined ? lane.channel : patch.channel;
        return {
            id: lane.id,
            source,
            heightPx:
                patch.heightPx == null ? lane.heightPx : clampHeight(patch.heightPx, lane.heightPx),
            channel: midiLaneWritesEvents(source)
                ? concreteChannel(rawChannel)
                : clampChannel(rawChannel),
        };
    });
    return changed ? next : [...lanes];
}

/** 找一条行（不存在时 undefined）。 */
export function findMidiLane(lanes: readonly MidiLaneSpec[], id: string): MidiLaneSpec | undefined {
    return lanes.find((lane) => lane.id === id);
}

/** 行栈里是否已经有这条源（不看通道；"这条源在不在"这类判断用）。 */
export function hasMidiLaneSource(lanes: readonly MidiLaneSpec[], source: MidiLaneSource): boolean {
    return lanes.some((lane) => midiLaneSourceEquals(lane.source, source));
}

/**
 * 行栈里是否已经有这一条**行**（源 + 通道）。
 *
 * 菜单的"添加 / 改源"用它判重：CC 11 · CH 1 已经存在时，仍然可以再开一条
 * CC 11 · CH 2 —— 那是两条不同的曲线。
 */
export function hasMidiLaneTarget(
    lanes: readonly MidiLaneSpec[],
    source: MidiLaneSource,
    channel: number | null,
): boolean {
    return lanes.some((lane) => midiLaneTargetEquals(lane, { source, channel }));
}
