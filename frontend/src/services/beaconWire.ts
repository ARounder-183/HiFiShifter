/**
 * beaconWire — 主线程信标的**线格式**（阶段表 + 共享内存槽位）。
 *
 * # 为什么单独成模块
 *
 * 信标有**两个读者**：主线程（写）与看门狗 Worker（读）。两者必须对「第几个槽
 * 是什么」「阶段 id 怎么映射成名字」有逐字节一致的认知。把它们写在
 * `mainThreadBeacon.ts` 里也能跑，但 Worker 会因此把「启动定时器 / 注册监听器」
 * 那一整套主线程生命周期一起打包进来 —— 一份只能读的契约不该拖着一个只能写的
 * 实现。
 *
 * # 为什么阶段是整数
 *
 * 主线程每一帧都要写一次（Slip 期间是每条片段每帧）。字符串在那里意味着
 * 一次分配 + 一次哈希；整数是一个 `Atomics.store`。
 */

/** 阶段表：**下标即 id**，因此顺序是线格式的一部分，只能追加、不能重排。 */
export const HANG_STAGES = [
    "idle",
    "slip.preview",
    "slip.commit",
    "timeline.applySnapshot",
    "timeline.buildModel",
    "midi.preview.rebuild",
    "midi.sourceLine",
    "midi.curve",
    "pianoroll.fetch",
    "pianoroll.assemble",
    "history.checkpoint",
    // 渲染期的重活：此前完全没有埋点，于是 2026-12-05 03:48 那次 42 秒的卡死
    // 只能被定位到"history.checkpoint 之后"，再往后就没有名字了。
    "timeline.gridLines",
    "timeline.ticks",
    "timeline.render",
    "pianoroll.render",
    // 【为什么把 pianoroll.render 拆开】它 25–81 ms 的读数只能回答"整帧慢"，
    // 不能回答"是面板 Canvas2D、GL 还是 DOM 同步"。三段子阶段与它并存（外层
    // 仍然计时），下一次 ui.stage.slow 就直接指到其中一段。
    "pianoroll.render.panel",
    "pianoroll.render.gl",
    "pianoroll.render.dom",
] as const;

export type StageName = (typeof HANG_STAGES)[number];

/** `idle` 的 id（= 0）。未进入任何阶段时信标停在这里。 */
export const STAGE_ID_IDLE = 0;

const STAGE_IDS = new Map<string, number>(
    HANG_STAGES.map((name, index) => [name as string, index] as const),
);

/** 未知名字折到 `idle`：信标是**观测设施**，不能因为一个拼错的名字就抛错。 */
export function stageIdFor(name: StageName | string): number {
    const id = STAGE_IDS.get(name);
    return id === undefined ? STAGE_ID_IDLE : id;
}

export function stageNameFor(id: number): StageName | null {
    if (!Number.isInteger(id) || id < 0 || id >= HANG_STAGES.length) return null;
    return HANG_STAGES[id];
}

/* ── 共享内存槽位 ────────────────────────────────────────────────────────────
 *
 * 四个 `Int32` 槽。`startedAt` 存的是 `performance.now()` 的**低 31 位**
 * （约 24 天内不溢出）：跨线程读到的绝对值没有意义，它的用途是「和上一次读到
 * 的值比，看变没变」以及给人看的大致时刻 —— 真正的墙钟时刻由 Worker 自己打。
 */
export const SLOT_SEQ = 0;
export const SLOT_STAGE = 1;
export const SLOT_DEPTH = 2;
export const SLOT_STAGE_STARTED_AT = 3;
/** 槽位数量（字节数 = 4 × 本值）。 */
export const BEACON_SLOT_COUNT = 4;

export interface BeaconSnapshot {
    /** 单调递增：主线程每完成一次心跳 / 阶段切换 +1。 */
    readonly seq: number;
    /** 当前最内层阶段的 id（见 `HANG_STAGES`）。 */
    readonly stageId: number;
    /** `withStage` 的嵌套深度；0 = 不在任何受控块里。 */
    readonly depth: number;
    /** 当前阶段开始的单调时刻（毫秒，低 31 位）。 */
    readonly stageStartedAtMs: number;
}

export function readSharedBeacon(view: Int32Array): BeaconSnapshot {
    return {
        seq: Atomics.load(view, SLOT_SEQ),
        stageId: Atomics.load(view, SLOT_STAGE),
        depth: Atomics.load(view, SLOT_DEPTH),
        stageStartedAtMs: Atomics.load(view, SLOT_STAGE_STARTED_AT),
    };
}

export function writeSharedBeacon(view: Int32Array, snapshot: BeaconSnapshot): void {
    Atomics.store(view, SLOT_SEQ, snapshot.seq);
    Atomics.store(view, SLOT_STAGE, snapshot.stageId);
    Atomics.store(view, SLOT_DEPTH, snapshot.depth);
    Atomics.store(view, SLOT_STAGE_STARTED_AT, snapshot.stageStartedAtMs);
}

/** 把任意毫秒值压进一个非负 `Int32` 槽。 */
export function packMonotonicMs(ms: number): number {
    if (!Number.isFinite(ms)) return 0;
    return Math.abs(Math.round(ms)) & 0x7fff_ffff;
}
