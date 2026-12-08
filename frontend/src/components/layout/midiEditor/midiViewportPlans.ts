/**
 * 视口的**变更计划**：缩放 / 滚动 / 贴合 / 把一次提交写回视口。
 *
 * # 为什么与投影分开
 *
 * `midiViewport` 回答"秒 ↔ x、音高 ↔ y"；本文件回答"用户按下这个键之后视口应该变成
 * 什么样"。前者是**几何**（每次绘制都要），后者是**事务**（每次交互一次）。混在一起时，
 * 任何一个计划函数的单元测试都要先把整个投影模块读一遍。
 *
 * # 为什么计划函数返回"提交"而不是直接改视口
 *
 * 视口是 React state。计划函数返回一个 `MidiViewportCommit`，由调用方决定什么时候
 * 落库（手势期间可以只预览），于是"滚到哪里"与"什么时候滚"各归各的。
 */
import { resolveHorizontalWheelZoom } from "../timeline/runtime/timelineScrollRange";
import type { MidiViewport } from "./midiViewport";
import {
    MIDI_MAX_PX_PER_SEC,
    MIDI_PITCH_COUNT,
    clampPxPerSec,
    clampRowHeightPx,
    clampScrollTopPx,
    midiContentWidthPx,
    midiMinPxPerSec,
    midiScrollRange,
    pitchAtY,
} from "./midiViewport";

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
    return clampScrollLeftToPx(maxScrollLeftPx(pxPerSec, lengthSec, viewportWidthPx), value);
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
