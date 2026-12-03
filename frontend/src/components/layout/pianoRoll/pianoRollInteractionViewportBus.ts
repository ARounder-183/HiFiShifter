/**
 * 参数编辑器“交互视口”总线。
 *
 * 与只服务 sticky 图层的 `pianoRollViewportBus` 分开：交互重放需要同时知道
 * 水平投影与竖直值域（center / span / 高度）。拖拽中任一字段变化都必须按
 * 最近指针位置重放一次 pointermove，否则块/选区会停在旧内容坐标。
 *
 * 【它不做什么】不判「该不该重放」（那是 `viewportReplay` 的纯函数），
 * 不读 React state，不排帧。
 *
 * 【两条通知通道】绘制订阅（`subscribePaint`）必须**同步**：主曲线、波形、网格
 * 在 `applyScrollLayers` 的同一任务里重绘，背景 MIDI 层若等一个微任务，滚动时
 * 就会慢一帧（视觉上"偏移量等于最近一次滚动增量"）。重放订阅
 * （`subscribeReplay`）保留微任务：它会在回调里同步合成 pointermove，若同步
 * 通知会重入手势的 `edgeScrollDriver.track()`，每帧多排一个 rAF。
 *
 * 【违反边界的症状】
 * - 发布改回同步：拖得越久越卡（每帧多排一个 rAF，见 driver 模块头）；
 * - 去掉「值不变不广播」：同一帧里三处提交各触发一次重放，采样跑三遍；
 * - 把 `get()` 也改成异步：挂载瞬间读到 EMPTY，拖拽中的块闪一下。
 */
export interface PianoRollInteractionViewport {
    readonly scrollLeftPx: number;
    readonly pxPerSec: number;
    readonly viewportWidthPx: number;
    readonly viewportHeightPx: number;
    readonly param: string;
    readonly valueCenter: number;
    readonly valueSpan: number;
    readonly dpr: number;
}

const EMPTY: PianoRollInteractionViewport = {
    scrollLeftPx: 0,
    pxPerSec: 150,
    viewportWidthPx: 1,
    viewportHeightPx: 1,
    param: "pitch",
    valueCenter: 60,
    valueSpan: 24,
    dpr: 1,
};

let current = EMPTY;
const paintListeners = new Set<(next: PianoRollInteractionViewport) => void>();
const replayListeners = new Set<(next: PianoRollInteractionViewport) => void>();
/** 待投递的最新值；同一微任务内的多次发布只保留最后一个。 */
let pendingDelivery: PianoRollInteractionViewport | null = null;
let deliveryScheduled = false;

function scheduleReplay(next: PianoRollInteractionViewport): void {
    pendingDelivery = next;
    if (deliveryScheduled) return;
    deliveryScheduled = true;
    queueMicrotask(deliver);
}

function deliver(): void {
    deliveryScheduled = false;
    const next = pendingDelivery;
    pendingDelivery = null;
    if (next === null) return;
    for (const listener of replayListeners) listener(next);
}

export const pianoRollInteractionViewportBus = {
    /**
     * 发布一次交互视口。状态立刻生效；绘制订阅同步收到，重放订阅在微任务里合并。
     */
    publish(next: PianoRollInteractionViewport): void {
        if (isSameInteractionViewport(current, next)) return;
        current = next;
        for (const listener of paintListeners) listener(next);
        scheduleReplay(next);
    },
    get(): PianoRollInteractionViewport {
        return current;
    },
    /** 同步绘制通道（背景 MIDI 预览、波形层）。 */
    subscribePaint(fn: (next: PianoRollInteractionViewport) => void): () => void {
        paintListeners.add(fn);
        return () => {
            paintListeners.delete(fn);
        };
    },
    /** 微任务重放通道（viewportReplay / 手势重放）。 */
    subscribeReplay(fn: (next: PianoRollInteractionViewport) => void): () => void {
        replayListeners.add(fn);
        return () => {
            replayListeners.delete(fn);
        };
    },
    /** 兼容旧调用方：等同于 replay 通道。 */
    subscribe(fn: (next: PianoRollInteractionViewport) => void): () => void {
        return pianoRollInteractionViewportBus.subscribeReplay(fn);
    },
};

export function isSameInteractionViewport(
    a: PianoRollInteractionViewport | null,
    b: PianoRollInteractionViewport,
): boolean {
    return (
        a !== null &&
        a.scrollLeftPx === b.scrollLeftPx &&
        a.pxPerSec === b.pxPerSec &&
        a.viewportWidthPx === b.viewportWidthPx &&
        a.viewportHeightPx === b.viewportHeightPx &&
        a.param === b.param &&
        a.valueCenter === b.valueCenter &&
        a.valueSpan === b.valueSpan &&
        a.dpr === b.dpr
    );
}
