/**
 * 参数编辑器的**手势视口总线**：拖拽重放所需的"指针此刻对应的内容坐标"。
 *
 * # 它服务谁
 *
 * 只有手势重放：拖拽中视口在动（边缘自动滚屏、竖向平移），而指针没动。
 * 此时必须按最近一次指针位置重算一次内容坐标，否则块/选区会停在旧坐标上。
 *
 * # 它**不**服务谁（本轮的关键边界）
 *
 * **任何绘制层都不得订阅它**。历史实现让参数编辑器里的 MIDI 背景层订阅本总线
 * 的绘制通道，于是"当前视口"有了两份镜像：主画布读 `pitchViewRef` /
 * `paramViewsRef`，背景层读这里。写 ref 的路径不止一条（竖向逐帧回写只写 ref、
 * 不发布），两份镜像必然漂移 —— 用户看到的"MIDI 投影水平与竖直都在偏"就是它。
 *
 * 现在绘制的唯一投影是 `panel/renderViewport.ts` 的 `PianoRollRenderViewport`，
 * 由 `drawPianoRollFrame` 每帧发布。本文件与绘制无关。
 *
 * # 为什么重放通道必须是微任务
 *
 * 回调里会同步合成 pointermove；若同步通知，会重入手势的 `edgeScrollDriver.track()`，
 * 每帧多排一个 rAF（拖得越久越卡）。
 */
export interface PianoRollGestureViewport {
    readonly scrollLeftPx: number;
    readonly pxPerSec: number;
    readonly viewportWidthPx: number;
    readonly viewportHeightPx: number;
    readonly param: string;
    readonly valueCenter: number;
    readonly valueSpan: number;
    readonly dpr: number;
}

const EMPTY: PianoRollGestureViewport = {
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
const replayListeners = new Set<(next: PianoRollGestureViewport) => void>();
/** 待投递的最新值；同一微任务内的多次发布只保留最后一个。 */
let pendingDelivery: PianoRollGestureViewport | null = null;
let deliveryScheduled = false;

function scheduleReplay(next: PianoRollGestureViewport): void {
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

export const pianoRollGestureViewportBus = {
    /** 发布一次手势视口。状态立刻生效；重放订阅在微任务里合并。 */
    publish(next: PianoRollGestureViewport): void {
        if (isSameGestureViewport(current, next)) return;
        current = next;
        scheduleReplay(next);
    },
    get(): PianoRollGestureViewport {
        return current;
    },
    /** 微任务重放通道（viewportReplay / 手势重放）。**不是绘制通道**。 */
    subscribeReplay(fn: (next: PianoRollGestureViewport) => void): () => void {
        replayListeners.add(fn);
        return () => {
            replayListeners.delete(fn);
        };
    },
    /** 兼容旧调用方：等同于 replay 通道。 */
    subscribe(fn: (next: PianoRollGestureViewport) => void): () => void {
        return pianoRollGestureViewportBus.subscribeReplay(fn);
    },
};

export function isSameGestureViewport(
    a: PianoRollGestureViewport | null,
    b: PianoRollGestureViewport,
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
