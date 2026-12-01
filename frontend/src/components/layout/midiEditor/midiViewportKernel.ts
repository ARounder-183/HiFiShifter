/**
 * MIDI 卷帘的**唯一视口真值**。
 *
 * # 为什么需要内核，而不是"再小心一点的 React state"
 *
 * 旧实现有三份滚动位置：
 *
 * | 名字 | 谁写 | 用途 |
 * |---|---|---|
 * | 原生 scroller 的 `scrollLeft/Top` | 浏览器 / 程序化写入 | 真正的滚动 |
 * | 一对 ref 镜像 | `onScroll` | 绘制 |
 * | React 的量化锚点（256px） | `onScroll` / `applyScroll` | 刻度窗口化 **与绘制** |
 *
 * 第三份被当成绘制偏移传给了网格，于是缩放时"先跳到旧偏移、再被命令式重绘纠偏"；
 * `onScroll` 又没有回声判据，程序化写入触发的 `scroll` 事件被当成用户滚动采纳，
 * 夹取后的值再写回内核 —— 位置就永久漂移了。
 *
 * 本内核把三者收敛成两条：
 *
 * 1. **live**（`read()`）= 绘制 / 命中 / 标尺 / 播放头的唯一来源，值永远等于原生
 *    scroller 的实际偏移（写回后立刻回读，浏览器夹取多少就是多少）；
 * 2. **anchored**（React state，量化到 256px）= 只服务"刻度窗口化"，**不参与绘制**。
 *
 * # 写入顺序是承重的
 *
 * 缩放时 `contentWidth = pxPerSec × length` 会变。若先写 `scrollLeft` 再写 spacer
 * 宽度，浏览器会按**旧**的 `scrollWidth` 夹取目标值；紧接着的 `scroll` 事件又把这个
 * 被夹取的值当成用户滚动 —— 用户看到的是"缩放后位置漂了"。因此 `commitScroll` 的
 * 顺序固定为：**spacer 尺寸 → 滚动位置 → 记镜像 → 更新 live → 同步重绘**。
 *
 * # 回声判据比的是"上次写进去的值"
 *
 * 与 `timeline/scrollEcho.isMirrorEcho` 同一条：拿事件值和**上次镜像写入值**比，
 * 不拿它和内核当前值比。连续滚动时内核每帧都在前进，事件报来的是上一帧的值 ——
 * 后者必然"不等"，回声会被稳定误收。
 */

import { frontendLog } from "../../../services/frontendLog";
import { isMirrorEcho } from "../timeline/scrollEcho";
import { quantizeTickAnchor } from "../timeline/runtime/tickAxis";
import {
    clampPxPerSec,
    clampRowHeightPx,
    clampScrollTopPx,
    contentHeightPx,
    contentWidthFor,
    MIDI_DEFAULT_PX_PER_SEC,
    MIDI_DEFAULT_ROW_HEIGHT_PX,
    pitchAtY,
    xToSec,
    type MidiViewport,
} from "./midiViewport";

/** 竖直锚点的量化步长（CSS px）：只为让"内容层跟随"不逐像素重渲。 */
export const MIDI_VERTICAL_ANCHOR_STEP_PX = 64;

/** 一帧的完整视口快照（`MidiViewport` 的超集：投影函数可直接吃它）。 */
export interface MidiFrame extends MidiViewport {
    /** 视口宽高的别名（与 `viewportWidthPx` / `viewportHeightPx` 同值）。 */
    readonly widthPx: number;
    readonly heightPx: number;
    readonly dpr: number;
    readonly frameId: number;
}

/** 一个参与统一帧提交的图层。 */
export interface MidiFrameLayer {
    readonly name: string;
    paint(frame: MidiFrame): void;
}

/** dev 下的帧日志条目（`window.__midiFrameLog`，环形 240 条）。 */
export interface MidiFrameLogEntry {
    frameId: number;
    scrollLeft: number;
    pxPerSec: number;
    /** 网格本帧实际使用的绘制偏移（必须恒等于 `scrollLeft`）。 */
    gridScrollLeft?: number;
    phase?: string;
}

export interface MidiViewportKernel {
    /** 挂上原生 scroller 与 spacer（`null` = 卸载）。 */
    attach(parts: { scroller: HTMLDivElement | null; spacer: HTMLDivElement | null }): void;
    /** 绘制 / 命中 / 标尺 / 播放头的唯一来源。 */
    read(): MidiFrame;
    /** 片段长度（秒）：内容宽度由它派生。 */
    setLengthSec(lengthSec: number): void;
    /** 视口尺寸（CSS px）：由**滚动容器**量测，不由画布量。 */
    setSize(widthPx: number, heightPx: number): void;
    /** 横向缩放，锚定指针下的**内容秒**。 */
    zoomBy(factor: number, anchorClientX?: number | null): void;
    /** 纵向缩放，锚定指针下的**音高**。 */
    zoomVerticalBy(factor: number, anchorClientY?: number | null): void;
    /** 绝对滚动（写入前先写 spacer 尺寸）。 */
    setScroll(leftPx: number, topPx: number): void;
    /** 相对滚动。 */
    scrollBy(deltaLeftPx: number, deltaTopPx: number): void;
    /** 原生 `scroll` 事件入口（内含回声判据）。 */
    onNativeScroll(): void;
    /** 注册一个图层；返回注销函数。 */
    subscribeFrame(layer: MidiFrameLayer): () => void;
    /** 订阅"视口变了"（React 侧量化锚点用）。 */
    subscribe(listener: () => void): () => void;
    /** 合并到下一帧。 */
    requestFrame(): void;
    /** 用户手势内同步提交（绝不晚一帧）。 */
    paintNow(): void;
    /** 会话缓存。 */
    capture(): { pxPerSec: number; rowHeightPx: number; scrollLeftPx: number; scrollTopPx: number };
    restore(state: {
        pxPerSec: number;
        rowHeightPx: number;
        scrollLeftPx: number;
        scrollTopPx: number;
    }): void;
    /** dev 帧日志：网格上报本帧实际绘制偏移。 */
    recordGridOffset(scrollLeftPx: number): void;
    /** dev 帧日志：会话阶段。 */
    setPhase(phase: string): void;
    /** dev 帧日志（只读快照）。 */
    frameLog(): readonly MidiFrameLogEntry[];
}

/** dev 帧日志的环形长度。 */
const FRAME_LOG_LIMIT = 240;

function readDpr(): number {
    const value = (globalThis as { devicePixelRatio?: number }).devicePixelRatio;
    return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : 1;
}

/**
 * 创建视口内核。
 *
 * @param args 初始长度与（可选的）会话视口。
 */
export function createMidiViewportKernel(args: {
    lengthSec: number;
    initial?: {
        pxPerSec: number;
        rowHeightPx: number;
        scrollLeftPx: number;
        scrollTopPx: number;
    } | null;
}): MidiViewportKernel {
    let lengthSec = args.lengthSec;
    let pxPerSec = clampPxPerSec(args.initial?.pxPerSec ?? MIDI_DEFAULT_PX_PER_SEC);
    let rowHeightPx = clampRowHeightPx(args.initial?.rowHeightPx ?? MIDI_DEFAULT_ROW_HEIGHT_PX);
    let scrollLeftPx = Math.max(0, args.initial?.scrollLeftPx ?? 0);
    let scrollTopPx = Math.max(0, args.initial?.scrollTopPx ?? 0);
    let widthPx = 1;
    let heightPx = 1;
    let frameId = 0;
    let phase = "idle";

    let scroller: HTMLDivElement | null = null;
    let spacer: HTMLDivElement | null = null;

    /** 上次**写进**原生 scroller 的值：回声判据的唯一基准。 */
    let mirroredLeft = Number.NaN;
    let mirroredTop = Number.NaN;

    let frameHandle: number | null = null;
    const layers: MidiFrameLayer[] = [];
    const listeners = new Set<() => void>();
    const log: MidiFrameLogEntry[] = [];
    // 【dev 下把帧日志挂到 window】B10 的判据（"每一帧的网格偏移 === live
    // scrollLeft"）只能在真浏览器里量：它问的是**绘制顺序**，而 jsdom 没有布局引擎，
    // 量到的每个数都是 0。挂的是同一个数组引用，所以它始终是最新的一份；生产构建里
    // 这段被 `import.meta.env.DEV` 整个摇掉，不留任何全局。
    if (import.meta.env.DEV && typeof window !== "undefined") {
        (window as unknown as { __midiFrameLog?: MidiFrameLogEntry[] }).__midiFrameLog = log;
    }

    const viewportOf = (): MidiViewport => ({
        pxPerSec,
        scrollLeftPx,
        scrollTopPx,
        contentWidthPx: contentWidthFor(pxPerSec, lengthSec),
        rowHeightPx,
        viewportWidthPx: Math.max(1, widthPx),
        viewportHeightPx: Math.max(1, heightPx),
    });

    const read = (): MidiFrame => {
        const view = viewportOf();
        return {
            ...view,
            widthPx: view.viewportWidthPx,
            heightPx: view.viewportHeightPx,
            dpr: readDpr(),
            frameId,
        };
    };

    const notify = () => {
        for (const listener of listeners) listener();
    };

    const record = (frame: MidiFrame) => {
        if (log.length >= FRAME_LOG_LIMIT) log.shift();
        log.push({
            frameId: frame.frameId,
            scrollLeft: frame.scrollLeftPx,
            pxPerSec: frame.pxPerSec,
            phase,
        });
    };

    const paint = () => {
        const frame = read();
        record(frame);
        for (const layer of layers) {
            try {
                layer.paint(frame);
            } catch (error) {
                // 一个图层坏掉不该让整块卷帘停画（与 timelineFrameCommitter 同一纪律）。
                // 走 frontendLog（全仓唯一日志出口），生产构建里 console.* 是门禁禁止的。
                frontendLog("error", `[midiFrame] layer "${layer.name}" paint failed`, error);
            }
        }
    };

    const paintNow = () => {
        frameId += 1;
        paint();
    };

    const requestFrame = () => {
        if (frameHandle != null) return;
        const raf = (globalThis as { requestAnimationFrame?: (cb: () => void) => number })
            .requestAnimationFrame;
        if (typeof raf !== "function") {
            paintNow();
            return;
        }
        frameHandle = raf(() => {
            frameHandle = null;
            paintNow();
        });
    };

    /**
     * 提交滚动位置。
     *
     * 顺序固定：**内容尺寸 → 滚动位置 → 镜像基准 → live → 同步重绘**。
     * 详见文件头注。
     */
    const commitScroll = (left: number, top: number) => {
        const view = viewportOf();
        const maxLeft = Math.max(0, view.contentWidthPx - view.viewportWidthPx);
        const nextLeft = Math.max(0, Math.min(maxLeft, Number.isFinite(left) ? left : 0));
        const nextTop = clampScrollTopPx(view, top);

        if (spacer) {
            spacer.style.width = view.contentWidthPx + "px";
            spacer.style.height = Math.max(0, contentHeightPx(view) - view.viewportHeightPx) + "px";
        }
        if (scroller) {
            if (Math.abs(scroller.scrollLeft - nextLeft) >= 0.5) scroller.scrollLeft = nextLeft;
            if (Math.abs(scroller.scrollTop - nextTop) >= 0.5) scroller.scrollTop = nextTop;
            // ③ 记录镜像基准（回声判据）。
            mirroredLeft = scroller.scrollLeft;
            mirroredTop = scroller.scrollTop;
            scrollLeftPx = mirroredLeft;
            scrollTopPx = mirroredTop;
        } else {
            scrollLeftPx = nextLeft;
            scrollTopPx = nextTop;
            mirroredLeft = nextLeft;
            mirroredTop = nextTop;
        }
        notify();
        paintNow();
    };

    return {
        attach(parts) {
            scroller = parts.scroller;
            spacer = parts.spacer;
        },

        read,

        setLengthSec(next) {
            lengthSec = Number.isFinite(next) && next > 0 ? next : 1;
            const view = viewportOf();
            const maxLeft = Math.max(0, view.contentWidthPx - view.viewportWidthPx);
            if (scrollLeftPx > maxLeft) {
                commitScroll(maxLeft, scrollTopPx);
                return;
            }
            notify();
            requestFrame();
        },

        setSize(nextWidth, nextHeight) {
            const w = Math.max(1, Math.round(nextWidth));
            const h = Math.max(1, Math.round(nextHeight));
            if (w === widthPx && h === heightPx) return;
            widthPx = w;
            heightPx = h;
            const view = viewportOf();
            const maxLeft = Math.max(0, view.contentWidthPx - view.viewportWidthPx);
            if (scrollLeftPx > maxLeft || scrollTopPx > clampScrollTopPx(view, scrollTopPx)) {
                commitScroll(Math.min(scrollLeftPx, maxLeft), scrollTopPx);
                return;
            }
            notify();
            requestFrame();
        },

        zoomBy(factor, anchorClientX) {
            const view = viewportOf();
            const next = clampPxPerSec(pxPerSec * factor);
            if (Math.abs(next - pxPerSec) < 1e-9) return;
            const rect = scroller?.getBoundingClientRect();
            const localX =
                anchorClientX != null && rect
                    ? anchorClientX - rect.left
                    : view.viewportWidthPx / 2;
            // 先转成**内容秒**，再换缩放、再反算滚动量（顺序不能反）。
            const anchorSec = xToSec(view, localX);
            pxPerSec = next;
            commitScroll(anchorSec * next - localX, scrollTopPx);
        },

        zoomVerticalBy(factor, anchorClientY) {
            const view = viewportOf();
            const next = clampRowHeightPx(rowHeightPx * factor);
            if (Math.abs(next - rowHeightPx) < 1e-9) return;
            const rect = scroller?.getBoundingClientRect();
            const localY =
                anchorClientY != null && rect
                    ? anchorClientY - rect.top
                    : view.viewportHeightPx / 2;
            const anchorPitch = pitchAtY(view, localY);
            rowHeightPx = next;
            commitScroll(scrollLeftPx, (128 - anchorPitch) * next - localY);
        },

        setScroll(leftPx, topPx) {
            commitScroll(leftPx, topPx);
        },

        scrollBy(deltaLeftPx, deltaTopPx) {
            commitScroll(scrollLeftPx + deltaLeftPx, scrollTopPx + deltaTopPx);
        },

        onNativeScroll() {
            if (!scroller) return;
            /*
             * 【回声判据】只忽略"与上次写入值相同"的事件。用户真实滚动会把容器带到
             * 别的值上；程序化写入的量化误差由 0.5px 容差吸收（见 scrollEcho 头注）。
             */
            if (
                isMirrorEcho({ mirroredPx: mirroredLeft, nativePx: scroller.scrollLeft }) &&
                isMirrorEcho({ mirroredPx: mirroredTop, nativePx: scroller.scrollTop })
            ) {
                return;
            }
            scrollLeftPx = scroller.scrollLeft;
            scrollTopPx = scroller.scrollTop;
            // 用户滚动之后，镜像基准跟着走 —— 否则下一次程序化写入前，任何中间事件
            // 都会被判成"不是回声"而重复采纳。
            mirroredLeft = scroller.scrollLeft;
            mirroredTop = scroller.scrollTop;
            notify();
            requestFrame();
        },

        subscribeFrame(layer) {
            layers.push(layer);
            return () => {
                const index = layers.indexOf(layer);
                if (index >= 0) layers.splice(index, 1);
            };
        },

        subscribe(listener) {
            listeners.add(listener);
            return () => {
                listeners.delete(listener);
            };
        },

        requestFrame,
        paintNow,

        capture() {
            return { pxPerSec, rowHeightPx, scrollLeftPx, scrollTopPx };
        },

        restore(state) {
            pxPerSec = clampPxPerSec(state.pxPerSec);
            rowHeightPx = clampRowHeightPx(state.rowHeightPx);
            commitScroll(state.scrollLeftPx, state.scrollTopPx);
        },

        recordGridOffset(next) {
            const last = log[log.length - 1];
            if (last) last.gridScrollLeft = next;
        },

        setPhase(next) {
            phase = next;
        },

        frameLog() {
            return log;
        },
    };
}

/**
 * React 侧的量化锚点：只服务"刻度窗口化"，**绝不参与绘制**。
 *
 * 与 `useTimelineState` 的 `REACT_SCROLL_STEP_PX` 同一口径（256px）。
 */
export function quantizeMidiAnchor(frame: MidiFrame): {
    scrollLeftAnchorPx: number;
    scrollTopAnchorPx: number;
} {
    return {
        scrollLeftAnchorPx: quantizeTickAnchor(frame.scrollLeftPx),
        scrollTopAnchorPx:
            Math.round(frame.scrollTopPx / MIDI_VERTICAL_ANCHOR_STEP_PX) *
            MIDI_VERTICAL_ANCHOR_STEP_PX,
    };
}
