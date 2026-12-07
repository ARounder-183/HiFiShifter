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
    clampScrollLeftToPx,
    clampScrollTopPx,
    contentHeightPx,
    midiContentWidthPx,
    midiMinPxPerSec,
    midiScrollRange,
    MIDI_DEFAULT_PX_PER_SEC,
    MIDI_DEFAULT_ROW_HEIGHT_PX,
    scrollTopForTopPitch,
    topPitchOf,
    type MidiViewport,
    type MidiViewportCommit,
    type MidiViewportReason,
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
    /**
     * 这一帧是**一次显式缩放提交**的产物时，记下当时提交的缩放。
     *
     * 【为什么需要它】门禁要能回答"这一帧的刻度几何与绘制偏移是不是同一次提交"。
     * 纯滚动帧没有这个字段（它们不改变缩放，也就不可能产生混合帧）。
     */
    readonly committedPxPerSec?: number;
    /** 这一帧的写入原因（诊断用；生产逻辑不读它）。 */
    readonly reason?: MidiViewportReason;
    /**
     * 视口上缘的连续音高（**竖向真值**）。
     *
     * 只作为 dev 调试出口写进 scroller 的 dataset：验收脚本要按"指针在哪个音高"
     * 反算音符中心，读 scrollTop 会在"面板高度变化只改看见多少"的路径上失配。
     */
    readonly topPitch: number;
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
    /** 这一帧是一次缩放事务的产物时，记下提交的缩放（门禁 B12 读它）。 */
    committedPxPerSec?: number;
    reason?: MidiViewportReason;
    phase?: string;
}

export interface MidiViewportKernel {
    /** 挂上原生 scroller 与 spacer（`null` = 卸载）。 */
    attach(parts: { scroller: HTMLDivElement | null; spacer: HTMLDivElement | null }): void;
    /** 绘制 / 命中 / 标尺 / 播放头的唯一来源。 */
    read(): MidiFrame;
    /** 片段长度（秒）：内容宽度由它派生。 */
    setLengthSec(lengthSec: number): void;
    /**
     * **手势期间**的临时可滚范围（秒）。0 = 没有扩展。
     *
     * 它只推远**可滚上限**（`contentWidthPx`），绝不改 `documentWidthPx` ——
     * 于是滚动条的 thumb 长度在整个拖动过程中一个像素都不动。
     *
     * 【为什么是内核方法而不是 React state】它每帧被手势派发调用一次，而调用它的
     * 地方已经在"不碰 React"的纪律里。走 state 就是每个 pointermove 一次全树重渲染。
     */
    setGestureScrollExtentSec(sec: number): void;
    /** 视口尺寸（CSS px）：由**滚动容器**量测，不由画布量。 */
    setSize(widthPx: number, heightPx: number): void;
    /**
     * **唯一**的视口写入入口。
     *
     * 策略（"缩放到多少"）在 `midiViewport.ts` 的纯函数里，事务（"什么时候写"）在
     * `useMidiViewportState` 里；内核只负责"把目标写进 DOM 并重绘"。
     * 见文件头注与 `MidiViewportCommit`。
     */
    commit(target: MidiViewportCommit): MidiFrame;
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
    /**
     * **竖向真值**：视口上缘的连续音高（128 = 顶部）。
     *
     * 【为什么不是 scrollTop】见 `midiViewport.topPitchOf` 与方案 §3.4：
     * `scrollTop` 是派生量，视口一改高就要重新夹取，夹取点就是漂移发生的地方。
     * 存音高之后，"面板变高"只是多看见几行，上缘一个像素都不动。
     */
    let topPitch = topPitchOf({ scrollTopPx, rowHeightPx });
    /**
     * **手势期间**的临时可滚范围（秒）。0 = 没有扩展。
     *
     * 【为什么它与 lengthSec 分开】`lengthSec` 是**文档**：它一变，滚动条的 thumb
     * 长度就变。手势只是想把"能滚多远"临时推远，不该让用户看到总长度在拖动时抖动。
     */
    let gestureScrollSec = 0;
    let widthPx = 1;
    let heightPx = 1;
    let frameId = 0;
    let phase = "idle";
    /** 这一次写入的缩放（只有显式提交缩放时才有值；见 `MidiFrame.committedPxPerSec`）。 */
    let commitPxPerSec: number | undefined;
    /** 这一次写入的原因。 */
    let commitReason: MidiViewportReason | undefined;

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

    const viewportOf = (): MidiViewport => {
        // 文档宽只由长度决定：手势永远改不到它。
        const documentWidthPx = midiContentWidthPx(pxPerSec, lengthSec);
        // 可滚上限由 max(文档长度, 手势扩展) 决定。
        const effectiveLengthSec = Math.max(lengthSec, gestureScrollSec);
        const range = midiScrollRange(pxPerSec, effectiveLengthSec, widthPx);
        return {
            pxPerSec,
            scrollLeftPx,
            scrollTopPx,
            documentWidthPx,
            contentWidthPx: range.maxScrollLeft,
            paddedContentWidthPx: range.paddedContentWidth,
            rowHeightPx,
            viewportWidthPx: Math.max(1, widthPx),
            viewportHeightPx: Math.max(1, heightPx),
        };
    };

    const read = (): MidiFrame => {
        const view = viewportOf();
        return {
            ...view,
            topPitch,
            widthPx: view.viewportWidthPx,
            heightPx: view.viewportHeightPx,
            dpr: readDpr(),
            frameId,
            ...(commitPxPerSec != null ? { committedPxPerSec: commitPxPerSec } : {}),
            ...(commitReason != null ? { reason: commitReason } : {}),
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
            ...(frame.committedPxPerSec != null
                ? { committedPxPerSec: frame.committedPxPerSec }
                : {}),
            ...(frame.reason != null ? { reason: frame.reason } : {}),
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
     * 写**内容盒**（spacer 的宽高）：它决定原生 scroller 的可滚范围。
     *
     * 【为什么单独成函数】它曾经只活在 `writePosition` 里，而 `writePosition` 只被
     * `commit` 调用。于是打开面板后到第一次提交（第一次缩放 / 滚动）之前，spacer
     * 没有任何尺寸：`scrollHeight === clientHeight`，浏览器认为容器不可滚。
     * 所有依赖原生滚动范围的路径（触控板惯性、scrollIntoView、首次 scrollTop 写入）
     * 因此静默失效 —— 而本应用用的是**自绘**滚动条（它走 commit），所以手工验收
     * 看不出来。
     *
     * 调用点有四个，缺一不可：`attach`（挂上 spacer 的那一刻）、`setSize`（视口高变了）、
     * `setLengthSec`（内容宽变了）、`commit`（缩放变了）。
     */
    const writeContentBox = () => {
        if (!spacer) return;
        const view = viewportOf();
        // 内容**外层**宽：原生滚动范围要能覆盖到"内容末端贴左缘"那个位置。
        spacer.style.width = view.paddedContentWidthPx + "px";
        spacer.style.height = Math.max(0, contentHeightPx(view) - view.viewportHeightPx) + "px";
    };

    /**
     * 写入位置：**滚动位置 → 镜像基准 → live**。
     *
     * 不写内容盒（见 `writeContentBox`）、不通知、不重绘 —— 那是 `commit` 的事。
     */
    const writePosition = (left: number, top: number) => {
        const view = viewportOf();
        // 上限读**当前**可滚范围（手势期间可能比文档更远）。
        const nextLeft = clampScrollLeftToPx(view.contentWidthPx, left);
        const nextTop = clampScrollTopPx(view, top);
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
        // 位置一落地就刷新竖向真值：之后任何一次高度变化都从它重算，而不是从像素。
        topPitch = topPitchOf({ scrollTopPx, rowHeightPx });
    };

    /**
     * **唯一**的视口写入：改缩放（可选）→ 写位置 → 通知 → 同步重绘。
     *
     * 【为什么缩放与位置必须在这一次调用里一起落地】缩放会改变内容宽度，而位置是
     * 按**新**宽度算出来的。分两次写就会有一帧"新缩放 + 旧位置"（或反之），那正是
     * 用户看到的"缩放时画面先跳一下再被纠正"。
     *
     * 【为什么这里是同步 `paint()` 而不是 `requestFrame()`】调用方（事务的 layout
     * effect）已经保证此刻 React 侧的刻度几何刚刚提交完毕；再等一帧就会让内核的
     * 绘制落后于 DOM 一帧，混合帧重新出现。
     */
    const commit = (target: MidiViewportCommit): MidiFrame => {
        const previousPxPerSec = pxPerSec;
        if (target.pxPerSec != null) {
            /*
             * 下限与规划层**同一个**（`midiMinPxPerSec`）。若这里用绝对下限，规划出来
             * 的 0.4px/s 会被抬到 1px/s —— React 侧提交的是前者、内核写的是后者，
             * 同一帧里两套缩放（混合帧）。
             */
            pxPerSec = clampPxPerSec(target.pxPerSec, midiMinPxPerSec(lengthSec, widthPx));
        }
        if (target.rowHeightPx != null) rowHeightPx = clampRowHeightPx(target.rowHeightPx);
        if (
            import.meta.env.DEV &&
            target.reason === "scroll" &&
            Math.abs(pxPerSec - previousPxPerSec) > 1e-9
        ) {
            // 纯滚动提交**不许**改缩放：那会绕过事务（React 侧的刻度几何不会跟着变），
            // 也就是 I1 的直接违反。dev 下当场炸掉，比在生产里看混合帧便宜得多。
            throw new Error("midi viewport: a scroll commit must not change the horizontal scale");
        }
        commitReason = target.reason;
        commitPxPerSec = target.pxPerSec != null ? pxPerSec : undefined;
        writeContentBox();
        writePosition(target.scrollLeftPx, target.scrollTopPx);
        frameId += 1;
        notify();
        paint();
        // 【一次性】只标注**这一次**写入产生的那一帧；下一次纯滚动不该继承它。
        commitPxPerSec = undefined;
        commitReason = undefined;
        return read();
    };
    return {
        attach(parts) {
            scroller = parts.scroller;
            spacer = parts.spacer;
            // 挂上 spacer 的这一刻就要有尺寸，否则要等第一次 commit。
            writeContentBox();
        },

        read,

        commit,

        setLengthSec(next) {
            lengthSec = Number.isFinite(next) && next > 0 ? next : 1;
            writeContentBox();
            const maxLeft = viewportOf().contentWidthPx;
            if (scrollLeftPx > maxLeft) {
                commit({ scrollLeftPx: maxLeft, scrollTopPx, reason: "resize" });
                return;
            }
            notify();
            requestFrame();
        },

        setGestureScrollExtentSec(sec) {
            const next = Number.isFinite(sec) && sec > 0 ? sec : 0;
            if (next === gestureScrollSec) return;
            gestureScrollSec = next;
            // 可滚范围变了 ⇒ 内容盒（spacer）必须跟着变，否则原生滚动范围挡在前面。
            writeContentBox();
            const maxLeft = viewportOf().contentWidthPx;
            if (scrollLeftPx > maxLeft) {
                commit({ scrollLeftPx: maxLeft, scrollTopPx, reason: "resize" });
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
            writeContentBox();
            const maxLeft = viewportOf().contentWidthPx;
            /*
             * 【高度变化只改"看见多少"，不改"上缘在哪"】按 `topPitch` 重算 scrollTop：
             * 面板变高 ⇒ 下面多露出几行；变矮 ⇒ 少露几行。上缘音高一个像素都不动。
             * 旧实现拿旧的 `scrollTopPx` 去夹 —— 那一夹没有任何理由，却正是
             * 用户看到的"改高度就上下漂"。
             */
            const nextTop = scrollTopForTopPitch(topPitch, rowHeightPx, h);
            if (scrollLeftPx > maxLeft || Math.abs(nextTop - scrollTopPx) >= 0.5) {
                commit({
                    scrollLeftPx: Math.min(scrollLeftPx, maxLeft),
                    scrollTopPx: nextTop,
                    reason: "resize",
                });
                return;
            }
            notify();
            requestFrame();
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
            topPitch = topPitchOf({ scrollTopPx, rowHeightPx });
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
            // 会话恢复同样是一次**缩放 + 位置**的原子写入：分成两次会先画一帧旧缩放。
            commit({
                pxPerSec: state.pxPerSec,
                rowHeightPx: state.rowHeightPx,
                scrollLeftPx: state.scrollLeftPx,
                scrollTopPx: state.scrollTopPx,
                reason: "restore",
            });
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
