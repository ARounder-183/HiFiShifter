/**
 * MIDI 标尺的**连续拖动 seek**。
 *
 * # 为什么需要
 *
 * 此前标尺只有 `mousedown` 一次 seek：按住拖 200px，播放头停在按下的位置不动。
 * 想定位到片段中段只能"点一下、看一眼、再点一下"。
 *
 * # 为什么不另写一套语义
 *
 * 时间轴与参数编辑器的标尺已经有一套成熟实现：`planSeekGesture` 决定"按下 /
 * 拖动 / 松手"在播放态与非播放态各自写不写播放头、写乐观值还是提交后端。MIDI
 * 复用它，而不是重新发明一遍"播放中要不要闪回"。
 *
 * # 三件必须一起做的事
 *
 * 1. **rAF 合帧**：mousemove 每秒可到 120 次，每次两个 dispatch 会与绘制抢帧；
 * 2. **视口重放**：拖动期间滚轮 / 缩放改变视口后，落点必须按最后指针重算，
 *    否则光标与指针脱开（与时间轴同一条理由）；
 * 3. **失焦收尾**：切窗时 mouseup 不送达，必须摘监听且**不提交**最后坐标。
 */
import { planSeekGesture } from "../timeline/kernel/interaction/seekGesture";
import { registerDragAbort } from "../../../utils/gestureFocusGuard";
import type { ClipInfo } from "../../../features/session/sessionTypes";
import type { ClipConsumption } from "../../../features/timeline/clipConsumption";
import { resolveMidiSourceSeek } from "./midiSeekTarget";
import { createRulerDragAutoScroll } from "../shared/rulerDragAutoScroll";
import { DRAG_EDGE_SCROLL_MAX_SPEED_PX_PER_SEC } from "../timeline/kernel/input/dragAutoScroll";

/**
 * 指针客户端 X → **源域**秒。
 *
 * 与 `TimeRuler` 的 `timeAtPointerX` 同一个公式：滚动量取**实时**值（内核真值），
 * 不是 React 量化的 256px 锚点 —— 否则落点会稳定偏一个残差。
 */
export function midiRulerSourceSecAt(args: {
    readonly clientX: number;
    readonly boundsLeft: number;
    readonly scrollLeftPx: number;
    readonly pxPerSec: number;
}): number {
    const pps = Number.isFinite(args.pxPerSec) && args.pxPerSec > 1e-9 ? args.pxPerSec : 1e-9;
    return (args.clientX - args.boundsLeft + args.scrollLeftPx) / pps;
}

export interface MidiRulerSeekArgs {
    readonly clientX: number;
    /** 按下时的 clientY（拖拽阈值用；缺省 0）。 */
    readonly clientY?: number;
    /** 标尺宿主元素（按下时捕获；拖动期间量它的 rect）。 */
    readonly ruler: HTMLElement;
    readonly clip: ClipInfo | null;
    /** 草稿片段的消费描述（没有绑定片段时用，见 `resolveMidiSourceSeek`）。 */
    readonly draftConsumption: ClipConsumption | null;
    /** 播放态的**实时**判定（store，不是滞后的镜像）。 */
    readonly isPlaying: () => boolean;
    /**
     * 播放头此刻的**工程域**秒（实时）。
     *
     * 【为什么标尺需要它】Loop 片段里同一段内容响 N 次，而"点这一下该落在第几圈"
     * 只有知道播放头在哪一圈才能回答。旧实现没有传它，于是标尺永远落第 1 圈、
     * 卷帘空白永远保留当前圈 —— **同一句话在两个入口两个答案**。
     */
    readonly readPlayheadSec: () => number;
    readonly readViewport: () => { readonly scrollLeftPx: number; readonly pxPerSec: number };
    /** 写播放头：true = 同时提交后端 seek。 */
    readonly applyPlayhead: (projectSec: number, commit: boolean) => void;
    readonly subscribeViewport: (listener: () => void) => () => void;
    /** 水平滚动增量（CSS px）：标尺拖拽的边缘自动滚屏落点（走视口内核）。 */
    readonly scrollBy: (deltaLeftPx: number) => void;
    /** 当前可滚上限（视口 `contentWidthPx`），供边缘滚屏轴判断还能不能滚。 */
    readonly readMaxScrollLeft: () => number;
}

/**
 * 启动一次标尺拖动。
 *
 * 返回一个"结束"函数：调用它等同于一次 pointerup（测试与命令式收尾用）。
 */
export function startMidiRulerSeek(args: MidiRulerSeekArgs): (commitRelease?: boolean) => void {
    const isPlayingNow = () => Boolean(args.isPlaying());
    let lastClientX = args.clientX;
    let pendingClientX: number | null = null;
    let frame: number | null = null;
    let disposed = false;

    const resolveAt = (clientX: number): number | null => {
        const rect = args.ruler.getBoundingClientRect();
        const view = args.readViewport();
        const sourceSec = midiRulerSourceSecAt({
            clientX,
            boundsLeft: rect.left,
            scrollLeftPx: view.scrollLeftPx,
            pxPerSec: view.pxPerSec,
        });
        return resolveMidiSourceSeek({
            sourceSec,
            clip: args.clip,
            draftConsumption: args.draftConsumption,
            playheadSec: args.readPlayheadSec(),
        });
    };

    /*
     * 落点**不是**永远有答案：标尺上的 x 对应一个源域秒，而那个秒可能落在这条
     * 片段的播放窗口之外 —— 那里没有位置。此时不写播放头（光标留在原处），
     * 但指针位置照常推进：下一次移动可能进入窗口，那一下就应当生效。
     */
    const write = (clientX: number, commit: boolean) => {
        const target = resolveAt(clientX);
        if (target == null) return;
        args.applyPlayhead(target, commit);
    };

    const cancelFrame = () => {
        if (frame == null) return;
        cancelAnimationFrame(frame);
        frame = null;
        pendingClientX = null;
    };

    const flush = () => {
        frame = null;
        const clientX = pendingClientX;
        pendingClientX = null;
        if (clientX == null || disposed) return;
        if (planSeekGesture("move", isPlayingNow()).playhead === "preview") {
            write(clientX, false);
        }
    };

    const queue = (clientX: number) => {
        lastClientX = clientX;
        pendingClientX = clientX;
        if (frame != null) return;
        frame = requestAnimationFrame(flush);
    };

    // 标尺拖拽的水平边缘自动滚屏：与内核 seek 手势同一套规则（只滚水平轴、越过
    // 拖拽阈值才启动、每帧按同一指针位置重放落点，见共享装配的说明）。
    const autoScroll = createRulerDragAutoScroll({
        getBounds: () => {
            const rect = args.ruler.getBoundingClientRect();
            return { left: rect.left, right: rect.right };
        },
        getScrollLeft: () => args.readViewport().scrollLeftPx,
        setScrollLeft: (next) => {
            const current = args.readViewport().scrollLeftPx;
            if (next !== current) args.scrollBy(next - current);
        },
        getMaxScrollLeft: () => args.readMaxScrollLeft(),
        maxSpeedPxPerSec: DRAG_EDGE_SCROLL_MAX_SPEED_PX_PER_SEC,
        onScrolled: (clientX) => queue(clientX),
    });
    autoScroll.down(args.clientX, args.clientY ?? 0);

    // ── 按下 ───────────────────────────────────────────────────────
    /*
     * 【为什么这里不登记吸附手势】拖动标尺**不吸附任何东西**（I30）。旧实现登记了
     * `beginSnapGesture("midi")`，于是拖标尺时工具条的吸附按钮翻灰 —— 一个"正在
     * 吸附"的视觉承诺，而这次拖动一个格点都不会吸。
     */
    if (planSeekGesture("press", isPlayingNow()).playhead === "commit") {
        write(args.clientX, true);
    }

    const unsubscribeViewport = args.subscribeViewport(() => {
        // 视口变了（滚轮 / 缩放 / 自动滚动）：按最后指针位置重放。
        queue(lastClientX);
    });

    const onMove = (event: MouseEvent) => {
        queue(event.clientX);
        autoScroll.move(event.clientX, event.clientY);
    };

    const finish = (commitRelease: boolean) => {
        if (disposed) return;
        disposed = true;
        cancelFrame();
        autoScroll.stop();
        unsubscribeAbort();
        unsubscribeViewport();
        window.removeEventListener("mousemove", onMove, true);
        window.removeEventListener("mouseup", onUp, true);
        window.removeEventListener("mouseleave", onLeave, true);
        if (commitRelease && planSeekGesture("release", isPlayingNow()).playhead === "commit") {
            write(lastClientX, true);
        }
    };

    const onUp = (event: MouseEvent) => {
        lastClientX = event.clientX;
        finish(true);
    };

    /**
     * 只认「指针离开**标尺本身**」的 mouseleave。
     *
     * `mouseleave` 不冒泡，但捕获阶段的 window 监听器会收到**任意子元素**的
     * 离开事件（刻度 / 播放头等）。把它们当成松手，拖动刚离开起手标签就结束，
     * 播放头停在半路。
     */
    const onLeave = (event: MouseEvent) => {
        if (event.target !== args.ruler) return;
        onUp(event);
    };

    const unsubscribeAbort = registerDragAbort(() => finish(false));

    window.addEventListener("mousemove", onMove, true);
    window.addEventListener("mouseup", onUp, true);
    window.addEventListener("mouseleave", onLeave, true);

    return (commitRelease = true) => finish(commitRelease);
}
