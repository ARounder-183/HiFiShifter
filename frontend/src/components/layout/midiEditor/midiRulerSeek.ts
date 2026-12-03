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
import { clearSnapHighlights, SNAP_HIGHLIGHT_GROUP } from "../../../utils/snapHighlight";
import { beginSnapGesture, endSnapGesture } from "../../../utils/timelineSnapping";
import { registerDragAbort } from "../../../utils/gestureFocusGuard";
import type { ClipInfo } from "../../../features/session/sessionTypes";
import type { MidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import { resolveMidiSourceSeek } from "./midiSeekTarget";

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
    /** 标尺宿主元素（按下时捕获；拖动期间量它的 rect）。 */
    readonly ruler: HTMLElement;
    readonly clip: ClipInfo | null;
    /** 草稿片段的工程域起点（没有绑定片段时用，见 `resolveMidiSourceSeek`）。 */
    readonly draftStartSec: number;
    /** 音乐网格（I18）：标尺落点与卷帘网格必须同一份。 */
    readonly grid: MidiMusicalGrid;
    readonly snapEnabled: boolean;
    /** 按下那一刻的"免吸附"状态（用户配置的绑定，不是写死的 Shift）。 */
    readonly noSnapAtPress: boolean;
    /** 拖动中按事件现算"免吸附"（用户随时可以按下 / 松开修饰键）。 */
    readonly noSnapAt: (event: MouseEvent) => boolean;
    /** 播放态的**实时**判定（store，不是滞后的镜像）。 */
    readonly isPlaying: () => boolean;
    readonly readViewport: () => { readonly scrollLeftPx: number; readonly pxPerSec: number };
    /** 写播放头：true = 同时提交后端 seek。 */
    readonly applyPlayhead: (projectSec: number, commit: boolean) => void;
    readonly subscribeViewport: (listener: () => void) => () => void;
}

/**
 * 启动一次标尺拖动。
 *
 * 返回一个"结束"函数：调用它等同于一次 pointerup（测试与命令式收尾用）。
 */
export function startMidiRulerSeek(args: MidiRulerSeekArgs): () => void {
    const isPlayingNow = () => Boolean(args.isPlaying());
    let noSnap = args.noSnapAtPress;
    let lastClientX = args.clientX;
    let pendingClientX: number | null = null;
    let frame: number | null = null;
    let disposed = false;

    const resolveAt = (clientX: number): number => {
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
            draftStartSec: args.draftStartSec,
            snapEnabled: args.snapEnabled,
            grid: args.grid,
            noSnap,
        });
    };

    /*
     * 落点永远有答案（钳到片段两端，见 `resolveMidiSourceSeek`）：标尺上
     * 任何一点都对应一个合法的工程位置，所以这里不再有"映射不出来就不动"的分支。
     */
    const write = (clientX: number, commit: boolean) => {
        args.applyPlayhead(resolveAt(clientX), commit);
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

    // ── 按下 ───────────────────────────────────────────────────────
    /*
     * 标尺拖动也是一次"吸附感知的手势"：拖动期间按住免吸附键，吸附按钮必须翻灰。
     * 登记在 "midi" 名下（I24），与卷帘手势共用同一个主人 —— 它们不会同时发生，
     * 深度也不会互相抵消。
     */
    beginSnapGesture("midi");
    if (planSeekGesture("press", isPlayingNow()).playhead === "commit") {
        write(args.clientX, true);
    }

    const unsubscribeViewport = args.subscribeViewport(() => {
        // 视口变了（滚轮 / 缩放 / 自动滚动）：按最后指针位置重放。
        queue(lastClientX);
    });

    const onMove = (event: MouseEvent) => {
        noSnap = args.noSnapAt(event);
        queue(event.clientX);
    };

    const finish = (commitRelease: boolean) => {
        if (disposed) return;
        disposed = true;
        endSnapGesture("midi");
        cancelFrame();
        unsubscribeAbort();
        unsubscribeViewport();
        window.removeEventListener("mousemove", onMove, true);
        window.removeEventListener("mouseup", onUp, true);
        window.removeEventListener("mouseleave", onUp, true);
        if (commitRelease && planSeekGesture("release", isPlayingNow()).playhead === "commit") {
            write(lastClientX, true);
        }
        // 拖动中间帧可能发布过吸附高亮：不清会冻结在画面上。
        clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
    };

    const onUp = (event: MouseEvent) => {
        lastClientX = event.clientX;
        finish(true);
    };

    const unsubscribeAbort = registerDragAbort(() => finish(false));

    window.addEventListener("mousemove", onMove, true);
    window.addEventListener("mouseup", onUp, true);
    window.addEventListener("mouseleave", onUp, true);

    return () => finish(true);
}
