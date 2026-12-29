/**
 * MIDI 面板的**传输层**：播放头镜像、定位命令、标尺拖动。
 *
 * # 为什么单独成 hook
 *
 * 这三件事共享同一条约束：**播放头不进 React 渲染路径**。33Hz 的传输轮询会让整块
 * 面板（数十个 hook + 三块 canvas + 上百条 SVG）每帧重渲染，因此模型只持有一个
 * `playheadSecRef` 镜像，需要当前值的命令从 ref 现读。
 *
 * 把它们从 3800 行的面板模型里分出来之后，"谁在读播放头、谁在写播放头"变成一份
 * 可以单独读的代码；面板模型只剩装配。
 *
 * # 与视图层的关系
 *
 * 定位会顺带滚动视口（`locateClipStart`），但**不**持有视口状态：视口真值在
 * `MidiViewportKernel`，这里只调用它的命令式 API。
 */
import React from "react";

import type { AppDispatch, RootState } from "../../../app/store";
import { seekPlayhead, setPlayheadSec } from "../../../features/session/sessionSlice";
import type { ClipInfo } from "../../../features/session/sessionTypes";
import type { MidiEditorViewportApi } from "./useMidiViewportState";
import { startMidiRulerSeek } from "./midiRulerSeek";
import { resolveMidiSourceSeek } from "./midiSeekTarget";
import {
    resolveClipConsumptionFromClip,
    type ClipConsumption,
} from "../../../features/timeline/clipConsumption";

export interface MidiTransportArgs {
    readonly clip: ClipInfo | null;
    /**
     * 草稿片段的消费描述（空编辑器）；`null` = 已绑定真实片段。
     *
     * 【为什么是一份消费描述而不是一个起点】草稿是"未来的片段"：它既有起点，也有
     * 长度。只传起点，窗口就没有右边界，"点标尺能跳到草稿之外"会重新出现 ——
     * 而那里同样没有位置。起点由模型在"进入草稿态"那一刻冻结（见
     * `draftStartSecRef`），否则"点标尺 → 播放头动 → 原点跟着动 → 再点又动"
     * 会形成反馈。
     */
    readonly draftConsumption: ClipConsumption | null;
    readonly dispatch: AppDispatch;
    readonly store: { getState: () => RootState; subscribe: (listener: () => void) => () => void };
    readonly readViewport: MidiEditorViewportApi["readViewport"];
    readonly subscribeViewport: MidiEditorViewportApi["subscribe"];
    readonly viewportRef: React.MutableRefObject<MidiEditorViewportApi>;
}

export interface MidiTransportApi {
    /** 播放头的**同步镜像**（不进渲染路径）。 */
    readonly playheadSecRef: React.MutableRefObject<number>;
    /**
     * 源域秒 → 工程域，并移动播放头。
     *
     * 【为什么没有第二个参数】导航不吸附（I30）。旧签名带一个 `noSnap`，于是
     * "这一次定位要不要吸"变成每个调用点各自回答的问题 —— 而答案永远是"不吸"。
     */
    readonly seekToSource: (sourceSec: number) => void;
    readonly locateClipStart: () => void;
    readonly seekClipEdge: (edge: "start" | "end") => void;
    /** 标尺按下：启动一次连续拖动（见 midiRulerSeek）。 */
    readonly onRulerPointerDown: (sec: number, event: React.MouseEvent<HTMLDivElement>) => void;
}

export function useMidiTransport(args: MidiTransportArgs): MidiTransportApi {
    const {
        clip,
        dispatch,
        store,
        draftConsumption,
        readViewport,
        subscribeViewport,
        viewportRef,
    } = args;

    /*
     * 播放头**不进 React 渲染路径**。
     *
     * 【为什么】33Hz 的传输轮询会让整块面板每帧重渲染。需要当前值的命令（分割 /
     * 粘贴锚点 / 菜单可用性）从 ref 里现读 —— 事件触发时读到的就是最新值。
     */
    const playheadSecRef = React.useRef(0);
    React.useEffect(() => {
        playheadSecRef.current = store.getState().session.playheadSec;
        return store.subscribe(() => {
            playheadSecRef.current = store.getState().session.playheadSec;
        });
    }, [store]);

    /** 标尺拖动的 disposer：卸载或再次按下时必须释放 window 监听器。 */
    const rulerSeekDisposeRef = React.useRef<((commitRelease?: boolean) => void) | null>(null);
    React.useEffect(
        () => () => {
            // 卸载不是一次有效松手：只清理监听器，不补写最后位置。
            rulerSeekDisposeRef.current?.(false);
            rulerSeekDisposeRef.current = null;
        },
        [],
    );

    /**
     * 把播放头移到**源域**的某个位置。
     *
     * 四条纪律：**不吸附**（导航没有落点，I30）；源域 → 工程域只走
     * `resolveMidiSourceSeek`；**窗口之外不跳**（那里没有位置，I300）；
     * 传入当前播放头是"保留当前圈"的前提（Loop 片段里同一段内容会响 N 次，
     * 光标不该因为点了一下就跳回第 1 圈）。
     */
    const seekToSource = React.useCallback(
        (sourceSec: number) => {
            const project = resolveMidiSourceSeek({
                sourceSec,
                clip,
                draftConsumption,
                playheadSec: playheadSecRef.current,
            });
            if (project == null) return;
            dispatch(setPlayheadSec(project));
            void dispatch(seekPlayhead(project));
        },
        [clip, dispatch, draftConsumption],
    );

    /**
     * 定位到片段头：播放头到工程起点，视口滚到**源域窗口起点**。
     *
     * 【为什么不是滚到 0】`sourceStartSec = 2` 的裁剪片段上，滚到源 0 会让
     * 片段头留在视口右侧 2 秒处 —— 用户按了"定位到片段头"，看到的却是一片空白
     * 加一条偏在右边的边界线。时间轴的 `locateClipStart` 也是滚到片段自己的起点。
     */
    const locateClipStart = React.useCallback(() => {
        if (!clip) return;
        dispatch(setPlayheadSec(clip.startSec));
        void dispatch(seekPlayhead(clip.startSec));
        viewportRef.current.scrollToSec(resolveClipConsumptionFromClip(clip).passStartSec);
    }, [clip, dispatch, viewportRef]);

    const seekClipEdge = React.useCallback(
        (edge: "start" | "end") => {
            if (!clip) return;
            const target = edge === "start" ? clip.startSec : clip.startSec + clip.lengthSec;
            dispatch(setPlayheadSec(target));
            void dispatch(seekPlayhead(target));
            if (edge === "start") {
                viewportRef.current.scrollToSec(resolveClipConsumptionFromClip(clip).passStartSec);
            }
        },
        [clip, dispatch, viewportRef],
    );

    /**
     * 标尺按下：**一次按下 + 连续拖动**。
     *
     * 阶段策略（`planSeekGesture`）、rAF 合帧、视口重放、失焦取消全部在
     * `midiRulerSeek` 里 —— 与时间轴 / 参数编辑器的标尺同一套语义。
     */
    const onRulerPointerDown = React.useCallback(
        (_sec: number, event: React.MouseEvent<HTMLDivElement>) => {
            if (event.button !== 0) return;
            const ruler = event.currentTarget as HTMLDivElement;
            // 上一次拖动若未正常松手，先释放它的监听器，避免两套 mousemove 竞争。
            rulerSeekDisposeRef.current?.(false);
            rulerSeekDisposeRef.current = startMidiRulerSeek({
                clientX: event.clientX,
                clientY: event.clientY,
                ruler,
                clip,
                draftConsumption,
                // 播放态必须读 store 的实时值：镜像要等一次 effect 提交才更新。
                isPlaying: () => Boolean(store.getState().session.runtime.isPlaying),
                readViewport,
                // 标尺与卷帘空白必须给出同一个答案：同一句话不能有两个圈号。
                readPlayheadSec: () => playheadSecRef.current,
                applyPlayhead: (projectSec, commit) => {
                    dispatch(setPlayheadSec(projectSec));
                    if (commit) void dispatch(seekPlayhead(projectSec));
                },
                subscribeViewport,
                scrollBy: (deltaLeftPx) => viewportRef.current.scrollBy(deltaLeftPx, 0),
                readMaxScrollLeft: () => readViewport().contentWidthPx,
            });
        },
        [clip, dispatch, draftConsumption, readViewport, viewportRef, store, subscribeViewport],
    );

    return React.useMemo<MidiTransportApi>(
        () => ({
            playheadSecRef,
            seekToSource,
            locateClipStart,
            seekClipEdge,
            onRulerPointerDown,
        }),
        [locateClipStart, onRulerPointerDown, seekClipEdge, seekToSource],
    );
}
