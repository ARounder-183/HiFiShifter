/**
 * MIDI 播放头 / 自动滚屏驱动。
 *
 * # 为什么是一个返回 null 的小组件
 *
 * 面板模型的 store 选择器包含整个 session；若 `playheadSec` 也由模型订阅，
 * 33Hz 的轮询会让整块 MIDI 面板（数十个 hook、画布、菜单）每帧重渲染。
 * 把这条高频通路收进一个只返回 null 的 memo 组件之后，面板只在真正的编辑状态
 * 变化时渲染，而光标仍由共享视觉时钟逐帧驱动。
 *
 * # 为什么必须用共享视觉时钟
 *
 * 时间轴、参数编辑器与 MIDI 编辑器各跑一条 rAF 时，锚点建立时刻、回调时间戳与
 * 纠偏步长都不完全相同，光标在三个面板里会相差一帧；自动滚屏又拿其中一条时钟
 * 算滚动位置 —— 表现为“播放时光标相对滚动抽动”。`useVisualPlayhead` 的
 * 进程级共享时钟让所有消费者在同一帧拿到同一个数。
 *
 * # 标尺与画布必须同源
 *
 * 标尺线是 DOM、卷帘线是 canvas，两者都从 `playheadLineLeftViewportPx` 取左缘，
 * 并且都在**这一帧**重写。任何一处偷懒（例如标尺只在 React 提交时更新）都会让
 * 两条线分离 —— 那是用户能一眼看出来的缺陷。
 */

import React from "react";
import { shallowEqual } from "react-redux";

import { useAppSelector } from "../../../app/hooks";
import { isTransportAdvancing } from "../../../features/session/selectors/transport";
import { useVisualPlayhead } from "../../../hooks/useVisualPlayhead";
import { readDevicePixelRatio } from "../../../utils/devicePixelLine";
import { playheadLineLeftViewportPx } from "../renderKernel/timelineAxis";
import type { AutoScrollMode } from "../../../utils/autoFollowScroll";
import type { MidiPlayheadCanvasHandle } from "./MidiPlayheadOverlay";
import type { MidiViewport } from "./midiViewport";

export const MidiPlayheadDriver = React.memo(function MidiPlayheadDriver({
    visualPlayheadSecRef,
    readPlayheadSourceSec,
    readViewport,
    subscribeViewport,
    autoScrollTo,
    overlayRef,
    rulerLineRef,
    rulerHeadRef,
    laneLineRef,
}: {
    visualPlayheadSecRef: React.MutableRefObject<number>;
    readPlayheadSourceSec: () => number | null;
    readViewport: () => MidiViewport;
    subscribeViewport: (listener: () => void) => () => void;
    autoScrollTo: (sec: number, mode: AutoScrollMode) => void;
    overlayRef: React.RefObject<MidiPlayheadCanvasHandle | null>;
    rulerLineRef: React.RefObject<HTMLDivElement | null>;
    rulerHeadRef: React.RefObject<HTMLDivElement | null>;
    /** 控制器行里的播放头竖线（与卷帘同一条线的 DOM 版本）。 */
    laneLineRef?: React.RefObject<HTMLDivElement | null>;
}) {
    const transport = useAppSelector(
        (state) => ({
            playheadSec: state.session.playheadSec,
            playheadSampledAtMs: state.session.playheadSampledAtMs,
            isPlaying: state.session.runtime.isPlaying,
            positionAdvancing: state.session.runtime.positionAdvancing,
            positionAgeMs: state.session.runtime.positionAgeMs,
            transportSource: state.session.runtime.transportSource,
            playbackWaitingForRender: state.session.runtime.playbackWaitingForRender,
            autoScrollEnabled: state.session.autoScrollEnabled,
            autoScrollMode: state.session.autoScrollMode,
        }),
        shallowEqual,
    );
    const transportAdvancing = isTransportAdvancing(transport);

    /** 把当前视觉播放头写进标尺线与叠加层（同一帧、同一函数）。 */
    const sync = React.useCallback(() => {
        const sourceSec = readPlayheadSourceSec();
        overlayRef.current?.draw(sourceSec);
        const laneLine = laneLineRef?.current;
        if (sourceSec == null || !Number.isFinite(sourceSec)) {
            // 播放头不在片段内：lane 里那条线必须**消失**，而不是停在旧位置。
            if (laneLine) laneLine.style.display = "none";
            return;
        }
        const view = readViewport();
        const left = playheadLineLeftViewportPx({
            sec: sourceSec,
            pxPerSec: view.pxPerSec,
            scrollLeftPx: view.scrollLeftPx,
            dpr: readDevicePixelRatio(),
        });
        const px = `${left}px`;
        if (rulerLineRef.current) rulerLineRef.current.style.left = px;
        if (rulerHeadRef.current) rulerHeadRef.current.style.left = px;
        if (laneLine) {
            // 视口外不画（留 1px 余量，避免半条线在边缘闪）。
            laneLine.style.display = left < -2 || left > view.viewportWidthPx + 2 ? "none" : "";
            laneLine.style.left = px;
        }
    }, [laneLineRef, overlayRef, readPlayheadSourceSec, readViewport, rulerHeadRef, rulerLineRef]);

    // 滚动 / 缩放 / 尺寸变化：同一帧重写位置，保证标尺线不落后于内容。
    // 依赖只写稳定的 useCallback 成员（不要传整个 viewportApi —— 它每次渲染都是新对象）。
    React.useEffect(() => subscribeViewport(sync), [subscribeViewport, sync]);

    const onFrame = React.useCallback(
        (visualPlayheadSec: number) => {
            void visualPlayheadSec;
            sync();
            if (transport.autoScrollEnabled && transport.isPlaying) {
                const sourceSec = readPlayheadSourceSec();
                // 自动滚屏的秒域必须是**源域**：工程播放头映射不进片段时不滚。
                if (sourceSec != null) {
                    autoScrollTo(sourceSec, transport.autoScrollMode);
                }
            }
        },
        [
            autoScrollTo,
            readPlayheadSourceSec,
            sync,
            transport.autoScrollEnabled,
            transport.autoScrollMode,
            transport.isPlaying,
        ],
    );

    useVisualPlayhead({
        visualPlayheadSecRef,
        syncedPlayheadSec: transport.playheadSec,
        syncedAtMs: transport.playheadSampledAtMs,
        isTransportAdvancing: transportAdvancing,
        onFrame,
    });

    return null;
});
