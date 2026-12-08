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
 * 标尺线是 DOM、卷帘线是 canvas，两者都从 `planMidiPlayhead` 取落点，
 * 并且都在**这一帧**重写。任何一处偷懒（例如标尺只在 React 提交时更新）都会让
 * 两条线分离 —— 那是用户能一眼看出来的缺陷。
 *
 * # “没有位置”只能写成 display:none（I27）
 *
 * 源域播放头可以是 `null`（播放头在片段之外）。旧实现在 null 分支里只藏了 lane
 * 线就 `return`，标尺线与箭头保留**上一次**的像素 —— 于是滚动、缩放之后那条线
 * 不跟视口动，用户看到的是一条“贴着屏幕不走的红线”。而 `positionFromProps === false`
 * 时元素连 `left` 都没有（静态位置 0），冷启动第一帧同样在标尺最左缘留半条线。
 *
 * 现在三个 DOM 元素与画布共用 `planMidiPlayhead` 这一个判据：不可见 ⇒
 * `display: none`，可见 ⇒ 先 `display: ""` 再写 `left`。挂载时补一次 layout
 * effect —— 订阅只保证“下一次视口帧”，不保证“现在”。
 */

import React from "react";
import { shallowEqual } from "react-redux";

import { useAppSelector } from "../../../app/hooks";
import { isTransportAdvancing } from "../../../features/session/selectors/transport";
import { useVisualPlayhead } from "../../../hooks/useVisualPlayhead";
import { readDevicePixelRatio } from "../../../utils/devicePixelLine";
import type { AutoScrollMode } from "../../../utils/autoFollowScroll";
import { projectToSource, type ClipConsumption } from "../../../features/timeline/clipConsumption";
import { applyPlayheadDom, planMidiPlayhead } from "./midiPlayheadPlacement";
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
    consumption,
}: {
    visualPlayheadSecRef: React.MutableRefObject<number>;
    /** 工程域秒 → 源域秒；省略时读 store 镜像（视口重绘路径）。 */
    readPlayheadSourceSec: (projectSec?: number) => number | null;
    readViewport: () => MidiViewport;
    subscribeViewport: (listener: () => void) => () => void;
    autoScrollTo: (sec: number, mode: AutoScrollMode) => void;
    overlayRef: React.RefObject<MidiPlayheadCanvasHandle | null>;
    rulerLineRef: React.RefObject<HTMLDivElement | null>;
    rulerHeadRef: React.RefObject<HTMLDivElement | null>;
    /** 控制器行里的播放头竖线（与卷帘同一条线的 DOM 版本）。 */
    laneLineRef?: React.RefObject<HTMLDivElement | null>;
    /**
     * 这条 take 怎么被片段消费；`null` = 草稿态（源域即工程域，恒跟随）。
     *
     * 【为什么自动滚屏需要它】落点不再钳制（I202），于是播放头跑到工程里很远的
     * 地方时，"它对应的 take 位置"也会跑到很远 —— 而那一段 take 根本不在这条
     * 片段的播放范围里。自动滚屏跟随它会把卷帘钉死在最右缘。
     *
     * 【为什么只影响滚屏，不影响画线】线画在哪儿是**换算**的答案（线性外延，
     * 用户点 6 秒就该画在 6 秒）；跟随不跟随是**意图**的答案（"我要一直看见
     * 播放头"只在播放头真的在播这条 take 时才成立）。
     */
    consumption?: ClipConsumption | null;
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

    /** 把当前视觉播放头写进标尺线、lane 线与叠加层（同一帧、同一个判据）。 */
    const sync = React.useCallback(
        (projectSec?: number) => {
            const sourceSec = readPlayheadSourceSec(projectSec);
            const view = readViewport();
            overlayRef.current?.draw(sourceSec);
            const place = planMidiPlayhead({
                sourceSec,
                pxPerSec: view.pxPerSec,
                scrollLeftPx: view.scrollLeftPx,
                viewportWidthPx: view.viewportWidthPx,
                dpr: readDevicePixelRatio(),
            });
            applyPlayheadDom(rulerLineRef.current, place);
            applyPlayheadDom(rulerHeadRef.current, place);
            applyPlayheadDom(laneLineRef?.current ?? null, place);
        },
        [laneLineRef, overlayRef, readPlayheadSourceSec, readViewport, rulerHeadRef, rulerLineRef],
    );

    // 滚动 / 缩放 / 尺寸变化：同一帧重写位置，保证标尺线不落后于内容。
    // 依赖只写稳定的 useCallback 成员（不要传整个 viewportApi —— 它每次渲染都是新对象）。
    React.useEffect(() => subscribeViewport(sync), [subscribeViewport, sync]);

    /*
     * 挂载首帧：订阅只保证“下一次”视口帧，不保证“现在”。
     *
     * 没有这一条，从打开面板到第一次滚动之间，三个元素的 display 是 CSS 默认值
     * 而 left 从未被写过 —— 标尺最左缘的一条红线加半个箭头，就是冷启动残影。
     * 用 layout effect 而不是 passive effect：它必须在浏览器绘制**之前**跑完，
     * 否则用户能看见那一帧。
     */
    React.useLayoutEffect(() => {
        sync();
    }, [sync]);

    const onFrame = React.useCallback(
        (visualPlayheadSec: number) => {
            // 用共享视觉时钟的 60fps 值，而不是 33Hz store 镜像：
            // 否则标尺线/画布和自动滚屏都会按采样步进，播放时可见抖动。
            sync(visualPlayheadSec);
            if (transport.autoScrollEnabled && transport.isPlaying) {
                const sourceSec = readPlayheadSourceSec(visualPlayheadSec);
                /*
                 * 自动滚屏的秒域必须是**源域**：工程播放头映射不进片段时不滚。
                 * "映射不进片段"现在的判据是 `inClip`（不是"映射为 null"）——
                 * 换算已经全域有值，只有"在不在播放范围里"才是另一件事。
                 */
                const inClip =
                    consumption == null ||
                    projectToSource(consumption, visualPlayheadSec)?.inClip === true;
                if (sourceSec != null && inClip) {
                    autoScrollTo(sourceSec, transport.autoScrollMode);
                }
            }
        },
        [
            autoScrollTo,
            consumption,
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
