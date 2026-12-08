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
 * # “没有位置”只能写成 display:none（I27 / I301）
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
import type { ClipConsumption, SourceAtProject } from "../../../features/timeline/clipConsumption";
import { applyLapBadgeDom, applyPlayheadDom, planMidiPlayhead } from "./midiPlayheadPlacement";
import type { MidiPlayheadCanvasHandle } from "./MidiPlayheadOverlay";
import type { MidiViewport } from "./midiViewport";

export const MidiPlayheadDriver = React.memo(function MidiPlayheadDriver({
    visualPlayheadSecRef,
    readPlayheadPlacement,
    readViewport,
    subscribeViewport,
    autoScrollTo,
    overlayRef,
    rulerLineRef,
    rulerHeadRef,
    laneLineRef,
    lapBadgeRef,
    consumption,
}: {
    visualPlayheadSecRef: React.MutableRefObject<number>;
    /**
     * 工程域秒 → 源域**位置**；这条 take 此刻不在响时返回 `null`。
     *
     * 【为什么不是 `projectToSource`】后者对任何工程秒都有答案（非 Loop 线性外延、
     * Loop 取模）。用它画线，播放头在片段之外时会被画成片段内部的某个位置 ——
     * 用户看到的就是"时间轴上根本没播这条 take，卷帘里的光标却在循环动"。
     */
    readPlayheadPlacement: (projectSec?: number) => SourceAtProject | null;
    readViewport: () => MidiViewport;
    subscribeViewport: (listener: () => void) => () => void;
    autoScrollTo: (sec: number, mode: AutoScrollMode) => void;
    overlayRef: React.RefObject<MidiPlayheadCanvasHandle | null>;
    rulerLineRef: React.RefObject<HTMLDivElement | null>;
    rulerHeadRef: React.RefObject<HTMLDivElement | null>;
    /** 控制器行里的播放头竖线（与卷帘同一条线的 DOM 版本）。 */
    laneLineRef?: React.RefObject<HTMLDivElement | null>;
    /** 圈号徽标（"第 3 / 4 圈"）；只在 Loop 片段上出现。 */
    lapBadgeRef?: React.RefObject<HTMLSpanElement | null>;
    /**
     * 这条 take 怎么被片段消费；`null` = 没有片段（草稿态）。
     *
     * 【现在它只回答一件事：这条 take 播几遍】落点本身已经由
     * `readPlayheadPlacement` 回答（窗口之外是 `null`，不是"外延到很远"），
     * 因此自动滚屏不再需要第二个判据。圈数来自 `consumption.laps`。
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
            const placement = readPlayheadPlacement(projectSec);
            const sourceSec = placement?.sourceSec ?? null;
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
            applyLapBadgeDom(
                lapBadgeRef?.current ?? null,
                place,
                placement?.lap ?? null,
                consumption?.laps ?? 1,
            );
        },
        [
            consumption,
            lapBadgeRef,
            laneLineRef,
            overlayRef,
            readPlayheadPlacement,
            readViewport,
            rulerHeadRef,
            rulerLineRef,
        ],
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
                /*
                 * 自动滚屏的秒域必须是**源域**，而且只在"这条 take 真的在响"时跟随：
                 * `readPlayheadPlacement` 在窗口之外返回 `null`，于是"跟随"与"画线"
                 * 是同一个判据 —— 不会出现"线没了、视口还在被拖走"。
                 */
                const placement = readPlayheadPlacement(visualPlayheadSec);
                if (placement) autoScrollTo(placement.sourceSec, transport.autoScrollMode);
            }
        },
        [
            autoScrollTo,
            readPlayheadPlacement,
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
