/**
 * MIDI 音符编辑器的**视口接线**：视口内核、传输、读数、重绘信号、源域读取器。
 *
 * # 为什么这一组单独成文件
 *
 * 视口是"唯一活真值"（`MidiViewportKernel`），它**不经过 React**：滚动与缩放只改
 * ref 并 `requestFrame()`，内核把同一帧里的所有请求合并成一次 `paintNow`。因此
 * 与它相关的接线全部是"注册 / 订阅 / 延迟绑定"，与面板的数据层没有任何交集：
 *
 * - 视口就绪之前就要能调用的两个命令 → `earlyViewportRef`（`requestFrame` / `centerOnPitch`）；
 * - 物化要把"此刻的视口"种给新绑定 → `captureViewportForDraftRef`；
 * - 缩放锚点要读"播放头此刻在源域的哪一秒" → `latePlayheadSourceRef`；
 * - 滚动 / 缩放 / 手势请求的帧 → 一次 `repaint`；
 * - 视口回写会话缓存（100ms 节流）。
 *
 * # 三条延迟绑定都是同一条做法
 *
 * 先给一个恒定读取器，视口（或传输）就绪后把实现填进去。这样"谁先声明谁赢"
 * 就不再是答案 —— 环被显式断开了。
 */

import React from "react";

import { useAppStore } from "../../../app/hooks";
import type { ClipInfo } from "../../../features/session/sessionTypes";
import { isModifierActive, selectKeybinding } from "../../../features/keybindings/keybindingsSlice";
import {
    projectToSourceInClip,
    type ClipConsumption,
    type SourceAtProject,
} from "../../../features/timeline/clipConsumption";
import type { MidiExpressionEvent } from "../../../features/midiEditor/types";
import { useMidiViewportState } from "./useMidiViewportState";
import { useMidiReadout } from "./useMidiReadout";
import { useMidiTransport } from "./useMidiTransport";
import type { MidiWheelBindings } from "./midiWheelMatrix";
import {
    readMidiSession,
    writeMidiSession,
    type MidiEditorSessionViewport,
} from "./midiEditorSessionCache";
import {
    setSourceBypassed,
    subscribeSourceBypass,
} from "../../../features/midiEditor/sourceBypass";
import type { AppDispatch } from "../../../app/store";
import type { MidiEditorSettings } from "../../../features/midiEditor/settings";
import type {
    TimelineSnapSettings,
    TimeUnit,
    TimeUnitChoice,
} from "../../../features/session/sessionTypes";
import type { MidiEditorDerived } from "./useMidiEditorDerived";

/** `useMidiEditorViewportWiring` 的输入。 */
export interface MidiEditorViewportWiringArgs {
    readonly clip: ClipInfo | null;
    /**
     * 这条 take 怎么被片段消费（**唯一**换算器）；草稿态是草稿自己的消费描述。
     *
     * 【为什么由模型传进来，而不是这里再解析一次】"一个模型一个消费描述"：模型已经
     * 从 `itemTarget` 得到它，视口/传输/播放头再各自 `resolveClipConsumptionFromClip`
     * 就等于同一份事实有三个副本 —— 而其中任何一个副本都可能在片段变化的那一帧
     * 落后一帧。
     */
    readonly consumption: ClipConsumption | null;
    readonly rootRef: React.RefObject<HTMLDivElement | null>;
    readonly bindingKey: string;
    /** 派生层：画布长度、编辑用 BPM / 拍号 / 网格 / 速度表。 */
    readonly derived: MidiEditorDerived;
    readonly primaryTimeUnit: TimeUnit;
    readonly secondaryTimeUnit: TimeUnitChoice;
    readonly rulerLabelSpacingPx: number;
    /** 时间轴吸附设置（只读 `gridMinSpacingPx`）。 */
    readonly timelineSnap: TimelineSnapSettings;
    /** 面板设置（只读摇摆参数）。 */
    readonly midiSettings: MidiEditorSettings;
    readonly wheelBindings: MidiWheelBindings;
    /** 上一次离开时的视口（见 `midiEditorSessionCache`）。 */
    readonly cachedSession: ReturnType<typeof readMidiSession>;
    readonly playheadZoomEnabled: boolean;
    readonly dispatch: AppDispatch;
    readonly store: ReturnType<typeof useAppStore>;
    readonly repaint: () => void;
    readonly requestFrame: () => void;
    readonly showParamValuePopup: boolean;
    readonly expressionEvents: readonly MidiExpressionEvent[];
    readonly kbSourceBypass: ReturnType<typeof selectKeybinding>;
    /** 视口就绪之前就要能调用的两个命令（见 `earlyViewportRef`）。 */
    readonly earlyViewportRef: {
        current: { requestFrame: () => void; centerOnPitch: (pitch: number) => void } | null;
    };
    /** 物化要把"此刻的视口"种给新绑定。 */
    readonly captureViewportForDraftRef: { current: (() => MidiEditorSessionViewport) | null };
}
function useMidiEditorViewportWiring(args: MidiEditorViewportWiringArgs) {
    const {
        clip,
        consumption,
        rootRef,
        bindingKey,
        primaryTimeUnit,
        secondaryTimeUnit,
        rulerLabelSpacingPx,
        timelineSnap,
        midiSettings,
        wheelBindings,
        cachedSession,
        playheadZoomEnabled,
        dispatch,
        store,
        repaint,
        requestFrame,
        showParamValuePopup,
        expressionEvents,
        kbSourceBypass,
        earlyViewportRef,
        captureViewportForDraftRef,
    } = args;
    const { canvasLengthSec, editorBpm, editorBeatsPerBar, grid, editorTempoMap } = args.derived;

    /**
     * 缩放锚点要读"播放头此刻在源域的哪一秒"。
     *
     * 【为什么是一个延迟绑定的 ref】播放头位置来自传输层，而传输层依赖视口
     * （它要 `scrollToPx`）。同一个环已经用 `earlyViewportRef` 破过一次，
     * 这里用同一条做法：先给一个恒定的读取器，就绪后把实现填进去。
     */
    const latePlayheadSourceRef = React.useRef<() => number | null>(() => null);
    const readPlayheadSourceSecForZoom = React.useCallback(
        () => latePlayheadSourceRef.current(),
        [],
    );

    const viewportApi = useMidiViewportState({
        playheadZoomEnabled,
        readPlayheadSourceSec: readPlayheadSourceSecForZoom,
        rootRef,
        lengthSec: canvasLengthSec,
        primaryUnit: primaryTimeUnit,
        secondaryUnit: secondaryTimeUnit,
        bpm: editorBpm,
        beatsPerBar: editorBeatsPerBar,
        grid,
        minLabelSpacingPx: rulerLabelSpacingPx,
        minGridSpacingPx: timelineSnap.gridMinSpacingPx,
        swingPercent: midiSettings.swingEnabled ? midiSettings.swingPercent : 0,
        tempoMap: editorTempoMap,
        wheelBindings,
        initialViewport: cachedSession?.viewport ?? null,
        restoreKey: bindingKey,
    });
    const { readViewport, subscribe } = viewportApi;

    /**
     * 视口 API 的**最新值**（命令式访问用）。
     *
     * 【为什么不能把 `viewportApi` 放进 effect 的依赖】它每次渲染都返回一个新的
     * 对象字面量（成员都是稳定的 useCallback，但袋子本身每次都是新的）。写进依赖
     * 等于“每次渲染都变”，effect 会因此每渲染后重跑、各自 setState、再渲染 ——
     * 浏览器里报 Maximum update depth exceeded。
     */
    const viewportRef = React.useRef(viewportApi);
    viewportRef.current = viewportApi;
    /*
     * 填上"视口就绪之前就要能调用"的两个命令（见 `earlyViewportRef`）。
     *
     * 【为什么在渲染期赋值】与 `viewportRef.current = viewportApi` 同一条：这里写的是
     * 一个 ref，不触发渲染；而任何事件（选区请求帧 / 首次打开中置音高）都发生在
     * 本次提交之后，读到的必然是最新视口。
     */
    earlyViewportRef.current = {
        requestFrame: () => viewportApi.kernel.requestFrame(),
        centerOnPitch: viewportApi.centerOnPitch,
    };
    // 物化要把"此刻的视口"种给新绑定（见会话层的 captureViewport）。
    captureViewportForDraftRef.current = () => viewportApi.captureViewport();

    /*
     * 传输层（播放头镜像 / 定位 / 标尺拖动）单独成 hook，见 `useMidiTransport`。
     *
     * 【为什么在视口之后】定位会顺带滚动视口（`locateClipStart`），需要
     * `viewportRef`；而视口 API 在模型顶部就绪。
     */
    const transport = useMidiTransport({
        clip,
        draftConsumption: consumption != null && clip == null ? consumption : null,
        dispatch,
        store,
        readViewport,
        subscribeViewport: viewportApi.subscribe,
        viewportRef,
    });
    const { playheadSecRef, seekToSource, locateClipStart, seekClipEdge, onRulerPointerDown } =
        transport;

    /*
     * 读数层（四类读数、一个开关）。见 `useMidiReadout` 的头注。
     *
     * 容器 rect 取**面板根节点**：指针气泡与轴列气泡都在面板坐标系里定位，因此同一个
     * 节点既能服务卷帘、琴键，也能服务 lane（lane 在滚动容器之外）。
     */
    const readout = useMidiReadout({
        enabled: showParamValuePopup,
        getContainerRect: () => rootRef.current?.getBoundingClientRect() ?? null,
    });

    /*
     * 视口变化（滚动 / 缩放 / 手势请求的帧）都要重绘画布。
     *
     * 【为什么注册成内核图层】滚动与框选都只改 ref 并 `requestFrame()`：内核把同一帧里
     * 的所有请求合并成一次 `paintNow`，这里再转成一次画布重绘。若仍然用
     * `subscribe(repaint)` + 每个 move 直接 `repaint()`，120Hz 指针就会画出 120 帧
     * 谁也看不到的中间态。
     */
    React.useEffect(
        () => viewportApi.kernel.subscribeFrame({ name: "midi-panel", paint: () => repaint() }),
        [repaint, viewportApi.kernel],
    );

    /*
     * 诊断出口（**只在 DEV 构建里存在**）：`window.__hfsMidiViewport`。
     *
     * 【为什么需要它】卷帘是自绘的：缩放与滚动只活在内核里，DOM 上只有两个
     * `data-midi-*` 读数，**没有任何写入口**。于是"把视口放回一个已知状态"
     * （浏览器验收在用例之间复位世界）只能靠"滚轮转几圈、再猜滚到哪" ——
     * 那是在量运气，不是量产品。
     *
     * 【为什么是这三个方法，而不是一个万能 setter】它们与面板自己的三条入口
     * 一一对应：`apply` 就是会话恢复（`applyViewport`）用的那一条事务，
     * `centerPitch` 就是首次打开中置音高的那一条，`read` 就是内核每帧读的那份
     * 帧。**没有第二套实现**，因此经它写入的视口与用户操作写出的完全同源。
     *
     * 【为什么挂在 effect 里】写入发生在提交之后，且卸载时删掉 —— 与时间轴的
     * `window.__hfsKernel` 同一条纪律。
     */
    React.useEffect(() => {
        if (!import.meta.env.DEV || typeof window === "undefined") return;
        const hook = {
            read: () => viewportRef.current.kernel.read(),
            apply: (state: MidiEditorSessionViewport) => viewportRef.current.applyViewport(state),
            centerPitch: (pitch: number) => viewportRef.current.centerOnPitch(pitch),
        };
        const target = window as unknown as { __hfsMidiViewport?: typeof hook };
        target.__hfsMidiViewport = hook;
        return () => {
            if (target.__hfsMidiViewport === hook) delete target.__hfsMidiViewport;
        };
    }, []);

    /*
     * 视口回写会话缓存（100ms 节流）。
     *
     * 【为什么不 setState】视口是“用户离开时停在哪”的意图，不是渲染输入；写缓存
     * 不触发任何渲染。节流让连续滚动只写最后一次。
     */
    React.useEffect(() => {
        if (!bindingKey) return;
        let handle: number | null = null;
        const flush = () => {
            handle = null;
            writeMidiSession(bindingKey, { viewport: viewportRef.current.captureViewport() });
        };
        const unsubscribe = subscribe(() => {
            if (handle != null) return;
            handle = window.setTimeout(flush, 100);
        });
        return () => {
            unsubscribe();
            if (handle != null) window.clearTimeout(handle);
            flush();
        };
    }, [bindingKey, subscribe]);

    /*
     * 控制器事件的**同步镜像**。
     *
     * 【为什么由模型持有】命令层（先建立）与控制器手势层（后建立）都要读它；
     * 让模型持有这份镜像，两层就都只依赖一个 ref，不必互相等待。
     */
    const expressionEventsRef = React.useRef<readonly MidiExpressionEvent[]>(expressionEvents);
    expressionEventsRef.current = expressionEvents;

    /*
     * 来源 A/B 旁通（M-18）的键盘通道。
     *
     * 【为什么挂在 window 捕获阶段】Shift 可能按在画布上、也可能按在工具条上；
     * 捕获阶段能保证"按下那一刻"就切到旁通态，而不是等焦点所在元素先处理完。
     * 失焦时强制复位：切窗后 keyup 收不到，否则旁通会永久卡住。
     */
    React.useEffect(() => {
        const sync = (event: KeyboardEvent) =>
            setSourceBypassed(isModifierActive(kbSourceBypass, event));
        const clear = () => setSourceBypassed(false);
        window.addEventListener("keydown", sync, true);
        window.addEventListener("keyup", sync, true);
        window.addEventListener("blur", clear);
        return () => {
            window.removeEventListener("keydown", sync, true);
            window.removeEventListener("keyup", sync, true);
            window.removeEventListener("blur", clear);
            clear();
        };
    }, [kbSourceBypass]);
    // 旁通态一变就重画：画布读的是模块原子，不经过 React。
    React.useEffect(() => subscribeSourceBypass(requestFrame), [requestFrame]);

    /**
     * 播放头在**源域**的位置（`null` = 这条 take 此刻不在响）。
     *
     * 【为什么是 `projectToSourceInClip` 而不是 `projectToSource`】后者对任何工程秒
     * 都有答案（非 Loop 线性外延、Loop 取模）。用它画线，播放头在片段**之前**会被
     * 画成片段内部的某个位置、在片段**之后**会被画成内容末尾之外 —— 用户看到的是
     * "时间轴上根本没播这条 take，卷帘里的光标却在循环动"。
     *
     * 四个可见元素（标尺线、标尺箭头、控制器行线、画布叠加层）共用这一个答案：
     * `null` 就 `display:none`。
     *
     * 【为什么放在这里】它要读 `playheadSecRef`，而播放头归传输层管；传输层又要
     * 读视口。三者在这一份文件里首尾相接，别的层只读答案。
     */
    const readPlayheadPlacement = React.useCallback(
        (projectSec: number = playheadSecRef.current): SourceAtProject | null =>
            consumption ? projectToSourceInClip(consumption, projectSec) : null,
        [consumption, playheadSecRef],
    );
    const readPlayheadSourceSec = React.useCallback(
        (projectSec?: number) => readPlayheadPlacement(projectSec)?.sourceSec ?? null,
        [readPlayheadPlacement],
    );
    // 缩放锚点（见 `readPlayheadSourceSecForZoom`）：此刻起读到的就是真实播放头。
    latePlayheadSourceRef.current = readPlayheadSourceSec;

    return {
        viewportApi,
        viewportRef,
        readViewport,
        subscribe,
        playheadSecRef,
        seekToSource,
        locateClipStart,
        seekClipEdge,
        onRulerPointerDown,
        readout,
        readPlayheadPlacement,
        readPlayheadSourceSec,
        readPlayheadSourceSecForZoom,
        expressionEventsRef,
    };
}

/** `useMidiEditorViewportWiring` 的返回类型（扁平模型与交互层的输入之一）。 */
export type MidiEditorViewportWiringResult = ReturnType<typeof useMidiEditorViewportWiring>;

export { useMidiEditorViewportWiring };
