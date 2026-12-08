/**
 * 卷帘的**自绘滚动条**：每帧同步 thumb + 注册拖拽 / 翻页。
 *
 * # 为什么从 `MidiEditorArea` 拆出来
 *
 * 这两件事都是**命令式**的：它们只碰 DOM、只订阅内核帧，一行 React state 都不写。
 * 与它们相邻的 JSX 每一行都在描述布局 —— 混在一份文件里时，读布局的人要跳过
 * 一百五十行滚动条算术，改滚动条的人又要担心自己动到了某个 ref。
 *
 * # 同步为什么每帧
 *
 * 滚动期间 thumb 必须跟着 live 走；用 React state 会让整块面板每帧重渲染
 * （工具条、菜单、对话框全在树上）。而几何来自 `renderKernel/scrollbars`，
 * 行为来自 `shared/domScrollbar` —— 这里只负责"把两者接上"。
 */
import React from "react";

import { AXIS_W } from "../pianoRoll/constants";
import { attachDomScrollbar, syncDomScrollbar } from "../shared/domScrollbar";
import { midiScrollbarGeometry } from "./midiScrollbar";
import { maxScrollTopPx } from "./midiViewport";
import type { MidiEditorViewportApi } from "./useMidiViewportState";

export function useMidiAreaScrollbars(viewportApi: MidiEditorViewportApi): void {
    const kernel = viewportApi.kernel;

    React.useEffect(() => {
        const sync = () => {
            const frame = kernel.read();
            const scroller = viewportApi.scrollerRef.current;
            if (scroller) {
                // 调试出口：**内核时钟**（不是 React 的镜像值）。
                scroller.dataset.midiPxPerSec = String(frame.pxPerSec);
                scroller.dataset.midiRowHeight = String(frame.rowHeightPx);
                scroller.dataset.midiScrollLeft = String(frame.scrollLeftPx);
                scroller.dataset.midiScrollTop = String(frame.scrollTopPx);
                scroller.dataset.midiTopPitch = String(frame.topPitch);
            }
            const hTrack = viewportApi.hScrollbarTrackRef.current;
            const vTrack = viewportApi.vScrollbarTrackRef.current;
            const hThumb = viewportApi.hScrollbarThumbRef.current;
            const vThumb = viewportApi.vScrollbarThumbRef.current;
            if (hThumb) {
                syncDomScrollbar({
                    axis: "x",
                    track: hTrack,
                    thumb: hThumb,
                    insetPx: AXIS_W,
                    geometry: midiScrollbarGeometry(frame, "x"),
                });
            }
            if (vThumb) {
                syncDomScrollbar({
                    axis: "y",
                    track: vTrack,
                    thumb: vThumb,
                    geometry: midiScrollbarGeometry(frame, "y"),
                });
            }
        };
        sync();
        return kernel.subscribe(sync);
    }, [
        kernel,
        viewportApi.hScrollbarThumbRef,
        viewportApi.hScrollbarTrackRef,
        viewportApi.scrollerRef,
        viewportApi.vScrollbarThumbRef,
        viewportApi.vScrollbarTrackRef,
    ]);

    /*
     * 滚动条交互：thumb 拖拽 + 轨道翻页。
     *
     * 旧实现只写 thumb 的 width/height/transform，从未注册 `pointerdown` ——
     * 这就是用户报告的"滚动条拖不动"。
     */
    React.useEffect(() => {
        const disposers: Array<() => void> = [];
        const hTrack = viewportApi.hScrollbarTrackRef.current;
        const hThumb = viewportApi.hScrollbarThumbRef.current;
        if (hTrack && hThumb) {
            disposers.push(
                attachDomScrollbar({
                    axis: "x",
                    track: hTrack,
                    thumb: hThumb,
                    insetPx: AXIS_W,
                    getGeometry: () => midiScrollbarGeometry(kernel.read(), "x"),
                    getScroll: () => kernel.read().scrollLeftPx,
                    getViewportSize: () => kernel.read().viewportWidthPx,
                    /*
                     * 水平滚动上限 = **文档宽**（不是可滚上限）。
                     *
                     * 手势期间可滚上限会比文档更远（见 extendContentTo）；若这里读它，
                     * 拖拽 thumb 的换算比例会在手势中变化 —— 同一个像素位移对应不同
                     * 的秒数，拖起来"忽快忽慢"。
                     */
                    getMaxScroll: () => kernel.read().documentWidthPx,
                    setScroll: (next) =>
                        kernel.commit({
                            scrollLeftPx: next,
                            scrollTopPx: kernel.read().scrollTopPx,
                            reason: "scroll",
                        }),
                }),
            );
        }
        const vTrack = viewportApi.vScrollbarTrackRef.current;
        const vThumb = viewportApi.vScrollbarThumbRef.current;
        if (vTrack && vThumb) {
            disposers.push(
                attachDomScrollbar({
                    axis: "y",
                    track: vTrack,
                    thumb: vThumb,
                    getGeometry: () => midiScrollbarGeometry(kernel.read(), "y"),
                    getScroll: () => kernel.read().scrollTopPx,
                    getViewportSize: () => kernel.read().viewportHeightPx,
                    getMaxScroll: () => maxScrollTopPx(kernel.read()),
                    setScroll: (next) =>
                        kernel.commit({
                            scrollLeftPx: kernel.read().scrollLeftPx,
                            scrollTopPx: next,
                            reason: "scroll",
                        }),
                }),
            );
        }
        return () => {
            for (const dispose of disposers) dispose();
        };
    }, [
        kernel,
        viewportApi.hScrollbarThumbRef,
        viewportApi.hScrollbarTrackRef,
        viewportApi.vScrollbarThumbRef,
        viewportApi.vScrollbarTrackRef,
    ]);
}
