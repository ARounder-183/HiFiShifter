/**
 * 标尺上的**播放范围带**：这条片段播 take 的哪一段、播几遍。
 *
 * # 为什么是"带"而不是"两个记号"
 *
 * 上一轮用两条 2px 竖刻标出"取用起点"与"回绕点"。两个点解释的是**端点**，
 * 而用户的问题从来不是"端点在哪"，是"**这一段会不会播**"：
 *
 * - 看不见窗口的**宽度**；
 * - 窗口之外的音符与窗口之内**完全同色**；
 * - Loop 片段播了 4.5 圈，界面上没有任何地方写着"4.5 圈"。
 *
 * 范围带回答的是"这一整段会被播"，右端的 `×N` 回答"播几遍"。两个端点仍然画，
 * 但它们是**端帽**（6px 高），不是记号本身。
 *
 * # 为什么是只读的
 *
 * 它不拖、不改片段长度。想改片段长度去时间轴拖片段边缘；想改内容长度拖内容长度
 * 手柄。范围带只是**描述**，不是第二个世界 —— 也不做循环重复绘制
 * （`G-NO-LOOP-TILING` 继续有效）。
 *
 * # 为什么是命令式定位
 *
 * 位置是**视口事实**（缩放 / 横向滚动 / 宽度），而视口不进 React 渲染路径。
 * 与内容长度手柄、播放头同一套做法：订阅视口内核，逐帧写 `transform` / `width`。
 * 每帧只写两个属性，不读布局。
 */
import React from "react";

import { secToX } from "./midiViewport";
import type { MidiRollModel } from "./midiModelFacades";
import { planMidiPlayWindow } from "./midiPlayWindow";

/** 范围带的高度（CSS px）：2px 是"一条注记"，再高就会被误读成可拖的手柄。 */
const BAND_HEIGHT_PX = 2;
/** 端帽高度：比带子高，端点才看得见；但仍远低于刻度文字。 */
const CAP_HEIGHT_PX = 6;
/** 端帽 / 带子宽度的视口外容差（CSS px）。 */
const SLACK_PX = 2;

export function MidiPlayWindowBand({ roll }: { roll: MidiRollModel }) {
    const { itemTarget, takeLengthSec, viewportApi, tVars } = roll;
    const kernel = viewportApi.kernel;
    const bandRef = React.useRef<HTMLDivElement | null>(null);
    const startCapRef = React.useRef<HTMLDivElement | null>(null);
    const endCapRef = React.useRef<HTMLDivElement | null>(null);
    const labelRef = React.useRef<HTMLSpanElement | null>(null);

    /*
     * 规划只在"片段 / 内容长度"变化时重算 —— 它不含视口。视口变化只影响
     * 三个元素的 `transform` / `width`，那是 `sync` 每帧做的事。
     */
    const plan = React.useMemo(
        () =>
            planMidiPlayWindow({
                consumption: itemTarget.consumption,
                contentLengthSec: takeLengthSec,
            }),
        [itemTarget.consumption, takeLengthSec],
    );

    const sync = React.useCallback(() => {
        const view = kernel.read();
        const width = Math.max(0, view.viewportWidthPx);
        const setHidden = (element: HTMLElement | null) => {
            if (element) element.style.display = "none";
        };
        if (!plan || !plan.showBand) {
            setHidden(bandRef.current);
            setHidden(startCapRef.current);
            setHidden(endCapRef.current);
            setHidden(labelRef.current);
            return;
        }
        const rawStart = secToX(view, plan.startSec);
        const rawEnd = secToX(view, plan.endSec);
        if (rawEnd < -SLACK_PX || rawStart > width + SLACK_PX) {
            setHidden(bandRef.current);
            setHidden(startCapRef.current);
            setHidden(endCapRef.current);
            setHidden(labelRef.current);
            return;
        }
        /*
         * 【为什么要夹到视口】带子是一个矩形，负的 `left` 会让它画到琴键列上。
         * 夹取是**裁剪**（"这一段在视口外"），不是"窗口到这里结束"。
         */
        const left = Math.max(0, Math.min(width, rawStart));
        const right = Math.max(left, Math.min(width, rawEnd));

        const band = bandRef.current;
        if (band) {
            band.style.display = "";
            band.style.transform = "translate3d(" + String(left) + "px, 0, 0)";
            band.style.width = String(right - left) + "px";
        }
        /*
         * 端帽只在"端点与内容末端不重合"时画：内容长度手柄已经画着那一条线，
         * 再叠一个端帽会让同一个位置看起来像两个东西。
         */
        const startCap = startCapRef.current;
        if (startCap) {
            const visible = plan.startSec > 1e-9 && rawStart >= -SLACK_PX && rawStart <= width;
            startCap.style.display = visible ? "" : "none";
            if (visible) {
                startCap.style.transform = "translate3d(" + String(rawStart) + "px, 0, 0)";
            }
        }
        const endCap = endCapRef.current;
        if (endCap) {
            const visible =
                Math.abs(plan.endSec - takeLengthSec) > 1e-9 &&
                rawEnd >= 0 &&
                rawEnd <= width + SLACK_PX;
            endCap.style.display = visible ? "" : "none";
            if (visible) {
                endCap.style.transform = "translate3d(" + String(rawEnd) + "px, 0, 0)";
            }
        }
        const label = labelRef.current;
        if (label) {
            if (plan.lapLabel == null) {
                label.style.display = "none";
            } else {
                label.style.display = "";
                /*
                 * 右对齐到带子末端：先平移到末端，再左移自身宽度（`translateX(-100%)`）。
                 * 两个都是平移，顺序不影响结果 —— 因此不必测量文字宽度。
                 */
                label.style.transform =
                    "translate3d(" + String(Math.max(0, right - 4)) + "px, 0, 0) translateX(-100%)";
                /*
                 * 文案走**模板键**（`tVars`）：`"×" + n` 这种拼接在别的语系里
                 * 会塌（乘号的位置、全角半角、数字格式都不一定相同）。
                 */
                label.textContent = tVars("midi_play_window_laps", { n: plan.lapLabel });
            }
        }
    }, [kernel, plan, takeLengthSec, tVars]);

    React.useEffect(() => {
        sync();
        return kernel.subscribe(sync);
    }, [kernel, sync]);

    return (
        <>
            <div
                ref={bandRef}
                aria-hidden
                data-hs-midi-play-window
                data-midi-window-start={plan ? plan.startSec : ""}
                data-midi-window-end={plan ? plan.endSec : ""}
                className="pointer-events-none absolute bottom-0 left-0 z-10 bg-(--qt-midi-window-band)"
                style={{ height: BAND_HEIGHT_PX, display: "none" }}
            />
            <div
                ref={startCapRef}
                aria-hidden
                className="pointer-events-none absolute bottom-0 left-0 z-10 bg-(--qt-midi-window-edge)"
                style={{ width: 1, height: CAP_HEIGHT_PX, display: "none" }}
            />
            <div
                ref={endCapRef}
                aria-hidden
                className="pointer-events-none absolute bottom-0 left-0 z-10 bg-(--qt-midi-window-edge)"
                style={{ width: 1, height: CAP_HEIGHT_PX, display: "none" }}
            />
            <span
                ref={labelRef}
                aria-hidden
                data-hs-midi-play-window-laps
                className="hs-type-caption pointer-events-none absolute bottom-0 left-0 z-10 whitespace-nowrap text-qt-text-muted"
                style={{ display: "none" }}
            />
        </>
    );
}
