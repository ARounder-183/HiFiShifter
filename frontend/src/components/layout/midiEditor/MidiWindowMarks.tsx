/**
 * 标尺上的窗口记号（1–2 条 6px 竖刻）。
 *
 * # 为什么是命令式定位
 *
 * 记号的位置是**视口事实**（缩放 / 横向滚动 / 宽度），而视口不进 React 渲染路径
 * （33Hz 传输轮询会让整块面板每帧重渲染）。与内容长度手柄、播放头同一套做法：
 * 订阅视口内核，逐帧写 `transform`。
 *
 * # 为什么不压暗画布
 *
 * 压暗在说"这块不属于你"。而 take 里那一段内容**真实存在、也真的可以编辑** ——
 * 它只是不被这条片段播放。否定它的所有权是错的；标出两个端点是够的。
 */
import React from "react";

import { secToX } from "./midiViewport";
import type { MidiRollModel } from "./midiModelFacades";
import { midiWindowMarks, type MidiWindowMarkKind } from "./midiWindowMarkPlan";

/** 记号的宽度（CSS 像素）：3px 太细看不见，8px 会被误读成可拖的手柄。 */
const MARK_WIDTH_PX = 2;
/** 记号的高度：只占标尺顶部一小条，不干扰刻度与指针交互。 */
const MARK_HEIGHT_PX = 6;

export function MidiWindowMarks({ roll }: { roll: MidiRollModel }) {
    const { itemTarget, viewportApi } = roll;
    const { t } = roll;
    const kernel = viewportApi.kernel;
    const passStartRef = React.useRef<HTMLDivElement | null>(null);
    const wrapRef = React.useRef<HTMLDivElement | null>(null);

    const consumption = itemTarget.kind === "take" ? itemTarget.consumption : null;

    const sync = React.useCallback(() => {
        const view = kernel.read();
        const present = new Map<MidiWindowMarkKind, number>();
        if (consumption) {
            for (const mark of midiWindowMarks(consumption)) present.set(mark.kind, mark.sec);
        }
        const targets: Array<[MidiWindowMarkKind, HTMLDivElement | null]> = [
            ["passStart", passStartRef.current],
            ["wrap", wrapRef.current],
        ];
        for (const [kind, element] of targets) {
            if (!element) continue;
            const sec = present.get(kind);
            if (sec == null) {
                element.style.visibility = "hidden";
                continue;
            }
            const x = secToX(view, sec);
            element.style.transform = "translate3d(" + String(x) + "px, 0, 0)";
            element.style.visibility =
                x >= -MARK_WIDTH_PX && x <= view.viewportWidthPx + MARK_WIDTH_PX
                    ? "visible"
                    : "hidden";
        }
    }, [consumption, kernel]);

    React.useEffect(() => {
        sync();
        return kernel.subscribe(sync);
    }, [kernel, sync]);

    const common: React.CSSProperties = {
        left: 0,
        width: MARK_WIDTH_PX,
        height: MARK_HEIGHT_PX,
        visibility: "hidden",
        pointerEvents: "none",
    };

    return (
        <>
            <div
                ref={passStartRef}
                aria-hidden
                data-hs-midi-window-mark="passStart"
                data-tooltip={t("midi_window_pass_start")}
                className="absolute top-0 z-20 rounded-b-sm bg-(--qt-subtle-3)"
                style={common}
            />
            <div
                ref={wrapRef}
                aria-hidden
                data-hs-midi-window-mark="wrap"
                data-tooltip={t("midi_window_wrap")}
                className="absolute top-0 z-20 rounded-b-sm bg-(--qt-snap-clip)"
                style={common}
            />
        </>
    );
}
