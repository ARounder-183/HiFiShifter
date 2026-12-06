/**
 * MIDI 卷帘的框选矩形（DOM overlay）。
 *
 * 与时间轴共用 `.hs-marquee-box`：1px 虚线 `--qt-highlight` + 12% 填充，
 * 因此两个表面的框选视觉逐字一致。画布不再画框 —— 框是瞬态 chrome，不是内容。
 */
import React from "react";
import { useI18n } from "../../../i18n/I18nProvider";
import type { MidiMarquee } from "./midiGestureState";
import type { MidiViewport } from "./midiViewport";
import { secToX, yOfPitch } from "./midiViewport";
import { marqueeModeLabelKey } from "../../../features/selection/marqueeMode";

export function MidiMarqueeOverlay({
    marqueeRef,
    readViewport,
    subscribePaint,
}: {
    readonly marqueeRef: React.RefObject<MidiMarquee | null>;
    readonly readViewport: () => MidiViewport;
    readonly subscribePaint: (listener: () => void) => () => void;
}) {
    const { t } = useI18n();
    const boxRef = React.useRef<HTMLDivElement | null>(null);
    const badgeRef = React.useRef<HTMLDivElement | null>(null);

    React.useLayoutEffect(() => {
        const paint = () => {
            const box = boxRef.current;
            const badge = badgeRef.current;
            if (!box || !badge) return;
            const marquee = marqueeRef.current;
            if (!marquee) {
                box.style.display = "none";
                return;
            }
            const view = readViewport();
            const x0 = secToX(view, marquee.anchor.sec);
            const x1 = secToX(view, marquee.current.sec);
            const y0 = yOfPitch(view, marquee.anchor.pitch);
            const y1 = yOfPitch(view, marquee.current.pitch);
            const left = Math.min(x0, x1);
            const top = Math.min(y0, y1);
            const width = Math.abs(x1 - x0);
            const height = Math.abs(y1 - y0);
            box.dataset.mode = marquee.mode;
            badge.textContent = t(marqueeModeLabelKey(marquee.mode));
            box.style.display = "block";
            if (marquee.mode === "horizontal") {
                box.style.left = left + "px";
                box.style.top = "0px";
                box.style.width = width + "px";
                box.style.height = view.viewportHeightPx + "px";
            } else if (marquee.mode === "vertical") {
                box.style.left = "0px";
                box.style.top = top + "px";
                box.style.width = view.viewportWidthPx + "px";
                box.style.height = height + "px";
            } else {
                box.style.left = left + "px";
                box.style.top = top + "px";
                box.style.width = width + "px";
                box.style.height = height + "px";
            }
        };
        paint();
        return subscribePaint(paint);
    }, [marqueeRef, readViewport, subscribePaint, t]);

    return (
        <div className="pointer-events-none absolute inset-0 z-[15]" aria-hidden>
            <div ref={boxRef} className="hs-marquee-box" style={{ display: "none" }}>
                <div ref={badgeRef} className="hs-marquee-box__badge" />
            </div>
        </div>
    );
}
