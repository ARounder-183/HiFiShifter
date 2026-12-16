// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { MidiMarqueeOverlay } from "./MidiMarqueeOverlay";
import type { MidiMarquee } from "./midiGestureState";
import type { MidiViewport } from "./midiViewport";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const view: MidiViewport = {
    pxPerSec: 100,
    scrollLeftPx: 0,
    scrollTopPx: 0,
    documentWidthPx: 1000,
    contentWidthPx: 1000,
    paddedContentWidthPx: 1200,
    rowHeightPx: 10,
    viewportWidthPx: 400,
    viewportHeightPx: 200,
};

let host: HTMLDivElement;
let root: Root;
let marquee: MidiMarquee | null = null;

beforeEach(() => {
    localStorage.setItem("hifishifter.locale", "en-US");
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});
afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

async function mount(mode: MidiMarquee["mode"]) {
    marquee = {
        anchor: { sec: 1, pitch: 60 },
        current: { sec: 2, pitch: 64 },
        mode,
        hits: null,
        effective: new Set(),
    };
    await act(async () => {
        root.render(
            <I18nProvider>
                <MidiMarqueeOverlay
                    marqueeRef={{ current: marquee }}
                    readViewport={() => view}
                    subscribePaint={() => () => undefined}
                />
            </I18nProvider>,
        );
    });
    return host.querySelector<HTMLElement>(".hs-marquee-box")!;
}

describe("MidiMarqueeOverlay", () => {
    it("普通模式：矩形就是锚点与当前点的投影", async () => {
        const box = await mount("normal");
        expect(box.style.left).toBe("100px");
        expect(box.style.width).toBe("100px");
        expect(box.style.height).toBe("40px");
        expect(box.dataset.mode).toBe("normal");
    });

    it("水平模式：左右边保留，纵向铺满视口", async () => {
        const box = await mount("horizontal");
        expect(box.style.top).toBe("0px");
        expect(box.style.height).toBe("200px");
        expect(box.style.width).toBe("100px");
    });

    it("竖直模式：上下边保留，横向铺满视口", async () => {
        const box = await mount("vertical");
        expect(box.style.left).toBe("0px");
        expect(box.style.width).toBe("400px");
        expect(box.style.height).toBe("40px");
    });

    it("共用 hs-marquee-box 与时间轴同一套符号 badge（不出现文本）", async () => {
        const horizontal = await mount("horizontal");
        expect(horizontal.className).toContain("hs-marquee-box");
        expect(horizontal.querySelector(".hs-marquee-box__badge")?.textContent).toBe("↔");
        expect(horizontal.textContent).toBe("↔");

        const vertical = await mount("vertical");
        expect(vertical.querySelector(".hs-marquee-box__badge")?.textContent).toBe("↕");

        const normal = await mount("normal");
        expect(normal.querySelector(".hs-marquee-box__badge")?.textContent).toBe("");
        expect(normal.textContent).toBe("");
    });

    it("没有框选时不显示", async () => {
        marquee = null;
        await act(async () => {
            root.render(
                <I18nProvider>
                    <MidiMarqueeOverlay
                        marqueeRef={{ current: null }}
                        readViewport={() => view}
                        subscribePaint={() => () => undefined}
                    />
                </I18nProvider>,
            );
        });
        const box = host.querySelector<HTMLElement>(".hs-marquee-box");
        expect(box?.style.display).toBe("none");
    });
});
