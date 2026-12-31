// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { clearAnnouncements, currentAnnouncements } from "../../../../a11y/announcerStore";
import { I18nProvider } from "../../../../i18n/I18nProvider";
import { ParamBlockSeamA11y, type ParamBlockSeamA11yItem } from "./ParamBlockSeamA11y";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    localStorage.setItem("hifishifter.locale", "en-US");
    clearAnnouncements();
    host = document.createElement("div");
    document.body.appendChild(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

const item: ParamBlockSeamA11yItem = {
    key: "a@200",
    leftId: "a",
    rightId: "b",
    leftLabel: "60",
    rightLabel: "62",
    halfWidthSec: 0.01,
    leftFrames: 40,
    rightFrames: 80,
    framePeriodMs: 5,
};

async function render(items: readonly ParamBlockSeamA11yItem[], onSetHalfWidth = vi.fn()) {
    await act(async () => {
        root.render(
            <I18nProvider>
                <ParamBlockSeamA11y items={items} onSetHalfWidth={onSetHalfWidth} />
            </I18nProvider>,
        );
    });
    return onSetHalfWidth;
}

describe("ParamBlockSeamA11y", () => {
    it("exposes each seam as a keyboard slider with localized bounds and value text", async () => {
        await render([item]);
        const slider = host.querySelector<HTMLElement>('[role="slider"]')!;
        expect(slider.getAttribute("aria-valuemin")).toBe("0");
        expect(slider.getAttribute("aria-valuemax")).toBe("100");
        expect(slider.getAttribute("aria-valuenow")).toBe("2");
        expect(slider.getAttribute("aria-valuetext")).toBe("Transition 20 ms (each side 10 ms)");
        expect(slider.getAttribute("aria-label")).toContain("60");
        expect(slider.getAttribute("aria-label")).toContain("62");
    });

    it("ArrowRight / Shift+ArrowRight / Home / End adjust by whole frames and announce", async () => {
        const onSetHalfWidth = await render([item]);
        const slider = host.querySelector<HTMLElement>('[role="slider"]')!;
        await act(async () => {
            slider.dispatchEvent(
                new KeyboardEvent("keydown", {
                    key: "ArrowRight",
                    bubbles: true,
                    cancelable: true,
                }),
            );
        });
        expect(onSetHalfWidth).toHaveBeenLastCalledWith(item, 3);
        expect(currentAnnouncements().at(-1)?.message).toBe("Transition 30 ms (each side 15 ms)");
        await act(async () => {
            slider.dispatchEvent(
                new KeyboardEvent("keydown", {
                    key: "ArrowRight",
                    shiftKey: true,
                    bubbles: true,
                    cancelable: true,
                }),
            );
        });
        expect(onSetHalfWidth).toHaveBeenLastCalledWith(item, 12);
        await act(async () => {
            slider.dispatchEvent(
                new KeyboardEvent("keydown", { key: "Home", bubbles: true, cancelable: true }),
            );
        });
        expect(onSetHalfWidth).toHaveBeenLastCalledWith(item, 0);
        await act(async () => {
            slider.dispatchEvent(
                new KeyboardEvent("keydown", { key: "End", bubbles: true, cancelable: true }),
            );
        });
        expect(onSetHalfWidth).toHaveBeenLastCalledWith(item, 20);
        expect(currentAnnouncements().length).toBeGreaterThan(0);
    });

    it("renders nothing when there are no seams", async () => {
        await render([]);
        expect(host.textContent).toBe("");
    });
});
