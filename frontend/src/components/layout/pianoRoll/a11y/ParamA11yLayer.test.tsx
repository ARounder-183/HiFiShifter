// @vitest-environment jsdom
import { configureStore } from "@reduxjs/toolkit";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { Provider } from "react-redux";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import sessionReducer, { undoRemote } from "../../../../features/session/sessionSlice";
import { I18nProvider } from "../../../../i18n/I18nProvider";
import { paramsApi } from "../../../../services/api/params";
import { webApi } from "../../../../services/webviewApi";
import { resetParamUndoGroupStateForTests } from "../withParamUndoGroup";
import { ParamA11yLayer } from "./ParamA11yLayer";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    localStorage.setItem("hifishifter.locale", "en-US");
    resetParamUndoGroupStateForTests();
    vi.spyOn(paramsApi, "getParamFrames").mockResolvedValue({
        ok: true,
        edit: [60],
        orig: [60],
    } as never);
    vi.spyOn(paramsApi, "setParamFrames").mockResolvedValue({ ok: true } as never);
    vi.spyOn(webApi, "beginUndoGroup").mockResolvedValue({ ok: true } as never);
    vi.spyOn(webApi, "endUndoGroup").mockResolvedValue({ ok: true } as never);
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
    vi.restoreAllMocks();
});

async function mount() {
    const store = configureStore({ reducer: { session: sessionReducer } });
    await act(async () => {
        root.render(
            <Provider store={store}>
                <I18nProvider>
                    <ParamA11yLayer
                        params={[]}
                        editParam="pitch"
                        rootTrackId="track-1"
                        playheadSec={1}
                        formatValue={(value) => String(value)}
                        range={{ min: 24, max: 108 }}
                    />
                </I18nProvider>
            </Provider>,
        );
    });
    return store;
}

async function setInputValue(input: HTMLInputElement, value: string) {
    await act(async () => {
        const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
        setter.call(input, value);
        input.dispatchEvent(new Event("input", { bubbles: true }));
    });
}

describe("ParamA11yLayer pitch exact value", () => {
    it("enables and localizes the pitch value field when only a range is known", async () => {
        await mount();
        const input = document.getElementById("hs-a11y-param-value") as HTMLInputElement;
        expect(input).toBeTruthy();
        expect(input.disabled).toBe(false);
        const label = document.querySelector('label[for="hs-a11y-param-value"]');
        expect(label?.textContent).toContain("Pitch");
    });

    it("loads and commits the pitch value through the same parameter API", async () => {
        await mount();
        const input = document.getElementById("hs-a11y-param-value") as HTMLInputElement;
        await act(async () => input.focus());
        await act(async () => {});
        expect(paramsApi.getParamFrames).toHaveBeenCalledWith("track-1", "pitch", 200, 1, 1);

        await setInputValue(input, "61");
        await act(async () => {
            input.dispatchEvent(
                new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }),
            );
        });
        await act(async () => {});
        expect(paramsApi.setParamFrames).toHaveBeenCalledWith("track-1", "pitch", 200, [61], true, [
            true,
        ]);
    });

    it("keeps focus while the current value is loading", async () => {
        let releaseLoad!: (value: unknown) => void;
        vi.mocked(paramsApi.getParamFrames).mockImplementationOnce(
            () =>
                new Promise((resolve) => {
                    releaseLoad = resolve;
                }) as never,
        );
        await mount();
        const input = document.getElementById("hs-a11y-param-value") as HTMLInputElement;
        await act(async () => input.focus());
        expect(document.activeElement).toBe(input);
        expect(input.readOnly).toBe(true);
        await act(async () => {
            releaseLoad({ ok: true, edit: [60], orig: [60] });
        });
        expect(input.readOnly).toBe(false);
        expect(input.value).toBe("60");
    });

    it("collapses a focus bounce into one undo group and one write", async () => {
        await mount();
        const input = document.getElementById("hs-a11y-param-value") as HTMLInputElement;
        await act(async () => input.focus());
        await act(async () => {});
        await setInputValue(input, "61");

        let releaseBegin!: (value: unknown) => void;
        vi.mocked(webApi.beginUndoGroup).mockImplementationOnce(
            () =>
                new Promise((resolve) => {
                    releaseBegin = resolve;
                }) as never,
        );

        await act(async () => {
            input.blur();
        });
        await act(async () => {
            await Promise.resolve();
        });
        expect(webApi.beginUndoGroup).toHaveBeenCalledTimes(1);
        await act(async () => {
            input.focus();
            input.blur();
        });
        await act(async () => {
            releaseBegin({ ok: true });
        });
        await act(async () => {});
        await act(async () => {});
        expect(webApi.beginUndoGroup).toHaveBeenCalledTimes(1);
        expect(paramsApi.setParamFrames).toHaveBeenCalledTimes(1);
        expect(paramsApi.setParamFrames).toHaveBeenCalledWith("track-1", "pitch", 200, [61], true, [
            true,
        ]);
    });

    it("does not drop a newer value typed while a commit is in flight", async () => {
        await mount();
        const input = document.getElementById("hs-a11y-param-value") as HTMLInputElement;
        await act(async () => input.focus());
        await act(async () => {});
        await setInputValue(input, "61");

        let releaseBegin!: (value: unknown) => void;
        vi.mocked(webApi.beginUndoGroup).mockImplementationOnce(
            () =>
                new Promise((resolve) => {
                    releaseBegin = resolve;
                }) as never,
        );

        await act(async () => {
            input.blur();
        });
        await act(async () => {
            await Promise.resolve();
        });
        await setInputValue(input, "62");
        await act(async () => {
            input.focus();
            input.blur();
        });
        await act(async () => {
            releaseBegin({ ok: true });
        });
        await act(async () => {});
        await act(async () => {});
        await act(async () => {});

        expect(paramsApi.setParamFrames).toHaveBeenCalledTimes(2);
        expect(paramsApi.setParamFrames).toHaveBeenNthCalledWith(
            1,
            "track-1",
            "pitch",
            200,
            [61],
            true,
            [true],
        );
        expect(paramsApi.setParamFrames).toHaveBeenNthCalledWith(
            2,
            "track-1",
            "pitch",
            200,
            [62],
            true,
            [true],
        );
    });

    it("reloads the value after undo instead of keeping the pre-undo text", async () => {
        const store = await mount();
        const input = document.getElementById("hs-a11y-param-value") as HTMLInputElement;
        await act(async () => input.focus());
        await act(async () => {});
        expect(input.value).toBe("60");

        await setInputValue(input, "61");
        await act(async () => {
            input.dispatchEvent(
                new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }),
            );
        });
        await act(async () => {});
        expect(input.value).toBe("61");

        await act(async () => {
            store.dispatch(undoRemote.pending("req-undo", undefined));
            store.dispatch(
                undoRemote.fulfilled(
                    {
                        ok: true,
                        tracks: [],
                        clips: [],
                        bpm: 120,
                        playhead_sec: 1,
                        undo_depth: 0,
                        redo_depth: 1,
                    } as never,
                    "req-undo",
                    undefined,
                ),
            );
        });
        await act(async () => {});
        expect(paramsApi.getParamFrames).toHaveBeenCalledTimes(2);
        expect(input.value).toBe("60");
    });
});
