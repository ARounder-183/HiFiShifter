// @vitest-environment jsdom
/**
 * 新建 MIDI 片段对话框的**行为**契约（默认值与"开门沿"重置）。
 *
 * 默认值的**数值与源码结构**在 `NewMidiClipDialog.defaults.test.ts`（node）里验；
 * 这里只验"挂上去之后用户看见什么"：
 *
 * 1. 长度字段显示的是按小节换算出来的秒数（默认 120 BPM / 4-4 → 8 秒）；
 * 2. 名称字段显示模板名；
 * 3. **播放中打开时，起点字段不会被播放头每帧改写** —— 旧 effect 把
 *    `playheadSec` 写进依赖，这条曾经是"用户根本改不动起点"的真缺陷；
 * 4. 关掉再打开才重新取默认值；
 * 5. 名称留空时提交的是本地化默认名，不是空串（插件会拿它在宿主清单里建条目，
 *    空名字在宿主里就是一行空白）。
 */
import { configureStore } from "@reduxjs/toolkit";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { Provider } from "react-redux";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import keybindingsReducer from "../../../features/keybindings/keybindingsSlice";
import sessionReducer, {
    setBpm,
    setPlayheadSec,
} from "../../../features/session/sessionSlice";
import { enUS } from "../../../i18n/en-US";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { paramsApi } from "../../../services/api/params";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { NewMidiClipDialog } from "./NewMidiClipDialog";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

const tVars = (key: keyof typeof enUS, vars: Record<string, string | number>) => {
    let out = String(enUS[key] ?? key);
    for (const [name, value] of Object.entries(vars)) {
        out = out.split("{" + name + "}").join(String(value));
    }
    return out;
};

let store: ReturnType<typeof makeStore>;
let host: HTMLDivElement;
let root: Root;

function makeStore() {
    return configureStore({
        reducer: {
            session: sessionReducer,
            keybindings: keybindingsReducer,
        },
    });
}

beforeEach(() => {
    localStorage.setItem("hifishifter.locale", "en-US");
    store = makeStore();
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
    vi.restoreAllMocks();
});

async function mount(open = true) {
    const onOpenChange = vi.fn();
    const onCreated = vi.fn();
    const render = async (isOpen: boolean) => {
        await act(async () => {
            root.render(
                <Provider store={store}>
                    <AppThemeProvider>
                        <I18nProvider>
                            <NewMidiClipDialog
                                open={isOpen}
                                onOpenChange={onOpenChange}
                                onCreated={onCreated}
                            />
                        </I18nProvider>
                    </AppThemeProvider>
                </Provider>,
            );
        });
    };
    await render(open);
    return { onOpenChange, onCreated, render };
}

const numbers = () => Array.from(document.querySelectorAll<HTMLInputElement>('input[type="number"]'));
const nameInput = () => document.querySelector<HTMLInputElement>('input[type="text"]')!;

describe("对话框行为", () => {
    it("长度字段显示的是按小节算出来的值", async () => {
        await mount();
        // 默认 120 BPM / 4-4 → 4 小节 = 8 秒（旧值是写死的 4）。
        expect(numbers()).toHaveLength(2);
        expect(Number(numbers()[1].value)).toBeCloseTo(8);
    });

    it("名称字段显示模板名", async () => {
        await mount();
        expect(nameInput().value).toBe(tVars("midi_default_clip_name", { n: 1 }));
    });

    it("播放头移动不会改写用户正在编辑的起点", async () => {
        store.dispatch(setPlayheadSec(5));
        await mount();
        expect(Number(numbers()[0].value)).toBeCloseTo(5);
        // 播放中：播放头一路走，起点字段必须纹丝不动。
        await act(async () => {
            store.dispatch(setPlayheadSec(9));
        });
        expect(Number(numbers()[0].value)).toBeCloseTo(5);
    });

    it("关掉再打开会重新取默认值", async () => {
        const { render } = await mount();
        await act(async () => {
            store.dispatch(setPlayheadSec(9));
        });
        await act(async () => render(false));
        await act(async () => render(true));
        expect(Number(numbers()[0].value)).toBeCloseTo(9);
    });

    it("开着的时候 BPM 变化不重置长度（小节数由打开那一刻决定）", async () => {
        await mount();
        expect(Number(numbers()[1].value)).toBeCloseTo(8);
        await act(async () => {
            store.dispatch(setBpm(60));
        });
        expect(Number(numbers()[1].value)).toBeCloseTo(8);
    });

    it("名称留空时提交本地化默认名", async () => {
        const spy = vi
            .spyOn(paramsApi, "createMidiClip")
            .mockResolvedValue({ ok: true, clipId: "c1" } as never);
        const { onOpenChange } = await mount();
        const input = nameInput();
        await act(async () => {
            // React 受控组件：走原生 setter 再派发 input 事件。
            const setter = Object.getOwnPropertyDescriptor(
                HTMLInputElement.prototype,
                "value",
            )!.set!;
            setter.call(input, "   ");
            input.dispatchEvent(new Event("input", { bubbles: true }));
        });
        const create = Array.from(document.querySelectorAll("button")).find(
            (node) => (node.textContent ?? "").trim() === String(enUS.midi_new_clip_create),
        )!;
        expect(create, "找不到「新建」按钮").toBeDefined();
        await act(async () => {
            create.click();
        });
        expect(spy).toHaveBeenCalledTimes(1);
        expect((spy.mock.calls[0][0] as { name: string }).name).toBe(
            tVars("midi_default_clip_name", { n: 1 }),
        );
        expect(onOpenChange).toHaveBeenCalledWith(false);
    });
});
