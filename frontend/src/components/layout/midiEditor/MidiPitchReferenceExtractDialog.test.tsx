// @vitest-environment jsdom
/**
 * 音高参考提取对话框：**字段、禁用、提交载荷**。
 *
 * 【为什么这些必须逐条断言】对话框是"一次 IPC 决定删不删源音符"的地方。默认值错了
 * （例如默认勾上"从源移除"）会在用户按下确定时**直接丢数据**，而画面上看不出任何
 * 异常。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { enUS } from "../../../i18n/en-US";
import type { MidiNote } from "../../../features/midiEditor/types";
import type { MidiExtractRequestPayload } from "../../../features/midiEditor/pitchReferenceExtract";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiPitchReferenceExtractDialog } from "./MidiPitchReferenceExtractDialog";

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

const t = (key: keyof typeof enUS) => String(enUS[key]);
const tVars = (key: keyof typeof enUS, vars: Record<string, string | number>) =>
    String(enUS[key]).replace(/\{(\w+)\}/g, (_match, name: string) => String(vars[name] ?? ""));

function note(startSec: number, channel: number): MidiNote {
    return {
        startSec,
        endSec: startSec + 0.5,
        note: 60,
        velocity: 100,
        channel,
        muted: false,
        releaseVelocity: 0,
    };
}

const NOTES: MidiNote[] = [note(0, 0), note(0.5, 0), note(1, 2)];

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

function mount(
    overrides: {
        scope?: "selection" | "channels";
        canExtract?: boolean;
        canRemove?: boolean;
        indices?: number[];
        onSubmit?: (request: MidiExtractRequestPayload) => void;
        onClose?: () => void;
        busy?: boolean;
    } = {},
) {
    const onSubmit: (request: MidiExtractRequestPayload) => void = overrides.onSubmit ?? vi.fn();
    const onClose = overrides.onClose ?? vi.fn();
    act(() => {
        root.render(
            <AppThemeProvider>
                <MidiPitchReferenceExtractDialog
                    scope={overrides.scope ?? "selection"}
                    context={{
                        notes: NOTES,
                        indices: overrides.indices ?? [0, 1],
                        sourceName: "Bass",
                        canRemoveFromSource: overrides.canRemove ?? true,
                    }}
                    clipId="clip-1"
                    takeId="take-1"
                    contentHash="hash-1"
                    canExtract={overrides.canExtract ?? true}
                    busy={overrides.busy ?? false}
                    onSubmit={onSubmit}
                    onClose={onClose}
                    t={t}
                    tVars={tVars}
                />
            </AppThemeProvider>,
        );
    });
    return { onSubmit, onClose };
}

/** 从 mock 里取第一份提交的载荷（`vi.fn()` 的 `.mock` 不在参数类型上）。 */
function submitted(
    onSubmit: (request: MidiExtractRequestPayload) => void,
): MidiExtractRequestPayload {
    const mock = (onSubmit as unknown as { mock: { calls: [MidiExtractRequestPayload][] } }).mock;
    return mock.calls[0]![0];
}

function applyButton(): HTMLButtonElement {
    const buttons = [...document.querySelectorAll("button")];
    const found = buttons.find((button) => button.textContent === enUS.midi_extract_apply);
    if (!found) throw new Error("apply button not found");
    return found as HTMLButtonElement;
}

describe("音高参考提取对话框", () => {
    it("默认摘要显示将创建的片段 / 轨道 / 音符数", () => {
        mount();
        const summary = document.querySelector("[data-hs-midi-extract-summary]");
        expect(summary?.getAttribute("data-hs-midi-extract-summary")).toBe("ok");
        expect(summary?.textContent).toContain("1");
    });

    it("确定提交的载荷带 clip / take / 哈希与选区下标", () => {
        const { onSubmit } = mount();
        act(() => applyButton().click());
        expect(onSubmit).toHaveBeenCalledTimes(1);
        const request = (onSubmit as unknown as { mock: { calls: [MidiExtractRequestPayload][] } })
            .mock.calls[0]![0];
        expect(request.sourceClipId).toBe("clip-1");
        expect(request.takeId).toBe("take-1");
        expect(request.expectedContentHash).toBe("hash-1");
        expect(request.scope).toEqual({ kind: "selection", indices: [0, 1] });
        // 默认是**复制**：破坏性动作必须显式勾选。
        expect(request.removeFromSource).toBe(false);
        expect(request.target).toBe("new_track_below");
    });

    it("源不可写时移动模式被禁用，载荷里恒为 false", () => {
        const { onSubmit } = mount({ canRemove: false });
        act(() => applyButton().click());
        const request = submitted(onSubmit);
        expect(request.removeFromSource).toBe(false);
    });

    it("没有可提取的内容时确定被禁用，摘要给出错误码", () => {
        mount({ indices: [] });
        expect(applyButton().disabled).toBe(true);
        expect(
            document
                .querySelector("[data-hs-midi-extract-summary]")
                ?.getAttribute("data-hs-midi-extract-summary"),
        ).toBe("midi_extract_empty");
    });

    it("草稿态（canExtract=false）确定被禁用并说明原因", () => {
        mount({ canExtract: false });
        expect(applyButton().disabled).toBe(true);
        expect(document.body.textContent).toContain(enUS.midi_extract_needs_clip);
    });

    it("按通道作用域把 scope 换成 channels", () => {
        const { onSubmit } = mount({ scope: "channels", indices: [0, 1, 2] });
        act(() => applyButton().click());
        const request = submitted(onSubmit);
        expect(request.scope).toEqual({ kind: "channels", channels: [0, 2] });
        expect(request.perChannel).toBe(true);
    });
});
