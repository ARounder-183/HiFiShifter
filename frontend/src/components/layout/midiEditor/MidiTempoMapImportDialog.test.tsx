// @vitest-environment jsdom
/**
 * 速度映射导入对话框：**只回答"这三类事件要不要写进工程"**。
 *
 * 三条契约：
 *
 * 1. 计数来自文件（勾一个文件里没有的东西是空操作）；
 * 2. 文件里没有的那一类默认不勾、且禁用；
 * 3. 提交载荷是三项布尔 —— 不是"导入目标"，因为 tempo map 是工程级数据。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { enUS } from "../../../i18n/en-US";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiTempoMapImportDialog } from "./MidiTempoMapImportDialog";

const params = vi.hoisted(() => ({ getMidiTracks: vi.fn() }));
vi.mock("../../../services/api/params", () => ({ paramsApi: params }));

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    params.getMidiTracks.mockReset();
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

async function mount(onConfirm = vi.fn()) {
    await act(async () => {
        root.render(
            <AppThemeProvider>
                <I18nProvider>
                    <MidiTempoMapImportDialog
                        open
                        midiPath="/tmp/a.mid"
                        onOpenChange={() => {}}
                        onConfirm={onConfirm}
                    />
                </I18nProvider>
            </AppThemeProvider>,
        );
    });
    await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 32));
    });
    return onConfirm;
}

function checkboxes(): HTMLButtonElement[] {
    return Array.from(document.querySelectorAll<HTMLButtonElement>('[role="checkbox"]'));
}

function importButton(): HTMLButtonElement | null {
    return (
        Array.from(document.querySelectorAll<HTMLButtonElement>("button")).find(
            (element) => element.textContent?.trim() === enUS.midi_tempo_map_import_button,
        ) ?? null
    );
}

test("三项都按文件里的计数显示；没有的那一类默认不勾且禁用", async () => {
    params.getMidiTracks.mockResolvedValue({
        ok: true,
        tempo_point_count: 3,
        time_signature_count: 1,
        key_signature_count: 0,
    });
    await mount();
    const text = document.body.textContent ?? "";
    expect(text).toContain(enUS.midi_tempo_map_tempo);
    expect(text).toContain(enUS.midi_tempo_map_time_signature);
    expect(text).toContain(enUS.midi_tempo_map_key_signature);
    const boxes = checkboxes();
    expect(boxes).toHaveLength(3);
    expect(boxes[0]!.getAttribute("aria-checked")).toBe("true");
    expect(boxes[1]!.getAttribute("aria-checked")).toBe("true");
    // 文件里没有调号 ⇒ 不勾、不可点。
    expect(boxes[2]!.getAttribute("aria-checked")).toBe("false");
    expect(boxes[2]!.disabled).toBe(true);
});

test("提交载荷是三项布尔（不是导入目标）", async () => {
    params.getMidiTracks.mockResolvedValue({
        ok: true,
        tempo_point_count: 2,
        time_signature_count: 2,
        key_signature_count: 2,
    });
    const onConfirm = await mount();
    await act(async () => {
        importButton()!.click();
    });
    expect(onConfirm).toHaveBeenCalledWith({
        tempo: true,
        timeSignature: true,
        keySignature: true,
    });
});

test("文件里三类都没有：主按钮禁用，并给出说明", async () => {
    params.getMidiTracks.mockResolvedValue({
        ok: true,
        tempo_point_count: 0,
        time_signature_count: 0,
        key_signature_count: 0,
    });
    await mount();
    expect(document.body.textContent ?? "").toContain(enUS.midi_tempo_map_empty);
    expect(importButton()!.disabled).toBe(true);
});

test("读文件失败：主按钮禁用，错误上屏", async () => {
    params.getMidiTracks.mockResolvedValue({ ok: false, error: "file_not_found" });
    await mount();
    expect(importButton()!.disabled).toBe(true);
    expect(document.body.textContent ?? "").toContain("file_not_found");
});
