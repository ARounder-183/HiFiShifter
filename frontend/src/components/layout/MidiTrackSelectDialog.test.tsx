/**
 * MIDI **轨道选择器**的三个 mode。
 *
 * 【要钉死什么】标题 / 描述 / 主按钮必须由 `mode` 决定，而不是由"当前导入目标"
 * 之类的第二个状态决定。旧实现在 MIDI 片段目标下仍然显示"导入为音高参考块"的
 * 标题与按钮 —— 用户选着 MIDI 片段，文案却在说另一种东西。这里逐 mode 对照
 * i18n 表，任何"文案读另一格"的回归都会当场失败。
 *
 * 另外钉死两件事：选择器里**没有**角色 / 导入目标控件；`split` 模式不显示
 * "多轨合并"（拆分本身就是逐轨）。
 */
// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { I18nProvider } from "../../i18n/I18nProvider";
import { enUS } from "../../i18n/en-US";
import { AppThemeProvider } from "../../theme/AppThemeProvider";
import { MidiTrackSelectDialog, type MidiTrackPickMode } from "./MidiTrackSelectDialog";

const { getMidiTracks } = vi.hoisted(() => ({
    getMidiTracks: vi.fn(async () => ({
        ok: true,
        tracks: [
            { index: 0, name: "Piano", note_count: 4, min_note: 60, max_note: 64 },
            { index: 1, name: "Bass", note_count: 3, min_note: 36, max_note: 40 },
        ],
        initial_bpm: 120,
        has_bpm: true,
    })),
}));

vi.mock("../../services/api/params", async () => {
    const actual = await vi.importActual<typeof import("../../services/api/params")>(
        "../../services/api/params",
    );
    return {
        ...actual,
        paramsApi: { ...actual.paramsApi, getMidiTracks },
    };
});

vi.mock("../../services/api/settings", async () => {
    const actual = await vi.importActual<typeof import("../../services/api/settings")>(
        "../../services/api/settings",
    );
    return {
        ...actual,
        settingsApi: {
            ...actual.settingsApi,
            getUiSettings: vi.fn(async () => ({})),
            saveUiSettings: vi.fn(async () => ({ ok: true })),
        },
    };
});

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe() {}
    unobserve() {}
    disconnect() {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

let container: HTMLDivElement;
let root: Root;

beforeEach(() => {
    localStorage.setItem("hifishifter.locale", "en-US");
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    getMidiTracks.mockClear();
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
});

afterEach(() => {
    act(() => root.unmount());
    container.remove();
    document.body.innerHTML = "";
    localStorage.removeItem("hifishifter.locale");
    vi.restoreAllMocks();
});

async function render(mode: MidiTrackPickMode, onConfirm = vi.fn()) {
    await act(async () =>
        root.render(
            <AppThemeProvider>
                <I18nProvider>
                    <MidiTrackSelectDialog
                        open
                        onOpenChange={() => undefined}
                        mode={mode}
                        midiPath="C:\\midi\\note.mid"
                        dropTarget={{ trackId: "track-1", startSec: 2 }}
                        onConfirm={onConfirm}
                    />
                </I18nProvider>
            </AppThemeProvider>,
        ),
    );
    await act(async () => undefined);
    return onConfirm;
}

function buttonNamed(label: string): HTMLButtonElement | undefined {
    return Array.from(document.querySelectorAll("button")).find((button) =>
        (button.textContent ?? "").includes(label),
    );
}

function bodyText(): string {
    return document.body.textContent ?? "";
}

test("import mode uses the import title and primary button", async () => {
    await render("import");
    expect(bodyText()).toContain(enUS.midi_import_title);
    expect(bodyText()).toContain(enUS.midi_import_desc);
    expect(buttonNamed(enUS.midi_import)).toBeTruthy();
});

test("replace mode uses the replace title and primary button", async () => {
    await render("replace");
    expect(bodyText()).toContain(enUS.midi_replace_title);
    expect(buttonNamed(enUS.midi_replace_button)).toBeTruthy();
    expect(buttonNamed(enUS.midi_import)).toBeUndefined();
});

test("split mode uses the split title and primary button, without advanced options", async () => {
    await render("split");
    expect(bodyText()).toContain(enUS.midi_split_tracks_title);
    expect(buttonNamed(enUS.midi_split_tracks)).toBeTruthy();
    // 拆分逐轨进行，没有"多轨合并"这一格。
    expect(buttonNamed(enUS.midi_import_advanced)).toBeUndefined();
});

test("confirm passes every selected track plus the drop target", async () => {
    const onConfirm = await render("import");
    const confirm = buttonNamed(enUS.midi_import);
    expect(confirm).toBeTruthy();
    await act(async () => confirm!.click());
    expect(onConfirm).toHaveBeenCalledTimes(1);
    const args = onConfirm.mock.calls[0][0] as {
        trackIndices: number[];
        target: { trackId: string | null; startSec: number };
        options: { multiTrackMerge: boolean; closeLeadingGap: boolean };
    };
    expect(args.trackIndices).toEqual([0, 1]);
    expect(args.target).toEqual({ trackId: "track-1", startSec: 2 });
    expect(args.options.multiTrackMerge).toBe(true);
    expect(args.options.closeLeadingGap).toBe(true);
});

test("the picker never offers an import target or a role", async () => {
    await render("import");
    const text = bodyText();
    // 旧对话框里的三格目标 + 角色文案都不得出现在这里。
    expect(text).not.toContain("Import Target");
    expect(text).not.toContain("Pitch Parameter");
    expect(text).not.toContain("Pitch Reference Block");
    expect(text).not.toContain("MIDI Take");
});
