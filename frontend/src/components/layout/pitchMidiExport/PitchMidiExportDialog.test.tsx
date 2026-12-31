// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { messages } from "../../../i18n/messages";
import { PitchMidiExportDialog } from "./PitchMidiExportDialog";
import type { PitchMidiExportDraft } from "./pitchMidiExportDraft";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

const mocks = vi.hoisted(() => ({
    previewPitchMidiExport: vi.fn(),
    exportPitchToMidi: vi.fn(),
    pickMidiOutputPath: vi.fn(),
    getPitchMidiExportProgress: vi.fn(),
    cancelPitchMidiExport: vi.fn(),
    revealExportPaths: vi.fn(),
    getUiSettings: vi.fn(),
    saveUiSettings: vi.fn(),
}));

vi.mock("../../../services/api/params", async () => {
    const actual = await vi.importActual<typeof import("../../../services/api/params")>(
        "../../../services/api/params",
    );
    return {
        ...actual,
        paramsApi: {
            ...actual.paramsApi,
            previewPitchMidiExport: mocks.previewPitchMidiExport,
            exportPitchToMidi: mocks.exportPitchToMidi,
        },
    };
});

vi.mock("../../../services/api/settings", async () => {
    const actual = await vi.importActual<typeof import("../../../services/api/settings")>(
        "../../../services/api/settings",
    );
    return {
        ...actual,
        settingsApi: {
            ...actual.settingsApi,
            getUiSettings: mocks.getUiSettings,
            saveUiSettings: mocks.saveUiSettings,
        },
    };
});

vi.mock("../../../services/api/core", async () => {
    const actual = await vi.importActual<typeof import("../../../services/api/core")>(
        "../../../services/api/core",
    );
    return {
        ...actual,
        coreApi: {
            ...actual.coreApi,
            pickMidiOutputPath: mocks.pickMidiOutputPath,
            getPitchMidiExportProgress: mocks.getPitchMidiExportProgress,
            cancelPitchMidiExport: mocks.cancelPitchMidiExport,
            revealExportPaths: mocks.revealExportPaths,
        },
    };
});

const draft: PitchMidiExportDraft = {
    source: "timeline-clips",
    tracks: [
        {
            trackId: "t1",
            rootTrackId: "t1",
            name: "Lead",
            startSec: 0,
            endSec: 2,
        },
    ],
    summary: { trackCount: 1, rangeCount: 1, startSec: 0, endSec: 2 },
    bpm: 120,
    beatsPerBar: 4,
    baseScale: "C",
    projectScaleNotes: [0, 2, 4, 5, 7, 9, 11],
};

const en = messages["en-US"];
let host: HTMLDivElement;
let root: Root;
let onOpenChange: (open: boolean) => void;

function previewPayload() {
    return {
        ok: true,
        gameAvailable: true,
        gameUnavailableReason: null,
        totalSec: 2,
        audioCoveredSec: 2,
        audioUncoveredSec: 0,
        gameWindowCount: 1,
        gameUnitCount: 1,
        legacyUnitCount: 0,
        tracks: [
            {
                name: "Lead",
                startSec: 0,
                endSec: 2,
                audioCoveredSec: 2,
                audioUncoveredSec: 0,
                gameWindowCount: 1,
            },
        ],
    };
}

async function flush() {
    await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 0));
    });
}

function buttonWithText(
    text: string,
    excludeProgressCancel = false,
): HTMLButtonElement | undefined {
    return [...document.body.querySelectorAll("button")].find((button) => {
        if (excludeProgressCancel && button.hasAttribute("data-hs-progress-cancel")) return false;
        return (button.textContent ?? "").trim() === text;
    }) as HTMLButtonElement | undefined;
}

function checkboxWithLabel(text: string): HTMLButtonElement | undefined {
    const label = [...document.body.querySelectorAll("label")].find(
        (node) => (node.textContent ?? "").trim() === text,
    );
    const id = label?.getAttribute("for");
    if (!id) return undefined;
    return (document.getElementById(id) as HTMLButtonElement | null) ?? undefined;
}

async function click(element: Element | undefined) {
    expect(element).toBeDefined();
    await act(async () => {
        element!.dispatchEvent(new MouseEvent("click", { bubbles: true }));
        await new Promise((resolve) => setTimeout(resolve, 0));
    });
}

async function renderDialog(open: boolean) {
    await act(async () => {
        root.render(
            <AppThemeProvider>
                <I18nProvider>
                    <PitchMidiExportDialog open={open} draft={draft} onOpenChange={onOpenChange} />
                </I18nProvider>
            </AppThemeProvider>,
        );
    });
    await flush();
}

async function mount() {
    onOpenChange = vi.fn<(open: boolean) => void>();
    await renderDialog(true);
}

beforeEach(() => {
    localStorage.setItem("hifishifter.locale", "en-US");
    mocks.previewPitchMidiExport.mockReset().mockResolvedValue(previewPayload());
    mocks.exportPitchToMidi.mockReset();
    mocks.pickMidiOutputPath.mockReset().mockResolvedValue({
        ok: true,
        canceled: false,
        path: "/tmp/out.mid",
    });
    mocks.getPitchMidiExportProgress.mockReset().mockResolvedValue({
        active: true,
        stage: "game",
        completedWindows: 1,
        totalWindows: 2,
        message: null,
    });
    mocks.cancelPitchMidiExport.mockReset().mockResolvedValue({ ok: true });
    mocks.revealExportPaths.mockReset().mockResolvedValue({ ok: true });
    mocks.getUiSettings.mockReset().mockResolvedValue({});
    mocks.saveUiSettings.mockReset().mockResolvedValue({ ok: true });
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

test("requires a path and sends the selected segmentation mode", async () => {
    await mount();

    const exportLabel = en.pitch_midi_export_export;
    expect(buttonWithText(exportLabel)?.disabled).toBe(true);

    await click(buttonWithText(en.pitch_midi_export_choose_path));
    expect(buttonWithText(exportLabel)?.disabled).toBe(false);

    const legacy = [...document.body.querySelectorAll('[role="radio"]')].find(
        (node) => (node.textContent ?? "").trim() === en.pitch_midi_export_segmentation_legacy,
    );
    await click(legacy);

    mocks.exportPitchToMidi.mockResolvedValue({
        ok: true,
        outputPath: "/tmp/out.mid",
        noteCount: 3,
        gameNoteCount: 2,
        legacyNoteCount: 1,
        gameWindowCount: 1,
        fallbackRangeCount: 0,
        warnings: [],
        elapsedMs: 5,
    });
    await click(buttonWithText(exportLabel));
    await flush();

    expect(mocks.exportPitchToMidi).toHaveBeenCalledWith(
        expect.objectContaining({
            outputPath: "/tmp/out.mid",
            segmentationMode: "legacy",
            tracks: draft.tracks,
            moveExportRegionToStart: false,
        }),
    );
    expect(document.body.textContent).toContain("Exported 3 notes · GAME 2 · classic 1");
});

test("keeps the dialog open after export and exports again with changed options", async () => {
    await mount();
    await click(buttonWithText(en.pitch_midi_export_choose_path));
    mocks.exportPitchToMidi.mockResolvedValue({
        ok: true,
        outputPath: "/tmp/out.mid",
        noteCount: 3,
        gameNoteCount: 2,
        legacyNoteCount: 1,
        gameWindowCount: 1,
        fallbackRangeCount: 0,
        warnings: [],
        elapsedMs: 5,
    });

    await click(buttonWithText(en.pitch_midi_export_export));
    await flush();

    // 导出完成后弹窗不关闭：主按钮仍是「导出」，可以直接改选项再导一次。
    expect(onOpenChange).not.toHaveBeenCalled();
    expect(buttonWithText(en.pitch_midi_export_export)).toBeDefined();
    expect(buttonWithText(en.pitch_midi_export_open_folder)).toBeDefined();

    const checkbox = checkboxWithLabel(en.pitch_midi_export_slides_as_pitch_bend);
    await click(checkbox ?? undefined);
    await click(buttonWithText(en.pitch_midi_export_export));
    await flush();

    expect(mocks.exportPitchToMidi).toHaveBeenCalledTimes(2);
    expect(mocks.exportPitchToMidi).toHaveBeenLastCalledWith(
        expect.objectContaining({ exportSlidesAsPitchBend: true }),
    );
});

test("slide export is off by default and is sent when enabled", async () => {
    await mount();
    const checkbox = checkboxWithLabel(en.pitch_midi_export_slides_as_pitch_bend);
    expect(checkbox).not.toBeNull();
    expect(checkbox?.getAttribute("aria-checked")).toBe("false");

    await click(checkbox ?? undefined);
    expect(checkbox?.getAttribute("aria-checked")).toBe("true");

    await click(buttonWithText(en.pitch_midi_export_choose_path));
    mocks.exportPitchToMidi.mockResolvedValue({
        ok: true,
        outputPath: "/tmp/out.mid",
        noteCount: 1,
        gameNoteCount: 0,
        legacyNoteCount: 1,
        gameWindowCount: 0,
        fallbackRangeCount: 1,
        warnings: [],
        elapsedMs: 1,
    });
    await click(buttonWithText(en.pitch_midi_export_export));
    await flush();

    expect(mocks.exportPitchToMidi).toHaveBeenCalledWith(
        expect.objectContaining({ exportSlidesAsPitchBend: true }),
    );
});

test("move region to start is off by default and is sent when enabled", async () => {
    await mount();
    const move = checkboxWithLabel(en.pitch_midi_export_move_region_to_start);
    expect(move).not.toBeNull();
    expect(move?.getAttribute("aria-checked")).toBe("false");

    await click(move ?? undefined);
    expect(move?.getAttribute("aria-checked")).toBe("true");
    expect(mocks.saveUiSettings).toHaveBeenCalledWith({
        pitchMidiExportMoveRegionToStart: true,
    });

    await click(buttonWithText(en.pitch_midi_export_choose_path));
    mocks.exportPitchToMidi.mockResolvedValue({
        ok: true,
        outputPath: "/tmp/out.mid",
        noteCount: 1,
        gameNoteCount: 0,
        legacyNoteCount: 1,
        gameWindowCount: 0,
        fallbackRangeCount: 1,
        warnings: [],
        elapsedMs: 1,
    });
    await click(buttonWithText(en.pitch_midi_export_export));
    await flush();

    expect(mocks.exportPitchToMidi).toHaveBeenCalledWith(
        expect.objectContaining({ moveExportRegionToStart: true }),
    );
});

test("closing during export cancels and waits for the response before closing", async () => {
    await mount();
    await click(buttonWithText(en.pitch_midi_export_choose_path));
    let resolveExport: (value: unknown) => void = () => undefined;
    mocks.exportPitchToMidi.mockImplementation(
        () =>
            new Promise((resolve) => {
                resolveExport = resolve;
            }),
    );
    await click(buttonWithText(en.pitch_midi_export_export));
    expect(mocks.exportPitchToMidi).toHaveBeenCalledTimes(1);

    const cancelLabel = messages["en-US"].cancel;
    const footerCancel = buttonWithText(cancelLabel, true);
    await click(footerCancel);
    expect(mocks.cancelPitchMidiExport).toHaveBeenCalled();
    expect(onOpenChange).not.toHaveBeenCalled();

    await act(async () => {
        resolveExport({ ok: false, error: "cancelled" });
        await new Promise((resolve) => setTimeout(resolve, 0));
    });
    expect(onOpenChange).toHaveBeenCalledWith(false);
});

test("restores persisted options and remembers every change", async () => {
    mocks.getUiSettings.mockResolvedValue({
        pitchMidiExportSegmentationMode: "legacy",
        pitchMidiExportSlidesAsPitchBend: true,
        pitchMidiExportMoveRegionToStart: true,
        pitchMidiExportOutputPath: "/tmp/persisted.mid",
    });
    await mount();

    const legacy = [...document.body.querySelectorAll('[role="radio"]')].find(
        (node) => (node.textContent ?? "").trim() === en.pitch_midi_export_segmentation_legacy,
    );
    expect(legacy?.getAttribute("aria-checked")).toBe("true");
    const checkbox = checkboxWithLabel(en.pitch_midi_export_slides_as_pitch_bend);
    expect(checkbox?.getAttribute("aria-checked")).toBe("true");
    const moveCheckbox = checkboxWithLabel(en.pitch_midi_export_move_region_to_start);
    expect(moveCheckbox?.getAttribute("aria-checked")).toBe("true");
    const pathInput = [...document.body.querySelectorAll("input")].find(
        (input) => input.value === "/tmp/persisted.mid",
    );
    expect(pathInput).toBeDefined();
    expect(buttonWithText(en.pitch_midi_export_export)?.disabled).toBe(false);

    await click(
        [...document.body.querySelectorAll('[role="radio"]')].find(
            (node) => (node.textContent ?? "").trim() === en.pitch_midi_export_segmentation_auto,
        ),
    );
    expect(mocks.saveUiSettings).toHaveBeenCalledWith({
        pitchMidiExportSegmentationMode: "auto",
    });

    await click(checkbox ?? undefined);
    expect(mocks.saveUiSettings).toHaveBeenCalledWith({
        pitchMidiExportSlidesAsPitchBend: false,
    });

    await click(moveCheckbox ?? undefined);
    expect(mocks.saveUiSettings).toHaveBeenCalledWith({
        pitchMidiExportMoveRegionToStart: false,
    });

    await click(buttonWithText(en.pitch_midi_export_choose_path));
    expect(mocks.saveUiSettings).toHaveBeenCalledWith({
        pitchMidiExportOutputPath: "/tmp/out.mid",
    });
});

test("does not reset persisted choices when the dialog is reopened", async () => {
    mocks.getUiSettings.mockResolvedValue({
        pitchMidiExportSegmentationMode: "legacy",
        pitchMidiExportSlidesAsPitchBend: true,
        pitchMidiExportMoveRegionToStart: true,
        pitchMidiExportOutputPath: "/tmp/persisted.mid",
    });
    await mount();

    await renderDialog(false);
    await renderDialog(true);

    const legacy = [...document.body.querySelectorAll('[role="radio"]')].find(
        (node) => (node.textContent ?? "").trim() === en.pitch_midi_export_segmentation_legacy,
    );
    expect(legacy?.getAttribute("aria-checked")).toBe("true");
    const checkbox = checkboxWithLabel(en.pitch_midi_export_slides_as_pitch_bend);
    expect(checkbox?.getAttribute("aria-checked")).toBe("true");
    const moveCheckbox = checkboxWithLabel(en.pitch_midi_export_move_region_to_start);
    expect(moveCheckbox?.getAttribute("aria-checked")).toBe("true");
    const pathInput = [...document.body.querySelectorAll("input")].find(
        (input) => input.value === "/tmp/persisted.mid",
    );
    expect(pathInput).toBeDefined();
});

test("reloads the latest settings when reopened", async () => {
    mocks.getUiSettings.mockResolvedValue({
        pitchMidiExportSegmentationMode: "legacy",
        pitchMidiExportSlidesAsPitchBend: true,
        pitchMidiExportMoveRegionToStart: true,
        pitchMidiExportOutputPath: "/tmp/one.mid",
    });
    await mount();
    await renderDialog(false);

    mocks.getUiSettings.mockResolvedValue({
        pitchMidiExportSegmentationMode: "auto",
        pitchMidiExportSlidesAsPitchBend: false,
        pitchMidiExportMoveRegionToStart: false,
        pitchMidiExportOutputPath: "",
    });
    await renderDialog(true);

    const auto = [...document.body.querySelectorAll('[role="radio"]')].find(
        (node) => (node.textContent ?? "").trim() === en.pitch_midi_export_segmentation_auto,
    );
    expect(auto?.getAttribute("aria-checked")).toBe("true");
    const checkbox = checkboxWithLabel(en.pitch_midi_export_slides_as_pitch_bend);
    expect(checkbox?.getAttribute("aria-checked")).toBe("false");
    const moveCheckbox = checkboxWithLabel(en.pitch_midi_export_move_region_to_start);
    expect(moveCheckbox?.getAttribute("aria-checked")).toBe("false");
    const pathInput = [...document.body.querySelectorAll("input")].find(
        (input) => input.value === "/tmp/one.mid",
    );
    expect(pathInput).toBeUndefined();
});
