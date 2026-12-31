import { useEffect, useId, useRef, useState } from "react";
import { useI18n } from "../../../i18n/I18nProvider";
import type { MessageKey } from "../../../i18n/messages";
import { coreApi } from "../../../services/api/core";
import { paramsApi } from "../../../services/api/params";
import { settingsApi } from "../../../services/api/settings";
import type {
    PitchMidiExportProgressPayload,
    PitchMidiExportResultPayload,
    PitchMidiSegmentationMode,
} from "../../../types/api";
import { AppButton, AppSegmentedControl, AppTextField } from "../../../ui";
import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm, AppSwitchRow } from "../../../ui/Field";
import { announce, announceError } from "../../../a11y/announcerStore";
import { ProgressBar } from "../../ProgressBar";
import { buildPitchMidiExportRequest, type PitchMidiExportDraft } from "./pitchMidiExportDraft";

interface PitchMidiExportDialogProps {
    open: boolean;
    draft: PitchMidiExportDraft | null;
    onOpenChange: (open: boolean) => void;
}

function detailOf(error: unknown): string {
    if (error instanceof Error) return error.message;
    return String(error);
}

function stageKey(stage: string): MessageKey {
    switch (stage) {
        case "reading":
            return "pitch_midi_export_progress_reading";
        case "game":
            return "pitch_midi_export_progress_game";
        case "encoding":
            return "pitch_midi_export_progress_encoding";
        default:
            return "pitch_midi_export_progress_planning";
    }
}

/**
 * 三个音高线导出入口共用的导出对话框。
 *
 * 导出成功后弹窗保持打开，改完选项可以直接再次导出（与音频导出弹窗一致）。
 * 关闭时若仍在导出，先发取消并等本次 invoke 回执再关，避免留下后台任务。
 */
export function PitchMidiExportDialog({ open, draft, onOpenChange }: PitchMidiExportDialogProps) {
    const { t, tVars } = useI18n();
    const pathInputId = useId();
    const closeAfterResponseRef = useRef(false);
    const settingsTouchedRef = useRef(false);
    const [mode, setMode] = useState<PitchMidiSegmentationMode>("auto");
    const [exportSlidesAsPitchBend, setExportSlidesAsPitchBend] = useState(false);
    const [moveRegionToStart, setMoveRegionToStart] = useState(false);
    const [outputPath, setOutputPath] = useState("");
    const [submitting, setSubmitting] = useState(false);
    const [progress, setProgress] = useState<PitchMidiExportProgressPayload | null>(null);
    const [result, setResult] = useState<PitchMidiExportResultPayload | null>(null);
    const [errorText, setErrorText] = useState("");
    const [lastOutputPath, setLastOutputPath] = useState("");

    useEffect(() => {
        if (!open || !draft) return;
        let cancelled = false;
        settingsTouchedRef.current = false;
        // 每次打开都重新读取设置：两个挂载点（时间轴 / 参数编辑器）各有自己的
        // 弹窗实例，不能在启动时各缓存一份，否则在另一入口改过的选项这里会过期。
        void settingsApi
            .getUiSettings()
            .then((settings) => {
                if (cancelled || settingsTouchedRef.current) return;
                setMode(settings?.pitchMidiExportSegmentationMode === "legacy" ? "legacy" : "auto");
                setExportSlidesAsPitchBend(Boolean(settings?.pitchMidiExportSlidesAsPitchBend));
                setMoveRegionToStart(Boolean(settings?.pitchMidiExportMoveRegionToStart));
                setOutputPath(settings?.pitchMidiExportOutputPath?.trim() ?? "");
            })
            .catch(() => {
                // 读不到设置时保持当前值（首次打开即出厂默认），不影响本次导出。
            });
        setSubmitting(false);
        setProgress(null);
        setResult(null);
        setErrorText("");
        setLastOutputPath("");
        closeAfterResponseRef.current = false;
        return () => {
            cancelled = true;
        };
    }, [open, draft]);

    useEffect(() => {
        if (!submitting) {
            setProgress(null);
            return;
        }
        let stopped = false;
        let timer: number | undefined;
        const tick = async () => {
            try {
                const current = await coreApi.getPitchMidiExportProgress();
                if (!stopped) setProgress(current);
            } catch {
                // 轮询是增强信息；失败不打断导出，下一拍继续。
            }
            if (!stopped) timer = window.setTimeout(() => void tick(), 250);
        };
        void tick();
        return () => {
            stopped = true;
            if (timer !== undefined) window.clearTimeout(timer);
        };
    }, [submitting]);

    function persistOption(patch: {
        pitchMidiExportSegmentationMode?: PitchMidiSegmentationMode;
        pitchMidiExportSlidesAsPitchBend?: boolean;
        pitchMidiExportMoveRegionToStart?: boolean;
        pitchMidiExportOutputPath?: string | null;
    }) {
        settingsTouchedRef.current = true;
        void settingsApi.saveUiSettings(patch).catch(() => undefined);
    }

    function changeMode(next: PitchMidiSegmentationMode) {
        setMode(next);
        persistOption({ pitchMidiExportSegmentationMode: next });
    }

    function changeExportSlidesAsPitchBend(next: boolean) {
        setExportSlidesAsPitchBend(next);
        persistOption({ pitchMidiExportSlidesAsPitchBend: next });
    }

    function changeMoveRegionToStart(next: boolean) {
        setMoveRegionToStart(next);
        persistOption({ pitchMidiExportMoveRegionToStart: next });
    }

    function persistOutputPath(value: string) {
        persistOption({ pitchMidiExportOutputPath: value.trim() || null });
    }

    async function pickOutputPath() {
        try {
            const picked = await coreApi.pickMidiOutputPath();
            if (picked.ok && !picked.canceled && picked.path) {
                setOutputPath(picked.path);
                persistOutputPath(picked.path);
            }
        } catch (error) {
            setErrorText(tVars("pitch_midi_export_failed", { error: detailOf(error) }));
        }
    }

    function requestClose() {
        if (submitting) {
            closeAfterResponseRef.current = true;
            void coreApi.cancelPitchMidiExport().catch(() => undefined);
            return;
        }
        onOpenChange(false);
    }

    async function submit() {
        if (!draft || !outputPath.trim() || submitting) return;
        setSubmitting(true);
        setErrorText("");
        setResult(null);
        setProgress(null);
        closeAfterResponseRef.current = false;
        try {
            const response = await paramsApi.exportPitchToMidi(
                buildPitchMidiExportRequest(
                    draft,
                    outputPath.trim(),
                    mode,
                    exportSlidesAsPitchBend,
                    moveRegionToStart,
                ),
            );
            if (closeAfterResponseRef.current) {
                closeAfterResponseRef.current = false;
                setSubmitting(false);
                onOpenChange(false);
                return;
            }
            if (!response?.ok) {
                if (response?.error === "cancelled") {
                    setSubmitting(false);
                    return;
                }
                const message = response?.error ?? "unknown error";
                const text = tVars("pitch_midi_export_failed", { error: message });
                setErrorText(text);
                announceError(text);
                setSubmitting(false);
                return;
            }
            setResult(response);
            const finalOutputPath = response.outputPath ?? outputPath.trim();
            setLastOutputPath(finalOutputPath);
            persistOutputPath(finalOutputPath);
            setSubmitting(false);
            const count = response.noteCount ?? 0;
            const game = response.gameNoteCount ?? 0;
            const legacy = response.legacyNoteCount ?? 0;
            announce(tVars("pitch_midi_export_success", { count, game, legacy }));
        } catch (error) {
            if (closeAfterResponseRef.current) {
                closeAfterResponseRef.current = false;
                setSubmitting(false);
                onOpenChange(false);
                return;
            }
            const text = tVars("pitch_midi_export_failed", { error: detailOf(error) });
            setErrorText(text);
            announceError(text);
            setSubmitting(false);
        }
    }

    const canExport = Boolean(outputPath.trim()) && !submitting;
    const stage = progress?.stage || "planning";
    const progressLabel = t(stageKey(stage));
    const progressPercent =
        progress && progress.totalWindows > 0
            ? Math.min(100, (progress.completedWindows / progress.totalWindows) * 100)
            : 0;
    const windowsText =
        progress && progress.totalWindows > 0
            ? ` · ${tVars("pitch_midi_export_progress_windows", {
                  done: progress.completedWindows,
                  total: progress.totalWindows,
              })}`
            : "";

    // 导出后弹窗保持打开：用户可以直接改选项再点一次「导出」，不必关掉重开。
    // 与音频导出弹窗一致 —— 「打开文件夹」在产出路径存在时出现，主按钮始终是「导出」。
    const actions = [
        ...(lastOutputPath && !submitting
            ? [
                  {
                      id: "open-folder",
                      label: t("pitch_midi_export_open_folder"),
                      autoClose: false,
                      onClick: () => {
                          void coreApi.revealExportPaths([lastOutputPath]).catch(() => undefined);
                      },
                  },
              ]
            : []),
        {
            id: "cancel",
            label: t("cancel"),
            autoClose: false,
            onClick: requestClose,
        },
        {
            id: "export",
            label: t("pitch_midi_export_export"),
            intent: "primary" as const,
            autoClose: false,
            disabled: !canExport,
            onClick: () => {
                void submit();
            },
        },
    ];

    const summary = result?.ok ? (
        <div className="flex flex-col gap-1 rounded border border-qt-border bg-qt-window p-2">
            <span className="hs-type-body">
                {tVars("pitch_midi_export_success", {
                    count: result.noteCount ?? 0,
                    game: result.gameNoteCount ?? 0,
                    legacy: result.legacyNoteCount ?? 0,
                })}
            </span>
            {result.warnings && result.warnings.length > 0 ? (
                <details>
                    <summary className="hs-type-caption">{t("pitch_midi_export_warnings")}</summary>
                    <ul className="m-0 mt-1 flex list-disc flex-col gap-0.5 pl-4">
                        {result.warnings.map((warning) => (
                            <li key={warning.code} className="hs-type-caption">
                                {warning.message}
                            </li>
                        ))}
                    </ul>
                </details>
            ) : null}
        </div>
    ) : null;

    return (
        <AppDialog
            open={open}
            onOpenChange={(nextOpen) => {
                if (nextOpen) onOpenChange(true);
                else requestClose();
            }}
            title={t("pitch_midi_export_title")}
            size="lg"
            actions={actions}
        >
            <AppForm labelWidth="auto">
                <AppField label={t("pitch_midi_export_segmentation")}>
                    <div className="flex w-full flex-col gap-1">
                        <AppSegmentedControl<PitchMidiSegmentationMode>
                            value={mode}
                            onChange={changeMode}
                            ariaLabel={t("pitch_midi_export_segmentation")}
                            options={[
                                { value: "auto", label: t("pitch_midi_export_segmentation_auto") },
                                {
                                    value: "legacy",
                                    label: t("pitch_midi_export_segmentation_legacy"),
                                },
                            ]}
                            className="w-full"
                        />
                    </div>
                </AppField>
                <AppSwitchRow
                    control="checkbox"
                    label={t("pitch_midi_export_slides_as_pitch_bend")}
                    checked={exportSlidesAsPitchBend}
                    onCheckedChange={changeExportSlidesAsPitchBend}
                    disabled={submitting}
                />
                <AppSwitchRow
                    control="checkbox"
                    label={t("pitch_midi_export_move_region_to_start")}
                    checked={moveRegionToStart}
                    onCheckedChange={changeMoveRegionToStart}
                    disabled={submitting}
                />
                <AppField label={t("pitch_midi_export_output_path")} htmlFor={pathInputId}>
                    <div className="flex min-w-0 flex-1 gap-2">
                        <AppTextField
                            fullWidth={false}
                            id={pathInputId}
                            value={outputPath}
                            placeholder={t("pitch_midi_export_path_placeholder")}
                            onChange={(event) => {
                                settingsTouchedRef.current = true;
                                setOutputPath(event.target.value);
                            }}
                            onBlur={() => persistOutputPath(outputPath)}
                            disabled={submitting}
                        />
                        <AppButton
                            size="sm"
                            intent="default"
                            disabled={submitting}
                            onClick={() => void pickOutputPath()}
                        >
                            {t("pitch_midi_export_choose_path")}
                        </AppButton>
                    </div>
                </AppField>
                {submitting ? (
                    <div className="rounded border border-qt-border bg-qt-window p-2">
                        <ProgressBar
                            percentage={progressPercent}
                            label={`${progressLabel}${windowsText}`}
                            showCancel
                            onCancel={() => {
                                void coreApi.cancelPitchMidiExport().catch(() => undefined);
                            }}
                        />
                    </div>
                ) : null}
                {summary}
                {errorText ? (
                    <span className="hs-type-body" style={{ color: "var(--qt-danger-text)" }}>
                        {errorText}
                    </span>
                ) : null}
            </AppForm>
        </AppDialog>
    );
}
