/**
 * 「导入 MIDI 到音高曲线」——参数编辑器自己的导入器。
 *
 * 【为什么与 `MidiTrackSelectDialog` 分成两个对话框】那个是**轨道选择器**，只做
 * 一件事：从一份 MIDI 文件里挑出要导入的轨道。它所属的流程是"把文件变成时间线
 * 上的片段"（导入 / 替换 / 按轨道拆分）。而本对话框回答的是完全不同的另一件事：
 * 把音符写进**当前参数曲线**的选区里 —— 它有导入位置、填补空隙、Compose 前置
 * 校验这些只对音高编辑有意义的选项，没有角色、没有"建成片段"、没有 tempo map。
 *
 * 旧实现把两件事塞进同一个 1251 行的模态：五个正交决策里三个只在某些目标下
 * 有效，于是任何一格漏判都会给出一个无效控件（用户引用的"导入 MIDI 为音高参考块"
 * 就是这一格的产物）。拆开之后，两边都不再需要"按目标隐藏控件"的分支。
 */
import React, { useCallback, useEffect, useRef, useState } from "react";
import { Flex, ScrollArea, RadioGroup } from "@radix-ui/themes";
import { useI18n } from "../../i18n/I18nProvider";
import { paramsApi } from "../../services/api/params";
import { AppButton, AppNumberField } from "../../ui";
import { AppDialog, type AppDialogAction } from "../../ui/Dialog";
import { AppForm, AppSwitchRow, AppTextField } from "../../ui/Field";
import { frontendLog } from "../../services/frontendLog";

/** MIDI 轨道信息（与后端返回结构对齐）。 */
interface MidiTrackInfo {
    index: number;
    name: string;
    note_count: number;
    min_note: number;
    max_note: number;
}

export interface MidiPitchImportDialogProps {
    readonly open: boolean;
    readonly onOpenChange: (open: boolean) => void;
    /** 已经选定的文件；null = 由用户在对话框里浏览或读剪贴板。 */
    readonly midiPath: string | null;
    readonly clipboardGuid?: string | null;
    /**
     * 参数编辑器的多选区（每段 startFrame/frameCount）。
     * 导入时音符对齐首段起点，且只写入落在任一段内的帧 —— 断层保持原值。
     */
    readonly selectionRanges?: Array<{ startFrame: number; frameCount: number }>;
    /** selection 模式是否可用（有选区且当前为选择工具）。 */
    readonly selectionAvailable?: boolean;
    readonly importPosition?: string;
    readonly onImportPositionChange?: (position: string) => void;
    readonly fillGaps?: boolean;
    readonly onFillGapsChange?: (fillGaps: boolean) => void;
    readonly projectBpm?: number;
    readonly importBpmAsProject?: boolean;
    readonly onImportBpmAsProjectChange?: (v: boolean) => void;
    readonly noteBpmMode?: string;
    readonly onNoteBpmModeChange?: (v: string) => void;
    readonly specifiedBpm?: number;
    readonly onSpecifiedBpmChange?: (v: number) => void;
    readonly closeLeadingGap?: boolean;
    readonly onCloseLeadingGapChange?: (v: boolean) => void;
    /** 根轨是否已开启 Compose（用于前置校验）。 */
    readonly rootTrackComposeEnabled?: boolean;
    readonly onRequestEnableCompose?: () => void;
    readonly onImported?: (result: { notes_imported: number; frames_touched: number }) => void;
}

/** MIDI note number → 音名。 */
function noteToName(note: number): string {
    const names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
    const octave = Math.floor(note / 12) - 1;
    return `${names[note % 12]}${octave}`;
}

export const MidiPitchImportDialog: React.FC<MidiPitchImportDialogProps> = ({
    open,
    onOpenChange,
    midiPath,
    clipboardGuid = null,
    selectionRanges,
    selectionAvailable = false,
    importPosition = "selection",
    onImportPositionChange,
    fillGaps = false,
    onFillGapsChange,
    projectBpm,
    importBpmAsProject = false,
    onImportBpmAsProjectChange,
    noteBpmMode = "midi",
    onNoteBpmModeChange,
    specifiedBpm = 120,
    onSpecifiedBpmChange,
    closeLeadingGap = true,
    onCloseLeadingGapChange,
    rootTrackComposeEnabled,
    onRequestEnableCompose,
    onImported,
}) => {
    const { tf, tVars } = useI18n();

    const [tracks, setTracks] = useState<MidiTrackInfo[]>([]);
    const [loading, setLoading] = useState(false);
    const [importing, setImporting] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [selectedTracks, setSelectedTracks] = useState<number[]>([]);
    const [localMidiPath, setLocalMidiPath] = useState<string | null>(null);
    const [localClipboardGuid, setLocalClipboardGuid] = useState<string | null>(null);
    const [initialBpm, setInitialBpm] = useState<number | null>(null);
    const [midiHasBpm, setMidiHasBpm] = useState<boolean>(true);
    const [composeConfirmOpen, setComposeConfirmOpen] = useState(false);
    const [readingClipboard, setReadingClipboard] = useState(false);
    const autoReadTriedRef = useRef(false);
    const loadSeqRef = useRef(0);

    const effectivePath = localMidiPath ?? midiPath;
    const effectiveClipboardGuid = localClipboardGuid ?? clipboardGuid;

    const loadTracks = useCallback(
        (path: string) => {
            const seq = ++loadSeqRef.current;
            setLoading(true);
            setError(null);
            paramsApi
                .getMidiTracks(path)
                .then((res) => {
                    if (seq !== loadSeqRef.current) return;
                    if (res.ok && res.tracks) {
                        setTracks(res.tracks);
                        setInitialBpm(res.initial_bpm ?? null);
                        setMidiHasBpm(res.has_bpm ?? true);
                        setSelectedTracks(res.tracks.map((track) => track.index));
                    } else {
                        setError(res.error ?? tf("midi_import_failed"));
                        setTracks([]);
                        setInitialBpm(null);
                        setMidiHasBpm(true);
                    }
                })
                .catch((err) => {
                    frontendLog("error", "[midi_pitch_import] load_tracks:error", err);
                    setError(tf("midi_import_failed"));
                    setTracks([]);
                    setInitialBpm(null);
                    setMidiHasBpm(true);
                })
                .finally(() => setLoading(false));
        },
        [tf],
    );

    const loadTracksFromClipboard = useCallback(
        (guid: string) => {
            const seq = ++loadSeqRef.current;
            setLoading(true);
            setError(null);
            paramsApi
                .getMidiTracks("", guid)
                .then((res) => {
                    if (seq !== loadSeqRef.current) return;
                    if (res.ok && res.tracks) {
                        setTracks(res.tracks);
                        setInitialBpm(res.initial_bpm ?? null);
                        setMidiHasBpm(res.has_bpm ?? true);
                        setSelectedTracks(res.tracks.map((track) => track.index));
                    } else {
                        setError(res.error ?? tf("midi_clipboard_read_failed"));
                        setTracks([]);
                        setInitialBpm(null);
                        setMidiHasBpm(true);
                    }
                })
                .catch((err) => {
                    frontendLog("error", "[midi_pitch_import] load_clipboard:error", err);
                    setError(tf("midi_clipboard_read_failed"));
                    setTracks([]);
                    setInitialBpm(null);
                    setMidiHasBpm(true);
                })
                .finally(() => setLoading(false));
        },
        [tf],
    );

    useEffect(() => {
        if (!open) {
            loadSeqRef.current += 1;
            setTracks([]);
            setError(null);
            setSelectedTracks([]);
            setInitialBpm(null);
            return;
        }
        if (effectiveClipboardGuid) {
            if (tracks.length === 0) loadTracksFromClipboard(effectiveClipboardGuid);
            return;
        }
        if (!effectivePath) {
            setTracks([]);
            setError(null);
            setSelectedTracks([]);
            setInitialBpm(null);
            return;
        }
        loadTracks(effectivePath);
    }, [open, effectivePath, effectiveClipboardGuid, loadTracks, loadTracksFromClipboard]); // eslint-disable-line react-hooks/exhaustive-deps -- tracks.length 不参与：轨道列表变化不该触发重新加载

    useEffect(() => {
        if (!open) {
            setLocalMidiPath(null);
            setLocalClipboardGuid(null);
            setInitialBpm(null);
            setMidiHasBpm(true);
            setReadingClipboard(false);
            autoReadTriedRef.current = false;
        }
    }, [open]);

    // 没有来源时自动读一次剪贴板（参数编辑器里"从 REAPER 复制 MIDI 再导入"的常用路径）。
    useEffect(() => {
        if (!open || effectivePath || effectiveClipboardGuid) return;
        if (autoReadTriedRef.current) return;
        autoReadTriedRef.current = true;
        paramsApi
            .readMidiClipboardToMemory()
            .then((res) => {
                if (res.ok && res.guid) {
                    setLocalClipboardGuid(res.guid);
                    if (res.tracks && res.tracks.length > 0) {
                        setTracks(res.tracks);
                        setInitialBpm(res.initial_bpm ?? null);
                        setMidiHasBpm(res.has_bpm ?? true);
                        setSelectedTracks(res.tracks.map((track) => track.index));
                    }
                }
            })
            .catch(() => {
                // 剪贴板里没有 MIDI：静默忽略。
            });
    }, [open, effectivePath, effectiveClipboardGuid]);

    const handleBrowse = useCallback(async () => {
        try {
            const coreApi = (await import("../../services/api/core")).coreApi;
            const picked = await coreApi.openMidiDialog();
            if (!(picked as { ok?: boolean }).ok) return;
            if ((picked as { canceled?: boolean }).canceled || !(picked as { path?: string }).path)
                return;
            setLocalMidiPath((picked as { path: string }).path);
            setLocalClipboardGuid(null);
            setError(null);
        } catch {
            // 静默忽略。
        }
    }, []);

    const handleReadClipboard = useCallback(async () => {
        setReadingClipboard(true);
        setError(null);
        try {
            const res = await paramsApi.readMidiClipboardToMemory();
            if (res.ok && res.guid) {
                setLocalMidiPath(null);
                setLocalClipboardGuid(res.guid);
                if (res.tracks && res.tracks.length > 0) {
                    setTracks(res.tracks);
                    setInitialBpm(res.initial_bpm ?? null);
                    setMidiHasBpm(res.has_bpm ?? true);
                    setSelectedTracks(res.tracks.map((track) => track.index));
                }
            } else {
                setError(tf(res.error ?? "midi_clipboard_read_failed"));
            }
        } catch {
            setError(tf("midi_clipboard_read_failed"));
        } finally {
            setReadingClipboard(false);
        }
    }, [tf]);

    const runImport = useCallback(async () => {
        const midiSrc = effectivePath ?? "";
        const trackIndices = selectedTracks;
        let effectivePosition = importPosition;
        if (effectivePosition === "selection") {
            if (selectionRanges == null || selectionRanges.length === 0 || !selectionAvailable) {
                effectivePosition = "playhead";
            }
        }
        const rangesForImport = effectivePosition === "selection" ? selectionRanges : undefined;
        setImporting(true);
        try {
            const res = await paramsApi.importMidiToPitch(
                midiSrc,
                trackIndices,
                rangesForImport,
                fillGaps || undefined,
                noteBpmMode,
                noteBpmMode === "specified" ? specifiedBpm : undefined,
                importBpmAsProject || undefined,
                effectiveClipboardGuid ?? undefined,
                closeLeadingGap,
            );
            if (res.ok) {
                onImported?.({
                    notes_imported: res.notes_imported ?? 0,
                    frames_touched: res.frames_touched ?? 0,
                });
                onOpenChange(false);
            } else {
                const knownErrors: Record<string, string> = {
                    file_not_found: tf("midi_file_not_found"),
                    no_notes_in_track: tf("midi_no_notes"),
                    no_frames_touched: tf("midi_no_frames_touched"),
                    no_pitch_line_selected: tf("vs_paste_no_pitch_line"),
                    pitch_requires_compose: tf("pitch_requires_compose"),
                    pitch_requires_algo: tf("pitch_requires_algo"),
                };
                setError(knownErrors[res.error ?? ""] ?? res.error ?? tf("midi_import_failed"));
            }
        } catch (err) {
            frontendLog("error", "[midi_pitch_import] import:error", err);
            setError(tf("midi_import_failed"));
        } finally {
            setImporting(false);
        }
    }, [
        effectivePath,
        effectiveClipboardGuid,
        selectedTracks,
        importPosition,
        selectionRanges,
        selectionAvailable,
        fillGaps,
        noteBpmMode,
        specifiedBpm,
        importBpmAsProject,
        closeLeadingGap,
        onImported,
        onOpenChange,
        tf,
    ]);

    const handleImport = useCallback(() => {
        if ((!effectivePath && !effectiveClipboardGuid) || selectedTracks.length === 0) return;
        if (rootTrackComposeEnabled === false) {
            setComposeConfirmOpen(true);
            return;
        }
        void runImport();
    }, [effectivePath, effectiveClipboardGuid, selectedTracks, rootTrackComposeEnabled, runImport]);

    const handleComposeConfirm = useCallback(() => {
        setComposeConfirmOpen(false);
        onRequestEnableCompose?.();
        void runImport();
    }, [onRequestEnableCompose, runImport]);

    const displayNoteBpmMode = !midiHasBpm && noteBpmMode === "midi" ? "project" : noteBpmMode;
    const showFooter = Boolean((effectivePath || effectiveClipboardGuid) && !loading);
    const footerActions: AppDialogAction[] | undefined = !showFooter
        ? undefined
        : tracks.length === 0
          ? [{ id: "close", label: tf("kb_close"), onClick: () => onOpenChange(false) }]
          : [
                {
                    id: "close",
                    label: tf("kb_close"),
                    disabled: importing,
                    onClick: () => onOpenChange(false),
                },
                {
                    id: "import",
                    label: importing ? tf("midi_importing") : tf("midi_import"),
                    intent: "primary",
                    disabled: importing || loading || selectedTracks.length === 0 || !!error,
                    autoClose: false,
                    onClick: handleImport,
                },
            ];

    return (
        <>
            <AppDialog
                open={open}
                onOpenChange={onOpenChange}
                title={tf("midi_pitch_import_title")}
                description={tf("midi_pitch_import_desc")}
                size="md"
                actions={footerActions}
            >
                <Flex direction="column" gap="1" mt="3">
                    <span className="hs-type-label font-medium">{tf("midi_file_path")}</span>
                    <Flex gap="2" align="center" wrap="wrap">
                        <AppTextField
                            type="text"
                            fullWidth={false}
                            readOnly
                            tone={effectivePath || effectiveClipboardGuid ? "default" : "muted"}
                            value={
                                effectiveClipboardGuid
                                    ? tVars("midi_clipboard_midi_file", {
                                          file: effectiveClipboardGuid + ".mid",
                                      })
                                    : effectivePath
                                      ? effectivePath
                                      : tf("midi_no_file_selected")
                            }
                        />
                        <AppButton size="sm" onClick={handleBrowse} disabled={importing}>
                            {tf("midi_browse")}
                        </AppButton>
                        <AppButton
                            size="sm"
                            onClick={handleReadClipboard}
                            disabled={importing || readingClipboard}
                        >
                            {readingClipboard ? tf("midi_importing") : tf("midi_read_clipboard")}
                        </AppButton>
                    </Flex>
                </Flex>

                {loading && (
                    <Flex justify="center" py="4">
                        <span className="hs-type-muted">{tf("common_loading")}</span>
                    </Flex>
                )}

                {error && (
                    <Flex py="2">
                        <span className="hs-type-body" style={{ color: "var(--qt-danger-text)" }}>
                            {error}
                        </span>
                    </Flex>
                )}

                {effectivePath && !loading && !error && tracks.length === 0 && (
                    <Flex py="4" justify="center">
                        <span className="hs-type-muted">{tf("midi_no_tracks")}</span>
                    </Flex>
                )}

                {!loading && tracks.length > 0 && (
                    <>
                        <Flex gap="2" mt="3">
                            <AppButton
                                size="sm"
                                onClick={() =>
                                    setSelectedTracks(tracks.map((track) => track.index))
                                }
                            >
                                {tf("midi_select_all")}
                            </AppButton>
                            <AppButton size="sm" onClick={() => setSelectedTracks([])}>
                                {tf("midi_deselect_all")}
                            </AppButton>
                            {initialBpm != null && (
                                <span
                                    className="hs-type-label ml-auto self-center"
                                    style={
                                        midiHasBpm ? undefined : { color: "var(--qt-danger-text)" }
                                    }
                                >
                                    {midiHasBpm
                                        ? tf("midi_midi_bpm_label").replace(
                                              "{bpm}",
                                              initialBpm.toFixed(2),
                                          )
                                        : tf("midi_no_bpm")}
                                </span>
                            )}
                        </Flex>

                        <ScrollArea
                            style={{ maxHeight: 200 }}
                            className="hs-scroll-area mt-2 rounded border border-qt-border"
                        >
                            <Flex direction="column" gap="0">
                                {tracks.map((track) => (
                                    <label
                                        key={track.index}
                                        className="flex items-center gap-2 px-3 py-2 hover:bg-qt-highlight cursor-pointer border-b border-qt-border last:border-b-0"
                                    >
                                        <AppForm booleanRow="leading">
                                            <AppSwitchRow
                                                control="checkbox"
                                                ariaLabel={track.name || `Track ${track.index + 1}`}
                                                checked={selectedTracks.includes(track.index)}
                                                onCheckedChange={(next) => {
                                                    setSelectedTracks(
                                                        next
                                                            ? [...selectedTracks, track.index]
                                                            : selectedTracks.filter(
                                                                  (index) => index !== track.index,
                                                              ),
                                                    );
                                                }}
                                            />
                                        </AppForm>
                                        <Flex direction="column" gap="0" className="flex-1 min-w-0">
                                            <span className="hs-type-label font-medium truncate">
                                                {track.name || `Track ${track.index + 1}`}
                                            </span>
                                            <Flex gap="2">
                                                <span className="hs-type-caption">
                                                    {tf("midi_track_notes").replace(
                                                        "{count}",
                                                        String(track.note_count),
                                                    )}
                                                </span>
                                                <span className="hs-type-caption">
                                                    {tf("midi_track_range")
                                                        .replace(
                                                            "{min}",
                                                            noteToName(track.min_note),
                                                        )
                                                        .replace(
                                                            "{max}",
                                                            noteToName(track.max_note),
                                                        )}
                                                </span>
                                            </Flex>
                                        </Flex>
                                    </label>
                                ))}
                            </Flex>
                        </ScrollArea>

                        <AppForm
                            booleanRow="leading"
                            className={`mt-3 ${midiHasBpm ? "" : "opacity-50"}`}
                        >
                            <AppSwitchRow
                                control="checkbox"
                                label={tf("midi_import_bpm_as_project")}
                                checked={importBpmAsProject}
                                disabled={!midiHasBpm}
                                onCheckedChange={(checked) => onImportBpmAsProjectChange?.(checked)}
                            />
                        </AppForm>

                        <Flex direction="column" gap="1" mt="2">
                            <span className="hs-type-label font-medium">{tf("midi_note_bpm")}</span>
                            <RadioGroup.Root
                                value={displayNoteBpmMode}
                                onValueChange={(value) => onNoteBpmModeChange?.(value)}
                            >
                                <Flex direction="column" gap="1">
                                    <label
                                        className={`flex items-center gap-1 ${
                                            midiHasBpm ? "cursor-pointer" : "opacity-50"
                                        }`}
                                    >
                                        <RadioGroup.Item value="midi" disabled={!midiHasBpm} />
                                        <span className="hs-type-label">
                                            {tf("midi_note_bpm_midi")}
                                        </span>
                                    </label>
                                    <label className="flex items-center gap-1 cursor-pointer">
                                        <RadioGroup.Item value="project" />
                                        <span className="hs-type-label">
                                            {tf("midi_note_bpm_project")}
                                            {projectBpm != null
                                                ? ` (${projectBpm.toFixed(2)} BPM)`
                                                : ""}
                                        </span>
                                    </label>
                                    <label className="flex items-center gap-1 cursor-pointer">
                                        <RadioGroup.Item value="specified" />
                                        <span className="hs-type-label">
                                            {tf("midi_note_bpm_specified")}
                                        </span>
                                    </label>
                                    {noteBpmMode === "specified" && (
                                        <Flex
                                            gap="2"
                                            align="center"
                                            className="ml-5 mt-1"
                                            wrap="wrap"
                                        >
                                            <AppNumberField
                                                value={specifiedBpm}
                                                unit="bpm"
                                                min={1}
                                                max={999}
                                                width={80}
                                                ariaLabel={tf("midi_note_bpm_specified")}
                                                onCommit={(next) => onSpecifiedBpmChange?.(next)}
                                            />
                                            <span className="hs-type-caption">
                                                {tf("midi_specified_bpm_placeholder")}
                                            </span>
                                        </Flex>
                                    )}
                                </Flex>
                            </RadioGroup.Root>
                        </Flex>

                        <Flex direction="column" gap="1" mt="3">
                            <span className="hs-type-label font-medium">
                                {tf("midi_import_position")}
                            </span>
                            <RadioGroup.Root
                                value={
                                    importPosition === "selection" && !selectionAvailable
                                        ? "playhead"
                                        : importPosition
                                }
                                onValueChange={(value) => onImportPositionChange?.(value)}
                            >
                                <Flex gap="3">
                                    <label className="flex items-center gap-1 cursor-pointer">
                                        <RadioGroup.Item value="projectStart" />
                                        <span className="hs-type-label">
                                            {tf("midi_import_position_start")}
                                        </span>
                                    </label>
                                    <label className="flex items-center gap-1 cursor-pointer">
                                        <RadioGroup.Item value="playhead" />
                                        <span className="hs-type-label">
                                            {tf("midi_import_position_playhead")}
                                        </span>
                                    </label>
                                    <label className="flex items-center gap-1 cursor-pointer">
                                        <RadioGroup.Item
                                            value="selection"
                                            disabled={!selectionAvailable}
                                        />
                                        <span
                                            className="hs-type-label"
                                            style={
                                                selectionAvailable
                                                    ? undefined
                                                    : { color: "var(--qt-text-muted)" }
                                            }
                                        >
                                            {tf("midi_import_position_selection")}
                                        </span>
                                    </label>
                                </Flex>
                            </RadioGroup.Root>
                        </Flex>

                        <AppForm booleanRow="leading" className="mt-3">
                            <AppSwitchRow
                                control="checkbox"
                                label={tf("midi_fill_gaps")}
                                checked={fillGaps}
                                onCheckedChange={(checked) => onFillGapsChange?.(checked)}
                            />
                        </AppForm>

                        <AppForm booleanRow="leading" className="mt-3">
                            <AppSwitchRow
                                control="checkbox"
                                label={tf("midi_close_leading_gap")}
                                checked={closeLeadingGap}
                                onCheckedChange={(checked) => onCloseLeadingGapChange?.(checked)}
                            />
                        </AppForm>
                    </>
                )}
            </AppDialog>

            <AppDialog
                open={composeConfirmOpen}
                onOpenChange={setComposeConfirmOpen}
                title={tf("midi_compose_required_title")}
                message={tf("midi_compose_required_message")}
                size="sm"
                actions={[
                    {
                        id: "cancel",
                        label: tf("cancel"),
                        onClick: () => setComposeConfirmOpen(false),
                    },
                    {
                        id: "confirm",
                        label: tf("ok"),
                        intent: "primary",
                        onClick: handleComposeConfirm,
                    },
                ]}
            />
        </>
    );
};
