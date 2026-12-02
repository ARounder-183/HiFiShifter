/**
 * MIDI **轨道选择器** —— 只做一件事：从一份 MIDI 文件里挑出要处理的轨道。
 *
 * # 三个 mode，同一张表
 *
 * | mode | 来源 | 主按钮 | 用途 |
 * |---|---|---|---|
 * | `import` | 文件 / 剪贴板 | 导入 | 把选中的轨道建到时间线的落点上 |
 * | `replace` | 文件 | 替换 | 用选中的轨道替换一条已有 MIDI 片段的内容 |
 * | `split` | 已有片段 | 拆分 | 把一条已有片段按轨道拆成多条 |
 *
 * 标题、描述、主按钮**由 mode 决定**。旧实现在"MIDI 片段"目标下仍然显示
 * "导入为音高参考块"的标题与按钮 —— 因为标题读的是另一个状态。把三者收进
 * 一张表之后，这种"控件与文案各说各话"的分支从结构上消失。
 *
 * # 为什么不再有"导入目标 / 角色 / tempo map"
 *
 * 角色是**内容属性**（`midi_take` ↔ `pitch_reference`），导入后随时能在片段
 * 右键菜单里转；tempo map 是**工程级**数据，走文件菜单的独立命令。把这两件事
 * 塞进轨道选择器，等于在"挑哪条轨道"的时候回答三个与轨道无关的问题。
 *
 * 剩下的三个高级选项都真正属于"怎么把轨道变成片段"：多轨合并、关闭开头空隙、
 * 音符 BPM。它们放在折叠区里，默认值就是绝大多数用户想要的。
 */
import React, { useCallback, useEffect, useRef, useState } from "react";
import { Flex, ScrollArea, RadioGroup } from "@radix-ui/themes";
import { useI18n } from "../../i18n/I18nProvider";
import { paramsApi } from "../../services/api/params";
import { settingsApi } from "../../services/api/settings";
import { AppButton, AppNumberField } from "../../ui";
import { AppDialog, type AppDialogAction } from "../../ui/Dialog";
import { AppForm, AppSwitchRow } from "../../ui/Field";
import { frontendLog } from "../../services/frontendLog";

/** MIDI 轨道信息（与后端返回结构对齐）。 */
interface MidiTrackInfo {
    index: number;
    name: string;
    note_count: number;
    min_note: number;
    max_note: number;
}

/** 选择器的三个职责。 */
export type MidiTrackPickMode = "import" | "replace" | "split";

/** 高级选项：只影响"怎么把轨道变成片段"。 */
export interface MidiTrackPickOptions {
    readonly multiTrackMerge: boolean;
    readonly closeLeadingGap: boolean;
    readonly noteBpmMode: string;
    readonly specifiedBpm?: number;
}

export interface MidiTrackSelectDialogProps {
    readonly open: boolean;
    readonly onOpenChange: (open: boolean) => void;
    readonly mode: MidiTrackPickMode;
    /** import / replace 的来源文件。 */
    readonly midiPath: string | null;
    /** 从剪贴板读取的 MIDI（与 midiPath 二选一）。 */
    readonly clipboardGuid?: string | null;
    /** split 的来源片段。 */
    readonly sourceClipId?: string | null;
    /** 落点（import 模式）。 */
    readonly dropTarget?: { trackId: string | null; startSec: number } | null;
    readonly onConfirm: (args: {
        readonly trackIndices: number[];
        readonly midiPath: string;
        readonly clipboardGuid?: string;
        readonly target: { trackId: string | null; startSec: number };
        readonly options: MidiTrackPickOptions;
    }) => void;
}

/** MIDI note number → 音名。 */
function noteToName(note: number): string {
    const names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
    const octave = Math.floor(note / 12) - 1;
    return `${names[note % 12]}${octave}`;
}

/** 三种 mode 的标题 / 描述 / 主按钮（唯一一张表）。 */
const MODE_TEXT = {
    import: {
        title: "midi_import_title",
        description: "midi_import_desc",
        button: "midi_import",
    },
    replace: {
        title: "midi_replace_title",
        description: "midi_replace_desc",
        button: "midi_replace_button",
    },
    split: {
        title: "midi_split_tracks_title",
        description: "midi_split_tracks_desc",
        button: "midi_split_tracks",
    },
} as const;

export const MidiTrackSelectDialog: React.FC<MidiTrackSelectDialogProps> = ({
    open,
    onOpenChange,
    mode,
    midiPath,
    clipboardGuid = null,
    dropTarget = null,
    onConfirm,
}) => {
    const { tf } = useI18n();
    const text = MODE_TEXT[mode];

    const [tracks, setTracks] = useState<MidiTrackInfo[]>([]);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [selectedTracks, setSelectedTracks] = useState<number[]>([]);
    const [initialBpm, setInitialBpm] = useState<number | null>(null);
    const [midiHasBpm, setMidiHasBpm] = useState<boolean>(true);
    const [advancedOpen, setAdvancedOpen] = useState(false);
    const [multiTrackMerge, setMultiTrackMerge] = useState(true);
    const [closeLeadingGap, setCloseLeadingGap] = useState(true);
    const [noteBpmMode, setNoteBpmMode] = useState<string>("midi");
    const [specifiedBpm, setSpecifiedBpm] = useState(120);
    const loadSeqRef = useRef(0);

    // 高级选项的出厂值与持久化：它们是"导入偏好"，不是工程数据。
    useEffect(() => {
        settingsApi
            .getUiSettings()
            .then((settings) => {
                if (settings?.midiMultiTrackMerge != null) {
                    setMultiTrackMerge(settings.midiMultiTrackMerge);
                }
                if (settings?.midiCloseLeadingGap != null) {
                    setCloseLeadingGap(settings.midiCloseLeadingGap);
                }
                if (settings?.midiNoteBpmMode != null) {
                    setNoteBpmMode(settings.midiNoteBpmMode);
                }
                if (settings?.midiSpecifiedBpm != null) {
                    setSpecifiedBpm(settings.midiSpecifiedBpm);
                }
            })
            .catch(() => {
                // 读不到设置时保持出厂默认。
            });
    }, []);

    const loadTracks = useCallback(
        (path: string, guid: string | null) => {
            const seq = ++loadSeqRef.current;
            setLoading(true);
            setError(null);
            const request = guid
                ? paramsApi.getMidiTracks("", guid)
                : paramsApi.getMidiTracks(path);
            request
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
                    frontendLog("error", "[midi_track_picker] load_tracks:error", err);
                    setError(tf("midi_import_failed"));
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
            // 关闭即作废在途加载：迟到的响应不得把上一份文件的轨道列表写进下一次打开。
            loadSeqRef.current += 1;
            setTracks([]);
            setError(null);
            setSelectedTracks([]);
            setInitialBpm(null);
            setAdvancedOpen(false);
            return;
        }
        if (!midiPath && !clipboardGuid) {
            setTracks([]);
            setError(tf("midi_no_file_selected"));
            setSelectedTracks([]);
            return;
        }
        loadTracks(midiPath ?? "", clipboardGuid);
        // `loadTracks` 只依赖 tf；把 mode 计入会导致"切 mode 重读文件"。
    }, [open, midiPath, clipboardGuid, loadTracks, tf]);

    const persistOption = useCallback((patch: Record<string, unknown>) => {
        void settingsApi.saveUiSettings(patch).catch(() => {
            // 偏好写不进去不影响本次导入。
        });
    }, []);

    const handleConfirm = useCallback(() => {
        if (selectedTracks.length === 0) return;
        onConfirm({
            trackIndices: selectedTracks,
            midiPath: midiPath ?? "",
            clipboardGuid: clipboardGuid ?? undefined,
            target: dropTarget ?? { trackId: null, startSec: 0 },
            options: {
                multiTrackMerge,
                closeLeadingGap,
                noteBpmMode,
                specifiedBpm: noteBpmMode === "specified" ? specifiedBpm : undefined,
            },
        });
        onOpenChange(false);
    }, [
        selectedTracks,
        midiPath,
        clipboardGuid,
        dropTarget,
        multiTrackMerge,
        closeLeadingGap,
        noteBpmMode,
        specifiedBpm,
        onConfirm,
        onOpenChange,
    ]);

    const showFooter = Boolean((midiPath || clipboardGuid) && !loading);
    const footerActions: AppDialogAction[] | undefined = !showFooter
        ? undefined
        : tracks.length === 0
          ? [{ id: "close", label: tf("kb_close"), onClick: () => onOpenChange(false) }]
          : [
                {
                    id: "close",
                    label: tf("kb_close"),
                    onClick: () => onOpenChange(false),
                },
                {
                    id: "confirm",
                    label: tf(text.button),
                    intent: "primary",
                    disabled: loading || selectedTracks.length === 0 || !!error,
                    autoClose: false,
                    onClick: handleConfirm,
                },
            ];

    return (
        <AppDialog
            open={open}
            onOpenChange={onOpenChange}
            title={tf(text.title)}
            description={tf(text.description)}
            size="md"
            actions={footerActions}
        >
            <Flex gap="2" mt="3">
                <AppButton
                    size="sm"
                    onClick={() => setSelectedTracks(tracks.map((track) => track.index))}
                >
                    {tf("midi_select_all")}
                </AppButton>
                <AppButton size="sm" onClick={() => setSelectedTracks([])}>
                    {tf("midi_deselect_all")}
                </AppButton>
                {initialBpm != null && (
                    <span
                        className="hs-type-label ml-auto self-center"
                        style={midiHasBpm ? undefined : { color: "var(--qt-danger-text)" }}
                    >
                        {midiHasBpm
                            ? tf("midi_midi_bpm_label").replace("{bpm}", initialBpm.toFixed(2))
                            : tf("midi_no_bpm")}
                    </span>
                )}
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

            {!loading && !error && tracks.length === 0 && (
                <Flex py="4" justify="center">
                    <span className="hs-type-muted">{tf("midi_no_tracks")}</span>
                </Flex>
            )}

            {!loading && tracks.length > 0 && (
                <>
                    <ScrollArea
                        style={{ maxHeight: 240 }}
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
                                                    .replace("{min}", noteToName(track.min_note))
                                                    .replace("{max}", noteToName(track.max_note))}
                                            </span>
                                        </Flex>
                                    </Flex>
                                </label>
                            ))}
                        </Flex>
                    </ScrollArea>

                    {mode !== "split" && (
                        <Flex direction="column" gap="2" mt="3">
                            <AppButton
                                size="sm"
                                emphasis="soft"
                                aria-expanded={advancedOpen}
                                onClick={() => setAdvancedOpen((openNow) => !openNow)}
                            >
                                {tf("midi_import_advanced")}
                            </AppButton>
                            {advancedOpen && (
                                <Flex
                                    direction="column"
                                    gap="2"
                                    className="rounded border border-qt-border p-2"
                                >
                                    {mode === "import" && (
                                        <AppForm booleanRow="leading">
                                            <AppSwitchRow
                                                control="checkbox"
                                                label={tf("midi_multi_track_merge")}
                                                checked={multiTrackMerge}
                                                onCheckedChange={(checked) => {
                                                    setMultiTrackMerge(checked);
                                                    persistOption({ midiMultiTrackMerge: checked });
                                                }}
                                            />
                                        </AppForm>
                                    )}
                                    <AppForm booleanRow="leading">
                                        <AppSwitchRow
                                            control="checkbox"
                                            label={tf("midi_close_leading_gap")}
                                            checked={closeLeadingGap}
                                            onCheckedChange={(checked) => {
                                                setCloseLeadingGap(checked);
                                                persistOption({ midiCloseLeadingGap: checked });
                                            }}
                                        />
                                    </AppForm>
                                    <Flex direction="column" gap="1">
                                        <span className="hs-type-label font-medium">
                                            {tf("midi_note_bpm")}
                                        </span>
                                        <RadioGroup.Root
                                            value={
                                                !midiHasBpm && noteBpmMode === "midi"
                                                    ? "project"
                                                    : noteBpmMode
                                            }
                                            onValueChange={(value) => {
                                                setNoteBpmMode(value);
                                                persistOption({ midiNoteBpmMode: value });
                                            }}
                                        >
                                            <Flex direction="column" gap="1">
                                                <label
                                                    className={`flex items-center gap-1 ${
                                                        midiHasBpm ? "cursor-pointer" : "opacity-50"
                                                    }`}
                                                >
                                                    <RadioGroup.Item
                                                        value="midi"
                                                        disabled={!midiHasBpm}
                                                    />
                                                    <span className="hs-type-label">
                                                        {tf("midi_note_bpm_midi")}
                                                    </span>
                                                </label>
                                                <label className="flex items-center gap-1 cursor-pointer">
                                                    <RadioGroup.Item value="project" />
                                                    <span className="hs-type-label">
                                                        {tf("midi_note_bpm_project")}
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
                                                    >
                                                        <AppNumberField
                                                            value={specifiedBpm}
                                                            unit="bpm"
                                                            min={1}
                                                            max={999}
                                                            width={80}
                                                            ariaLabel={tf(
                                                                "midi_note_bpm_specified",
                                                            )}
                                                            onCommit={(next) => {
                                                                setSpecifiedBpm(next);
                                                                persistOption({
                                                                    midiSpecifiedBpm: next,
                                                                });
                                                            }}
                                                        />
                                                        <span className="hs-type-caption">
                                                            {tf("midi_specified_bpm_placeholder")}
                                                        </span>
                                                    </Flex>
                                                )}
                                            </Flex>
                                        </RadioGroup.Root>
                                    </Flex>
                                </Flex>
                            )}
                        </Flex>
                    )}
                </>
            )}
        </AppDialog>
    );
};
