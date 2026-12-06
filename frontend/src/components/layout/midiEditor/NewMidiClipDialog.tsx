/**
 * 新建 MIDI 片段对话框。
 *
 * 【为什么在插件里走 `createMidiItem`】插件的片段是宿主清单的投影，只能通过
 * "在宿主里建一个 MIDI item"来创建；独立 App 直接建本地片段。两条路径的差别
 * 只在这里，UI 完全一致。
 */

import React from "react";

import { useAppDispatch, useAppSelector } from "../../../app/hooks";
import { useI18n } from "../../../i18n/I18nProvider";
import { fetchTimeline } from "../../../features/session/sessionSlice";
import { paramsApi } from "../../../services/api/params";
import { hostMode } from "../../../services/hostCapabilities";
import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm, AppSwitchRow, AppTextField } from "../../../ui/Field";
import { AppNumberField, AppSelect } from "../../../ui";
import { formatDurationText } from "../timeline/timeValueText";

interface Props {
    open: boolean;
    onOpenChange: (open: boolean) => void;
    onCreated?: (clipId: string | null) => void;
}

export function NewMidiClipDialog({ open, onOpenChange, onCreated }: Props) {
    const dispatch = useAppDispatch();
    const { t, tf, tVars } = useI18n();
    const tracks = useAppSelector((state) => state.session.tracks);
    const selectedTrackId = useAppSelector((state) => state.session.selectedTrackId);
    const playheadSec = useAppSelector((state) => state.session.playheadSec);
    const clips = useAppSelector((state) => state.session.clips);
    const bpm = useAppSelector((state) => state.session.bpm);
    const primaryTimeUnit = useAppSelector((state) => state.session.primaryTimeUnit);
    const secondaryTimeUnit = useAppSelector((state) => state.session.secondaryTimeUnit);
    const grid = useAppSelector((state) => state.session.grid);
    const beatsPerBar = useAppSelector((state) => state.session.project?.beatsPerBar ?? 4);
    const timeContext = React.useMemo(
        () => ({ primaryTimeUnit, secondaryTimeUnit, bpm, beatsPerBar, grid }),
        [primaryTimeUnit, secondaryTimeUnit, bpm, beatsPerBar, grid],
    );
    const [trackId, setTrackId] = React.useState<string>("");
    const [startSec, setStartSec] = React.useState(0);
    const [lengthSec, setLengthSec] = React.useState(4);
    const [name, setName] = React.useState("MIDI 1");
    const [pitchSource, setPitchSource] = React.useState(false);
    const [busy, setBusy] = React.useState(false);
    const [error, setError] = React.useState("");
    // 名称输入框的 id：`AppField` 靠 `htmlFor` 把标签和控件连起来，点标签即聚焦。
    // 用 `useId` 而不是写死字符串 —— 两个 MIDI 面板同时开着时静态 id 会撞。
    const nameFieldId = React.useId();

    React.useEffect(() => {
        if (!open) return;
        setTrackId(selectedTrackId ?? tracks[0]?.id ?? "");
        setStartSec(Math.max(0, Number(playheadSec) || 0));
        setLengthSec(4);
        /*
         * 默认名走**本地化模板**（`midi_default_clip_name` = "MIDI {n}"），
         * 序号取"工程里现有的 MIDI 片段数 + 1"。硬编码 "MIDI 1" 在五个语言里
         * 都是英文，而且第二条片段仍然叫 "MIDI 1" —— 两条同名片段在时间轴上
         * 无法区分。
         */
        const midiCount = clips.filter(
            (clip) => clip.midiContentKind != null || clip.midiNoteCount != null,
        ).length;
        setName(tVars("midi_default_clip_name", { n: midiCount + 1 }));
        setPitchSource(false);
        setError("");
    }, [open, playheadSec, selectedTrackId, tracks, clips, tVars]);

    async function create() {
        setBusy(true);
        setError("");
        try {
            if (hostMode() === "plugin") {
                const createdResult = await paramsApi.createMidiItem(
                    trackId || null,
                    startSec,
                    lengthSec,
                    name,
                    pitchSource,
                );
                if (createdResult?.ok === false) {
                    setError(String(createdResult.error ?? "create_failed"));
                    return;
                }
                const timeline = await dispatch(fetchTimeline()).unwrap();
                const created = timeline.clips.find(
                    (clip) =>
                        clip.name === name &&
                        Math.abs(clip.start_sec - startSec) < 1e-3 &&
                        clip.midi_content_kind != null,
                );
                if (!created) {
                    setError("create_failed");
                    return;
                }
                onCreated?.(created.id);
            } else {
                const result = await paramsApi.createMidiClip(
                    trackId || null,
                    startSec,
                    lengthSec,
                    name,
                    pitchSource,
                );
                if (result.ok === false) {
                    setError(String(result.error ?? "create_failed"));
                    return;
                }
                const clipId = result.created_clip_ids?.[0] ?? null;
                await dispatch(fetchTimeline()).unwrap();
                onCreated?.(clipId);
            }
            onOpenChange(false);
        } catch (cause) {
            setError(String(cause));
        } finally {
            setBusy(false);
        }
    }

    return (
        <AppDialog
            open={open}
            onOpenChange={onOpenChange}
            title={tf("midi_new_clip_title")}
            size="sm"
            actions={[
                { id: "cancel", label: tf("cancel"), onClick: () => onOpenChange(false) },
                {
                    id: "create",
                    label: tf("midi_new_clip_create"),
                    intent: "primary",
                    disabled: busy,
                    onClick: () => void create(),
                },
            ]}
        >
            <AppForm>
                <AppField label={tf("midi_new_clip_track")}>
                    <AppSelect
                        value={trackId}
                        onValueChange={setTrackId}
                        options={tracks.map((track) => ({ value: track.id, label: track.name }))}
                    />
                </AppField>
                <AppField
                    label={tf("midi_new_clip_start")}
                    hint={formatDurationText(startSec, timeContext)}
                >
                    <AppNumberField
                        value={startSec}
                        unit="clipSeconds"
                        suffix="s"
                        min={0}
                        onCommit={(value) => setStartSec(Math.max(0, value))}
                    />
                </AppField>
                <AppField
                    label={tf("midi_new_clip_length")}
                    hint={formatDurationText(lengthSec, timeContext)}
                >
                    <AppNumberField
                        value={lengthSec}
                        unit="clipSeconds"
                        suffix="s"
                        min={0.1}
                        onCommit={(value) => setLengthSec(Math.max(0.1, value))}
                    />
                </AppField>
                <AppField label={tf("midi_new_clip_name")} htmlFor={nameFieldId}>
                    <AppTextField
                        id={nameFieldId}
                        type="text"
                        maxLength={200}
                        value={name}
                        onChange={(event) => setName(event.target.value)}
                    />
                </AppField>
                {/*
                 * 【为什么是一个开关而不是"角色"下拉】角色是互斥的；来源不是 ——
                 * 一条 take 可以既是可编辑的 MIDI，又是人声音高线的来源。这里只问
                 * "建出来要不要顺便当来源"，之后随时可以在菜单里改。
                 */}
                <AppSwitchRow
                    label={t("midi_pitch_source_enabled")}
                    checked={pitchSource}
                    onCheckedChange={setPitchSource}
                />
                {error ? <div className="text-qt-xs text-qt-danger-text">{error}</div> : null}
                <div className="text-qt-xs text-qt-text-muted">{t("midi_new_clip_hint")}</div>
            </AppForm>
        </AppDialog>
    );
}
