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
import { applyMidiCreatePayload } from "../../../features/session/sessionSlice";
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
            const request = {
                trackId: trackId || null,
                startSec,
                lengthSec,
                name,
                pitchSource,
            };
            if (hostMode() === "plugin") {
                const created = await paramsApi.createMidiItem(request);
                if (created?.ok === false) {
                    setError(String(created.error ?? "create_failed"));
                    return;
                }
                /*
                 * 【绝不按名字猜】回包里的 `imported_clip_id` 是刚建出来的那一条的
                 * **唯一**身份。旧实现去时间线里按"名字 + 起点"找 —— 同名旧片段会让
                 * 后续编辑写进别人的内容，而且每次都多拉一次全量时间线。
                 */
                if (!created.imported_clip_id) {
                    setError("create_failed");
                    return;
                }
                onCreated?.(created.imported_clip_id);
            } else {
                const result = await paramsApi.createMidiClip(request);
                if (!result.ok || !result.clipId) {
                    setError(String(result.error ?? "create_failed"));
                    return;
                }
                // 作用域载荷：只描述新建的这一条片段（按 id 合并，不拉全量）。
                if (result.payload) dispatch(applyMidiCreatePayload(result.payload));
                onCreated?.(result.clipId);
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
