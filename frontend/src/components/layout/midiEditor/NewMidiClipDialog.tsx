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
import { AppField, AppForm } from "../../../ui/Field";
import { AppNumberField, AppSelect } from "../../../ui";

interface Props {
    open: boolean;
    onOpenChange: (open: boolean) => void;
    onCreated?: (clipId: string | null) => void;
}

export function NewMidiClipDialog({ open, onOpenChange, onCreated }: Props) {
    const dispatch = useAppDispatch();
    const { t, tf } = useI18n();
    const tracks = useAppSelector((state) => state.session.tracks);
    const selectedTrackId = useAppSelector((state) => state.session.selectedTrackId);
    const playheadSec = useAppSelector((state) => state.session.playheadSec);
    const [trackId, setTrackId] = React.useState<string>("");
    const [startSec, setStartSec] = React.useState(0);
    const [lengthSec, setLengthSec] = React.useState(4);
    const [name, setName] = React.useState("MIDI 1");
    const [role, setRole] = React.useState<"midi_take" | "pitch_reference">("midi_take");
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
        setName("MIDI 1");
        setRole("midi_take");
        setError("");
    }, [open, playheadSec, selectedTrackId, tracks]);

    async function create() {
        setBusy(true);
        setError("");
        try {
            if (hostMode() === "plugin") {
                await paramsApi.createMidiItem(trackId || null, startSec, lengthSec, name, role);
                const timeline = await dispatch(fetchTimeline()).unwrap();
                const created = timeline.clips.find(
                    (clip) =>
                        clip.name === name &&
                        Math.abs(clip.start_sec - startSec) < 1e-3 &&
                        clip.midi_role != null,
                );
                onCreated?.(created?.id ?? null);
            } else {
                const result = await paramsApi.createMidiClip(
                    trackId || null,
                    startSec,
                    lengthSec,
                    name,
                    role,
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
                <AppField label={tf("midi_new_clip_start")}>
                    <AppNumberField value={startSec} unit="seconds" onCommit={setStartSec} />
                </AppField>
                <AppField label={tf("midi_new_clip_length")}>
                    <AppNumberField
                        value={lengthSec}
                        unit="seconds"
                        onCommit={(value) => setLengthSec(Math.max(0.1, value))}
                    />
                </AppField>
                <AppField label={tf("midi_new_clip_name")} htmlFor={nameFieldId}>
                    <input
                        id={nameFieldId}
                        type="text"
                        maxLength={200}
                        className="w-full rounded border border-qt-border bg-qt-base px-2 py-1 text-qt-xs text-qt-text"
                        value={name}
                        onChange={(event) => setName(event.target.value)}
                    />
                </AppField>
                <AppField label={tf("midi_role")}>
                    <AppSelect
                        value={role}
                        onValueChange={(value) => setRole(value as "midi_take" | "pitch_reference")}
                        options={[
                            { value: "midi_take", label: tf("midi_role_take") },
                            { value: "pitch_reference", label: tf("midi_role_pitch_reference") },
                        ]}
                    />
                </AppField>
                {error ? <div className="text-qt-xs text-qt-danger-text">{error}</div> : null}
                <div className="text-qt-xs text-qt-text-muted">{t("midi_new_clip_hint")}</div>
            </AppForm>
        </AppDialog>
    );
}
