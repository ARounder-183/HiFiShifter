import { useEffect, useState } from "react";
import { useAppDispatch, useAppSelector } from "../../app/hooks";
import { useI18n } from "../../i18n/I18nProvider";
import { fetchTimeline } from "../../features/session/sessionSlice";
import { paramsApi } from "../../services/api/params";
import { hostMode } from "../../services/hostCapabilities";
import { AppDialog } from "../../ui/Dialog";
import { AppField, AppForm } from "../../ui/Field";
import { AppNumberField, AppSelect } from "../../ui";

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
    const [trackId, setTrackId] = useState<string>("");
    const [startSec, setStartSec] = useState(0);
    const [lengthSec, setLengthSec] = useState(4);
    const [name, setName] = useState("MIDI 1");
    const [role, setRole] = useState<"midi_take" | "pitch_reference">("midi_take");
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState("");

    useEffect(() => {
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
                <AppField label={tf("midi_new_clip_name")}>
                    <input
                        className="w-full rounded border border-qt-border bg-qt-window px-2 py-1"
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
