/**
 * 新建 MIDI 片段对话框。
 *
 * 【为什么在插件里走 `createMidiItem`】插件的片段是宿主清单的投影，只能通过
 * "在宿主里建一个 MIDI item"来创建；独立 App 直接建本地片段。两条路径的差别
 * 只在这里，UI 完全一致。
 *
 * # 两个默认值
 *
 * 1. **长度**：走 `midiNewClipDefaultLengthSec`（= 4 小节，随 BPM / 拍号换算），
 *    与空编辑器草稿的长度是**同一个函数**。此前这里写死 `4`（秒），于是在
 *    60 BPM 下用户先看到 16 秒的草稿、再点"新建"却得到 4 秒 —— 同一屏里两个
 *    "默认长度"。
 * 2. **名称**：初始为空串，打开时由 `midi_default_clip_name` 模板填成
 *    "MIDI {n}"。此前初值是硬编码 `"MIDI 1"` —— 五个语言里都是英文，而且首帧
 *    （effect 之前）会闪一下。
 *
 * # 为什么用"开门沿"而不是依赖数组
 *
 * 旧实现的 effect 把 `playheadSec` / `tracks` 都写进依赖里，每次变化就重设
 * 所有字段。播放中打开这个对话框时，播放头每帧都在动 —— 起点输入框被反复写回，
 * 用户根本改不动。现在只有 **closed → open 的那一次** 才灌默认值，之后的
 * 任何 store 变化都不再碰用户正在编辑的字段。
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
import { midiNewClipDefaultLengthSec } from "./midiItemTarget";

interface Props {
    open: boolean;
    onOpenChange: (open: boolean) => void;
    onCreated?: (clipId: string | null) => void;
}

/** 时间线上一条片段的**最小**信息（只够判断"它是不是 MIDI"）。 */
interface NamedClip {
    readonly midiContentKind?: unknown;
    readonly midiNoteCount?: unknown;
}

/**
 * 默认片段名：`midi_default_clip_name` 模板 + "工程里现有的 MIDI 片段数 + 1"。
 *
 * 抽成纯函数是为了能在 node 里验"第二条叫 MIDI 2"这类行为，而不必挂 React。
 */
export function midiDefaultClipName(
    clips: readonly NamedClip[],
    tVars: (key: "midi_default_clip_name", vars: { n: number }) => string,
): string {
    const midiCount = clips.filter(
        (clip) => clip.midiContentKind != null || clip.midiNoteCount != null,
    ).length;
    return tVars("midi_default_clip_name", { n: midiCount + 1 });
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
    // 初值就按小节算（不是写死的秒），首帧与 effect 灌入的值一致 —— 不闪。
    const [lengthSec, setLengthSec] = React.useState(() =>
        midiNewClipDefaultLengthSec(bpm, beatsPerBar),
    );
    // 空串：真名由打开时的 effect 按语系模板填，绝不硬编码英文。
    const [name, setName] = React.useState("");
    const [pitchSource, setPitchSource] = React.useState(false);
    const [busy, setBusy] = React.useState(false);
    const [error, setError] = React.useState("");
    // 名称输入框的 id：`AppField` 靠 `htmlFor` 把标签和控件连起来，点标签即聚焦。
    // 用 `useId` 而不是写死字符串 —— 两个 MIDI 面板同时开着时静态 id 会撞。
    const nameFieldId = React.useId();

    /**
     * "上一次渲染时是不是开着"——只在 `false → true` 的那一次灌默认值。
     *
     * 用 ref 而不是依赖数组：播放中 `playheadSec` 每帧都在变，把它写进依赖里
     * 就等于"用户每打一个字就被改回去一次"。
     */
    const wasOpenRef = React.useRef(false);

    React.useEffect(() => {
        if (!open) {
            wasOpenRef.current = false;
            return;
        }
        if (wasOpenRef.current) return;
        wasOpenRef.current = true;
        setTrackId(selectedTrackId ?? tracks[0]?.id ?? "");
        setStartSec(Math.max(0, Number(playheadSec) || 0));
        setLengthSec(midiNewClipDefaultLengthSec(bpm, beatsPerBar));
        /*
         * 默认名走**本地化模板**（`midi_default_clip_name` = "MIDI {n}"），
         * 序号取"工程里现有的 MIDI 片段数 + 1"。硬编码 "MIDI 1" 在五个语言里
         * 都是英文，而且第二条片段仍然叫 "MIDI 1" —— 两条同名片段在时间轴上
         * 无法区分。
         */
        setName(midiDefaultClipName(clips, tVars));
        setPitchSource(false);
        setError("");
    }, [open, playheadSec, selectedTrackId, tracks, clips, bpm, beatsPerBar, tVars]);

    async function create() {
        setBusy(true);
        setError("");
        try {
            /*
             * 名称被清空时**不要**把空串送到后端：插件路径会拿它在宿主清单里
             * 建条目，空名字在宿主里就是一行空白。退回本地化默认名。
             */
            const request = {
                trackId: trackId || null,
                startSec,
                lengthSec,
                name: name.trim() || midiDefaultClipName(clips, tVars),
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
