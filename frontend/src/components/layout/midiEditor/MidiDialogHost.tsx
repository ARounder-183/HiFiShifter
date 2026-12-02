/**
 * 对话框的**唯一挂载点**。
 *
 * 【为什么只有一个】11 个 `AppDialog` 全部常挂、各由一个布尔控制，是"两个对话框叠在
 * 一起"的根因。现在整棵面板里只有这一处 `<AppDialog>`（各对话框组件内部各一枚），
 * 而这里 `switch (dialog.kind)` 只渲染**一个**分支 —— 叠层从结构上不可能。
 *
 * 【它不做什么】它不持有草稿、不执行命令。草稿在 `MidiDialog` 联合的载荷里
 * （`useMidiDialogs`），命令在各自的对话框里调既有的纯函数 + `commitNextNotes`。
 *
 * 【为什么 props 这么长】它是组合根的代理：面板把每个对话框真正需要的那几个句柄
 * 交给它，而不是把一个 100+ 字段的模型塞进来。这样"某个对话框多读了一个字段"
 * 会在类型上暴露。
 */
import type { MidiEditorSettings } from "../../../features/midiEditor/settings";
import type { MidiPreviewSettings, MidiTakeSnapshot } from "../../../features/midiEditor/types";
import type { MidiPitchReferenceOptions } from "../../../features/midiEditor/pitchReference";
import type { TimeFormatContext, TimeUnit } from "../timeline/timeFormat";
import { MidiInfoDialog } from "./MidiInfoDialog";
import { MidiPitchReferenceDialog } from "./MidiPitchReferenceDialog";
import { MidiPreviewSettingsDialog } from "./MidiPreviewSettingsDialog";
import { MidiSettingsDialog } from "./MidiSettingsDialog";
import { MidiTimeStretchDialog } from "./MidiTimeStretchDialog";
import {
    MidiHumanizeDialog,
    MidiLegatoDialog,
    MidiQuantizeDialog,
    MidiTransposeDialog,
    MidiVelocityFixedDialog,
    type MidiTransformContext,
} from "./MidiTransformDialogs";
import { NewMidiClipDialog } from "./NewMidiClipDialog";
import React from "react";

import type { MidiDialogsApi } from "./midiDialogs";
import { pushMidiLayer } from "./midiLayerStack";
import type { MidiTimeStretchAnchor } from "./midiTimeStretch";
import type { MidiText } from "./midiTransformScope";

export interface MidiDialogHostProps extends MidiText {
    readonly dialogs: MidiDialogsApi;
    readonly settings: MidiEditorSettings;
    readonly patchSettings: (patch: Partial<MidiEditorSettings>) => void;
    readonly scaleHighlightAlways: boolean;
    readonly toggleScaleHighlight: () => void;
    readonly preview: MidiPreviewSettings | null;
    readonly isDark: boolean;
    readonly applyPreview: (draft: MidiPreviewSettings) => void;
    readonly pitchReference: unknown;
    readonly setPitchReferenceOptions: (options: MidiPitchReferenceOptions) => void;
    readonly snapshotData: MidiTakeSnapshot["data"] | null;
    /** 片段长度（`clip.lengthSec`）；没有绑定片段时为 null。 */
    readonly itemLengthSec: number | null;
    readonly primaryTimeUnit: TimeUnit;
    readonly timeContext: TimeFormatContext;
    readonly transform: MidiTransformContext;
    readonly stretchSelection: (percent: number, anchor: MidiTimeStretchAnchor) => void;
    readonly onClipCreated: (clipId: string | null) => void;
}

export function MidiDialogHost(props: MidiDialogHostProps) {
    const { dialogs, t, tVars } = props;
    const dialog = dialogs.current;
    const close = dialogs.close;
    const kind = dialog.kind;

    /*
     * 对话框也是一层：Esc 先关它，而不是顺手清空选区（见 `midiLayerStack`）。
     * 这里只登记"打开着的这一层"—— kind 变化时旧层自动弹出。
     */
    React.useEffect(() => {
        if (kind === "none") return;
        return pushMidiLayer({ id: "midi-dialog", close });
    }, [close, kind]);

    switch (dialog.kind) {
        case "none":
            return null;
        case "newClip":
            return (
                <NewMidiClipDialog
                    open
                    onOpenChange={(next) => {
                        if (!next) close();
                    }}
                    onCreated={(clipId) => {
                        if (clipId) close();
                        props.onClipCreated(clipId);
                    }}
                />
            );
        case "settings":
            return (
                <MidiSettingsDialog
                    settings={props.settings}
                    patchSettings={props.patchSettings}
                    scaleHighlightAlways={props.scaleHighlightAlways}
                    toggleScaleHighlight={props.toggleScaleHighlight}
                    onClose={close}
                    t={t}
                    tVars={tVars}
                />
            );
        case "preview":
            return (
                <MidiPreviewSettingsDialog
                    preview={props.preview}
                    isDark={props.isDark}
                    applyPreview={props.applyPreview}
                    onClose={close}
                    t={t}
                    tVars={tVars}
                />
            );
        case "pitchReference":
            return (
                <MidiPitchReferenceDialog
                    pitchReference={props.pitchReference}
                    setOptions={props.setPitchReferenceOptions}
                    onClose={close}
                    t={t}
                    tVars={tVars}
                />
            );
        case "info":
            return (
                <MidiInfoDialog
                    data={props.snapshotData}
                    itemLengthSec={props.itemLengthSec}
                    primaryTimeUnit={props.primaryTimeUnit}
                    timeContext={props.timeContext}
                    onClose={close}
                    t={t}
                    tVars={tVars}
                />
            );
        case "timeStretch":
            return (
                <MidiTimeStretchDialog
                    dialog={dialog}
                    patch={dialogs.patch}
                    stretchSelection={props.stretchSelection}
                    onClose={close}
                    t={t}
                    tVars={tVars}
                />
            );
        case "quantize":
            return (
                <MidiQuantizeDialog
                    dialog={dialog}
                    ctx={props.transform}
                    onPatch={dialogs.patch}
                    onClose={close}
                />
            );
        case "transpose":
            return (
                <MidiTransposeDialog
                    dialog={dialog}
                    ctx={props.transform}
                    onPatch={dialogs.patch}
                    onClose={close}
                />
            );
        case "legato":
            return (
                <MidiLegatoDialog
                    dialog={dialog}
                    ctx={props.transform}
                    onPatch={dialogs.patch}
                    onClose={close}
                />
            );
        case "humanize":
            return (
                <MidiHumanizeDialog
                    dialog={dialog}
                    ctx={props.transform}
                    onPatch={dialogs.patch}
                    onClose={close}
                />
            );
        case "velocityFixed":
            return (
                <MidiVelocityFixedDialog
                    dialog={dialog}
                    ctx={props.transform}
                    onPatch={dialogs.patch}
                    onClose={close}
                />
            );
    }
}
