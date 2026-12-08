/**
 * 对话框的**唯一挂载点**。
 *
 * 【为什么只有一个】11 个 `AppDialog` 全部常挂、各由一个布尔控制，是"两个对话框叠在
 * 一起"的根因。现在整棵面板里只有这一处 `<AppDialog>`（各对话框组件内部各一枚），
 * 而这里 `switch (dialog.kind)` 只渲染**一个**分支 —— 叠层从结构上不可能。
 *
 * 【它不做什么】它不持有草稿、不执行命令。草稿在 `MidiDialog` 联合的载荷里
 * （`useMidiDialogs`），命令在各自的对话框里调既有的纯函数 + `commitNotes`。
 *
 * 【为什么 props 这么长】它是组合根的代理：面板把每个对话框真正需要的那几个句柄
 * 交给它，而不是把一个 100+ 字段的模型塞进来。这样"某个对话框多读了一个字段"
 * 会在类型上暴露。
 */
import {
    midiSettingsDefaultsForReset,
    type MidiEditorSettings,
} from "../../../features/midiEditor/settings";
import type { MidiPreviewSettings, MidiTakeSnapshot } from "../../../features/midiEditor/types";
import type { MidiPitchSourceOptions } from "../../../features/midiEditor/pitchSource";
import type { MidiChannelTheme } from "../../../features/midiEditor/channelIdentity";
import type { TimeFormatContext, TimeUnit } from "../timeline/timeFormat";
import { MidiInfoDialog } from "./MidiInfoDialog";
import { MidiPitchSourceBakeDialog } from "./MidiPitchSourceBakeDialog";
import type {
    MidiBakeContext,
    MidiBakeRequestPayload,
} from "../../../features/midiEditor/pitchSourceBake";
import { MidiPitchSourceDialog } from "./MidiPitchSourceDialog";
import { MidiPreviewSettingsDialog } from "./MidiPreviewSettingsDialog";
import { MidiResetSettingsDialog } from "./MidiResetSettingsDialog";
import { MidiSettingsDialog } from "./MidiSettingsDialog";
import { MidiTakeLengthDialog } from "./MidiTakeLengthDialog";
import { MidiShortcutDialog } from "./MidiShortcutDialog";
import { MidiEventListDialog } from "./MidiEventListDialog";
import { MidiChordDialog } from "./MidiChordDialog";
import { MidiTimeStretchDialog } from "./MidiTimeStretchDialog";
import { MidiVelocityRampDialog, MidiVelocityScaleDialog } from "./MidiVelocityDialogs";
import {
    MidiHumanizeDialog,
    MidiLegatoDialog,
    MidiQuantizeDialog,
    MidiTransposeDialog,
    MidiQuantizeToScaleDialog,
    MidiVelocityFixedDialog,
    type MidiTransformContext,
} from "./MidiTransformDialogs";
import { NewMidiClipDialog } from "./NewMidiClipDialog";
import React from "react";

import type { MidiDialogsApi } from "./midiDialogs";
import { pushMidiLayer } from "./midiLayerStack";
import type { MidiTimeStretchAnchor } from "./midiTimeStretch";
import type { Keybinding } from "../../../features/keybindings/types";
import type { MidiText } from "./midiTransformScope";
import type { MidiMenuShortcuts } from "./midiMenuModel";
import type { MidiNote } from "../../../features/midiEditor/types";

export interface MidiDialogHostProps extends MidiText {
    readonly dialogs: MidiDialogsApi;
    /** 免吸附修饰键的主绑定：设置对话框用它解释"按住这个键"。 */
    readonly snapModifierKeybinding: Keybinding;
    readonly settings: MidiEditorSettings;
    readonly patchSettings: (patch: Partial<MidiEditorSettings>) => void;
    readonly scaleHighlightAlways: boolean;
    readonly toggleScaleHighlight: () => void;
    readonly showMidiLayer: boolean;
    readonly onToggleMidiLayer: () => void;
    readonly preview: MidiPreviewSettings | null;
    readonly isDark: boolean;
    readonly applyPreview: (draft: MidiPreviewSettings) => void;
    readonly pitchSource: unknown;
    /** 派生行里有几枚音符（快照给出；设置对话框的摘要读它）。 */
    readonly derivedNoteCount: number;
    /** 通道矩阵的配色主题（与卷帘同一套身份色）。 */
    readonly channelTheme: MidiChannelTheme;
    readonly setPitchSourceOptions: (options: MidiPitchSourceOptions) => void;
    readonly snapshotData: MidiTakeSnapshot["data"] | null;
    /** 片段长度（`clip.lengthSec`）；没有绑定片段时为 null。 */
    readonly itemLengthSec: number | null;
    readonly primaryTimeUnit: TimeUnit;
    readonly timeContext: TimeFormatContext;
    /** 快捷键参考的绑定表（`command → "Ctrl+Q"`，来自键位表）。 */
    readonly shortcutLabels: MidiMenuShortcuts;
    /** 和弦印章（F-03）：选中的音符（根音集合）与插入入口。 */
    readonly chord: {
        readonly selected: readonly MidiNote[];
        readonly insert: (added: readonly MidiNote[]) => void;
    };
    /** 事件列表（F-04）：音符表、选中入口与两个格式化器。 */
    readonly eventList: {
        readonly notes: readonly MidiNote[];
        readonly select: (index: number) => void;
        readonly formatPosition: (sec: number) => string;
        readonly formatDuration: (sec: number) => string;
    };
    /**
     * 内容长度编辑器（`takeLength` 一支）要的那三件事。
     *
     * 【为什么是一个小对象而不是三个 prop】它只服务一支对话框，而这三个值必须
     * 一起来（草稿的读数、写入口、屏幕上当前值）；拆成三个平铺字段之后，"某个
     * 对话框多读了模型的一个字段"就又变得看不出来了。
     */
    readonly takeLength: {
        readonly currentSec: number;
        readonly commit: (sec: number) => void;
        readonly readout: (sec: number) => string;
    };
    readonly transform: MidiTransformContext;
    readonly stretchSelection: (percent: number, anchor: MidiTimeStretchAnchor) => void;
    /** 烘焙：上下文快照 + 提交入口（见 `useMidiEditorModel` 的 `pitchBake`）。 */
    readonly pitchBake: {
        readonly context: MidiBakeContext;
        readonly clipId: string | null;
        readonly takeId: string | null;
        readonly contentHash: string;
        readonly busy: boolean;
        readonly submit: (request: MidiBakeRequestPayload) => void;
    };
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
        case "takeLength":
            return (
                <MidiTakeLengthDialog
                    dialog={dialog}
                    patch={dialogs.patch}
                    commit={props.takeLength.commit}
                    currentSec={props.takeLength.currentSec}
                    readout={props.takeLength.readout}
                    primaryTimeUnit={props.primaryTimeUnit}
                    onClose={close}
                    t={t}
                    tVars={tVars}
                />
            );
        case "resetSettings":
            return (
                <MidiResetSettingsDialog
                    /*
                     * 只恢复**偏好**，不动行栈（见 `midiSettingsDefaultsForReset`）：
                     * 行栈是工作区，删改它在行头菜单里、一条一行、可撤销。
                     */
                    onConfirm={() =>
                        props.patchSettings(midiSettingsDefaultsForReset(props.settings))
                    }
                    onClose={close}
                    t={t}
                    tVars={tVars}
                />
            );
        case "settings":
            return (
                <MidiSettingsDialog
                    snapModifierKeybinding={props.snapModifierKeybinding}
                    settings={props.settings}
                    preview={props.preview}
                    applyPreview={props.applyPreview}
                    channelTheme={props.channelTheme}
                    patchSettings={props.patchSettings}
                    scaleHighlightAlways={props.scaleHighlightAlways}
                    toggleScaleHighlight={props.toggleScaleHighlight}
                    showMidiLayer={props.showMidiLayer}
                    onToggleMidiLayer={props.onToggleMidiLayer}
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
        case "pitchSourceBake": {
            const bake = props.pitchBake;
            if (bake.clipId == null) return null;
            return (
                <MidiPitchSourceBakeDialog
                    context={bake.context}
                    clipId={bake.clipId}
                    takeId={bake.takeId}
                    contentHash={bake.contentHash}
                    busy={bake.busy}
                    submit={bake.submit}
                    onClose={close}
                    t={t}
                    tVars={tVars}
                />
            );
        }
        case "quantizeToScale":
            return (
                <MidiQuantizeToScaleDialog
                    dialog={dialog}
                    ctx={props.transform}
                    onPatch={dialogs.patch}
                    onClose={close}
                />
            );
        case "pitchSource":
            return (
                <MidiPitchSourceDialog
                    pitchSource={props.pitchSource}
                    derivedNotes={props.derivedNoteCount}
                    theme={props.channelTheme}
                    setOptions={props.setPitchSourceOptions}
                    onClose={close}
                    t={t}
                    tVars={tVars}
                />
            );
        case "chord":
            return (
                <MidiChordDialog
                    preset={dialog.preset}
                    onPatch={(preset) => dialogs.patch({ kind: "chord", preset })}
                    selected={props.chord.selected}
                    onInsert={props.chord.insert}
                    onClose={close}
                    t={t}
                    tVars={tVars}
                />
            );
        case "eventList":
            return (
                <MidiEventListDialog
                    notes={props.eventList.notes}
                    onSelect={(index) => {
                        props.eventList.select(index);
                        close();
                    }}
                    formatPosition={props.eventList.formatPosition}
                    formatDuration={props.eventList.formatDuration}
                    onClose={close}
                    t={t}
                    tVars={tVars}
                />
            );
        case "shortcuts":
            return (
                <MidiShortcutDialog
                    labels={props.shortcutLabels}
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
        case "velocityScale":
            return (
                <MidiVelocityScaleDialog
                    dialog={dialog}
                    ctx={props.transform}
                    onPatch={dialogs.patch}
                    onClose={close}
                />
            );
        case "velocityRamp":
            return (
                <MidiVelocityRampDialog
                    dialog={dialog}
                    ctx={props.transform}
                    onPatch={dialogs.patch}
                    onClose={close}
                />
            );
    }
}
