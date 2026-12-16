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
import type { MidiPreviewSettings } from "../../../features/midiEditor/types";
import type { MidiChannelTheme } from "../../../features/midiEditor/channelIdentity";
import { MidiPitchSourceBakeDialog } from "./MidiPitchSourceBakeDialog";
import type {
    MidiBakeContext,
    MidiBakeRequestPayload,
} from "../../../features/midiEditor/pitchSourceBake";
import { MidiResetSettingsDialog } from "./MidiResetSettingsDialog";
import { MidiSettingsDialog } from "./MidiSettingsDialog";
import { MidiCommandPalette } from "./MidiCommandPalette";
import { MidiChordDialog } from "./MidiChordDialog";
import { MidiTimeStretchDialog } from "./MidiTimeStretchDialog";
import { MidiVelocityDialog } from "./MidiVelocityDialog";
import {
    MidiHumanizeDialog,
    MidiLegatoDialog,
    MidiQuantizeDialog,
    MidiTransposeDialog,
    type MidiTransformContext,
} from "./MidiTransformDialogs";
import { NewMidiClipDialog } from "./NewMidiClipDialog";
import { MidiNotePropertiesDialog } from "./MidiNotePropertiesDialog";
import { MidiTakeLengthDialog } from "./MidiTakeLengthDialog";
import { MidiPitchSourceDialog } from "./MidiPitchSourceDialog";
import type { MidiNoteHandle } from "./midiNoteIdentity";
import type { MidiPitchSourceOptions } from "../../../features/midiEditor/pitchSource";
import React from "react";

import type { MidiDialogsApi } from "./midiDialogs";
import { pushMidiLayer } from "./midiLayerStack";
import type { MidiTimeStretchAnchor } from "./midiTimeStretch";
import type { Keybinding } from "../../../features/keybindings/types";
import type { MidiText } from "./midiTransformScope";
import type { MidiMenuShortcuts } from "./midiMenuModel";
import type { MidiCommandState, MidiEditCommand } from "./midiCommandSpecs";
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
    /** 派生行里有几枚音符（快照给出；设置对话框的摘要读它）。 */
    /** 通道矩阵的配色主题（与卷帘同一套身份色）。 */
    readonly channelTheme: MidiChannelTheme;

    /** 快捷键参考的绑定表（`command → "Ctrl+Q"`，来自键位表）。 */
    readonly shortcutLabels: MidiMenuShortcuts;
    /**
     * 命令带（`Ctrl+K`）。
     *
     * 【为什么禁用判据也传进来】它与右键菜单**同一份** `MidiCommandState`
     * （I303）—— 让命令带自己算一份就是第二套判据，而两套判据必然在某次改动后分叉。
     */
    readonly palette: {
        readonly state: MidiCommandState;
        readonly recent: readonly string[];
        readonly run: (command: MidiEditCommand) => void;
    };
    /** 和弦印章（F-03）：选中的音符（根音集合）与插入入口。 */
    readonly chord: {
        readonly selected: readonly MidiNote[];
        readonly insert: (added: readonly MidiNote[]) => void;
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
    /**
     * 「音符属性」要的三样东西（其余句柄来自 `transform`：那是同一份音符表与
     * 同一个写漏斗，再传一遍就是两个真值）。
     */
    readonly noteProperties: {
        readonly selection: ReadonlySet<MidiNoteHandle>;
        readonly readoutPosition: (sec: number) => string;
        readonly releaseVelocityRoundTrip: boolean;
    };
    /**
     * 「内容长度」：读数、唯一的写路径、三个预设要的命令入口。
     *
     * 【为什么写路径单独传】对话框不该知道"内容长度是怎么夹取的"（`resolveTakeLength`），
     * 它只回答"用户想要多少"。
     */
    readonly takeLength: {
        readonly seconds: number;
        readonly commit: (lengthSec: number) => Promise<boolean>;
        readonly writable: boolean;
        readonly readout: (sec: number) => string;
        readonly runCommand: (command: MidiEditCommand) => void;
    };
    /** 「音高参考规则」：派生段数（快照给出）+ 唯一的写路径。 */
    readonly pitchSource: {
        readonly derivedNotes: number;
        readonly setOptions: (next: MidiPitchSourceOptions) => void;
    };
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
                    initialSection={dialog.section}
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

        case "commandPalette":
            return (
                <MidiCommandPalette
                    state={props.palette.state}
                    shortcuts={props.shortcutLabels}
                    recent={props.palette.recent}
                    onRun={(command) => {
                        close();
                        props.palette.run(command);
                    }}
                    onClose={close}
                    t={t}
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
        case "velocity":
            return (
                <MidiVelocityDialog
                    dialog={dialog}
                    ctx={props.transform}
                    onPatch={dialogs.patch}
                    onClose={close}
                />
            );
        /*
         * 下面三支接住了被删掉的检查器的全部**可写**能力。它们与变换对话框共用
         * 同一个写漏斗（`commitNotes` / `commitTakeLength` / `setPitchSourceOptions`），
         * 因此"一次提交 = 一个撤销步"这条语义在两条入口上是同一件事。
         */
        case "noteProperties":
            return (
                <MidiNotePropertiesDialog
                    dialog={dialog}
                    ctx={{
                        ...props.transform,
                        selection: props.noteProperties.selection,
                        readoutPosition: props.noteProperties.readoutPosition,
                        releaseVelocityRoundTrip: props.noteProperties.releaseVelocityRoundTrip,
                    }}
                    onPatch={dialogs.patch}
                    onClose={close}
                />
            );
        case "takeLength":
            return (
                <MidiTakeLengthDialog
                    dialog={dialog}
                    ctx={{
                        t,
                        tVars,
                        takeLengthSec: props.takeLength.seconds,
                        commitTakeLength: props.takeLength.commit,
                        writable: props.takeLength.writable,
                        runCommand: props.takeLength.runCommand,
                        readoutTakeLength: props.takeLength.readout,
                    }}
                    onPatch={dialogs.patch}
                    onClose={close}
                />
            );
        case "pitchSourceRules":
            return (
                <MidiPitchSourceDialog
                    dialog={dialog}
                    ctx={{
                        t,
                        tVars,
                        derivedNotes: props.pitchSource.derivedNotes,
                        theme: props.channelTheme,
                        setPitchSourceOptions: props.pitchSource.setOptions,
                    }}
                    onPatch={dialogs.patch}
                    onClose={close}
                />
            );
    }
}
