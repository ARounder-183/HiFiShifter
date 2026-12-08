/**
 * MIDI 编辑命令的**入口**（菜单 / 快捷键 / 工具条溢出 / 命令索引共用一条路）。
 *
 * # 它现在只剩三件事
 *
 * 1. 把面板的稳定句柄打成一个**上下文对象**（字段 identity 不变，袋子每次渲染重建）；
 * 2. 给视图层一组**恒定身份**的入口函数（它们只读那个上下文的 ref）；
 * 3. 把 `runCommand` 交给命令注册表：`MIDI_COMMANDS[cmd].run(ctx, payload)`。
 *
 * 1273 行的 `switch` 已经不在这里 —— 它在 `midiCommandSpecs`（声明）与
 * `midiCommandActions`（实现）里，一条命令一行。
 *
 * # 为什么入口函数要"恒定身份"
 *
 * 工具条的「⋯」菜单按 `runCommand` 做 `useMemo`。如果它每次渲染都换一个函数，
 * 那个 memo 就等于没有 —— 16 个通道项 + 10 条菜单项会在每一次指针移动后的重渲染里
 * 重建一遍（D-29）。因此所有入口都是 `useCallback(…, [])`，从 ref 里取**此刻**的
 * 上下文：身份恒定，语义仍是"执行那一刻的事实"。
 *
 * # 一次操作 = 一个撤销单元
 *
 * 所有写入最终都落到 `commitOps`（一条 `update_notes` / `replace_notes`），
 * 因此菜单、快捷键、对话框提交产生的撤销步完全一致。
 */
import React from "react";

import type {
    MidiEditOp,
    MidiEditStep,
    MidiNote,
    MidiPreviewSettings,
} from "../../../features/midiEditor/types";
import type { MidiEditorSettings } from "../../../features/midiEditor/settings";
import type { MidiLaneSource } from "../../../features/midiEditor/lanes";
import type { MidiPitchSourceOptions } from "../../../features/midiEditor/pitchSource";
import type { MidiTimeStretchAnchor } from "./midiTimeStretch";
import type { MidiSnapLatch } from "./midiSnapLatch";
import type { MidiEditCommand } from "./midiCommandSpecs";
import { midiCommandSpec } from "./midiCommandSpecs";
import {
    applyPreview as applyPreviewImpl,
    changeVelocity as changeVelocityImpl,
    commitNotes as commitNotesImpl,
    commitTakeLength as commitTakeLengthImpl,
    copyMidiToClipboard as copyMidiToClipboardImpl,
    copySelected as copySelectedImpl,
    copySelectionAsSmf as copySelectionAsSmfImpl,
    createNoteAt as createNoteAtImpl,
    cutSelected as cutSelectedImpl,
    deleteSelected as deleteSelectedImpl,
    duplicateSelected as duplicateSelectedImpl,
    exportMidi as exportMidiImpl,
    insertNotesAt as insertNotesAtImpl,
    joinSelected as joinSelectedImpl,
    nudgeSelected as nudgeSelectedImpl,
    openHostEditor as openHostEditorImpl,
    pasteAnchorSec as pasteAnchorSecImpl,
    pasteFromSmf as pasteFromSmfImpl,
    addLane as addLaneImpl,
    patchMidiSettings as patchMidiSettingsImpl,
    patchPreview as patchPreviewImpl,
    removeLane as removeLaneImpl,
    setLaneChannel as setLaneChannelImpl,
    setLaneHeight as setLaneHeightImpl,
    setLaneSource as setLaneSourceImpl,
    setLaneVisible as setLaneVisibleImpl,
    setPitchSourceOptions as setPitchSourceOptionsImpl,
    setVelocityFixed as setVelocityFixedImpl,
    splitAtPlayhead as splitAtPlayheadImpl,
    stretchSelection as stretchSelectionImpl,
    toggleChannelFilter as toggleChannelFilterImpl,
    toggleMuteSelected as toggleMuteSelectedImpl,
    zoomToFit as zoomToFitImpl,
    zoomToSelection as zoomToSelectionImpl,
    type MidiCommandContext,
} from "./midiCommandActions";

/** 命令层的返回值（视图层用到的全部命令入口）。 */
export interface MidiCommandsApi {
    readonly pasteAnchorSec: () => number;
    readonly insertNotesAt: (notes: readonly MidiNote[]) => Promise<void>;
    readonly deleteSelected: () => Promise<void>;
    readonly copySelected: () => void;
    readonly cutSelected: () => Promise<void>;
    readonly duplicateSelected: () => Promise<void>;
    readonly commitNotes: (
        next: readonly MidiNote[],
        indices: readonly number[],
        step?: MidiEditStep,
    ) => Promise<void>;
    /**
     * 内容长度的**唯一写路径**（工具条字段 / 标尺手柄 / 信息对话框共用）。
     *
     * 值会被 `resolveTakeLength` 夹到 `[MIN, max(显式, 内容末端)]`，因此调用方
     * 不需要自己判断"能不能收得这么短"。
     *
     * 返回值 = "这一改真的落库了吗"：标尺手柄的显示值要等它收口（见
     * `takeLengthDisplay`）。不关心结果的调用点写 `void`。
     */
    readonly commitTakeLength: (lengthSec: number) => Promise<boolean>;
    readonly nudgeSelected: (deltaSec: number, deltaPitch: number) => Promise<void>;
    readonly changeVelocity: (delta: number) => Promise<void>;
    readonly setVelocityFixed: (value: number) => Promise<void>;
    readonly toggleMuteSelected: () => Promise<void>;
    readonly splitAtPlayhead: () => Promise<void>;
    readonly joinSelected: () => Promise<void>;
    /** 写回整份音高来源规则（设置对话框的提交入口）。 */
    readonly setPitchSourceOptions: (options: MidiPitchSourceOptions) => Promise<void>;
    readonly applyPreview: (patch: MidiPreviewSettings) => Promise<void>;
    readonly patchPreview: (
        patch:
            | Partial<MidiPreviewSettings>
            | ((current: MidiPreviewSettings) => Partial<MidiPreviewSettings>),
    ) => void;
    readonly copyMidiToClipboard: () => Promise<void>;
    readonly exportMidi: () => Promise<void>;
    readonly openHostEditor: () => Promise<void>;
    readonly zoomToFit: () => void;
    readonly zoomToSelection: () => void;
    readonly patchMidiSettings: (patch: Partial<MidiEditorSettings>) => void;
    /** 加一条行（已满 / 源重复时静默不动）。 */
    readonly addLane: (source: MidiLaneSource) => void;
    readonly removeLane: (id: string) => void;
    readonly setLaneSource: (id: string, source: MidiLaneSource) => void;
    readonly setLaneChannel: (id: string, channel: number | null) => void;
    /** 拖动结束时提交一次行高（拖动中只写 DOM）。 */
    readonly setLaneHeight: (id: string, heightPx: number) => void;
    readonly setLaneVisible: (next: boolean) => void;
    readonly toggleChannelFilter: () => void;
    readonly createNoteAt: (
        sec: number,
        pitch: number,
        endSec?: number,
        latch?: MidiSnapLatch,
    ) => MidiNote;
    /** 把选区时间伸缩到 `percent`（10–400）。 */
    readonly stretchSelection: (percent: number, anchor: MidiTimeStretchAnchor) => Promise<void>;
    /** 复制选区为 SMF（系统剪贴板）。 */
    readonly copySelectionAsSmf: () => Promise<void>;
    /** 从系统剪贴板粘贴 SMF。 */
    readonly pasteFromSmf: () => Promise<void>;
    /**
     * 执行一条命令。
     *
     * `fromMenu` 只影响锚点（I22）：菜单锚定指针，快捷键锚定播放头。
     */
    readonly runCommand: (
        command: MidiEditCommand,
        payload?: string | number,
        fromMenu?: boolean,
    ) => void;
}

/** 提交一组编辑补丁（对话框与手势层共用；这里只做类型转发）。 */
export type MidiCommitOps = (
    ops: MidiEditOp[],
    keepKeys?: ReadonlySet<unknown> | null,
) => Promise<boolean>;

export function useMidiCommands(ctx: MidiCommandContext): MidiCommandsApi {
    /*
     * 上下文进 ref：入口函数因此可以拥有**恒定身份**（见头注）。
     * 写入发生在渲染期，但只写 ref、不触发渲染 —— 与 `viewportRef.current = …`
     * 同一条做法；任何事件都发生在本轮提交之后，读到的必然是最新上下文。
     */
    const contextRef = React.useRef<MidiCommandContext>(ctx);
    contextRef.current = ctx;

    /*
     * 【为什么在渲染期懒建一次】入口函数必须**恒定身份**（见头注），而它们又必须
     * 读到**此刻**的上下文。把"读 ref"写进每个闭包，就可以只建一次对象：
     * 之后每次渲染只更新 `contextRef.current`，函数本身不再变化。
     */
    const apiRef = React.useRef<MidiCommandsApi | null>(null);
    if (apiRef.current == null) {
        apiRef.current = {
            pasteAnchorSec: () => pasteAnchorSecImpl(contextRef.current),
            insertNotesAt: (notes) => insertNotesAtImpl(contextRef.current, notes),
            deleteSelected: () => deleteSelectedImpl(contextRef.current),
            copySelected: () => copySelectedImpl(contextRef.current),
            cutSelected: () => cutSelectedImpl(contextRef.current),
            duplicateSelected: () => duplicateSelectedImpl(contextRef.current),
            commitNotes: (next, indices, step) =>
                commitNotesImpl(contextRef.current, next, indices, step),
            commitTakeLength: (lengthSec) => commitTakeLengthImpl(contextRef.current, lengthSec),
            nudgeSelected: (deltaSec, deltaPitch) =>
                nudgeSelectedImpl(contextRef.current, deltaSec, deltaPitch),
            changeVelocity: (delta) => changeVelocityImpl(contextRef.current, delta),
            setVelocityFixed: (value) => setVelocityFixedImpl(contextRef.current, value),
            toggleMuteSelected: () => toggleMuteSelectedImpl(contextRef.current),
            splitAtPlayhead: () => splitAtPlayheadImpl(contextRef.current),
            joinSelected: () => joinSelectedImpl(contextRef.current),
            setPitchSourceOptions: (options) =>
                setPitchSourceOptionsImpl(contextRef.current, options),
            applyPreview: (patch) => applyPreviewImpl(contextRef.current, patch),
            patchPreview: (patch) => patchPreviewImpl(contextRef.current, patch),
            copyMidiToClipboard: () => copyMidiToClipboardImpl(contextRef.current),
            exportMidi: () => exportMidiImpl(contextRef.current),
            openHostEditor: () => openHostEditorImpl(contextRef.current),
            zoomToFit: () => zoomToFitImpl(contextRef.current),
            zoomToSelection: () => zoomToSelectionImpl(contextRef.current),
            patchMidiSettings: (patch) => patchMidiSettingsImpl(contextRef.current, patch),
            addLane: (source) => addLaneImpl(contextRef.current, source),
            removeLane: (id) => removeLaneImpl(contextRef.current, id),
            setLaneSource: (id, source) => setLaneSourceImpl(contextRef.current, id, source),
            setLaneChannel: (id, channel) => setLaneChannelImpl(contextRef.current, id, channel),
            setLaneHeight: (id, heightPx) => setLaneHeightImpl(contextRef.current, id, heightPx),
            setLaneVisible: (next) => setLaneVisibleImpl(contextRef.current, next),
            toggleChannelFilter: () => toggleChannelFilterImpl(contextRef.current),
            createNoteAt: (sec, pitch, endSec, latch) =>
                createNoteAtImpl(contextRef.current, sec, pitch, endSec, latch),
            stretchSelection: (percent, anchor) =>
                stretchSelectionImpl(contextRef.current, percent, anchor),
            copySelectionAsSmf: () => copySelectionAsSmfImpl(contextRef.current),
            pasteFromSmf: () => pasteFromSmfImpl(contextRef.current),
            runCommand: (command: MidiEditCommand, payload?: string | number, fromMenu = false) => {
                const ctx = contextRef.current;
                const previous = ctx.invokedFromMenuRef.current;
                ctx.invokedFromMenuRef.current = fromMenu;
                try {
                    midiCommandSpec(command).run(ctx, payload);
                } finally {
                    ctx.invokedFromMenuRef.current = previous;
                }
            },
        };
    }
    return apiRef.current;
}
