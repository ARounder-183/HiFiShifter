/**
 * MIDI 面板的**派生值**：从各层状态算出来的、没有行为的那一批。
 *
 * # 为什么单独成 hook
 *
 * 这些值一个都不写状态、不发 IPC、不碰 DOM —— 它们是"当前是什么"。放在装配
 * 代码里会让"这一层在做什么"和"这一层算出了什么"混在一起；分出来之后，
 * 装配那段就只剩顺序与接线。
 *
 * # 编辑器的音乐时间来自 take，不是工程
 *
 * 140 BPM 的 MIDI 导入到 120 BPM 的工程里，音符的源域秒是按 140 BPM 记的。
 * 网格若按工程 BPM 画，每一拍都会偏移 —— 音符落在小节线之间，量化也"对不齐"。
 * 因此 `editorBpm` / `editorBeatsPerBar` / `editorTempoMap` 一律优先取 take 自己的。
 *
 * # 画布长度不是 take 长度
 *
 * `length_sec` 决定"播到哪里"，不决定"能画到哪里"。音符可以落在片段之外 ——
 * 这与 REAPER 的 MIDI item 一致。画布按内容长度 + 一小节余量展开，用户才不会
 * "画到边上就看不见"。
 */

import React from "react";

import type { GridSize } from "../../../features/session/sessionTypes";
import type { MidiNote, MidiTakeSnapshot } from "../../../features/midiEditor/types";
import type { MidiEditorSettings } from "../../../features/midiEditor/settings";
import type { MidiMenuShortcuts, MidiEditCommand } from "./midiMenuModel";
import type { Keybinding } from "../../../features/keybindings/types";
import { firstBinding, formatKeybinding } from "../../../features/keybindings/keybindingsSlice";
import {
    createMidiMusicalGrid,
    createMidiProjectGrid,
    type MidiMusicalGrid,
    type MidiProjectGrid,
} from "../../../features/midiEditor/musicalGrid";
import { buildScaleSegments, effectiveScaleAtSec } from "../../../utils/tempoMap";
import { scalePitchClassesAt as pitchClassesInSegments } from "../../../features/midiEditor/scaleTools";
import { resolveTakeExtent } from "../../../features/midiEditor/takeExtent";
import type { MidiPendingEditLike } from "./midiEditorTransaction";
import { minNoteLengthSec } from "./midiEditorState";
import { MIDI_COMMAND_ACTION_IDS } from "./midiMenuModel";
import { buildTempoMapFromTake, takeBeatsPerBar } from "./midiTimeMapping";
import { resolveScaleNotes, snapToScale, type ScaleLike } from "../../../utils/musicalScales";
import { resolveMidiEditorColors, type MidiEditorColors } from "./midiEditorColors";
import type { MidiItemTarget } from "./midiItemTarget";
import {
    formatCursorTime,
    formatDurationUnit,
    type TimeFormatContext,
    type TimeUnit,
    type TimeUnitChoice,
} from "../timeline/timeFormat";
import type { TempoMap } from "../../../utils/tempoMap";

export interface MidiEditorDerivedArgs {
    /**
     * 编辑器当前作用于哪一段（见 `midiItemTarget`）。
     *
     * 【为什么边界从这里来】旧实现读 `snapshot.data.lengthSec`（take 的内容长度），
     * 而时间轴画的是 `clip.lengthSec`。两者互不投影 —— 拖末端手柄改的永远是那个
     * 没人看的数（I14）。
     */
    readonly itemTarget: MidiItemTarget;
    readonly snapshot: MidiTakeSnapshot | null;
    /** confirmed 音符表。 */
    readonly notes: readonly MidiNote[];
    /** 已提交未确认的那一笔（画布长度要跟着它）。 */
    readonly pending: MidiPendingEditLike | null;
    readonly bpm: number;
    readonly beatsPerBar: number;
    readonly tempoMap: TempoMap | null;
    readonly midiSettings: MidiEditorSettings;
    readonly timelineSnap: {
        readonly snapSpacing: GridSize;
        readonly swingEnabled: boolean;
        readonly swingPercent: number;
    };
    readonly project: {
        readonly useCustomScale: boolean;
        readonly customScale: { readonly notes: ScaleLike } | null;
        readonly baseScale: ScaleLike | undefined;
    };
    readonly scaleHighlightMode: string;
    readonly primaryTimeUnit: TimeUnit;
    readonly secondaryTimeUnit: TimeUnitChoice;
    readonly keybindings: Readonly<Record<string, readonly Keybinding[]>>;
    readonly isDark: boolean;
}

export interface MidiEditorDerived {
    /** **片段长度**（`clip.lengthSec`）：编辑边界，不是内容长度（见 I14）。 */
    readonly lengthSec: number;
    readonly editorBpm: number;
    readonly editorBeatsPerBar: number;
    readonly editorTempoMap: TempoMap | null;
    readonly contentLengthSec: number;
    readonly grid: GridSize;
    readonly snapEnabled: boolean;
    readonly showGhosts: boolean;
    /** 音乐网格（显示 / 吸附 / 绘制 / 量化共用）。 */
    readonly musicalGrid: MidiMusicalGrid;
    /** 片段末端专用的工程网格（与音符网格分开，见 I18）。 */
    readonly projectGrid: MidiProjectGrid;
    /** @deprecated 只给尚未迁移的视觉消费者兜底：0 秒处的网格步长。 */
    readonly gridSec: number;
    /** 当前网格的音乐时值（人性化按它的百分比算，见 I32）。 */
    readonly gridSize: GridSize;
    /**
     * 任意音乐时值在某一秒的步长（秒）。
     *
     * 【为什么要这个函数】音乐单位换算成秒必须用**落点所在那一段**的步长：Tempo Map
     * 在 4 秒从 120 变 60 之后，同一个 1/8 在两个位置是两个长度。缓存按网格划分
     * 分档，Tempo Map / BPM / 拍号变化时整表失效（那会让**所有**档的步长都变）。
     */
    readonly stepSecFor: (size: GridSize, atSec: number) => number;
    readonly minLengthSec: number;
    /**
     * 新音符默认长度的**音乐时值网格**（`midiSettings.noteLength`）。
     *
     * 【为什么是网格而不是秒】默认长度是一个音乐时值（1/16…）。把它在 0 秒换算
     * 成秒，等于宣布"整条片段只有一个速度"：Tempo Map 在 4 秒从 120 变 60 之后，
     * 同样一个 1/4 音符应当是 1s，而 0 秒算出来是 0.5s（F-04）。消费方拿到网格后
     * 用**落点所在段**的 `stepSecAt(startSec)` 换算。
     */
    readonly noteLengthGrid: MidiMusicalGrid;
    readonly projectScale: ScaleLike | undefined;
    /**
     * 按 Tempo Map 分段的音阶行带（**唯一**的音阶真值）。
     *
     * 【为什么不再有"当前音阶"别名】音阶是按秒分段的东西；再导出一份"0 秒那一段"
     * 的 `scaleNotes`，就等于给每个消费者一次选错的机会 —— 琴键列曾因此永远画
     * 0 秒的调（F-12）。谁需要某一秒的音阶，就调 `scalePitchClassesAt(sec)`。
     */
    readonly scaleSegments: readonly {
        readonly startSec: number;
        readonly endSec: number;
        readonly pitchClasses: readonly number[];
    }[];
    /** 某一秒生效的音级集合（分段为空 / 该段无音阶时为空数组）。 */
    readonly scalePitchClassesAt: (sec: number) => readonly number[];
    /** 音阶吸附：±1 半音内才修正（按 `sec` 所在段）。 */
    readonly snapPitchToScale: (pitch: number, sec?: number) => number;
    readonly colors: MidiEditorColors;
    readonly timeContext: TimeFormatContext;
    /** 绝对位置：项目当前主时间单位（与标尺、光标读数、片段提示同一个函数）。 */
    readonly readoutPosition: (sec: number) => string;
    /** 相对时长：零基点的时长格式化（淡化长度浮标用的是同一个）。 */
    readonly readoutDuration: (sec: number) => string;
    /**
     * 免吸附修饰键的**主绑定**（`modifier.noteNoSnap`）。
     *
     * 【为什么它出现在派生层】工具条的吸附按钮要在"手势中按住它"时翻灰（I24），
     * 而"用户把它绑到哪个键"只有这里知道。传下去的是绑定本身，不是一句文案 ——
     * 文案只能看，绑定才能判。
     */
    readonly snapModifierKeybinding: Keybinding;
    readonly shortcutLabels: MidiMenuShortcuts;
}

export function useMidiEditorDerived(args: MidiEditorDerivedArgs): MidiEditorDerived {
    const {
        bpm,
        beatsPerBar,
        isDark,
        itemTarget,
        keybindings,
        midiSettings,
        notes,
        pending,
        primaryTimeUnit,
        project,
        scaleHighlightMode,
        secondaryTimeUnit,
        snapshot,
        tempoMap,
        timelineSnap,
    } = args;

    /*
     * 边界**只**来自片段（I14）。
     *
     * take 的 `length_sec` 仍然是内容长度：它出现在信息对话框里、决定导出 SMF 的
     * 末事件、是"收口到内容"的目标 —— 但它不再是这条竖线。
     */
    const lengthSec = itemTarget.projectLengthSec;
    const itemWindow = itemTarget.itemWindow;

    /*
     * 编辑器的**音乐时间**来自 take 自己，而不是工程。
     *
     * 140 BPM 的 MIDI 导入到 120 BPM 的工程里，音符的源域秒是按 140 BPM 记的。
     * 网格若按工程 BPM 画，每一拍都会偏移 —— 音符落在小节线之间，量化也“对不齐”。
     */
    const takeTempo = React.useMemo(
        () => ({
            sourceBpm: snapshot?.data.sourceBpm ?? 0,
            tempoMap: snapshot?.data.tempoMap ?? [],
            timeSignatures: snapshot?.data.timeSignatures ?? [],
            // 调号 → 源域音阶覆盖（见 buildTempoMapFromTake）：转调 MIDI 的行带 /
            // 吸附 / 量化到音阶必须按段走，而不是永远用 0 秒那一段（F-12）。
            keySignatures: snapshot?.data.keySignatures ?? [],
        }),
        [snapshot],
    );
    const editorBpm = takeTempo.sourceBpm > 0 ? takeTempo.sourceBpm : bpm;
    const editorBeatsPerBar = React.useMemo(
        () => takeBeatsPerBar(takeTempo) ?? Math.max(1, Math.round(beatsPerBar || 4)),
        [beatsPerBar, takeTempo],
    );
    const editorTempoMap = React.useMemo(
        () => buildTempoMapFromTake(takeTempo) ?? tempoMap,
        [takeTempo, tempoMap],
    );

    /**
     * **画布长度**（不是 take 的内容长度）。
     *
     * 【为什么必须分开】`length_sec` 决定"播到哪里"，不决定"能画到哪里"。音符
     * 可以落在片段之外 —— 这与 REAPER 的 MIDI item 一致。画布按内容长度 + 一小节
     * 余量展开，用户才不会"画到边上就看不见"。见方案 §5.5。
     */
    const takeExtent = React.useMemo(
        () =>
            resolveTakeExtent({
                notes: pending?.after ?? notes,
                takeLengthSec: snapshot?.data?.lengthSec ?? null,
                window: itemWindow,
            }),
        [itemWindow, notes, pending, snapshot],
    );

    const contentLengthSec = React.useMemo(() => {
        const barSec = (60 / Math.max(1, editorBpm)) * Math.max(1, editorBeatsPerBar);
        /*
         * 画布 = **take**（见 `resolveTakeExtent`），再加一小节余量。
         *
         * 【为什么不再是三条里取最大】那三条里有一条是**播放**的边界（圈数 × 周期）。
         * 按它展开画布，一个 5 圈的片段会把标尺拉到 768 s，而内容只占 1/6 —— 用户
         * "适配"之后看到一大片空白，还会以为右边应该有内容。
         *
         * 【为什么也不再用取用窗口】窗口在 Loop 片段上是一个周期，在 Slip 之后会整块
         * 移动。画布跟着它动，用户会以为 take 的内容变了 —— 而 take 一个像素都没动。
         */
        return Math.max(0, takeExtent.endSec) + barSec;
    }, [editorBpm, editorBeatsPerBar, takeExtent]);

    /**
     * MIDI 自己的网格 / 吸附划分。
     *
     * 【为什么读 midiSettings 而不是 session.grid】时间轴的网格服务于 clip 边界，
     * MIDI 的网格服务于音符起止：常用划分不同，共用一个开关会让“为了把音符对到
     * 1/16 而改整个工程”成为唯一路径（见 features/midiEditor/settings.ts）。
     * `followArrangeGrid` 是唯一的例外，且必须由用户显式打开。
     */
    const grid: GridSize = midiSettings.followArrangeGrid
        ? timelineSnap.snapSpacing
        : midiSettings.grid;
    const snapEnabled = midiSettings.snapEnabled;
    const showGhosts = midiSettings.showGhosts;
    const musicalGrid = React.useMemo(
        () =>
            createMidiMusicalGrid({
                bpm: editorBpm,
                beatsPerBar: editorBeatsPerBar,
                grid,
                tempoMap: editorTempoMap,
                swingPercent: midiSettings.swingEnabled ? midiSettings.swingPercent : 0,
            }),
        [
            editorBpm,
            editorBeatsPerBar,
            editorTempoMap,
            grid,
            midiSettings.swingEnabled,
            midiSettings.swingPercent,
        ],
    );
    const projectGrid = React.useMemo(
        () =>
            createMidiProjectGrid({
                bpm,
                beatsPerBar,
                grid: timelineSnap.snapSpacing,
                tempoMap,
                swingPercent: timelineSnap.swingEnabled ? timelineSnap.swingPercent : 0,
            }),
        [
            bpm,
            beatsPerBar,
            tempoMap,
            timelineSnap.snapSpacing,
            timelineSnap.swingEnabled,
            timelineSnap.swingPercent,
        ],
    );
    const gridSec = React.useMemo(() => musicalGrid.stepSecAt(0), [musicalGrid]);
    const stepSecFor = React.useMemo(() => {
        /*
         * 缓存与解析器**一起**建：缓存的生命周期就是这份解析器的生命周期，所以
         * Tempo Map / BPM / 拍号一变，整表自然作废（那会让所有档的步长都变）。
         */
        const cache = new Map<GridSize, MidiMusicalGrid>();
        return (size: GridSize, atSec: number): number => {
            let stepGrid = cache.get(size);
            if (!stepGrid) {
                stepGrid = createMidiMusicalGrid({
                    bpm: editorBpm,
                    beatsPerBar: editorBeatsPerBar,
                    grid: size,
                    tempoMap: editorTempoMap,
                    // Swing 只影响"落点在哪"，不影响"一格多长"。
                    swingPercent: 0,
                });
                cache.set(size, stepGrid);
            }
            return stepGrid.stepSecAt(atSec);
        };
    }, [editorBpm, editorBeatsPerBar, editorTempoMap]);
    const minLengthSec = React.useMemo(() => minNoteLengthSec(gridSec), [gridSec]);
    /**
     * 新音符默认长度的时值网格（见 `noteLengthGrid` 的说明）。
     *
     * Swing 恒为 0：默认长度是"一个十六分音符"，不是一个"摇摆的十六分音符"。
     */
    const noteLengthGrid = React.useMemo(
        () =>
            createMidiMusicalGrid({
                bpm: editorBpm,
                beatsPerBar: editorBeatsPerBar,
                grid: midiSettings.noteLength,
                tempoMap: editorTempoMap,
                swingPercent: 0,
            }),
        [editorBpm, editorBeatsPerBar, editorTempoMap, midiSettings.noteLength],
    );

    /** 工程音阶（与参数编辑器**同一份**状态：自定义音阶优先，否则基础音阶）。 */
    const projectScale = React.useMemo<ScaleLike | undefined>(
        () =>
            project.useCustomScale && project.customScale
                ? project.customScale.notes
                : project.baseScale,
        [project],
    );
    const scaleSegments = React.useMemo(() => {
        if (scaleHighlightMode !== "always") return [];
        const built = buildScaleSegments(
            editorTempoMap,
            projectScale,
            itemWindow.sourceStartSec,
            Math.max(itemWindow.sourceEndSec, contentLengthSec),
        );
        if (built == null) {
            const notes = projectScale ? resolveScaleNotes(projectScale) : [];
            return notes.length === 0
                ? []
                : [
                      {
                          startSec: itemWindow.sourceStartSec,
                          endSec: Math.max(itemWindow.sourceEndSec, contentLengthSec),
                          pitchClasses: notes.map((value) => ((value % 12) + 12) % 12),
                      },
                  ];
        }
        return built
            .filter(
                (segment): segment is typeof segment & { scale: ScaleLike } =>
                    segment.scale != null,
            )
            .map((segment) => ({
                startSec: segment.startSec,
                endSec: segment.endSec,
                pitchClasses: resolveScaleNotes(segment.scale).map(
                    (value) => ((value % 12) + 12) % 12,
                ),
            }));
    }, [
        contentLengthSec,
        editorTempoMap,
        itemWindow.sourceEndSec,
        itemWindow.sourceStartSec,
        projectScale,
        scaleHighlightMode,
    ]);
    /**
     * 某一秒生效的音级集合（琴键列 / 读数 / 任何"这一秒是什么调"的消费者）。
     *
     * 【为什么是函数而不是值】音阶按秒分段；把它压成一个值就等于宣布"只有 0 秒
     * 那一段算数"，那正是 F-12。
     */
    const scalePitchClassesAt = React.useCallback(
        (sec: number) => pitchClassesInSegments(scaleSegments, sec),
        [scaleSegments],
    );
    /** 音阶吸附：±1 半音内才修正（按目标起点所在段取音阶）。 */
    const snapPitchToScale = React.useCallback(
        (pitch: number, sec = 0): number => {
            if (!midiSettings.scaleSnap) return pitch;
            const scale = effectiveScaleAtSec(editorTempoMap, sec, projectScale);
            if (!scale) return pitch;
            const candidate = snapToScale(pitch, scale);
            return Math.abs(candidate - pitch) <= 1 ? candidate : pitch;
        },
        [editorTempoMap, midiSettings.scaleSnap, projectScale],
    );
    const colors = React.useMemo(() => resolveMidiEditorColors(isDark), [isDark]);
    const timeContext = React.useMemo<TimeFormatContext>(
        () => ({
            bpm: editorBpm,
            beatsPerBar: editorBeatsPerBar,
            grid,
            tempoMap: editorTempoMap,
        }),
        [editorBpm, editorBeatsPerBar, editorTempoMap, grid],
    );

    const readoutPosition = React.useCallback(
        (sec: number) =>
            formatCursorTime(primaryTimeUnit, secondaryTimeUnit, sec, timeContext).primaryLabel,
        [primaryTimeUnit, secondaryTimeUnit, timeContext],
    );

    /** 相对时长 / 增量：零基点的时长格式化（淡化长度浮标用的是同一个）。 */
    const readoutDuration = React.useCallback(
        (sec: number) => formatDurationUnit(primaryTimeUnit, sec, timeContext),
        [primaryTimeUnit, timeContext],
    );

    /*
     * 免吸附修饰键的主绑定：与 `isNoSnapEvent` 读同一条（`modifier.noteNoSnap`），
     * 不写死 Shift。没有绑定时返回"无"，判据那边自然恒假。
     */
    const snapModifierKeybinding = React.useMemo(
        () => firstBinding(keybindings["modifier.noteNoSnap"]),
        [keybindings],
    );
    const shortcutLabels = React.useMemo<MidiMenuShortcuts>(() => {
        const labels: MidiMenuShortcuts = {};
        for (const [command, actionId] of Object.entries(MIDI_COMMAND_ACTION_IDS)) {
            const bindings = keybindings[actionId as keyof typeof keybindings];
            if (!bindings || bindings.length === 0) continue;
            const text = formatKeybinding(bindings[0]!, "");
            if (text) labels[command as MidiEditCommand] = text;
        }
        return labels;
    }, [keybindings]);
    return {
        lengthSec,
        editorBpm,
        editorBeatsPerBar,
        editorTempoMap,
        contentLengthSec,
        grid,
        snapEnabled,
        showGhosts,
        musicalGrid,
        projectGrid,
        gridSec,
        gridSize: grid,
        stepSecFor,
        minLengthSec,
        noteLengthGrid,
        projectScale,
        scaleSegments,
        scalePitchClassesAt,
        snapPitchToScale,
        colors,
        timeContext,
        readoutPosition,
        readoutDuration,
        snapModifierKeybinding,
        shortcutLabels,
    };
}
