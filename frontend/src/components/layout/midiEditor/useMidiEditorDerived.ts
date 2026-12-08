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
import type {
    MidiExpressionEvent,
    MidiNote,
    MidiTakeSnapshot,
} from "../../../features/midiEditor/types";
import type { MidiEditorSettings } from "../../../features/midiEditor/settings";
import type { MidiMenuShortcuts, MidiEditCommand } from "./midiMenuModel";
import type { Keybinding } from "../../../features/keybindings/types";
import { firstBinding, formatKeybinding } from "../../../features/keybindings/keybindingsSlice";
import {
    createMidiMusicalGrid,
    type MidiMusicalGrid,
} from "../../../features/midiEditor/musicalGrid";
import { buildScaleSegments, effectiveScaleAtSec } from "../../../utils/tempoMap";
import { scalePitchClassesAt as pitchClassesInSegments } from "../../../features/midiEditor/scaleTools";
import { resolveTakeExtent } from "../../../features/midiEditor/takeExtent";
import { resolveTakeLength } from "../../../features/midiEditor/takeLength";
import { takeLengthFieldLabel } from "../../../features/midiEditor/takeLengthField";
import { MIDI_DRAFT_ITEM_BARS } from "./midiItemTarget";
import type { MidiPendingEditLike } from "./midiEditorTransaction";
import { minNoteLengthSec } from "./midiEditorState";
import { MIDI_COMMAND_ACTION_IDS } from "./midiMenuModel";
import { buildTempoMapFromTake, takeBeatsPerBar } from "./midiTimeMapping";
import { resolveScaleNotes, snapToScale, type ScaleLike } from "../../../utils/musicalScales";
import type { MidiEditorColors } from "./midiEditorColors";
import { resolveMidiEditorColors } from "./midiCanvasStyle";
import {
    formatCursorTime,
    formatDurationUnit,
    type TimeFormatContext,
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
    readonly snapshot: MidiTakeSnapshot | null;
    /** confirmed 音符表。 */
    readonly notes: readonly MidiNote[];
    /**
     * 显示层的控制器事件表（`hold → pending → confirmed`）。
     *
     * 【为什么内容长度要读它】CC / 弯音同样是内容：只画一个 8 秒处的 CC 时，
     * 内容长度必须长到 8 秒，否则 Loop 周期停在 4 秒、那个 CC 永远不会播。
     */
    readonly expression: readonly MidiExpressionEvent[];
    /** 已提交未确认的那一笔（画布长度要跟着它）。 */
    readonly pending: MidiPendingEditLike | null;
    /**
     * 草稿态的内容长度（源域秒）；`null` = 已经绑定了一条真实 take。
     *
     * 【为什么派生层要它】草稿没有快照，`snapshot.data.lengthSec` 读不到；
     * 而"这条 take 有多长"在物化之前就必须是一个可显示、可编辑的数。
     */
    readonly draftTakeLengthSec: number | null;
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
    /**
     * **卷帘自己的**标尺单位（来自 `midiSettings.rulerUnit`）。
     *
     * 【为什么不再读工程的 `primaryTimeUnit`】卷帘的网格是音乐时值；标尺若跟着
     * 工程单位走（默认秒），同一根尺子上"格子是小节、刻度是秒"就是两个坐标系。
     */
    readonly secondaryTimeUnit: TimeUnitChoice;
    /** 秒的后缀（已本地化，如 "秒" / "s"）。只有秒读数会用到它。 */
    readonly takeLengthUnitSuffix: string;
    readonly keybindings: Readonly<Record<string, readonly Keybinding[]>>;
    readonly isDark: boolean;
}

export interface MidiEditorDerived {
    readonly editorBpm: number;
    readonly editorBeatsPerBar: number;
    readonly editorTempoMap: TempoMap | null;
    /** take 的**内容长度**（内容长度 / 循环周期，源域秒）。 */
    readonly takeLengthSec: number;
    /**
     * 标尺与卷帘能滚动到的范围（源域秒）—— 不是内容长度，**也不是编辑上界**。
     *
     * 【为什么它不再是一条墙】编辑器没有"编辑域"：音符可以画到任意位置，内容长度
     * 跟着长。画布决定的是"能滚到哪"，滚动范围本身也会在手势期间被
     * `extendContentTo` 临时推出去（见 `useMidiViewportState`）。
     */
    readonly canvasLengthSec: number;
    readonly grid: GridSize;
    readonly snapEnabled: boolean;
    readonly showGhosts: boolean;
    /** 音乐网格（显示 / 吸附 / 绘制 / 量化共用）。 */
    readonly musicalGrid: MidiMusicalGrid;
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
    /** 画在卷帘上的音阶行带（高亮关掉时为空）。 */
    readonly scaleBands: readonly {
        readonly startSec: number;
        readonly endSec: number;
        readonly pitchClasses: readonly number[];
    }[];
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
     * 内容长度字段的读数（带单位，见 `takeLengthField`）。
     *
     * 【为什么与 `readoutDuration` 分开】时长读数回答"这段有多长"，单位由上下文
     * 决定；内容长度字段是一个**可编辑字段**，它必须让用户一眼看出自己填的是秒
     * 还是小节。两者共用同一套格式化，只在"补不补后缀"上分叉。
     */
    readonly readoutTakeLength: (sec: number) => string;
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
        draftTakeLengthSec,
        expression,
        isDark,
        keybindings,
        midiSettings,
        notes,
        pending,
        project,
        scaleHighlightMode,
        secondaryTimeUnit,
        snapshot,
        takeLengthUnitSuffix,
        tempoMap,
        timelineSnap,
    } = args;

    /*
     * 标尺单位是**卷帘自己的**设置（见 `MidiEditorSettings.rulerUnit`）。
     *
     * 它不是一个新概念：`timeContext`（BPM / 拍号 / Tempo Map）本来就是 take 自己的，
     * 网格也是 take 自己的 —— 只有"刻度写秒还是写小节"曾经跟着工程走。
     */
    const primaryTimeUnit = midiSettings.rulerUnit;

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
     * take 的**内容长度**（循环周期）。
     *
     * 【为什么它不再是画布长度】内容长度是内容事实（"这份 take 有多长"），画布是
     * 编辑事实（"用户能看到 / 能画到多远"）。把两者合成一个数，就是那条硬墙：
     * 空 take 的内容长度只有 1 秒，于是用户画的第一枚音符被夹在 1 秒内 ——
     * 而那个"1 秒"是一个尚未被创建的长度，不该有资格限制任何东西。
     *
     * 这里走 `resolveTakeLength`，因此 pending 里的 `afterLengthSec`（拖动中）
     * 在提交前就能被读到；内容变长时长度当场跟着长。草稿态读本地状态
     * （`draftTakeLengthSec`），因为它还没有快照。
     */
    const takeLengthSec = React.useMemo(
        () =>
            resolveTakeLength({
                explicitLengthSec:
                    draftTakeLengthSec ?? pending?.afterLengthSec ?? snapshot?.data?.lengthSec ?? 0,
                notes: pending?.after ?? notes,
                expression,
            }),
        [draftTakeLengthSec, expression, notes, pending, snapshot],
    );

    /** take 自身的时间范围（首尾音符 + 控制器事件 + 内容长度）；`zoomToFit` 读它，不读画布。 */
    const takeExtent = React.useMemo(
        () =>
            resolveTakeExtent({
                notes: pending?.after ?? notes,
                expression,
                takeLengthSec,
            }),
        [expression, notes, pending, takeLengthSec],
    );

    /**
     * **画布长度**：标尺与卷帘能滚动到的范围。**不是**编辑上界（见 `MidiEditorDerived`）。
     *
     * 【两条输入】
     *
     * 1. `takeExtent.endSec` —— 内容自己（含内容长度）；
     * 2. `MIDI_DRAFT_ITEM_BARS × barSec` —— 最小工作面（4 小节）。
     *
     * 再加一小节余量，用户才不会"画到边上就看不见"。
     *
     * 【为什么**不**读工程末端】它是这条 take **之外**的事实。在 300 s 处放一条
     * 音频，会让一条 12 s 的 take 拥有 320 s 的世界：水平滚动条缩到 4% 宽、标尺
     * 右半边全是空白、"缩放到片段"之后仍停在世界最左端。而"接着往后写"由
     * `takeExtent + 一小节` 已经满足 —— 画进去之后内容长度跟着长，世界自己会扩展。
     *
     * 【为什么不用播放边界 / 取用窗口】那是**放置**语义（圈数 × 周期、Slip 之后
     * 整块移动的窗口）。画布跟着它动，一个 5 圈的片段会把标尺拉到 768 s，而内容
     * 只占 1/6；Slip 几下之后画布无边无际，里面除了 take 什么都没有。
     */
    const canvasLengthSec = React.useMemo(() => {
        const barSec = (60 / Math.max(1, editorBpm)) * Math.max(1, editorBeatsPerBar);
        return Math.max(takeExtent.endSec, MIDI_DRAFT_ITEM_BARS * barSec) + barSec;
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
    /*
     * 【为什么**不**看 `scaleHighlightMode`】音阶是**音乐事实**，不是显示开关：
     * 「音高对齐到音阶」读的是同一份分段表，它在高亮关掉时也必须能工作。旧实现
     * 把两者合成一个 memo，于是关掉高亮就等于把整张音阶表也关掉 —— 用户打开
     * 对话框、点确定，一枚音符都不动，而且没有任何提示。
     *
     * 画在卷帘上的行带由 `scaleBands` 决定（见下）。
     */
    const scaleSegments = React.useMemo(() => {
        const built = buildScaleSegments(
            editorTempoMap,
            projectScale,
            takeExtent.startSec,
            Math.max(takeExtent.endSec, canvasLengthSec),
        );
        if (built == null) {
            const notes = projectScale ? resolveScaleNotes(projectScale) : [];
            return notes.length === 0
                ? []
                : [
                      {
                          startSec: takeExtent.startSec,
                          endSec: Math.max(takeExtent.endSec, canvasLengthSec),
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
    }, [canvasLengthSec, editorTempoMap, projectScale, takeExtent]);

    /**
     * 卷帘上**画出来的**音阶行带（"音阶高亮"关掉时为空）。
     *
     * 【为什么与 `scaleSegments` 分开】一个是音乐事实（对齐 / 吸附要用），一个是
     * 显示开关（用户想不想看见行带）。合成一个就等于"关掉高亮 ⇒ 对齐到音阶失效"。
     */
    const scaleBands = React.useMemo(
        () => (scaleHighlightMode === "always" ? scaleSegments : []),
        [scaleHighlightMode, scaleSegments],
    );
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
    // 同上：`isDark` 是"该重读令牌"的信号，不是取值参数。
    // eslint-disable-next-line react-hooks/exhaustive-deps
    const colors = React.useMemo(() => resolveMidiEditorColors(), [isDark]);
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
    const readoutTakeLength = React.useCallback(
        (sec: number) =>
            takeLengthFieldLabel({
                sec,
                unit: primaryTimeUnit,
                ctx: timeContext,
                unitSuffix: takeLengthUnitSuffix,
            }),
        [primaryTimeUnit, takeLengthUnitSuffix, timeContext],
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
        editorBpm,
        editorBeatsPerBar,
        editorTempoMap,
        takeLengthSec,
        canvasLengthSec,
        grid,
        snapEnabled,
        showGhosts,
        musicalGrid,
        gridSec,
        gridSize: grid,
        stepSecFor,
        minLengthSec,
        noteLengthGrid,
        projectScale,
        scaleSegments,
        scaleBands,
        scalePitchClassesAt,
        snapPitchToScale,
        colors,
        timeContext,
        readoutPosition,
        readoutDuration,
        readoutTakeLength,
        snapModifierKeybinding,
        shortcutLabels,
    };
}
