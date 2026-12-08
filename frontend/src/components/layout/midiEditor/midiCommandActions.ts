/**
 * MIDI 命令的**实现**（一条命令一个函数，全部接收同一个上下文）。
 *
 * # 为什么与注册表分开
 *
 * 注册表（`midiCommandSpecs`）回答"这条命令叫什么、出现在哪些菜单、什么时候可用"；
 * 本文件回答"它到底改什么"。两者混在一个文件里，改一个禁用条件就要翻过两千行
 * 实现才能确认自己没有动到别的命令。
 *
 * # 为什么是"上下文参数"而不是闭包
 *
 * 旧实现是一堆 `useCallback` 闭包：每条命令各自捕获自己需要的十几个变量，于是
 * 依赖数组成了唯一的契约，漏一项就是一个只在特定顺序下复现的缺陷。现在上下文是
 * **一个显式对象**，函数只从里面取自己声明的那几个字段（每个函数的首行就是它的
 * 完整依赖表）。
 *
 * # 上下文是"稳定句柄"的集合
 *
 * 对象字面量每次渲染重建，但字段本身的 identity 不变（ref / useCallback / setter）。
 * 因此 `useMidiCommands` 可以把它放进一个 ref，再给出**恒定身份**的入口函数 ——
 * 工具条那些 `useMemo` 才不会被每次渲染打回重算（D-29）。
 */
import type { AppDispatch } from "../../../app/store";
import {
    fetchTimeline,
    persistUiSettings,
    setMidiEditorSettings,
} from "../../../features/session/sessionSlice";
import type { ClipInfo, GridSize } from "../../../features/session/sessionTypes";
import type { MessageKey } from "../../../i18n/messages";
import type { MidiDialogsApi } from "./midiDialogs";
import { writeNoteClipboard } from "../../../features/midiEditor/noteClipboard";
import { coreApi } from "../../../services/api/core";
import { paramsApi } from "../../../services/api/params";
import {
    copyNotesRelative,
    duplicateNotes,
    joinNotes,
    nudgeNotes,
    pasteNotesRelative,
    projectToSource,
    splitNotesAt,
} from "../../../features/midiEditor/midiEditorModel";
import type { MidiEditorSettings } from "../../../features/midiEditor/settings";
import {
    addMidiLane,
    findMidiLane,
    removeMidiLane,
    updateMidiLane,
    type MidiLaneSource,
    type MidiLaneSpec,
} from "../../../features/midiEditor/lanes";
import {
    normalizeMidiTakeSnapshot,
    toBackendExpression,
    toBackendNote,
    type MidiEditOp,
    type MidiEditStep,
    type MidiExpressionEvent,
    type MidiNote,
    type MidiPreviewSettings,
    type MidiTakeSnapshot,
} from "../../../features/midiEditor/types";
import {
    MIDI_PITCH_SOURCE_ALL_CHANNELS,
    normalizePitchSourceState,
    pitchSourceChannelMask,
    toBackendPitchSourceUpdate,
    type MidiPitchSourceOptions,
    type MidiPitchSourceState,
} from "../../../features/midiEditor/pitchSource";
import {
    applyMidiOpsLocally,
    buildOpsForNextNotes,
    indicesByChannel,
    lengthToNextNote,
    minNoteLengthSec,
    planDrawNote,
    planVelocity,
    pinNotesToTimeRange,
    clampNotesToTimeRange,
    timeRangeChanged,
} from "./midiEditorState";
import {
    invertScopedSelection,
    scopedSelection,
    selectableIndices,
} from "../../../features/midiEditor/selectionScope";
import { clampNoteVelocity } from "../../../features/midiEditor/clamps";
import { applyStroke, movePoint, removePoints, snapExpressionTime } from "./midiExpressionEdit";
import { handleAt, type MidiNoteHandle } from "./midiNoteIdentity";
import { latchSnap, type MidiSnapLatch } from "./midiSnapLatch";
import { stretchNotes, type MidiTimeStretchAnchor } from "./midiTimeStretch";
import type { MidiEditCommand } from "./midiCommandSpecs";
import type { MidiTakeTarget } from "./midiItemTarget";
import type { ClipConsumption } from "../../../features/timeline/clipConsumption";
import { resolveTakeExtent } from "../../../features/midiEditor/takeExtent";
import {
    MIDI_TIME_MAX_SEC,
    contentEndSec,
    resolveTakeLength,
} from "../../../features/midiEditor/takeLength";
import type { MidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import type { MidiScaleSegment } from "../../../features/midiEditor/scaleTools";
import type { MidiLaneMenuContext } from "./useMidiEditorMenu";
import { midiNoteNavigationOrder, nextMidiNavigationIndex } from "./midiNoteNavigation";
import type { MidiEditorViewportApi } from "./useMidiViewportState";
import { pitchToY, type MidiViewport } from "./midiViewport";

/** 方向键在无选区时的滚动步长（CSS px）。 */
export const MIDI_ARROW_SCROLL_PX = 40;

/**
 * 命令层需要的面板上下文。
 *
 * 【为什么全部是"句柄"】每条命令都在事件里执行：它必须看到**此刻**的音符表、
 * 选区、播放头与设置。值拷贝会让命令读到打开菜单那一刻的旧值；ref 与稳定回调
 * 让"此刻"永远是此刻。
 */
export interface MidiCommandContext {
    readonly clip: ClipInfo | null;
    /**
     * 编辑器当前作用于哪一段（片段边界的唯一真值，见 `midiItemTarget`）。
     *
     * 【为什么命令层要它】"收口到内容"改的是**片段长度**；改它必须知道 clipId。
     * 草稿态下没有 clipId，这条命令就什么都不做（物化之后才成立）。
     */
    readonly itemTarget: MidiTakeTarget;
    readonly takeId: string;
    readonly snapshotRef: React.MutableRefObject<MidiTakeSnapshot | null>;
    readonly pendingRef: React.MutableRefObject<
        import("./useMidiEditorModel").MidiPendingEdit | null
    >;
    readonly notesRef: React.MutableRefObject<MidiNote[]>;
    readonly previewDraft: MidiPreviewSettings | null;
    readonly setPreviewDraft: React.Dispatch<React.SetStateAction<MidiPreviewSettings | null>>;
    readonly playheadSecRef: React.MutableRefObject<number>;
    /**
     * 源域秒 → 工程域，并移动播放头（**导航，不吸附**，见 I30）。
     *
     * 【为什么命令层需要它】"播放头按网格步进"（M-07）是一条导航命令：它算落点，
     * 但落点的写入必须与其它 seek 走同一个入口，否则会出现第二套钳制规则。
     */
    readonly seekToSource: (sourceSec: number) => void;
    readonly viewportRef: React.MutableRefObject<MidiEditorViewportApi>;
    readonly readViewport: () => MidiViewport;
    readonly menuPointerRef: React.MutableRefObject<{ sec: number; pitch: number }>;
    /**
     * 这条命令是不是从**菜单**触发的（I22）。
     *
     * 【为什么是一个 ref 而不是参数】锚点只影响极少数命令（粘贴 / 新建），而把
     * `fromMenu` 一路塞进 40 个 `run` 签名会让 39 条命令多一个永远用不到的参数。
     * 注册表在执行前把它置位、执行后复位，需要它的命令自己读。
     */
    readonly invokedFromMenuRef: React.MutableRefObject<boolean>;
    /** 控制器行右键菜单的上下文（见 `midiLaneContextMenu`）。 */
    readonly laneMenuRef: React.MutableRefObject<MidiLaneMenuContext | null>;
    /** 控制器事件的当前表（draft 优先，与 lane 画布同一入口）。 */
    readonly expressionEventsRef: React.MutableRefObject<readonly MidiExpressionEvent[]>;
    /** 行栈（每一条自带源 / 高度 / 通道过滤）。 */
    readonly lanes: readonly MidiLaneSpec[];
    /** 某一行是否只读（力度只看能否写音符；控制器还要看往返能力位）。 */
    readonly laneReadonlyFor: (spec: MidiLaneSpec) => boolean;
    /** 某一行的新点写进哪个通道。 */
    readonly expressionEditChannelFor: (spec: MidiLaneSpec) => number;

    readonly selectionRef: React.MutableRefObject<ReadonlySet<MidiNoteHandle>>;
    readonly midiSettings: MidiEditorSettings;
    readonly timelineSnap: { readonly showMidiNotesInParamEditor: boolean };
    /** 音乐网格（I18）：吸附与步长的唯一来源。 */
    readonly grid: MidiMusicalGrid;
    /** 新音符默认长度的时值网格（按落点所在段换算，见 `planDrawNote`）。 */
    readonly noteLengthGrid: MidiMusicalGrid;
    /** 片段源域窗口（边界 / 越界 / fit 的唯一来源）。 */
    readonly consumption: ClipConsumption;
    /** 片段源域边界（plan* 的唯一入参）。 */

    /**
     * take 的**内容长度**（循环周期，源域秒）。
     *
     * 【为什么命令层要读它】"收口到内容"与"内容长度设为选中末端"都在这里算；
     * 而且它已经包含了 pending 的 `afterLengthSec`，所以拖动中的读数与命令
     * 读到的是同一个数。
     */
    readonly takeLengthSec: number;
    /**
     * 草稿态的内容长度；`null` = 已经绑定了一条真实 take。
     *
     * 【为什么命令层要它】草稿没有快照、也没有 IPC 可发，但"这条 take 有多长"
     * 在物化之前就必须可编辑 —— 否则用户在空编辑器里拖末端会什么都没发生。
     */
    readonly draftTakeLengthSec: number | null;
    /** 改草稿的内容长度（只写本地状态，不碰 IPC）。 */
    readonly setDraftTakeLength: (sec: number) => void;
    /** 按段音阶（量化到音阶用）。 */
    readonly scaleSegments: readonly MidiScaleSegment[];
    /** take 的音乐 BPM（SMF 往返的 fallback）。 */
    readonly editorBpm: number;
    readonly snapEnabled: boolean;
    readonly showGhosts: boolean;
    /** 音阶吸附：把音高吸到当前音阶（±1 半音内才修正）。 */
    readonly snapPitch: (pitch: number, sec?: number) => number;
    readonly commitOps: (
        ops: MidiEditOp[],
        keepKeys?: ReadonlySet<MidiNoteHandle> | null,
        options?: {
            readonly afterExpression?: readonly MidiExpressionEvent[];
            /** 这一步的种类；缺省按 op 形状推导（见 `deriveStep`）。 */
            readonly step?: MidiEditStep;
        },
    ) => Promise<boolean>;
    readonly baseNotes: () => readonly MidiNote[];
    readonly selectedIndices: () => number[];
    /**
     * 选区里出现的通道（升序去重）。
     *
     * 【为什么是值而不是回调】菜单的"能不能点"读的是同一个数组（I25）。回调身份恒定，
     * 命令读到的永远是此刻，而菜单读到的会是打开那一刻 —— 两个答案、一个判据。
     */
    readonly selectionChannels: readonly number[];
    readonly applySelectionIndices: (indices: readonly number[], intentional: boolean) => void;
    readonly refreshTake: (options?: {
        readonly silent?: boolean;
        readonly centerOnFirstOpen?: boolean;
    }) => Promise<void>;
    readonly reportFailure: (cause: unknown) => void;
    readonly showError: (text: string, detail?: string) => void;
    readonly showNotice: (text: string) => void;
    /** 对话框联合：命令只负责"打开哪一个"，草稿与提交都在对话框里。 */
    readonly dialogs: MidiDialogsApi;
    /** 音符检查器右轨（它不是对话框，见 `midiDialogs` 头注）。 */
    readonly openInspector: () => void;
    readonly dispatch: AppDispatch;
    readonly t: (key: MessageKey) => string;
}

/** 未使用的类型在门禁里是"零消费者导出"，这里显式保留给实现文件的签名。 */
export type { GridSize, MidiEditCommand };

/**
 * 粘贴的落点（I22）。
 *
 * 【为什么由入口决定】菜单里的"粘贴"锚定**指针**（用户刚指着那儿），快捷键里的
 * "粘贴"锚定**播放头**（用户刚把播放头放在那儿）。旧实现两条命令、两个锚点、
 * 同一个词 —— 右键点在 6 秒处却贴在 0 秒，是这一轮最容易被用户发现的不一致。
 */
export function pasteAnchorSec(ctx: MidiCommandContext) {
    const { clip, invokedFromMenuRef, menuPointerRef, playheadSecRef, readViewport } = ctx;
    if (invokedFromMenuRef.current) return Math.max(0, menuPointerRef.current.sec);
    if (clip) {
        const source = projectToSource(clip, playheadSecRef.current);
        if (source != null) return Math.max(0, source);
    }
    const view = readViewport();
    return Math.max(0, view.scrollLeftPx / view.pxPerSec);
}

/**
 * 所有音符写入的**唯一出口**（I21）。
 *
 * 【为什么插入与变换必须共用】它们回答同一个问题 —— "这枚音符允许落在哪里"。
 * 两条路径各写一次夹取，就是两份边界；而边界只有一个真值（I15）。
 *
 * 【为什么夹取在漏斗里，不在每个命令里】11 条变换 + 5 个对话框 + 检查器 + 3 条
 * 插入路径都要记住夹取。记住 19 次与记住 1 次的区别不是风格，是 18 个可能的漏。
 *
 * 【为什么只钉 `indices` 里的那几枚】夹取只作用于**本次写入**：导入的素材、
 * 宿主里已有的越界音符原样保留（F-07 的"不做"）。
 *
 * 【为什么 keep 用下标而不是 handle】夹取会改 `startSec`，而 handle 的键包含它
 * （见 `midiNoteIdentity`）。先算 handle 再夹取，松手后选中的会是另一批音符。
 */
export async function commitNotes(
    ctx: MidiCommandContext,
    next: readonly MidiNote[],
    indices: readonly number[],
    /**
     * 这一步的种类（撤销列表的名字）。
     *
     * 【为什么放在这个漏斗上】19 条写入路径全部经过这里；每条各自 `commitOps(ops, keep, {step})`
     * 就等于把"这一步叫什么"记 19 次。缺省 = 按 op 形状推导（`deriveStep`），
     * 于是只有"op 形状分不出来"的那几条（力度 / 变换 / 量化）需要显式标注。
     */
    step?: MidiEditStep,
): Promise<void> {
    const { baseNotes, commitOps, consumption, grid, showNotice, t } = ctx;
    const minLengthSec = minNoteLengthSec(grid.minStepSecAt(consumption.passStartSec));
    const clamped = pinNotesToTimeRange(next, indices, minLengthSec);
    if (clamped !== next) showNotice(t("midi_notice_truncated"));
    const ops = buildOpsForNextNotes(baseNotes(), clamped);
    if (ops.length === 0) return;
    const keep = new Set<MidiNoteHandle>();
    for (const index of indices) {
        const handle = handleAt(clamped, index);
        if (handle) keep.add(handle);
    }
    await commitOps(ops, keep, step ? { step } : undefined);
}

/**
 * 插入（画 / 粘贴 / 复制拖动 / 导入）。
 *
 * 【为什么它还要自己夹一次】插入回答的是另一个问题："这些**新**音符里有哪些放得
 * 下"。起点落在片段之前的音符没有位置，丢弃是诚实的；而变换路径从不丢弃
 * （见 `commitNotes` 的钉取语义）。
 */
export async function insertNotesAt(ctx: MidiCommandContext, inserted: readonly MidiNote[]) {
    if (inserted.length === 0) return;
    const { baseNotes, consumption, grid, showNotice, t } = ctx;
    const minLengthSec = minNoteLengthSec(grid.minStepSecAt(consumption.passStartSec));
    const fitted = clampNotesToTimeRange(inserted, minLengthSec);
    /*
     * 【什么时候还会被丢弃】只剩"起点在 0 之前"这一种：UI 里画不出负时间，但导入的
     * SMF 可以有。提示与"部分截断"共用同一条文案 —— 它说的是同一件事（超出范围的
     * 部分没有写进去），而这里已经没有"片段边界"这个概念可讲了。
     */
    if (fitted.length === 0) {
        showNotice(t("midi_notice_truncated"));
        return;
    }
    if (timeRangeChanged(inserted, fitted)) showNotice(t("midi_notice_truncated"));
    const base = baseNotes();
    const first = base.length;
    await commitNotes(
        ctx,
        [...base, ...fitted],
        fitted.map((_note, offset) => first + offset),
    );
}

/**
 * 微移一步的秒数。
 *
 * 【为什么取选区最早起点处的步长】Swing 与 Tempo Map 下"一格"是逐段不同的。
 * 用 0 秒处的步长会让 4 秒之后的音符在 120→60 BPM 变化后每次只挪半格。
 */
export function nudgeStepSec(ctx: MidiCommandContext): number {
    const base = ctx.baseNotes();
    let earliest = Number.POSITIVE_INFINITY;
    for (const index of ctx.selectedIndices()) {
        const note = base[index];
        if (note) earliest = Math.min(earliest, note.startSec);
    }
    return ctx.grid.stepSecAt(Number.isFinite(earliest) ? earliest : 0);
}

export async function deleteSelected(ctx: MidiCommandContext) {
    const { commitOps, selectedIndices } = ctx;
    const indices = selectedIndices();
    if (indices.length === 0) return;
    await commitOps([{ type: "remove_notes", indices }], new Set());
}

export function copySelected(ctx: MidiCommandContext) {
    const { baseNotes, selectedIndices, showNotice, snapshotRef, t } = ctx;
    const clipboard = copyNotesRelative(baseNotes(), selectedIndices());
    if (clipboard.length === 0) return;
    /*
     * 【为什么写到模块级单例】剪贴板天然是进程内唯一的：两块 MIDI 面板必须共享，
     * 面板卸载也不该丢（见 `features/midiEditor/noteClipboard`）。
     */
    writeNoteClipboard({ notes: clipboard, sourceTakeId: snapshotRef.current?.takeId ?? null });
    showNotice(t("midi_copied"));
}

export async function cutSelected(ctx: MidiCommandContext) {
    const { commitOps, selectedIndices } = ctx;
    const indices = selectedIndices();
    if (indices.length === 0) return;
    copySelected(ctx);
    await commitOps([{ type: "remove_notes", indices }], new Set());
}

export async function duplicateSelected(ctx: MidiCommandContext) {
    const { baseNotes, grid, selectedIndices } = ctx;
    const indices = selectedIndices();
    if (indices.length === 0) return;
    const base = baseNotes();
    const picked = indices
        .map((index) => base[index])
        .filter((note): note is MidiNote => note != null);
    if (picked.length === 0) return;
    const span =
        Math.max(...picked.map((note) => note.endSec)) -
        Math.min(...picked.map((note) => note.startSec));
    // 零跨度选区（同一时刻的几枚音符）按一格后移，格来自音乐网格而不是秒数常量。
    await insertNotesAt(ctx, duplicateNotes(base, indices, span > 1e-6 ? span : grid.stepSecAt(0)));
}

export async function stretchSelection(
    ctx: MidiCommandContext,
    percent: number,
    anchor: MidiTimeStretchAnchor,
) {
    const { baseNotes, grid, selectedIndices } = ctx;
    const indices = selectedIndices();
    if (indices.length === 0) return;
    const next = stretchNotes({
        notes: baseNotes(),
        indices,
        factor: percent / 100,
        anchor,
        gridSec: grid.minStepSecAt(0),
    });
    if (!next) return;
    await commitNotes(ctx, next, indices, "transform");
}

export async function copySelectionAsSmf(ctx: MidiCommandContext) {
    const { clip, selectedIndices, showNotice, t, takeId } = ctx;
    const clipId = clip?.id;
    const indices = selectedIndices();
    if (!clipId || indices.length === 0) {
        showNotice(t("midi_smf_empty"));
        return;
    }
    const result = await paramsApi.copyMidiNotes(clipId, takeId || null, indices);
    if (!result?.ok) {
        showNotice(t("midi_smf_empty"));
        return;
    }
    showNotice(t("midi_copy_smf"));
}

export async function pasteFromSmf(ctx: MidiCommandContext) {
    const { clip, editorBpm, showError, showNotice, t, takeId } = ctx;
    const result = await paramsApi.pasteMidiNotes(editorBpm);
    if (!result?.ok || !result.data) {
        if (result?.error === "midi_smf_empty") showNotice(t("midi_smf_empty"));
        else if (result?.error) showError(t("midi_smf_empty"), result.error);
        return;
    }
    const snapshot = normalizeMidiTakeSnapshot({
        clipId: clip?.id ?? "",
        takeId,
        contentHash: "",
        data: result.data,
    });
    await insertNotesAt(ctx, pasteNotesRelative(snapshot.data.notes, pasteAnchorSec(ctx)));
}

/**
 * 从文件导入 MIDI 到**当前 take**（M-03）。
 *
 * 【为什么与 `pasteFromSmf` 分开】后者读的是系统剪贴板里的 SMF blob，要求用户先在
 * 别处"复制为 MIDI 文件"。而"把这个 .mid 的第二段并进来"没有入口 —— 而它恰恰是
 * 编曲里最常见的动作。
 *
 * 【为什么落点是指针】与"粘贴"同一条锚点规则（I22）：菜单里的命令锚定指针。
 */
export async function importMidiFile(ctx: MidiCommandContext) {
    const { clip, editorBpm, showError, showNotice, t, takeId } = ctx;
    const picked = await coreApi.openMidiDialog();
    if (!picked.ok || picked.canceled || !picked.path) return;
    const result = await paramsApi.readMidiFileNotes(picked.path, editorBpm);
    if (!result?.ok || !result.data) {
        if (result?.error === "midi_smf_empty") showNotice(t("midi_smf_empty"));
        else showError(t("midi_import_failed"), String(result?.error ?? ""));
        return;
    }
    const snapshot = normalizeMidiTakeSnapshot({
        clipId: clip?.id ?? "",
        takeId,
        contentHash: "",
        data: result.data,
    });
    if (snapshot.data.notes.length === 0) {
        showNotice(t("midi_smf_empty"));
        return;
    }
    await insertNotesAt(ctx, pasteNotesRelative(snapshot.data.notes, pasteAnchorSec(ctx)));
    showNotice(t("midi_imported"));
}

export async function nudgeSelected(ctx: MidiCommandContext, deltaSec: number, deltaPitch: number) {
    const { baseNotes, selectedIndices, showError, snapPitch, t } = ctx;
    const indices = selectedIndices();
    if (indices.length === 0) return;
    const base = baseNotes();
    /*
     * 音阶吸附也覆盖 ↑/↓ 的 nudge。
     *
     * 【为什么只处理 ±1 半音】八度 nudge（±12）永远是 ±12：音阶里的八度
     * 就是 12 个半音，把它"吸到音级"只会让它变成 11 或 13。而 ±1 半音
     * 的 nudge 在开启音阶吸附后应当落到**相邻音级**上 —— 否则用户看到的是
     * "吸附开了，但键盘仍然把它移到半音上"。
     *
     * 【为什么按主音符算位移】与拖动同一条规则：整组沿用同一个位移，
     * 和弦形状不变（见 `planMoveNotes` 的 `snapPitch`）。
     */
    let pitchDelta = deltaPitch;
    if (Math.abs(deltaPitch) === 1) {
        const primary = base[indices[0]!];
        if (primary) {
            const from = Math.round(primary.note);
            const to = Math.round(snapPitch(from + deltaPitch));
            pitchDelta = to - from;
        }
    }
    const next = nudgeNotes(base, indices, deltaSec, pitchDelta);
    if (!next) {
        showError(t("midi_transpose_out_of_range"));
        return;
    }
    await commitNotes(ctx, next, indices);
}

/**
 * 力度增减（**唯一实现**）。
 *
 * @param indices 作用域；缺省 = 当前选区。控制器行的菜单传"命中的那几根柱"
 *                （见 `laneMenuBarIndices`）。
 *
 * 【为什么合成一条】这里曾经有两份实现：卷帘的 `changeVelocity`（下限 0）与
 * 力度行的 `laneChangeVelocity`（下限 **1**）。同一个量两条规则，其中一条是错的 ——
 * 在力度行里把力度调到 0 是不可能的（菜单里的「设为力度 0」会静默变成 1）。
 *
 * 【为什么 0 是合法的】MIDI 的 note_on 力度 0 在协议上等价于 note_off，但 note_off
 * 用的是 **release velocity**，两者是不同的字段；力度 0 的音符在 DAW 里就是"听得见
 * 但几乎不出声"的一个值，用户有正当理由要它（做淡出、做测试）。一个把 0 静默改成 1
 * 的编辑器，是在替用户决定他的数据。
 */
export async function changeVelocity(
    ctx: MidiCommandContext,
    delta: number,
    indices?: readonly number[],
) {
    const { baseNotes, selectedIndices } = ctx;
    const scope = indices ?? selectedIndices();
    if (scope.length === 0) return;
    const base = baseNotes();
    const wanted = new Set(scope);
    const next = base.map((note, index) =>
        wanted.has(index)
            ? {
                  ...note,
                  velocity: clampNoteVelocity(note.velocity + delta),
              }
            : note,
    );
    await commitNotes(ctx, next, scope, "velocity");
}

export async function setVelocityFixed(ctx: MidiCommandContext, value: number) {
    const { baseNotes, selectedIndices } = ctx;
    const indices = selectedIndices();
    if (indices.length === 0) return;
    const next = planVelocity({
        base: baseNotes(),
        indices,
        edit: { kind: "absolute", value },
    });
    await commitNotes(ctx, next, indices, "velocity");
}

export async function toggleMuteSelected(ctx: MidiCommandContext) {
    const { baseNotes, selectedIndices } = ctx;
    const indices = selectedIndices();
    if (indices.length === 0) return;
    const base = baseNotes();
    const allMuted = indices.every((index) => base[index]?.muted === true);
    const next = base.map((note, index) =>
        indices.includes(index) ? { ...note, muted: !allMuted } : note,
    );
    await commitNotes(ctx, next, indices);
}

export async function splitAtPlayhead(ctx: MidiCommandContext) {
    const { baseNotes, clip, commitOps, playheadSecRef, selectedIndices, snapshotRef } = ctx;
    const indices = selectedIndices();
    const current = snapshotRef.current;
    if (indices.length === 0 || !clip || !current) return;
    const at = projectToSource(clip, playheadSecRef.current);
    // 播放头不在本片段内 = 这个命令此刻无意义。菜单里它已经是灰的，
    // 快捷键走到这里则**静默不动** —— 不弹一句解释，也不遮挡画布。
    if (at == null) return;
    const base = baseNotes();
    const { updates, inserts } = splitNotesAt(base, indices, at);
    if (updates.length === 0) return;
    const ops: MidiEditOp[] = [
        {
            type: "update_notes",
            updates: updates.map((entry) => ({
                index: entry.index,
                note: toBackendNote(entry.note),
            })),
        },
    ];
    if (inserts.length > 0) {
        ops.push({ type: "insert_notes", notes: inserts.map(toBackendNote) });
    }
    const keep = new Set<MidiNoteHandle>();
    for (const entry of updates) {
        const after = applyMidiOpsLocally(base, [
            {
                type: "update_notes",
                updates: [{ index: entry.index, note: toBackendNote(entry.note) }],
            },
        ]);
        if (after) {
            const handle = handleAt(after, entry.index);
            if (handle) keep.add(handle);
        }
    }
    await commitOps(ops, keep);
}

export async function joinSelected(ctx: MidiCommandContext) {
    const { baseNotes, commitOps, selectedIndices } = ctx;
    const indices = selectedIndices();
    if (indices.length < 2) return;
    const merged = joinNotes(baseNotes(), indices);
    // 同上：选区里音高不一致时“连接音符”无意义，菜单里灰着，快捷键静默不动。
    if (!merged) return;
    const first = merged.selection[0]!;
    await commitOps(
        [{ type: "replace_notes", notes: merged.notes.map(toBackendNote) }],
        new Set(
            [handleAt(merged.notes, first)].filter(
                (entry): entry is MidiNoteHandle => entry != null,
            ),
        ),
    );
}

/**
 * 选区出现的通道掩码（没有选区时退回"全部通道"）。
 *
 * 【为什么只读 `ctx.selectionChannels`】它与菜单项的 `disabled` 是同一个数组。
 * 旧实现自己又扫了一遍下标，于是"灰不灰"与"做什么"可以不同 —— 那正是 I25 要禁的。
 */
function selectionChannelMask(ctx: MidiCommandContext): number {
    const mask = pitchSourceChannelMask(ctx.selectionChannels);
    return mask === 0 ? MIDI_PITCH_SOURCE_ALL_CHANNELS : mask;
}

/**
 * 把来源规则写回内核（**唯一出口**）。
 *
 * 【为什么"来源"与"只让哪几枚参与"必须同一条命令】用户按一次菜单项，撤销也只有
 * 一步。拆成两条 IPC 会得到两个撤销步，而中间态是"来源已开、其余音符还没静音" ——
 * 那一刻派生线是整条 take 的，不是用户选的那几枚。
 */
async function applyPitchSource(
    ctx: MidiCommandContext,
    update: { readonly enabled?: boolean; readonly options?: MidiPitchSourceOptions },
    keepIndices?: readonly number[],
) {
    const { clip, dispatch, refreshTake, showError, snapshotRef, t, takeId } = ctx;
    if (!clip) return;
    const result = await paramsApi.setMidiPitchSource(
        clip.id,
        takeId || null,
        toBackendPitchSourceUpdate(update),
        keepIndices ? [...keepIndices] : undefined,
        keepIndices ? (snapshotRef.current?.contentHash ?? undefined) : undefined,
    );
    if (result && result.ok === false) {
        const code = String(result.error ?? "");
        showError(
            t(
                code === "midi_pitch_source_stale"
                    ? "midi_pitch_source_stale"
                    : "midi_pitch_source_failed",
            ),
            code,
        );
        return;
    }
    await dispatch(fetchTimeline());
    await refreshTake({ silent: true });
    /*
     * 首次打开来源时把**监听**打开一次（Q4 的答案）。
     *
     * 【为什么只做一次】打开来源的语义是「这条 MIDI 现在是别的东西的音高来源」。
     * 若监听还关着，用户听不到任何变化，会以为没生效。但「之后要不要听」必须交回
     * 用户 —— 所以只在这次写入后检查一次，不持续强制。
     */
    if (update.enabled === true) {
        const preview = snapshotRef.current?.data?.preview;
        if (preview && !preview.enabled) {
            await applyPreview(ctx, { ...preview, enabled: true });
            ctx.showNotice(t("midi_pitch_source_monitor_on"));
        }
    }
}

/** 当前来源**状态**（开关 + 规则；关闭时规则仍然在）。 */
export function currentPitchSourceState(ctx: MidiCommandContext): MidiPitchSourceState {
    return normalizePitchSourceState(ctx.snapshotRef.current?.pitchSource);
}

/**
 * 打开 / 关闭来源（I20）。
 *
 * 【打开时的默认值由选区推出】"我想让这几枚当参考"是最常见的意图；选区恰好落在
 * 一个通道上时，取最高音会挑到别的乐器。用户不满意再进设置。
 */
export async function togglePitchSource(ctx: MidiCommandContext) {
    /*
     * 【只翻开关】这是报告 3 的修法：关闭不再等于"忘掉规则"。
     *
     * 旧实现在关闭时把整份规则置空，重开时用**当前选区**重新推一遍通道掩码；
     * 没有选区就退回"全部通道"，于是"选 3 枚音符 → 关 → 不选 → 开"会得到一条
     * 完全不同的派生线。现在重开拿回的是同一份规则，"哪些音符参与"（静音位）
     * 也一个都没动过。
     */
    const state = currentPitchSourceState(ctx);
    await applyPitchSource(ctx, { enabled: !state.enabled });
}

/**
 * 压平方式（取最高音 / 取最低音）。
 *
 * 【为什么来源关着时也要工作】这两个按钮是菜单里最常点的两项，而冷启动时来源是
 * 关着的 —— 上一版让它们 `disabled: !pitchSource`，于是用户的第一屏里 9 项有 8 项
 * 是灰的，唯一的出路是先去点"启用"。现在点它 = **以这条规则打开来源**：一次点击、
 * 一个撤销步（`applyPitchSource` 是唯一出口）。
 */
export async function setPitchSourceFlatten(
    ctx: MidiCommandContext,
    flatten: "highest" | "lowest",
) {
    const current = currentPitchSourceState(ctx).options;
    await applyPitchSource(ctx, { enabled: true, options: { ...current, flatten } });
}

/**
 * 只显示选区里出现的那几路通道（M-05）。
 *
 * 【为什么"隐藏其余"而不是一个可见性矩阵】用户想说的永远是"我只想编这条贝斯"，
 * 而选区已经表达了"这条贝斯是哪几路"。矩阵是查表工具，不是动作。
 */
export function hideUnselectedChannels(ctx: MidiCommandContext) {
    // 同一个数组既是菜单的准入判据，也是这里写下去的掩码（I25）。
    const mask = pitchSourceChannelMask(ctx.selectionChannels);
    if (mask === 0) return;
    patchMidiSettings(ctx, { visibleChannels: mask });
    /*
     * 藏起来之后必须说一句（D-12）。
     *
     * 【为什么这条反馈不是装饰】这条命令的**直接效果是让音符从屏幕上消失**。
     * 用户看到一条空卷帘时，唯一合理的推断是"导入失败 / 数据丢了"；而它其实只是
     * 被过滤掉了。状态片还会常驻一条"已隐藏 N 个通道"，这句是一次性确认。
     */
    ctx.showNotice(ctx.t("midi_hidden_channels_notice"));
}

/** 恢复"全部通道可见"。 */
export function showAllChannels(ctx: MidiCommandContext) {
    patchMidiSettings(ctx, { visibleChannels: 0xffff });
}

/** 设置对话框的提交入口（整份规则）。 */
export async function setPitchSourceOptions(
    ctx: MidiCommandContext,
    options: MidiPitchSourceOptions,
) {
    // 改规则 = 以这条规则打开来源（一次点击、一个撤销步）。
    await applyPitchSource(ctx, { enabled: true, options });
}

export async function setPitchSourceAllChannels(ctx: MidiCommandContext) {
    const current = currentPitchSourceState(ctx).options;
    await applyPitchSource(ctx, {
        enabled: true,
        options: { ...current, channels: MIDI_PITCH_SOURCE_ALL_CHANNELS },
    });
}

export async function togglePitchSourceFillGaps(ctx: MidiCommandContext) {
    const current = currentPitchSourceState(ctx).options;
    await applyPitchSource(ctx, {
        enabled: true,
        options: { ...current, fillGaps: !current.fillGaps },
    });
}

export async function setPitchSourceFromChannels(ctx: MidiCommandContext) {
    const current = currentPitchSourceState(ctx).options;
    await applyPitchSource(ctx, {
        enabled: true,
        options: { ...current, channels: selectionChannelMask(ctx) },
    });
}

/**
 * 仅以选中音符为来源（路径 B）。
 *
 * 【为什么用静音表达"只要这几枚"】静音是已有的、可见的、可撤销的、可编辑的内容
 * 属性，而 flatten 本来就跳过静音音符。用一个新的"是否参与派生"标志会造出第二个
 * "音符是否有效"的概念，而它与静音的区别用户永远说不清。
 */
export async function setPitchSourceFromSelection(ctx: MidiCommandContext) {
    const indices = ctx.selectedIndices();
    if (indices.length === 0) return;
    const current = currentPitchSourceState(ctx).options;
    await applyPitchSource(
        ctx,
        { enabled: true, options: { ...current, channels: selectionChannelMask(ctx) } },
        indices,
    );
}

export async function applyPreview(ctx: MidiCommandContext, patch: MidiPreviewSettings) {
    const { clip, dispatch, refreshTake, reportFailure, setPreviewDraft, takeId } = ctx;
    if (!clip) return;
    setPreviewDraft(patch);
    try {
        const result = await paramsApi.setMidiPreview(
            clip.id,
            takeId || null,
            patch.enabled,
            patch.gainDb,
            patch.timbre,
            patch.polyphony,
            patch.channels,
        );
        // `invoke` 只在传输层抛错；业务拒绝是 `{ok:false}` 的正常回包。
        // 不检查就会保留一个从未落库的乐观草稿，随后 refresh 再把它静默回滚。
        if (result?.ok === false) {
            setPreviewDraft(null);
            reportFailure(result.error ?? "midi_preview_failed");
            return;
        }
        await dispatch(fetchTimeline());
        await refreshTake({ silent: true });
    } catch (cause) {
        setPreviewDraft(null);
        reportFailure(cause);
    }
}

export function patchPreview(
    ctx: MidiCommandContext,
    patch:
        | Partial<MidiPreviewSettings>
        | ((current: MidiPreviewSettings) => Partial<MidiPreviewSettings>),
) {
    const { previewDraft, snapshotRef } = ctx;
    const base = previewDraft ?? snapshotRef.current?.data.preview;
    if (!base) return;
    const delta = typeof patch === "function" ? patch(base) : patch;
    void applyPreview(ctx, { ...base, ...delta });
}

export async function copyMidiToClipboard(ctx: MidiCommandContext) {
    const { clip, reportFailure, showNotice, t, takeId } = ctx;
    if (!clip) return;
    const result = await paramsApi.copyMidiTake(clip.id, takeId || null);
    if (result && result.ok === false) {
        reportFailure(result.error ?? "midi_copy_failed");
        return;
    }
    showNotice(t("midi_copied"));
}

export async function exportMidi(ctx: MidiCommandContext) {
    const { clip, showError, t } = ctx;
    if (!clip) return;
    const picked = await coreApi.pickMidiOutputPath();
    if (!picked.ok || picked.canceled || !picked.path) return;
    const result = await paramsApi.exportMidiTake(clip.id, picked.path);
    if (result && result.ok === false) showError(t("midi_export_failed"));
}

/**
 * 导出**选中的音符**为 .mid（M-05）。
 *
 * 【为什么复用 export_midi_take 而不是新命令】导出器只有一份（`midi_export`），
 * 多一个命令就多一份"SMF 怎么写"的分支。这里只多传一个下标集合，tempo map /
 * 拍号 / 调号 / 通道仍由同一份编码器写出 —— 一个只含选中音符的 .mid 依然能在
 * 别的 DAW 里按原来的速度播放。
 */
export async function exportSelectionMidi(ctx: MidiCommandContext) {
    const { clip, selectedIndices, showError, showNotice, t } = ctx;
    if (!clip) return;
    const indices = selectedIndices();
    if (indices.length === 0) {
        showNotice(t("midi_smf_empty"));
        return;
    }
    const picked = await coreApi.pickMidiOutputPath();
    if (!picked.ok || picked.canceled || !picked.path) return;
    const result = await paramsApi.exportMidiTake(clip.id, picked.path, indices);
    if (result && result.ok === false) showError(t("midi_export_failed"));
}

export async function openHostEditor(ctx: MidiCommandContext) {
    const { clip, reportFailure } = ctx;
    if (!clip) return;
    const result = await paramsApi.openHostMidiEditor(clip.id);
    if (result && result.ok === false) reportFailure(result.error ?? "");
}

/**
 * 缩放至 take：把**这份 take** 铺满视口。
 *
 * 【为什么不是 `(0, lengthSec)`】`lengthSec` 是工程域长度。在 rate = 2、
 * sourceStart > 0 或裁剪的片段上，编辑器画的是源域 —— 从 0 开始适配会让内容整体
 * 跑到视口右侧，用户点「适配」之后看到的是片段之前的一片空白。
 *
 * 【为什么不是取用窗口】窗口在 Loop 片段上只有一个周期，Slip 之后还会整块移动。
 * 按它适配等于让「适配」的结果取决于片段怎么摆 —— 而用户按这个键时想的是
 * 「让我看见这份 take」。
 */
export function zoomToFit(ctx: MidiCommandContext) {
    const { baseNotes, viewportRef } = ctx;
    const notes = baseNotes();
    /*
     * 适配读的是**内容**（take 首尾 + 内容长度），不是画布。
     *
     * 【为什么内容长度要走 resolveTakeLength】画布现在是"take / 工程 / 草稿"三者的
     * 最大值（可能很远），按它适配等于让「适配」把内容缩成一条缝。内容长度是内容
     * 事实，`resolveTakeLength` 保证它已经把最后一个音符并进来。
     */
    const expression = ctx.expressionEventsRef.current;
    const extent = resolveTakeExtent({
        notes,
        expression,
        takeLengthSec: resolveTakeLength({
            explicitLengthSec: ctx.snapshotRef.current?.data?.lengthSec ?? 0,
            notes,
            expression,
        }),
    });
    viewportRef.current.zoomToRange(extent.startSec, extent.endSec);
    const pitches = notes.map((note) => note.note);
    if (pitches.length > 0) {
        viewportRef.current.zoomToPitchRange(Math.min(...pitches), Math.max(...pitches));
    }
}

/**
 * 内容长度的**唯一写路径**。
 *
 * 工具条字段、标尺手柄、溢出菜单、右键菜单都调用这一个函数；没有任何第二处
 * 拼 `set_length` 补丁。这既是"内容长度只有一个写入口"的实现，也是它的理由：
 * 两处各自拼补丁，迟早会有一处忘记走 `resolveTakeLength`，于是用户看到
 * "我把内容长度拖到 2 秒，它自己弹回 12 秒"（被内容末端抬高）却没有任何提示。
 *
 * 【为什么提交前先夹一次】夹取是**同一份算术**（`resolveTakeLength`），
 * 与后端 `normalize()` 逐字同构。前端先夹，用户看到的光标位置就是他松手后
 * 得到的位置；后端再夹一次是幂等的。
 *
 * 【为什么"先解释、再判无变化"】旧实现先比"夹完的值 == 当前值"就早退，于是
 * **缩短到内容末端之下**这条最常见的误操作既不写、也不提示 —— 用户拖到 2 秒，
 * 松手弹回 12 秒，一句话都没有。现在先说清"它不能更短"，再判"这一改有没有意义"。
 *
 * 【草稿态没有 IPC】空编辑器里内容长度是一个纯本地状态（物化时成为新片段长度），
 * 因此这里只 `setDraftTakeLength`。它同样走 `resolveTakeLength`，语义与真 take
 * 逐字相同。
 *
 * 【为什么要有返回值】标尺手柄是一条**位置连续**的线，它的显示值有三层
 * （拖动 → 待回执 → 事实，见 `takeLengthDisplay`）。而"这一改到底会不会落库"
 * 只有这里知道：让调用方去重算一遍 `resolveTakeLength` 等于把夹取算术复制一份。
 *
 * @returns `true` = 真的发出了一笔写（或写了草稿长度），显示层应当等回执；
 *          `false` = 什么都没写（无变化 / 只弹了夹取提示 / 写入被拒），
 *          显示层必须立刻回到事实 —— 否则线会停在一个不存在的数上。
 */
export async function commitTakeLength(
    ctx: MidiCommandContext,
    nextLengthSec: number,
): Promise<boolean> {
    const {
        baseNotes,
        commitOps,
        draftTakeLengthSec,
        setDraftTakeLength,
        showNotice,
        snapshotRef,
        t,
    } = ctx;
    const notes = baseNotes();
    // 内容末端包含控制器事件：一条 8 秒处的 CC 同样把内容撑到 8 秒。
    const expression = ctx.expressionEventsRef.current;
    const contentEnd = contentEndSec({ notes, expression });
    const currentEffective = resolveTakeLength({
        explicitLengthSec: draftTakeLengthSec ?? snapshotRef.current?.data?.lengthSec ?? 0,
        notes,
        expression,
    });
    const resolved = resolveTakeLength({ explicitLengthSec: nextLengthSec, notes, expression });

    // ① 先解释"为什么它不会变成你要的那个数"。
    if (nextLengthSec < contentEnd - 1e-6) showNotice(t("midi_take_length_short_notice"));

    // ② 再判"这一改有没有意义"。
    if (Math.abs(resolved - currentEffective) < 1e-9) return false;

    if (draftTakeLengthSec != null) {
        setDraftTakeLength(resolved);
        return true;
    }
    return commitOps([{ type: "set_length", lengthSec: resolved }]);
}

/** 内容长度收口到内容末端（删掉尾部音符之后的一键整理）。 */
export function takeLengthToContent(ctx: MidiCommandContext) {
    void commitTakeLength(
        ctx,
        contentEndSec({ notes: ctx.baseNotes(), expression: ctx.expressionEventsRef.current }),
    );
}

/**
 * 内容长度对齐到播放头。
 *
 * 【为什么与标尺手柄右键的"对齐到播放头"是同一条命令】两者都是"把这条 take 的
 * 内容长度落在播放头所在的那一秒"。手柄那条写在组件里（它有自己的菜单），命令层
 * 这条走命令层 —— 但落点算术只有一个：`projectToSource` + `commitTakeLength`。
 */
export function takeLengthToPlayhead(ctx: MidiCommandContext) {
    const { clip, playheadSecRef } = ctx;
    if (!clip) return;
    const source = projectToSource(clip, playheadSecRef.current);
    if (source == null || source <= 0) return;
    void commitTakeLength(ctx, source);
}

/** 内容长度设为选中音符的末端（用一段内容决定循环长度）。 */
export function takeLengthFromSelection(ctx: MidiCommandContext) {
    const { baseNotes, selectedIndices } = ctx;
    const base = baseNotes();
    let end = 0;
    for (const index of selectedIndices()) {
        const note = base[index];
        if (note && Number.isFinite(note.endSec) && note.endSec > end) end = note.endSec;
    }
    if (end <= 0) return;
    void commitTakeLength(ctx, end);
}

/**
 * 适配音域（F-6）：**只**调纵向标尺，横向一动不动。
 *
 * 【为什么需要一个独立的命令】`适配宽度` 顺手也会适配音域，但它的主语是时间；
 * 用户想「把纵向调回内容范围」时不该被迫改变横向缩放。而且时间轴预览的最小跨度
 * 规则（`MIN_PITCH_SPAN_SEMITONES`）故意保守 —— 它宁可把单音符 take 画成细带，
 * 也不把退化的输入放大成夸张的输出。这条命令就是那个保守选择的**显式逃生门**：
 * 用户说「我知道这条只有几个音，按我的意思铺满」。
 *
 * 【为什么读音符而不是读事实层】`zoomToPitchRange` 的语义就是「这几个音铺满视口」，
 * 它天然带 ±1 个半音的留白（见实现里的 `span + 2`）。事实层的 `contentRange` 是同一
 * 组音符的整数对齐结果，两者在这里等价；直接读音符少一次缓存查询，也不会因为
 * 事实层还没算过而拿不到值。
 */
export function fitPitchRange(ctx: MidiCommandContext) {
    const { baseNotes, viewportRef } = ctx;
    const pitches = baseNotes()
        .map((note) => Number(note.note))
        .filter((pitch) => Number.isFinite(pitch));
    if (pitches.length === 0) return;
    viewportRef.current.zoomToPitchRange(Math.min(...pitches), Math.max(...pitches));
}

export function zoomToSelection(ctx: MidiCommandContext) {
    const { baseNotes, selectedIndices, viewportRef } = ctx;
    const indices = selectedIndices();
    const base = baseNotes();
    const picked = indices.map((index) => base[index]).filter(Boolean) as MidiNote[];
    if (picked.length === 0) return;
    viewportRef.current.zoomToRange(
        Math.min(...picked.map((note) => note.startSec)),
        Math.max(...picked.map((note) => note.endSec)),
    );
    viewportRef.current.zoomToPitchRange(
        Math.min(...picked.map((note) => note.note)),
        Math.max(...picked.map((note) => note.note)),
    );
}

export function patchMidiSettings(ctx: MidiCommandContext, patch: Partial<MidiEditorSettings>) {
    const { dispatch } = ctx;
    dispatch(setMidiEditorSettings(patch));
    void dispatch(persistUiSettings());
}

/* ── 行栈（增删改）────────────────────────────────────────────── */

/** 行栈的唯一写入路径：一次改动 = 一次设置补丁（随 UI 设置落盘）。 */
function writeLanes(ctx: MidiCommandContext, lanes: readonly MidiLaneSpec[]) {
    patchMidiSettings(ctx, { lanes: [...lanes], laneVisible: true });
}

/** 加一条行（已满 / 源重复时静默不动，菜单项本身也已禁用）。 */
export function addLane(ctx: MidiCommandContext, source: MidiLaneSource) {
    writeLanes(ctx, addMidiLane(ctx.lanes, source));
}

/** 删掉一条行。删到空 = 行栈里没有行（`laneVisible` 不变：隐藏与清空是两件事）。 */
export function removeLane(ctx: MidiCommandContext, id: string) {
    patchMidiSettings(ctx, { lanes: [...removeMidiLane(ctx.lanes, id)] });
}

/** 改一条行的源（id 不变：手势 / 菜单上下文不会指向一个不存在的行）。 */
export function setLaneSource(ctx: MidiCommandContext, id: string, source: MidiLaneSource) {
    writeLanes(ctx, updateMidiLane(ctx.lanes, id, { source }));
}

/** 改一条行的通道过滤（null = 全部通道，只影响显示与命中）。 */
export function setLaneChannel(ctx: MidiCommandContext, id: string, channel: number | null) {
    writeLanes(ctx, updateMidiLane(ctx.lanes, id, { channel }));
}

/** 改一条行的高度（拖动结束时提交一次；拖动中只写 DOM）。 */
export function setLaneHeight(ctx: MidiCommandContext, id: string, heightPx: number) {
    patchMidiSettings(ctx, { lanes: [...updateMidiLane(ctx.lanes, id, { heightPx })] });
}

export function setLaneVisible(ctx: MidiCommandContext, next: boolean) {
    patchMidiSettings(ctx, { laneVisible: next });
}

export function toggleChannelFilter(ctx: MidiCommandContext) {
    const { baseNotes, midiSettings, snapshotRef, previewDraft, selectedIndices, showNotice, t } =
        ctx;
    const current = (previewDraft ?? snapshotRef.current?.data.preview)?.channels ?? 0xffff;
    if (current !== 0xffff) {
        // 关掉过滤：记住这一组，下次左键直接回到它。
        patchMidiSettings(ctx, { lastAudibleChannels: current & 0xffff });
        patchPreview(ctx, { channels: 0xffff });
        return;
    }
    const remembered = midiSettings.lastAudibleChannels & 0xffff;
    if (remembered !== 0xffff && remembered !== 0) {
        patchPreview(ctx, { channels: remembered });
        return;
    }
    const base = baseNotes();
    let mask = 0;
    for (const index of selectedIndices()) {
        const note = base[index];
        if (note) mask |= 1 << (Math.round(note.channel) & 15);
    }
    if (mask === 0) {
        showNotice(t("midi_channel_filter_no_selection"));
        return;
    }
    patchPreview(ctx, { channels: mask });
}

export function createNoteAt(
    ctx: MidiCommandContext,
    sec: number,
    pitch: number,
    endSec?: number,
    /** 按下时冻结的吸附判定；缺省时按当前设置现取（菜单 / 双击路径）。 */ latch?: MidiSnapLatch,
) {
    const { grid, midiSettings, noteLengthGrid, snapEnabled } = ctx;
    const anchorLatch = latch ?? latchSnap({ grid, snapEnabled, noSnapModifier: false });
    return planDrawNote({
        anchorSec: sec,
        anchorLatch,
        endSec,
        endLatch: anchorLatch,
        pitch,
        grid,
        lengthGrid: noteLengthGrid,
        velocity: midiSettings.defaultVelocity,
        channel: midiSettings.defaultChannel,
        snapPitch: ctx.snapPitch,
    });
}

export function selectAdjacentNote(ctx: MidiCommandContext, direction: 1 | -1) {
    const { applySelectionIndices, baseNotes, readViewport, selectedIndices, viewportRef } = ctx;
    const base = baseNotes();
    if (base.length === 0) return;
    const order = midiNoteNavigationOrder(base);
    const index = nextMidiNavigationIndex(order, new Set(selectedIndices()), direction);
    if (index == null) return;
    applySelectionIndices([index], true);
    const view = readViewport();
    const note = base[index]!;
    const targetX = note.startSec * view.pxPerSec;
    const margin = Math.min(48, view.viewportWidthPx * 0.1);
    if (
        targetX < view.scrollLeftPx + margin ||
        targetX > view.scrollLeftPx + view.viewportWidthPx - margin
    ) {
        viewportRef.current.scrollToPx(Math.max(0, targetX - margin), view.scrollTopPx);
    }
    const targetY = pitchToY(view, note.note);
    if (targetY < 0 || targetY > view.viewportHeightPx) {
        viewportRef.current.centerOnPitch(note.note);
    }
}

/* ── 控制器行（右键菜单）────────────────────────────────────────── */

/**
 * 九条控制器行命令的**共同前置**：读取打开菜单那一刻的上下文。
 *
 * 【为什么返回 null 而不是抛错】菜单可能已经被关掉（例如用户先点了菜单外的
 * 地方再触发快捷键）；此时命令静默不动，而不是对着一个空上下文改数据。
 */
function laneContext(ctx: MidiCommandContext): MidiLaneMenuContext | null {
    return ctx.laneMenuRef.current;
}

/**
 * 菜单那一行 + 它的规格。
 *
 * 【为什么必须按 id 找】行栈里可能同时有 CC11 与弯音：菜单只记"我落在哪一行的哪个
 * 点"，源与通道必须现查那一行。拿一个全局的"当前源"去写，等于把弯音的点写进 CC11。
 */
function laneTarget(
    ctx: MidiCommandContext,
): { readonly context: MidiLaneMenuContext; readonly spec: MidiLaneSpec } | null {
    const context = laneContext(ctx);
    if (!context) return null;
    const spec = findMidiLane(ctx.lanes, context.laneId);
    return spec ? { context, spec } : null;
}

/** 把命中的力度柱设成某个值（预设档位 / 菜单里的数值）。 */
export function laneSetVelocity(ctx: MidiCommandContext, payload?: string | number): void {
    const { baseNotes } = ctx;
    const context = laneContext(ctx);
    if (!context) return;
    const value = typeof payload === "number" ? payload : Number(payload);
    if (!Number.isFinite(value)) return;
    // 命中柱子 = 改这几根；空白处右键 = 改选中的音符（否则这是一条空命令）。
    const indices = context.barIndices.length > 0 ? [...context.barIndices] : ctx.selectedIndices();
    if (indices.length === 0) return;
    const wanted = new Set(indices);
    const next = baseNotes().map((note, index) =>
        wanted.has(index)
            ? // 下限 0：0 是合法的力度（见 `changeVelocity` 的头注）。
              { ...note, velocity: clampNoteVelocity(value) }
            : note,
    );
    void commitNotes(ctx, next, indices, "velocity");
}

/**
 * 菜单上下文里"命中的那几根柱"（没有命中时为空数组）。
 *
 * 【为什么单独成函数】力度行那两条"±力度"命令的作用域就是这个数组，而它住在
 * `laneMenuRef` 里。让两条命令各自去解引用同一个 ref，就会出现第三次"我知道柱在
 * 哪儿"的写法 —— 而它们本来就只是 `changeVelocity(ctx, ±10, 这几根)`。
 */
export function laneMenuBarIndices(ctx: MidiCommandContext): readonly number[] {
    return ctx.laneMenuRef.current?.barIndices ?? [];
}

/** 整组静音 / 取消静音。 */
export function laneMuteNotes(ctx: MidiCommandContext): void {
    const { baseNotes } = ctx;
    const context = laneContext(ctx);
    if (!context) return;
    const indices = context.barIndices;
    if (indices.length === 0) return;
    const muted = !context.muted;
    const next = baseNotes().map((note, index) =>
        indices.includes(index) ? { ...note, muted } : note,
    );
    void commitNotes(ctx, next, [...indices]);
}

/** 选中这几根柱对应的音符。 */
export function laneSelectNotes(ctx: MidiCommandContext): void {
    const { applySelectionIndices } = ctx;
    const context = laneContext(ctx);
    if (!context || context.barIndices.length === 0) return;
    applySelectionIndices([...context.barIndices], true);
}

/** 删除这几根柱对应的音符。 */
export function laneDeleteNotes(ctx: MidiCommandContext): void {
    const { commitOps } = ctx;
    const context = laneContext(ctx);
    // 同 `laneSetVelocity`：命中柱子删这几根，空白处删选中的。
    const indices =
        context && context.barIndices.length > 0 ? [...context.barIndices] : ctx.selectedIndices();
    if (indices.length === 0) return;
    void commitOps([{ type: "remove_notes", indices }], new Set());
}

/** 选中全部音符（控制器行空白的批量入口）。 */
export function laneSelectAllNotes(ctx: MidiCommandContext): void {
    const { applySelectionIndices, baseNotes } = ctx;
    // 与"全选"同一条判据：隐藏通道不参与（见 `selectionScope`）。
    applySelectionIndices(selectableIndices(baseNotes(), ctx.midiSettings.visibleChannels), false);
}

/**
 * 长度工具（M-03）：把选区的终点延到**同通道下一个音符**或**片段末端**。
 *
 * 作用域与其它变换命令一致：有选区用选区，无选区用**可见**音符（隐藏通道不参与，
 * 见 `selectionScope`）。
 */
function lengthToolScope(ctx: MidiCommandContext): readonly number[] {
    const selected = ctx.selectedIndices();
    if (selected.length > 0) return selected;
    return selectableIndices(ctx.baseNotes(), ctx.midiSettings.visibleChannels);
}

export function lengthToNext(ctx: MidiCommandContext): void {
    const base = ctx.baseNotes();
    const indices = lengthToolScope(ctx);
    if (indices.length === 0) return;
    const next = lengthToNextNote({
        notes: base,
        indices,
        minLengthSec: minNoteLengthSec(ctx.grid.minStepSecAt(ctx.consumption.passStartSec)),
        contentEndSec: ctx.takeLengthSec,
    });
    void commitNotes(ctx, next, indices, "transform");
}

/**
 * 播放头按网格步进（M-07）。
 *
 * 这是**导航**（I30）：它按格走是因为它本身就是"走一格"，不是因为吸附。
 * 落点夹在片段两端 —— 走到头就停在头，不回绕（与 seek 同一条）。
 */
export function seekByGridStep(ctx: MidiCommandContext, direction: -1 | 1): void {
    const { clip, grid, playheadSecRef, seekToSource } = ctx;
    /*
     * 播放头在**工程域**，而网格在**源域**：先投影回来再按格走。
     * 没有绑定片段时（草稿）源域与工程域同坐标系，直接用工程值。
     */
    const current = clip ? projectToSource(clip, playheadSecRef.current) : playheadSecRef.current;
    const base = current != null && Number.isFinite(current) ? current : 0;
    const step = grid.stepSecAt(base);
    seekToSource(base + direction * Math.max(1e-6, step));
}

/** 反选（控制器行空白的批量入口）。 */
export function laneInvertNotes(ctx: MidiCommandContext): void {
    const { applySelectionIndices, baseNotes, selectedIndices } = ctx;
    applySelectionIndices(
        invertScopedSelection(baseNotes(), ctx.midiSettings.visibleChannels, selectedIndices()),
        true,
    );
}

/**
 * 选中与命中的力度柱**同通道**的音符。
 *
 * 【为什么值得有】力度行空白处最常见的下一步是"把这条通道整体调一遍" —— 而
 * 用户刚刚点在某个通道的柱子上，通道身份已经在上下文里了。
 */
export function laneSelectChannelNotes(ctx: MidiCommandContext): void {
    const { applySelectionIndices, baseNotes } = ctx;
    const context = laneContext(ctx);
    if (!context) return;
    const base = baseNotes();
    const channels = new Set<number>();
    for (const index of context.barIndices) {
        const note = base[index];
        if (note) channels.add(Math.round(note.channel) & 15);
    }
    if (channels.size === 0) {
        // 没有命中柱子时退回"这一行自己的通道"（行栈里那一行的过滤）。
        const spec = findMidiLane(ctx.lanes, context.laneId);
        if (spec?.channel != null) channels.add(spec.channel);
    }
    if (channels.size === 0) return;
    applySelectionIndices(
        scopedSelection(base, ctx.midiSettings.visibleChannels, indicesByChannel(base, channels)),
        true,
    );
}

/** 把命中的控制器点设成某个值（值域五档）。 */
export function laneSetPointValue(ctx: MidiCommandContext, payload?: string | number): void {
    const { commitOps, expressionEventsRef } = ctx;
    const target = laneTarget(ctx);
    if (!target) return;
    const { context, spec } = target;
    if (spec.source.kind === "velocity" || ctx.laneReadonlyFor(spec) || context.pointIndex < 0) {
        return;
    }
    const value = typeof payload === "number" ? payload : Number(payload);
    if (!Number.isFinite(value)) return;
    const events = expressionEventsRef.current;
    const event = events[context.pointIndex];
    if (!event) return;
    const next = movePoint({
        events,
        index: context.pointIndex,
        timeSec: event.timeSec,
        // movePoint 按事件类型夹取（pitch bend 是 -8192..8191，CC 才是 0..127）。
        // 这里提前按 CC 夹会毁掉弯音点的值。
        value,
        /*
         * 【上界是**物理**上界，不是片段窗口】旧实现用 `consumption.passEndSec`：
         * 一个本来就落在 8 秒、而片段 sourceEnd 只有 4 秒的点，改一下值就会被夹到
         * 4 秒 —— 用户看到点自己往左跳。内容长度由 `contentEndSec` 负责增长。
         */
        lengthSec: MIDI_TIME_MAX_SEC,
    });
    void commitOps([{ type: "set_expression", expression: next.map(toBackendExpression) }], null, {
        afterExpression: next,
    });
}

/** 在指针处插入一个控制器点。 */
export function laneInsertPoint(ctx: MidiCommandContext): void {
    const { commitOps, expressionEventsRef } = ctx;
    const target = laneTarget(ctx);
    if (!target) return;
    const { context, spec } = target;
    if (spec.source.kind === "velocity" || ctx.laneReadonlyFor(spec)) return;
    const next = applyStroke({
        events: expressionEventsRef.current,
        source: spec.source,
        channel: ctx.expressionEditChannelFor(spec),
        samples: [{ timeSec: context.timeSec, value: context.value }],
    });
    void commitOps([{ type: "set_expression", expression: next.map(toBackendExpression) }], null, {
        afterExpression: next,
    });
}

/** 删除命中的控制器点。 */
export function laneDeletePoint(ctx: MidiCommandContext): void {
    const { commitOps, expressionEventsRef } = ctx;
    const target = laneTarget(ctx);
    if (!target) return;
    const { context, spec } = target;
    if (spec.source.kind === "velocity" || ctx.laneReadonlyFor(spec) || context.pointIndex < 0) {
        return;
    }
    const next = removePoints({
        events: expressionEventsRef.current,
        indices: [context.pointIndex],
    });
    void commitOps([{ type: "set_expression", expression: next.map(toBackendExpression) }], null, {
        afterExpression: next,
    });
}

/** 把命中的控制器点吸到网格。 */
export function laneSnapPoint(ctx: MidiCommandContext): void {
    const { commitOps, expressionEventsRef, grid, snapEnabled } = ctx;
    const target = laneTarget(ctx);
    if (!target) return;
    const { context, spec } = target;
    if (spec.source.kind === "velocity" || ctx.laneReadonlyFor(spec) || context.pointIndex < 0) {
        return;
    }
    const events = expressionEventsRef.current;
    const event = events[context.pointIndex];
    if (!event) return;
    const snapped = snapExpressionTime({
        timeSec: event.timeSec,
        grid,
        snapEnabled,
        noSnap: false,
        // 同上：上界是物理上界，不是片段窗口。
        lengthSec: MIDI_TIME_MAX_SEC,
    });
    const next = movePoint({
        events,
        index: context.pointIndex,
        timeSec: snapped,
        value:
            event.kind.type === "pitch_bend" || event.kind.type === "control_change"
                ? event.kind.value
                : 0,
        lengthSec: MIDI_TIME_MAX_SEC,
    });
    void commitOps([{ type: "set_expression", expression: next.map(toBackendExpression) }], null, {
        afterExpression: next,
    });
}

/**
 * 清空这一行的那条曲线。
 *
 * 【只清**这一条行**】过滤条件是 `源 + 通道`：同一号 CC 在 CH 2 上还有一条曲线时，
 * 在 CH 1 的行里点"清空"不该把它一起删掉。旧实现只按源过滤，于是"清空 CC 11"
 * 会把 16 个通道的 CC 11 全部抹掉 —— 而用户只看得见其中一条。
 */
export function laneClearController(ctx: MidiCommandContext): void {
    const { commitOps, expressionEventsRef } = ctx;
    const target = laneTarget(ctx);
    if (!target) return;
    const { spec } = target;
    if (spec.source.kind === "velocity" || ctx.laneReadonlyFor(spec)) return;
    const source = spec.source;
    // 控制器行的通道永远是具体值（见 MidiLaneSpec.channel）。
    const channel = spec.channel;
    const kept = expressionEventsRef.current.filter((entry) => {
        const entryChannel = "channel" in entry.kind ? entry.kind.channel : null;
        if (channel != null && entryChannel !== channel) return true;
        if (source.kind === "pitch_bend") return entry.kind.type !== "pitch_bend";
        return !(
            entry.kind.type === "control_change" && entry.kind.controller === source.controller
        );
    });
    void commitOps([{ type: "set_expression", expression: kept.map(toBackendExpression) }], null, {
        afterExpression: kept,
    });
}
