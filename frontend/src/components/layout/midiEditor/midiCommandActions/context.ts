/**
 * 命令实现的**共享底座**：上下文类型与跨主题的基础操作。
 *
 * `commitNotes` / `insertNotesAt` / `patchMidiSettings` 这些不是某一条命令的私有实现，而是六份主题文件共同的底层 —— 放在这里，主题文件之间就不必互相 import，也就不会绕回环形依赖。
 */
import type { AppDispatch } from "../../../../app/store";
import {
    fetchTimeline,
    persistUiSettings,
    setMidiEditorSettings,
} from "../../../../features/session/sessionSlice";
import type { ClipInfo, GridSize } from "../../../../features/session/sessionTypes";
import type { MessageKey } from "../../../../i18n/messages";
import type { MidiDialogsApi } from "../midiDialogs";
import { paramsApi } from "../../../../services/api/params";
import { projectToSourceInClip } from "../../../../features/timeline/clipConsumption";
import type { MidiEditorSettings } from "../../../../features/midiEditor/settings";
import { type MidiLaneSpec } from "../../../../features/midiEditor/lanes";
import {
    type MidiEditOp,
    type MidiEditStep,
    type MidiExpressionEvent,
    type MidiNote,
    type MidiPreviewSettings,
    type MidiTakeSnapshot,
} from "../../../../features/midiEditor/types";
import {
    buildOpsForNextNotes,
    minNoteLengthSec,
    pinNotesToTimeRange,
    clampNotesToTimeRange,
    timeRangeChanged,
} from "../midiEditorState";
import { handleAt, type MidiNoteHandle } from "../midiNoteIdentity";
import type { MidiEditCommand } from "../midiCommandSpecs";
import type { MidiTakeTarget } from "../midiItemTarget";
import type { ClipConsumption } from "../../../../features/timeline/clipConsumption";
import type { MidiMusicalGrid } from "../../../../features/midiEditor/musicalGrid";
import type { MidiScaleSegment } from "../../../../features/midiEditor/scaleTools";
import type { MidiLaneMenuContext } from "../useMidiEditorMenu";
import type { MidiEditorViewportApi } from "../useMidiViewportState";
import type { TakeLengthDisplay } from "../../../../features/midiEditor/takeLengthDisplay";
import { type MidiViewport } from "../midiViewport";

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
        import("../useMidiEditorModel").MidiPendingEdit | null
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
     * 内容长度的**显示层**（拖动 → 待回执 → 事实，见 `takeLengthDisplay`）。
     *
     * 【为什么写路径要碰它】"屏幕先于回执存在"这条纪律的落点是**写**，不是画：
     * 松手之后到回执之前那一段屏幕该显示什么，只有写路径知道（它刚算完夹取后的
     * 那个值）。手柄只是把它读出来画成一条线。
     */
    readonly takeLengthDisplayRef: React.MutableRefObject<TakeLengthDisplay>;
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
    /**
     * 把**另一条片段**的一条 take 挂成这条片段的音高参考（独立 App 的「取自」）。
     *
     * 【为什么它必须经过命令层】它是一条命令（`pitchReferenceFromClip`），而
     * 命令层是"写"的唯一入口。载荷是源片段 id，规则取当前快照里的那份 —— 用户
     * 改过的通道掩码不该因为"换了一条来源"被重置。
     */
    readonly attachPitchReference: (sourceClipId: string) => Promise<void>;
    readonly dispatch: AppDispatch;
    readonly t: (key: MessageKey) => string;
    /**
     * 带变量的文案（与 `t` 同一份词典）。
     *
     * 【为什么命令层需要它】唯一一处"成功也发言"的读数在这里：音高参考的结果在
     * 画布之外（另一条片段的声音），不给一句话用户无法确认（I706 的唯一例外）。
     * 那句话带一个数，而拼字符串是禁止的（见 style-guide §3.3）。
     */
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
}

/**
 * 这一次命令是不是从**控制器行菜单**触发的（= 作用域是那一行）。
 *
 * # 为什么作用域是一个判据而不是两份命令
 *
 * 力度行的"全选 / 删除 / 静音 / ±10"与音符菜单里的同名命令**逐字同义**，只差
 * "作用于哪几枚"。写成两份的代价是：同一件事两条命令、两个撤销标签、两处要一起改，
 * 而用户在两个菜单里读到的是同一个词。
 *
 * # 为什么读 `laneMenuRef`
 *
 * 行菜单的条目在 `onSelect` 里**先执行命令、再关闭菜单**（见 `useMidiEditorMenu`），
 * 因此命令执行的那一刻 `laneMenuRef.current` 就是"用户右键的那一行"。这条判据
 * 与菜单自己的 `laneValue` / `laneBend` 同源，不会出现"菜单说在行上、命令说在选区里"。
 */
export function isLaneScope(ctx: MidiCommandContext): boolean {
    return ctx.laneMenuRef.current != null;
}

/** 未使用的类型在门禁里是"零消费者导出"，这里显式保留给实现文件的签名。 */
export type { GridSize, MidiEditCommand };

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
 * 粘贴的落点（I22）。
 *
 * 【为什么由入口决定】菜单里的"粘贴"锚定**指针**（用户刚指着那儿），快捷键里的
 * "粘贴"锚定**播放头**（用户刚把播放头放在那儿）。旧实现两条命令、两个锚点、
 * 同一个词 —— 右键点在 6 秒处却贴在 0 秒，是这一轮最容易被用户发现的不一致。
 */
export function pasteAnchorSec(ctx: MidiCommandContext) {
    const { consumption, invokedFromMenuRef, menuPointerRef, playheadSecRef, readViewport } = ctx;
    if (invokedFromMenuRef.current) return Math.max(0, menuPointerRef.current.sec);
    /*
     * 播放头在窗口之外时没有源域落点：退回"视口左缘"而不是某个折回来的位置 ——
     * 粘贴落在用户正在看的地方，比落在一个凭空算出来的位置更容易理解。
     */
    const placement = projectToSourceInClip(consumption, playheadSecRef.current);
    if (placement) return Math.max(0, placement.sourceSec);
    const view = readViewport();
    return Math.max(0, view.scrollLeftPx / view.pxPerSec);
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

export function patchMidiSettings(ctx: MidiCommandContext, patch: Partial<MidiEditorSettings>) {
    const { dispatch } = ctx;
    dispatch(setMidiEditorSettings(patch));
    void dispatch(persistUiSettings());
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
