/**
 * MIDI take 的**会话层**：读、写、乐观事务、错误与提示。
 *
 * # 一次提交只有一个终态来源：宿主读回
 *
 * 插件在写完之后立刻回读，回包里带 `data` + `contentHash`（见 `client.rs` 的
 * `edit_midi_take`）；独立 App 同样回读快照。前端因此拿到的永远是"宿主认可的事实"，
 * 哈希不可能漂移。
 *
 * # 三层状态与三份序号
 *
 * | 东西 | 回答什么 |
 * |---|---|
 * | `pending` | 已发出、还没被确认的那一笔（乐观层） |
 * | `writeSeq` | 这个回包还该不该被采纳（撤销 / 换绑定会推进它） |
 * | `writeEcho` | 读回来的这一份是不是**我们自己**刚写的（否则会被判成冲突） |
 * | `inFlight` / `deferredRefresh` | 读与写不许重叠（重叠就是纯竞态） |
 *
 * # 顺序就是这条的全部意义
 *
 * `beginCommit` 是**同步**的：先立 pending，再发 IPC。旧实现在发 IPC 之前就把 draft
 * 清掉，于是松手那一帧画布按旧快照重画 —— 用户看到音符先回到原位，等 ack 回来再
 * 跳到新位置。
 *
 * # 冲突策略
 *
 * 真冲突（用户在 REAPER 里同时改了）先**静默重基**一次：把这笔 ops 应用到新内容上
 * 再提交；重基失败才丢弃，并只给一条 2.4s 的 notice（不再有常驻错误片）。
 */

import React from "react";

import type { AppDispatch } from "../../../app/store";
import { applyMidiEditPayload, fetchTimeline } from "../../../features/session/sessionSlice";
import { paramsApi, type MidiTakeInit } from "../../../services/api/params";
import { hostMode } from "../../../services/hostCapabilities";
import { frontendLog } from "../../../services/frontendLog";
import { notifyPanel } from "../../../utils/appNoticeBus";
import {
    normalizeMidiTakeSnapshot,
    toBackendNote,
    type MidiEditOp,
    type MidiEditStep,
    type MidiExpressionEvent,
    type MidiNote,
    type MidiPreviewSettings,
    type MidiTakeSnapshot,
} from "../../../features/midiEditor/types";
import { classifyMidiFailure, describeMidiFailure } from "../../../features/midiEditor/failure";
import type { MessageKey } from "../../../i18n/messages";
import { applyMidiOpsLocally } from "./midiEditorState";
import { createWriteSequence, deriveStep, type MidiPendingEdit } from "./midiEditorTransaction";
import type { MidiNoteHandle } from "./midiNoteIdentity";
import { remapHandles } from "./midiNoteIdentity";
import {
    midiSessionBindingKey,
    readMidiSession,
    writeMidiSession,
    type MidiEditorSessionViewport,
} from "./midiEditorSessionCache";
import { classifyMidiWriteFailure, midiWriteFailureMessage } from "./writeFailure";

/** 时间轴刷新节流：一次手势的提交只需要刷一次时间轴。 */
const TIMELINE_REFRESH_INTERVAL_MS = 250;

/** 会话阶段（只影响工具条状态片，不遮挡画布）。 */
export type MidiSessionPhase = "idle" | "opening" | "ready" | "refreshing";

/** 空编辑器物化时要用到的创建参数（见 `readDraftCreation`）。 */
export interface MidiDraftCreation {
    readonly trackId: string | null;
    readonly startSec: number;
    readonly lengthSec: number;
    readonly name: string;
}

/**
 * 刚建出来的那一条 take。
 *
 * `payload` = 这条命令带回来的**作用域**时间线载荷（只描述新片段）；
 * `null` = 宿主模式没有载荷（插件只回 id 与快照）。
 */
export interface MidiCreatedTake {
    readonly clipId: string;
    readonly takeId: string;
    readonly snapshot: MidiTakeSnapshot;
    readonly payload: unknown;
}

/**
 * 一次提交的可选项。
 *
 * 【为什么 `step` 在这里而不是单独一个参数】提交点有二十多处，每加一个位置参数
 * 都要改全部调用方；而"这一步是什么"只与"改完之后事件表长什么样"一起出现在
 * 少数几个地方（手势与命令层）。
 */
export interface MidiCommitOptions {
    /** 这笔编辑之后的控制器事件表（前端形状）。 */
    readonly afterExpression?: readonly MidiExpressionEvent[];
    /** 这一步的种类；缺省按 op 形状推导（见 `deriveStep`）。 */
    readonly step?: MidiEditStep;
}

/** 一次提交的令牌（序号 + 基准快照 + 这笔编辑）。 */
export interface MidiCommitToken {
    readonly snapshot: MidiTakeSnapshot;
    readonly edit: MidiPendingEdit;
    readonly writeSeq: number;
}

export interface MidiTakeSessionArgs {
    readonly clipId: string | null;
    readonly takeId: string;
    readonly isMidiClip: boolean;
    /** 绑定的稳定键（`clipId` + `takeId`），缓存与"打开一次"都以它为准。 */
    readonly bindingKey: string;
    readonly dispatch: AppDispatch;
    readonly t: (key: MessageKey) => string;
    // ── 内容层（唯一写入者是它自己，这里只借它的镜像与写入口）──
    readonly notesRef: React.RefObject<MidiNote[]>;
    readonly pendingRef: React.RefObject<MidiPendingEdit | null>;
    readonly commitConfirmed: (next: MidiNote[], replacePending: MidiPendingEdit | null) => void;
    readonly setPendingEdit: (edit: MidiPendingEdit | null) => void;
    readonly clearTransient: () => void;
    /**
     * 交接层（见 `useMidiEditorContent`）：物化期间画布必须继续显示的内容。
     *
     * 【为什么会话层要能写它】"第一次写入"这件事只发生在 `commitOps` 里，
     * 而 `commitOps` 住在会话层。让调用方各自立交接层，就等于 20 条写入路径
     * 各记一次 —— 漏一条就是"画完第一枚音符它消失了"。
     */
    readonly setHold: (next: readonly MidiNote[] | null) => void;
    /** 控制器事件的交接层（与音符的 hold 同寿，见 MidiEditorContent）。 */
    readonly setHoldExpression: (next: readonly MidiExpressionEvent[] | null) => void;
    /** 当前应当显示的事件表（一笔编辑的"改之前"）。 */
    readonly readDisplayExpression: () => readonly MidiExpressionEvent[];
    /** 读交接层（绑定切换时据此决定要不要清 confirmed）。 */
    readonly readHold: () => readonly MidiNote[] | null;
    /** 当前目标是不是草稿（空编辑器）。读取器，因为目标在本层之后才解析出来。 */
    readonly isDraftTarget: () => boolean;
    // ── 选区层（快照到达时要按 handle 保住选区）──
    readonly selectionRef: React.RefObject<ReadonlySet<MidiNoteHandle>>;
    readonly selectionIntentionalRef: React.RefObject<boolean>;
    readonly applySelection: (next: ReadonlySet<MidiNoteHandle>, intentional: boolean) => void;
    /** 首次打开且没有任何缓存视口时，把音高中置到这一枚。 */
    readonly centerOnPitch: (pitch: number) => void;
    /**
     * 草稿物化的创建参数（空编辑器才有；返回 `null` = 这一刻不是草稿）。
     *
     * 【为什么是一个读取器而不是值】会话层建立在 `itemTarget` 之前（它要先提供
     * 快照，而目标要读快照的角色）。读取器在**调用那一刻**才取值，于是"这一笔
     * 该建在哪条轨、多长、叫什么"永远是最新的。
     */
    readonly readDraftCreation: () => MidiDraftCreation | null;
    /**
     * 把编辑器绑定到刚建出来的那条 take。
     *
     * 【为什么必须带 takeId】绑定键是 `clipId|takeId`，而新片段一定有 active take
     * （后端建完就补一条）。绑成 `clipId|` 会让会话缓存键与真实绑定键错开，
     * 于是"物化不中置音高"永远命中不了 —— 用户画完第一枚音符，视图跳一下。
     */
    readonly bindCreated: (next: { readonly clipId: string; readonly takeId: string }) => void;
    /**
     * 当前视口（种给新绑定）。
     *
     * 物化是**同一条 take 的诞生**，不是"打开另一个片段"：滚动与缩放一格都不该动。
     */
    readonly captureViewport: () => MidiEditorSessionViewport | null;
}

export interface MidiTakeSession {
    readonly snapshot: MidiTakeSnapshot | null;
    readonly snapshotRef: React.RefObject<MidiTakeSnapshot | null>;
    readonly phase: MidiSessionPhase;
    /**
     * 首次载入中（骨架屏）。
     *
     * 【为什么与 `phase` 分开】"正在打开"是过程，"还没有内容"是结论 —— 卷帘的
     * 交互门槛问的是后者：空编辑器（没有绑定）不是载入中，它**可以**直接编辑。
     */
    readonly loading: boolean;
    /** 试听设置的**乐观草稿**（草稿优先，见 `preview`）。 */
    readonly previewDraft: MidiPreviewSettings | null;
    readonly setPreviewDraft: React.Dispatch<React.SetStateAction<MidiPreviewSettings | null>>;
    readonly busy: boolean;
    readonly error: string;
    readonly errorDetail: string;
    readonly notice: string;
    readonly setError: React.Dispatch<React.SetStateAction<string>>;
    /** 写一条错误（**已本地化**的文案 + 可选原文）。 */
    showError(text: string, detail?: string): void;
    /** 分类一次后端失败并上屏。 */
    reportFailure(cause: unknown): void;
    /** 一条 2.4s 的提示（冲突重同步 / 片段外提示）。 */
    showNotice(text: string): void;
    /** 应用一份快照（打开 / 静默刷新 / 写回包共用）。 */
    applySnapshot(
        next: MidiTakeSnapshot,
        options?: {
            keepSelection?: boolean;
            keepKeys?: ReadonlySet<MidiNoteHandle> | null;
            keepPending?: boolean;
        },
    ): void;
    /** 重读快照（open / silent refresh 共用）。 */
    refreshTake(options?: { silent?: boolean; centerOnFirstOpen?: boolean }): Promise<void>;
    /** 建立一笔 pending（**同步**，不 await）。 */
    beginCommit(
        ops: MidiEditOp[],
        keepKeys?: ReadonlySet<MidiNoteHandle> | null,
        options?: MidiCommitOptions,
    ): MidiCommitToken | null;
    /** 发出 IPC 并按序号采纳回包。 */
    flushCommit(token: MidiCommitToken, attempt?: number): Promise<boolean>;
    /**
     * 一次手势的提交：`beginCommit` + `flushCommit`。
     *
     * `options.afterExpression` 是**这笔编辑之后**的控制器事件表（前端形状）。
     * 控制器手势与控制器命令都传它：松手到回包之间画布必须画新的那一份，
     * 否则 CC 点会先消失、过一会儿再出现。
     */
    commitOps(
        ops: MidiEditOp[],
        keepKeys?: ReadonlySet<MidiNoteHandle> | null,
        options?: MidiCommitOptions,
    ): Promise<boolean>;
    /** 节流后的时间轴刷新。 */
    refreshTimeline(): void;
    /**
     * 作废所有在途写（撤销 / 换绑定 / 宿主改了内容）。
     *
     * 【为什么必须由会话层提供】序号是私有的；让调用方去碰 `writeSeqRef` 就等于
     * 让"谁能改 confirmed"重新变成一个开放问题。
     */
    invalidateWrites(): void;
}

/**
 * 草稿第一笔写入里的控制器内容。
 *
 * `set_expression` 的语义是**整表替换**，因此最后一个就是整份事件表；其余 op 不
 * 携带事件，空表即"这条 take 没有控制器内容"。
 */
function draftExpressionOf(ops: readonly MidiEditOp[]): Record<string, unknown>[] {
    let expression: Record<string, unknown>[] = [];
    for (const op of ops) if (op.type === "set_expression") expression = op.expression;
    return expression;
}

export function useMidiTakeSession(args: MidiTakeSessionArgs): MidiTakeSession {
    const {
        applySelection,
        bindingKey,
        centerOnPitch,
        clearTransient,
        clipId,
        commitConfirmed,
        bindCreated,
        captureViewport,
        dispatch,
        isMidiClip,
        notesRef,
        pendingRef,
        selectionIntentionalRef,
        selectionRef,
        readDraftCreation,
        readDisplayExpression,
        setPendingEdit,
        setHold,
        setHoldExpression,
        readHold,
        isDraftTarget,
        t,
        takeId,
    } = args;

    /** 服务端最后一次确认的快照。 */
    const [snapshot, setSnapshot] = React.useState<MidiTakeSnapshot | null>(null);
    /** 会话阶段：只体现在工具条状态片，绝不遮挡画布。 */
    const [phase, setPhase] = React.useState<MidiSessionPhase>("idle");
    /**
     * 试听设置的**乐观草稿**。
     *
     * 【为什么需要】试听开关与通道掩码的写入是异步的（一次 IPC + 一次快照回读）。
     * 连续点击两个通道时，第二次点击读到的还是**上一份快照**里的掩码 ——
     * 于是第二次的补集覆盖掉第一次的结果，用户看到"点了没反应"。
     */
    const [previewDraft, setPreviewDraft] = React.useState<MidiPreviewSettings | null>(null);
    const [busy, setBusy] = React.useState(false);
    const [error, setError] = React.useState("");
    /** 失败的原文（只在 tooltip 与日志里出现，绝不直接上屏）。 */
    const [errorDetail, setErrorDetail] = React.useState("");
    const [notice, setNotice] = React.useState("");

    const snapshotRef = React.useRef<MidiTakeSnapshot | null>(null);
    const requestSeqRef = React.useRef(0);
    /**
     * 当前绑定键的同步镜像。
     *
     * 【为什么需要】`refreshTake` / `flushCommit` 是可能在旧 render 的闭包里
     * 收尾的异步函数；绑定切走后，它们捕获的 `bindingKey` 已经过期。只比较
     * 请求序号不够 —— 空绑定分支在旧实现里根本不推进序号，于是旧 clip 的
     * 响应会把音符写进新绑定。
     */
    const bindingKeyRef = React.useRef(bindingKey);
    bindingKeyRef.current = bindingKey;
    /** 指向最新一次 render 的 `refreshTake`，供旧闭包在写收尾时触发正确的重读。 */
    const refreshTakeRef = React.useRef<
        ((options?: { silent?: boolean; centerOnFirstOpen?: boolean }) => Promise<void>) | null
    >(null);
    /**
     * 写请求序号：**只有最新一次写**可以改 confirmed。
     *
     * 【为什么读的序号不够】旧实现给读加了序号，写却没有：用户在 IPC 在途时按
     * Ctrl+Z，撤销把 confirmed 换成旧内容，随后写回包用 `applySnapshot(current + result)`
     * 把新内容盖回去 —— 用户看到"撤销了，音符又回来了"。
     */
    const writeSeqRef = React.useRef(createWriteSequence());
    /**
     * **写回声哈希表**：我们自己刚写出去的内容哈希。
     *
     * 【为什么必须有】写成功之后，宿主读回的哈希**必然**不等于这笔编辑的
     * `baseHash`。若重读只比较 baseHash，就会把我们自己的写判成"别处修改"，
     * 弹出"片段已被其他窗口修改" —— 用户报告的"画到片段外一定报错"。
     */
    const writeEchoRef = React.useRef<Set<string>>(new Set());
    /** 是否有一次写请求在途（期间的重读必须延后，避免写读重叠）。 */
    const inFlightRef = React.useRef(false);
    const deferredRefreshRef = React.useRef(false);
    const noticeTimerRef = React.useRef<number | null>(null);
    const lastTimelineRefreshRef = React.useRef(0);

    const rememberEcho = React.useCallback((hash: string | null | undefined) => {
        if (!hash) return;
        const set = writeEchoRef.current;
        set.add(hash);
        if (set.size > 8) {
            const oldest = set.values().next().value;
            if (oldest != null) set.delete(oldest);
        }
    }, []);

    /**
     * 写一条错误（**已本地化**的文案 + 可选原文）。
     *
     * 【为什么原文单独存】它要出现在 tooltip 与日志里（排查时唯一的线索），但绝不能
     * 直接当文案上屏 —— 那是 `BackendInvokeError: Backend invoke failed: ...` 的来源。
     */
    const showError = React.useCallback((text: string, detail = "") => {
        setError(text);
        setErrorDetail(detail);
        /*
         * 错误同时写进**应用底部状态栏**：面板里没有状态条了（见
         * `utils/appNoticeBus`）。`holdMs: 0` = 不自动消失 —— 一条失败不该在
         * 用户还没读完时自己消失；下一次成功动作会覆盖它。
         */
        notifyPanel(text, { tone: "danger", holdMs: 0, detail });
    }, []);

    /**
     * 分类一次后端失败并上屏。
     *
     * 【为什么必须走这里】直接把 cause 转成字符串会把它原样渲染给用户。
     * 未知失败一律显示通用文案，原文进日志（`frontendLog` 是全仓唯一日志出口）。
     */
    const reportFailure = React.useCallback(
        (cause: unknown) => {
            const failure = classifyMidiFailure(cause);
            const raw = describeMidiFailure(cause);
            if (raw) frontendLog("warn", "[midi] " + raw);
            showError(t(failure.messageKey), raw);
        },
        [showError, t],
    );

    const showNotice = React.useCallback((text: string) => {
        setNotice(text);
        if (noticeTimerRef.current != null) window.clearTimeout(noticeTimerRef.current);
        noticeTimerRef.current = window.setTimeout(() => setNotice(""), 2400);
        // 同一句话也进应用状态栏：面板内不再有常驻状态片。
        notifyPanel(text, { holdMs: 4000 });
    }, []);

    /**
     * 应用一份快照。
     *
     * `keepKeys` 优先（提交后"保持选区"），否则按 `keepSelection` 决定是否沿用当前
     * 选区。两者都按 **handle（值键 + 同值序号）** 映射：被撤销删掉的音符自然掉出选区，
     * 而不会把选区指到别的音符上。
     */
    const applySnapshot = React.useCallback(
        (
            next: MidiTakeSnapshot,
            options: {
                keepSelection?: boolean;
                keepKeys?: ReadonlySet<MidiNoteHandle> | null;
                /**
                 * 保留在途 pending（重读期间的正常情形）。
                 *
                 * 【为什么不能一律清掉】重读可能由宿主 hash 变化触发，而此刻用户刚
                 * 松手的一笔写还在途中。清掉 pending 会让画布回退到 confirmed ——
                 * 那正是"松手后闪回"的另一条路径。只有"重读到的内容与 pending 的
                 * 基准哈希不同"才该丢弃它（见 refreshTake）。
                 */
                keepPending?: boolean;
                /**
                 * 这份快照**属于哪条 take**（缺省 = 此刻绑定的那一条）。
                 *
                 * 【为什么需要】物化时"快照属于新 take"与"编辑器还绑在旧（空）绑定上"
                 * 是同一瞬间的两件事。按绑定键写缓存会把这份快照写进空键
                 * （`writeMidiSession("")` 直接返回 null），下一次打开同一条 take 又要
                 * 重新读一遍。快照必须写到"它属于哪条 take"的键上。
                 */
                sessionKey?: string;
            } = {},
        ) => {
            snapshotRef.current = next;
            setSnapshot(next);
            const nextNotes = next.data.notes;
            const keepSource =
                options.keepKeys != null
                    ? options.keepKeys
                    : options.keepSelection
                      ? selectionRef.current
                      : null;
            const kept = keepSource
                ? remapHandles(nextNotes, keepSource)
                : new Set<MidiNoteHandle>();
            clearTransient();
            commitConfirmed(nextNotes, options.keepPending ? pendingRef.current : null);
            applySelection(kept, selectionIntentionalRef.current);
            // 快照到达 = 服务端已确认，试听草稿使命结束。
            setPreviewDraft(null);
            writeMidiSession(options.sessionKey ?? bindingKey, {
                snapshot: next,
                lastContentHash: next.contentHash,
            });
        },
        [
            applySelection,
            bindingKey,
            clearTransient,
            commitConfirmed,
            pendingRef,
            selectionIntentionalRef,
            selectionRef,
        ],
    );

    /**
     * 重读快照（open / silent refresh 共用）。
     *
     * 【为什么不比较 hash】宿主 undo 之后 MIDI take 的 content hash 可能还是旧值 /
     * 尚未刷新；此时"hash 没变 ⇒ 不用读"会让画布永远停在撤销前的音符上。
     * 调用方按**原因**决定要不要读（historyRevision / 宿主事件 / 显式重载），
     * 这里只负责读一次、并丢弃过期响应。
     */
    const refreshTake = React.useCallback(
        async (options: { silent?: boolean; centerOnFirstOpen?: boolean } = {}) => {
            /*
             * 【在途写期间不读】读与写重叠时，"读到的"可能是写之前的内容，
             * 随后又被写回包覆盖 —— 那是纯竞态。延后到写结束（finally 里再跑）。
             */
            if (inFlightRef.current) {
                deferredRefreshRef.current = true;
                return;
            }
            if (!clipId || !isMidiClip) {
                // 空绑定也必须推进两个序号：否则上一个 clip 的在途读/写仍会被
                // 当成"最新"，把已卸载绑定的音符写回画布。
                requestSeqRef.current += 1;
                writeSeqRef.current.invalidate();
                snapshotRef.current = null;
                commitConfirmed([], null);
                applySelection(new Set(), false);
                setSnapshot(null);
                setPreviewDraft(null);
                setPendingEdit(null);
                setBusy(false);
                setPhase("idle");
                return;
            }
            const requestBinding = bindingKey;
            const requestId = requestSeqRef.current + 1;
            requestSeqRef.current = requestId;
            const currentSnapshot = snapshotRef.current;
            const hadSnapshot =
                currentSnapshot?.clipId === clipId &&
                (currentSnapshot?.takeId ?? "") === (takeId ?? "");
            setPhase(hadSnapshot || options.silent ? "refreshing" : "opening");
            if (!options.silent) showError("");
            try {
                const result = await paramsApi.getMidiTake(clipId, takeId || null);
                if (requestSeqRef.current !== requestId || bindingKeyRef.current !== requestBinding)
                    return;
                if (!result.ok || !result.snapshot) {
                    reportFailure(result.error ?? "midi_take_unavailable");
                    if (!hadSnapshot) {
                        snapshotRef.current = null;
                        setSnapshot(null);
                        commitConfirmed([], null);
                    }
                    return;
                }
                const normalized = normalizeMidiTakeSnapshot(result.snapshot);
                const inFlight = pendingRef.current;
                const echo = writeEchoRef.current.has(normalized.contentHash);
                const baseMatches =
                    inFlight != null && inFlight.baseHash === normalized.contentHash;
                const keepPending = inFlight != null && baseMatches && !echo;
                if (echo) {
                    // 读回来的正好是我们刚写的那一份：静默采纳，不提示。
                    setPendingEdit(null);
                } else if (inFlight && !baseMatches) {
                    /*
                     * 真冲突（用户确实在 REAPER 里同时改了）：丢掉这笔 pending，
                     * 只给一条 2.4s 的 notice —— 不再有常驻错误片。
                     */
                    writeSeqRef.current.invalidate();
                    setPendingEdit(null);
                    showNotice(t("midi_notice_resynced"));
                }
                applySnapshot(normalized, { keepSelection: hadSnapshot, keepPending });
                if (!hadSnapshot && options.centerOnFirstOpen) {
                    // 初始视图：只有**没有任何缓存视口**且首次打开时才中置音高。
                    // 之后任何刷新 / 撤销都不得重置滚动位置（旧实现每次重载都中置）。
                    if (!hadCachedViewportAtBindRef.current) {
                        const pitches = normalized.data.notes.map((note) => Math.round(note.note));
                        const center =
                            pitches.length === 0
                                ? 60
                                : [...pitches].sort((a, b) => a - b)[
                                      Math.floor(pitches.length / 2)
                                  ]!;
                        centerOnPitch(center);
                    }
                }
            } catch (cause) {
                if (requestSeqRef.current !== requestId || bindingKeyRef.current !== requestBinding)
                    return;
                reportFailure(cause);
            } finally {
                if (requestSeqRef.current === requestId && bindingKeyRef.current === requestBinding)
                    setPhase("ready");
            }
        },
        [
            applySelection,
            applySnapshot,
            bindingKey,
            centerOnPitch,
            clipId,
            commitConfirmed,
            isMidiClip,
            pendingRef,
            reportFailure,
            setPendingEdit,
            showError,
            showNotice,
            t,
            takeId,
        ],
    );
    // 旧闭包（在途写收尾）必须调用**当前绑定**的 refreshTake，而不是自己捕获的那份。
    refreshTakeRef.current = refreshTake;

    /*
     * 绑定：**打开一次**。
     *
     * 缓存命中时先恢复快照 / 选区 / 视口（零等待），再在后台校验一次；
     * 未命中才走真正的"打开"。绑定切走时把当前视口回写缓存（见模型的节流 effect）。
     */
    const openBindingRef = React.useRef<string | null>(null);
    /**
     * **绑定那一刻**缓存里有没有视口。
     *
     * 【为什么必须在这一刻抓，而不是等快照回来再问一次】视口的会话回写是节流的，
     * 而面板挂载后的第一次尺寸提交就会写一条缓存 —— 它通常**早于**快照回来。
     * 快照到达时再问一次"有没有缓存视口"，答案永远是"有"，于是首次打开从不中置
     * 音高：用户看到的是一块没有任何音符的空卷帘（音符全在可视音域之外），而
     * 力度行里明明有柱子。
     */
    const hadCachedViewportAtBindRef = React.useRef(false);
    React.useEffect(() => {
        if (openBindingRef.current === bindingKey) return;
        openBindingRef.current = bindingKey;
        hadCachedViewportAtBindRef.current = Boolean(readMidiSession(bindingKey)?.viewport);
        /*
         * 绑定切走：旧绑定的在途读/写一律作废。空绑定分支尤其不能只清 UI ——
         * 它不经过 `refreshTake`，旧请求序号不变，旧响应回来仍会通过检查。
         */
        requestSeqRef.current += 1;
        writeSeqRef.current.invalidate();
        setBusy(false);
        setPendingEdit(null);
        if (!bindingKey || !isMidiClip) {
            snapshotRef.current = null;
            commitConfirmed([], null);
            applySelection(new Set(), false);
            setSnapshot(null);
            setPreviewDraft(null);
            setPhase("idle");
            return;
        }
        const cached = readMidiSession(bindingKey);
        if (cached?.snapshot) {
            /*
             * 【选区跨过交接】切换到**同一份内容**（内容哈希相同）时保留选区 —— 那正是
             * 物化交接：编辑器从"草稿"换到"刚建出来的那条 take"，而用户刚画完的那一枚
             * 还该是选中的（下一步他会接着拖它）。判据是内容哈希，不是"是不是刚物化"：
             * 后者是一个无法在类型上表达的时间概念，而哈希就在手上。
             */
            const sameContent = snapshotRef.current?.contentHash === cached.snapshot.contentHash;
            applySnapshot(cached.snapshot, sameContent ? { keepKeys: selectionRef.current } : {});
            // 另一份内容 = 真的换了 take：选区是**上一份快照**里的身份，不能带过来。
            if (!sameContent) applySelection(new Set(), true);
            setPhase("ready");
            void refreshTake({ silent: true });
            return;
        }
        /*
         * 新绑定没有缓存：必须先把旧绑定的快照清掉。否则 `hadSnapshot` 为 true，
         * 旧音符会继续显示/可编辑，甚至让 `beginCommit` 拿旧快照去提交。
         */
        snapshotRef.current = null;
        setSnapshot(null);
        /*
         * 【交接期间不清 confirmed】草稿物化时这条 effect 会跑：新绑定还没有缓存。
         * 若此时把 confirmed 清空，画布就真的空了 —— 而用户刚画的那枚音符正躺在
         * 交接层里。只有"没有交接"时才允许清（那是真的换了一条 take）。
         */
        if (readHold() == null) commitConfirmed([], null);
        applySelection(new Set(), false);
        setPreviewDraft(null);
        void refreshTake({ centerOnFirstOpen: true });
    }, [
        applySelection,
        applySnapshot,
        bindingKey,
        commitConfirmed,
        isMidiClip,
        readHold,
        refreshTake,
        selectionRef,
        setPendingEdit,
    ]);

    React.useEffect(
        () => () => {
            if (noticeTimerRef.current != null) window.clearTimeout(noticeTimerRef.current);
        },
        [],
    );

    const refreshTimeline = React.useCallback(() => {
        const now = Date.now();
        if (now - lastTimelineRefreshRef.current < TIMELINE_REFRESH_INTERVAL_MS) return;
        lastTimelineRefreshRef.current = now;
        void dispatch(fetchTimeline());
    }, [dispatch]);

    /**
     * 建立一笔 pending（**同步**，不 await）。
     *
     * 【顺序就是这条的全部意义】调用方必须在**同一个 tick** 里：
     * `beginCommit` → 清 draft → 重绘 → 发 IPC。旧实现是"清 draft → 重绘 → 发 IPC"，
     * 中间那次重绘画的是 confirmed（旧位置）——用户看到音符先闪回原位。
     */
    const beginCommit = React.useCallback(
        (
            ops: MidiEditOp[],
            keepKeys?: ReadonlySet<MidiNoteHandle> | null,
            options?: MidiCommitOptions,
        ): MidiCommitToken | null => {
            const current = snapshotRef.current;
            if (!current || ops.length === 0) return null;
            const before = pendingRef.current?.after ?? notesRef.current;
            const after = applyMidiOpsLocally(before, ops);
            if (!after) return null;
            /*
             * 【片段长度**不**自动增长】`length_sec` 是编辑边界，不是"内容长度"。
             * 旧实现在这里补一条 `set_length` 把片段撑到最大结束时间 —— 于是
             * "画到片段外"永远不截断，片段还会越画越长。长度只由三个显式动作改变：
             * 标尺上的片段末端手柄、菜单里的「收口到内容」、时间轴上拖片段右缘。
             */
            const edit: MidiPendingEdit = {
                before,
                after,
                ops,
                keepKeys: keepKeys ?? new Set<MidiNoteHandle>(),
                baseHash: current.contentHash,
                /*
                 * 控制器事件的乐观层：调用方给了就用它的（手势草稿是唯一知道
                 * "改完之后是什么"的人）；没给就沿用当前显示的那一份 —— 音符类
                 * 编辑不碰事件表，沿用才是对的。
                 */
                afterExpression: options?.afterExpression ?? readDisplayExpression(),
                // 标签跟着这笔编辑走：冲突重基会重建 pending，那时调用参数已不在作用域。
                step: options?.step,
            };
            setPendingEdit(edit);
            setBusy(true);
            showError("");
            return { snapshot: current, edit, writeSeq: writeSeqRef.current.begin() };
        },
        [notesRef, pendingRef, readDisplayExpression, setPendingEdit, showError],
    );

    /**
     * 发出 IPC 并按序号采纳回包。
     *
     * 真冲突先静默重基一次；重基失败才丢弃并给 notice（见文件头注）。
     */
    const flushCommit = React.useCallback(
        async (token: MidiCommitToken, attempt = 0): Promise<boolean> => {
            const { snapshot: current, edit } = token;
            inFlightRef.current = true;
            try {
                const result = await paramsApi.editMidiTake(current.clipId, takeId || null, {
                    expectedHash: current.contentHash,
                    ops: edit.ops,
                    // 撤销列表按它命名这一步（见后端 `history_op_for`）。
                    step: deriveStep(edit.ops, edit.step),
                });
                // 【过期回包整体丢弃】撤销 / 重做 / 换绑定都会推进 writeSeq。
                if (!writeSeqRef.current.isCurrent(token.writeSeq)) return false;
                if (result && result.ok === false) {
                    const failureText = String(result.error ?? "");
                    const fresh = result.snapshot
                        ? normalizeMidiTakeSnapshot(result.snapshot)
                        : null;
                    const failure = classifyMidiWriteFailure(failureText, fresh != null);
                    /*
                     * 【不可重试的失败必须可见】旧实现在这里只做"丢弃 + 静默重读"：
                     * 于是内容长度写不进去（补丁键名对不上）这件事，用户点了确定
                     * 之后什么都不会发生。现在按分类分流：fatal 一定上屏。
                     */
                    if (failure === "fatal") {
                        setPendingEdit(null);
                        showError(midiWriteFailureMessage(failureText, t), failureText);
                        if (fresh) applySnapshot(fresh, { keepKeys: new Set<MidiNoteHandle>() });
                        else await refreshTake({ silent: true });
                        refreshTimeline();
                        return false;
                    }
                    if (!fresh) {
                        setPendingEdit(null);
                        await refreshTake({ silent: true });
                        return false;
                    }
                    /*
                     * 【静默重基】把用户这笔编辑重新应用到宿主刚读回的内容上。
                     * 只有下标越界 / 音符已不存在时才会失败 —— 那时才丢弃。
                     */
                    const rebased =
                        attempt < 1 ? applyMidiOpsLocally(fresh.data.notes, edit.ops) : null;
                    if (rebased) {
                        const retry: MidiPendingEdit = {
                            before: fresh.data.notes,
                            after: rebased,
                            ops: edit.ops,
                            keepKeys: edit.keepKeys,
                            baseHash: fresh.contentHash,
                            // 重基之后仍然是同一步操作，标签必须跟着走。
                            step: edit.step,
                        };
                        applySnapshot(fresh, { keepSelection: true });
                        setPendingEdit(retry);
                        return flushCommit(
                            {
                                snapshot: fresh,
                                edit: retry,
                                writeSeq: writeSeqRef.current.begin(),
                            },
                            attempt + 1,
                        );
                    }
                    setPendingEdit(null);
                    applySnapshot(fresh, { keepKeys: new Set<MidiNoteHandle>() });
                    showNotice(t("midi_notice_resynced"));
                    refreshTimeline();
                    return false;
                }
                if (result?.snapshot) {
                    const normalized = normalizeMidiTakeSnapshot(result.snapshot);
                    rememberEcho(normalized.contentHash);
                    applySnapshot(normalized, { keepKeys: edit.keepKeys });
                } else if (result?.data) {
                    const normalized = normalizeMidiTakeSnapshot({
                        ...current,
                        data: result.data,
                        contentHash: result.contentHash ?? current.contentHash,
                        expressionRoundTrip:
                            result.expressionRoundTrip ?? current.expressionRoundTrip,
                    });
                    rememberEcho(normalized.contentHash);
                    applySnapshot(normalized, { keepKeys: edit.keepKeys });
                } else {
                    /*
                     * 回包没有内容（旧后端 / 异常路径）：**不要在这里直接 await
                     * refreshTake** —— 那会在写仍"在途"时重读。标记延后，由
                     * finally 在写结束之后执行。
                     */
                    deferredRefreshRef.current = true;
                }
                /*
                 * 【一次写回最多一次时间线状态变更】（I118）
                 *
                 * 回包自带**作用域**载荷（只描述被写的这一条片段）时就地应用它：
                 * 其余片段按 id 合并保持引用，因此没有"整条时间线重建"。
                 * 只有回包没有载荷（插件 / 旧后端）时才退回节流刷新 —— 那是一次
                 * 全量 IPC，不该出现在正常路径上。
                 */
                if (result?.payload) dispatch(applyMidiEditPayload(result.payload));
                else refreshTimeline();
                return true;
            } catch (cause) {
                if (!writeSeqRef.current.isCurrent(token.writeSeq)) return false;
                setPendingEdit(null);
                reportFailure(cause);
                deferredRefreshRef.current = true;
                return false;
            } finally {
                inFlightRef.current = false;
                if (writeSeqRef.current.isCurrent(token.writeSeq)) setBusy(false);
                if (deferredRefreshRef.current) {
                    deferredRefreshRef.current = false;
                    // 用最新闭包：绑定可能在写期间已经切走，旧闭包会把旧快照
                    // 写回新绑定。
                    void refreshTakeRef.current?.({ silent: true });
                }
            }
        },
        [
            applySnapshot,
            dispatch,
            refreshTake,
            refreshTimeline,
            rememberEcho,
            reportFailure,
            setPendingEdit,
            showError,
            showNotice,
            t,
            takeId,
        ],
    );

    /**
     * 草稿的**物化**：把"空编辑器里的第一笔写入"变成一条真实的 take。
     *
     * # 一次命令，一条撤销
     *
     * 内容通过 `init` 跟着创建命令一起落库 —— 于是"建片段"与"写第一笔内容"是
     * **同一次**状态变更，只经过一个 `checkpoint_timeline`。用户按一次 Ctrl+Z 就
     * 回到"没有这条片段"，操作记录里也只有一条「新建片段」。
     *
     * # 零重载
     *
     * 回包自带 `clipId` / `takeId` / `snapshot` / 作用域 `payload`，因此这里
     * 不拉全量时间线、不轮询 `getMidiTake`、不按"名字 + 起点"去时间线里猜片段。
     *
     * 【插件模式为什么仍要读一次】宿主的 item 是在命令返回**之后**才进入编辑器时间线
     * 的（`refresh_ui_inventory` 是异步的），因此那条通路拿不到快照，只能按回包里的
     * `imported_clip_id` 精确读一次。那是"打开一条刚建出来的 take"的一次读，
     * 不是"整份时间线重载"。
     */
    const materialize = React.useCallback(
        async (
            notes: readonly MidiNote[],
            expression: readonly Record<string, unknown>[],
        ): Promise<MidiCreatedTake | null> => {
            const creation = readDraftCreation();
            if (!creation) return null;
            const init: MidiTakeInit = {
                notes: notes.map(toBackendNote),
                expression: [...expression],
            };
            try {
                if (hostMode() === "plugin") {
                    const created = await paramsApi.createMidiItem({
                        trackId: creation.trackId,
                        startSec: creation.startSec,
                        lengthSec: creation.lengthSec,
                        name: creation.name,
                        pitchSource: false,
                        init,
                    });
                    /*
                     * 【绝不按名字猜】宿主回包不带 id 就是失败。按"名字 + 起点"去时间线里
                     * 找会绑到同名的旧片段上，把用户的编辑写进别人的内容。
                     */
                    if (created?.ok === false || !created.imported_clip_id) return null;
                    const read = await paramsApi.getMidiTake(created.imported_clip_id, null);
                    if (!read.ok || !read.snapshot) return null;
                    const snapshot = normalizeMidiTakeSnapshot(read.snapshot);
                    return {
                        clipId: snapshot.clipId,
                        takeId: snapshot.takeId,
                        snapshot,
                        payload: null,
                    };
                }
                const created = await paramsApi.createMidiClip({
                    trackId: creation.trackId,
                    startSec: creation.startSec,
                    lengthSec: creation.lengthSec,
                    name: creation.name,
                    pitchSource: false,
                    init,
                });
                if (!created.ok || !created.clipId || !created.snapshot) return null;
                const snapshot = normalizeMidiTakeSnapshot(created.snapshot);
                return {
                    clipId: created.clipId,
                    takeId: created.takeId ?? snapshot.takeId,
                    snapshot,
                    payload: created.payload ?? null,
                };
            } catch {
                // 建不出来就**不提交**：草稿留在画布上，用户可以再试。
                return null;
            }
        },
        [readDraftCreation],
    );

    /**
     * 采纳刚建出来的 take：快照 / 缓存 / 视口 / 绑定 / 时间线，一次到位。
     *
     * 【顺序承重】先 `applySnapshot`（把 `confirmed` 换成新内容），再由调用方撤交接层。
     * 反过来会有一帧 draft / hold / pending 全空、`confirmed` 还是旧值 —— 画布闪一下空。
     */
    const adoptCreated = React.useCallback(
        (created: MidiCreatedTake, keepKeys?: ReadonlySet<MidiNoteHandle> | null) => {
            const key = midiSessionBindingKey(created.clipId, created.takeId);
            /*
             * 时间线先走一步：`bindCreated` 之后面板会立刻按新 clipId 去找片段，
             * 而片段此刻还没进会话 —— 那会被绑定校验判成"片段不存在"并把绑定清掉。
             */
            if (created.payload != null) dispatch(applyMidiEditPayload(created.payload));
            applySnapshot(created.snapshot, { keepKeys: keepKeys ?? null, sessionKey: key });
            /*
             * 视口种在**这条 take 自己的键**上：绑定切换时缓存命中 ⇒ 不会走
             * "首次打开 ⇒ 中置音高"，滚动与缩放一格都不动（物化不是"打开"）。
             */
            const viewport = captureViewport();
            if (viewport) writeMidiSession(key, { viewport });
            bindCreated({ clipId: created.clipId, takeId: created.takeId });
            setPhase("ready");
        },
        [applySnapshot, bindCreated, captureViewport, dispatch],
    );

    /**
     * 草稿态的**写入**（串行链上的一环）。
     *
     * 两种情形：
     * 1. 还没有 take ⇒ 物化（内容随创建一起落库），然后采纳；
     * 2. 并发链上的后续任务 ⇒ 此刻 take 已经就位，走普通写路径。
     *
     * 【为什么不在这里管交接层】交接层由 `commitOps` 在**同步**的第一段叠加：
     * 用户画出的每一枚音符必须立刻可见，哪怕它的写入还排在别人后面。这里的职责
     * 只有"把它写进去"。
     */
    const draftWrite = React.useCallback(
        async (
            ops: MidiEditOp[],
            keepKeys: ReadonlySet<MidiNoteHandle> | null | undefined,
            after: readonly MidiNote[],
            options?: MidiCommitOptions,
        ): Promise<boolean> => {
            if (snapshotRef.current) {
                /*
                 * 链上排到这一环时 take 已经就位 —— 走普通写路径。`options` 必须
                 * 透传：草稿态下量化/力度这类显式种类会在这里第一次真正落库。
                 */
                const token = beginCommit(ops, keepKeys, options);
                if (!token) return false;
                return flushCommit(token);
            }
            const created = await materialize(after, draftExpressionOf(ops));
            if (!created) return false;
            adoptCreated(created, keepKeys);
            return true;
        },
        [adoptCreated, beginCommit, flushCommit, materialize],
    );

    /**
     * 草稿态的提交链与在途计数。
     *
     * 【为什么必须串行】两次快速绘制在第一条 take 落地之前都会走到 `commitOps`：
     * 第一个任务创建 take（带第一笔内容），第二个必须**等**它落地，再用普通写路径
     * 提交自己的 ops。并行执行会让第二个任务也去创建一次 —— 两条撤销、两个片段，
     * 而用户只画了两枚音符。
     *
     * 【为什么还要计数】交接层由**所有**在途任务共享。只有最后一个任务结束时才能
     * 释放它 —— 第一个任务先完成就把 `hold` 清掉，会让还排在队里的那枚音符消失。
     */
    const draftChainRef = React.useRef<Promise<boolean>>(Promise.resolve(true));
    const draftInFlightRef = React.useRef(0);

    /**
     * 一次手势的提交：**唯一**的音符写入出口。
     *
     * 【为什么草稿分支不调 `beginCommit` / `flushCommit`】那两次调用属于"已经有
     * 一条 take"的路径：它们要拿 `contentHash` 做 CAS、要按序号采纳回包。草稿态
     * 没有快照，走那条路只会得到 `null`（用户画的第一枚音符凭空消失）。草稿态
     * 只有 `materialize` 一条路。
     */
    const commitOps = React.useCallback(
        async (
            ops: MidiEditOp[],
            keepKeys?: ReadonlySet<MidiNoteHandle> | null,
            options?: MidiCommitOptions,
        ) => {
            if (!isDraftTarget()) {
                const token = beginCommit(ops, keepKeys, options);
                if (!token) return false;
                return flushCommit(token);
            }
            /*
             * 交接层在**同步**的第一段就叠加（`setHold` 在第一个 await 之前），
             * 因此从 pointerup 到回包之间的每一帧画布都有内容。失败时画布要退回
             * confirmed，而不是继续显示没写进去的东西。
             */
            const before = readHold() ?? notesRef.current;
            const after = applyMidiOpsLocally(before, ops);
            if (!after) return false;
            draftInFlightRef.current += 1;
            setHold(after);
            /*
             * 事件表的交接层同理：物化期间 confirmed 是空的新 take，而用户刚画的
             * 那条 CC 必须还在屏幕上。没有这一行，CC 点会先消失几百毫秒。
             */
            setHoldExpression(options?.afterExpression ?? readDisplayExpression());
            const next = draftChainRef.current.then(() =>
                draftWrite(ops, keepKeys, after, options),
            );
            // 链上任何一环失败都不能卡死后续：吞掉拒绝，只让这一环返回 false。
            draftChainRef.current = next.catch(() => false);
            try {
                return await next;
            } finally {
                draftInFlightRef.current -= 1;
                if (draftInFlightRef.current <= 0) {
                    draftInFlightRef.current = 0;
                    setHold(null);
                    setHoldExpression(null);
                }
            }
        },
        [
            beginCommit,
            draftWrite,
            flushCommit,
            isDraftTarget,
            notesRef,
            readDisplayExpression,
            readHold,
            setHold,
            setHoldExpression,
        ],
    );

    const invalidateWrites = React.useCallback(() => {
        writeSeqRef.current.invalidate();
    }, []);

    return {
        snapshot,
        snapshotRef,
        phase,
        loading: phase === "opening" && snapshot == null,
        previewDraft,
        setPreviewDraft,
        busy,
        error,
        errorDetail,
        notice,
        setError,
        showError,
        reportFailure,
        showNotice,
        applySnapshot,
        refreshTake,
        beginCommit,
        flushCommit,
        commitOps,
        refreshTimeline,
        invalidateWrites,
    };
}
