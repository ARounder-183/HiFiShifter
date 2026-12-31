/**
 * take 会话的**读侧**：绑定时打开一次、静默重读、应用快照、节流刷新时间轴。
 *
 * # 为什么与写侧分开
 *
 * 读侧关心"这一份快照属于哪条 take、回包过不过期、要不要保留在途 pending"，写侧
 * 关心"这一笔 ops 怎么发出去、失败怎么重基"。两者只共享几个 ref 与序号 —— 而序号
 * 的语义（谁推进它、谁读它）在两份文件里各自说清楚，比塞进同一个一千行 hook 更可靠。
 *
 * # 为什么"读与写不许重叠"
 *
 * 读到的可能是写之前的内容，随后又被写回包覆盖 —— 那是纯竞态。读侧看到
 * `inFlightRef` 为真时只登记 `deferredRefreshRef`，交给写侧的 finally 再跑。
 */
import React from "react";

import { fetchTimeline, syncTakeMidiNotes } from "../../../features/session/sessionSlice";
import { paramsApi } from "../../../services/api/params";
import type { MidiNote, MidiTakeSnapshot } from "../../../features/midiEditor/types";
import type { MidiNoteHandle } from "./midiNoteIdentity";
import { normalizeMidiTakeSnapshot } from "../../../features/midiEditor/types";
import { readMidiSession, writeMidiSession } from "./midiEditorSessionCache";
import { remapHandles } from "./midiNoteIdentity";
import type { MidiPendingEdit } from "./midiEditorTransaction";
import type { AppDispatch } from "../../../app/store";
import type { MessageKey } from "../../../i18n/messages";

/** 时间轴刷新节流：一次手势的提交只需要刷一次时间轴。 */
const TIMELINE_REFRESH_INTERVAL_MS = 250;

export interface MidiTakeReads {
    readonly applySnapshot: (
        next: MidiTakeSnapshot,
        options?: {
            keepSelection?: boolean;
            keepKeys?: ReadonlySet<MidiNoteHandle> | null;
            keepPending?: boolean;
            sessionKey?: string;
        },
    ) => void;
    readonly refreshTake: (options?: {
        silent?: boolean;
        centerOnFirstOpen?: boolean;
    }) => Promise<void>;
    readonly refreshTimeline: () => void;
}

export function useMidiTakeReads(args: {
    readonly applySelection: (keys: ReadonlySet<MidiNoteHandle>, intentional: boolean) => void;
    readonly bindingKey: string;
    readonly bindingKeyRef: React.RefObject<string>;
    readonly centerOnPitch: (pitch: number) => void;
    readonly clearTransient: () => void;
    readonly clipId: string | null;
    readonly commitConfirmed: (notes: MidiNote[], pending: MidiPendingEdit | null) => void;
    readonly deferredRefreshRef: React.RefObject<boolean>;
    readonly dispatch: AppDispatch;
    readonly inFlightRef: React.RefObject<boolean>;
    readonly isMidiTarget: boolean;
    readonly pendingRef: React.RefObject<MidiPendingEdit | null>;
    readonly readHold: () => unknown;
    readonly refreshTakeRef: React.RefObject<
        ((options?: { silent?: boolean; centerOnFirstOpen?: boolean }) => Promise<void>) | null
    >;
    readonly reportFailure: (cause: unknown) => void;
    readonly requestSeqRef: React.RefObject<number>;
    readonly selectionIntentionalRef: React.RefObject<boolean>;
    readonly selectionRef: React.RefObject<ReadonlySet<MidiNoteHandle>>;
    readonly setBusy: (busy: boolean) => void;
    readonly setPendingEdit: (edit: MidiPendingEdit | null) => void;
    readonly setPhase: (phase: "idle" | "opening" | "ready" | "refreshing") => void;
    readonly setPreviewDraft: (draft: null) => void;
    readonly setSnapshot: (snapshot: MidiTakeSnapshot | null) => void;
    readonly showError: (text: string, detail?: string) => void;
    readonly showNotice: (text: string) => void;
    readonly snapshotRef: React.RefObject<MidiTakeSnapshot | null>;
    readonly t: (key: MessageKey) => string;
    readonly takeId: string | null;
    readonly writeEchoRef: React.RefObject<Set<string>>;
    readonly writeSeqRef: React.RefObject<{ invalidate: () => void }>;
}): MidiTakeReads {
    const {
        applySelection,
        bindingKey,
        bindingKeyRef,
        centerOnPitch,
        clearTransient,
        clipId,
        commitConfirmed,
        deferredRefreshRef,
        dispatch,
        inFlightRef,
        isMidiTarget,
        pendingRef,
        readHold,
        refreshTakeRef,
        reportFailure,
        requestSeqRef,
        selectionIntentionalRef,
        selectionRef,
        setBusy,
        setPendingEdit,
        setPhase,
        setPreviewDraft,
        setSnapshot,
        showError,
        showNotice,
        snapshotRef,
        t,
        takeId,
        writeEchoRef,
        writeSeqRef,
    } = args;

    const lastTimelineRefreshRef = React.useRef(0);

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
            /*
             * **权威内容回流时间轴**：编辑一条非活跃 MIDI Take 之后，那条 lane 的
             * 预览必须立刻跟着变。写的是"这份快照属于哪条 take"（`sessionKey`），
             * 不是"此刻绑定哪条 take" —— 物化交接时两者恰好不同。
             */
            const ownerKey = options.sessionKey ?? bindingKey;
            const sep = ownerKey.indexOf("|");
            const ownerClipId = sep > 0 ? ownerKey.slice(0, sep) : clipId;
            const ownerTakeId = sep > 0 ? ownerKey.slice(sep + 1) || null : takeId || null;
            if (ownerClipId) {
                dispatch(
                    syncTakeMidiNotes({
                        clipId: ownerClipId,
                        takeId: ownerTakeId,
                        contentHash: next.contentHash,
                        notes: nextNotes,
                    }),
                );
            }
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
            clipId,
            commitConfirmed,
            dispatch,
            pendingRef,
            selectionIntentionalRef,
            selectionRef,
            setPreviewDraft,
            setSnapshot,
            snapshotRef,
            takeId,
        ],
    );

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
            if (!clipId || !isMidiTarget) {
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
            bindingKeyRef,
            centerOnPitch,
            clipId,
            commitConfirmed,
            deferredRefreshRef,
            inFlightRef,
            isMidiTarget,
            pendingRef,
            reportFailure,
            requestSeqRef,
            setBusy,
            setPendingEdit,
            setPhase,
            setPreviewDraft,
            setSnapshot,
            showError,
            showNotice,
            snapshotRef,
            t,
            takeId,
            writeEchoRef,
            writeSeqRef,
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
        if (!bindingKey || !isMidiTarget) {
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
        isMidiTarget,
        readHold,
        refreshTake,
        requestSeqRef,
        selectionRef,
        setBusy,
        setPendingEdit,
        setPhase,
        setPreviewDraft,
        setSnapshot,
        snapshotRef,
        writeSeqRef,
    ]);

    const refreshTimeline = React.useCallback(() => {
        const now = Date.now();
        if (now - lastTimelineRefreshRef.current < TIMELINE_REFRESH_INTERVAL_MS) return;
        lastTimelineRefreshRef.current = now;
        void dispatch(fetchTimeline());
    }, [dispatch]);

    return { applySnapshot, refreshTake, refreshTimeline };
}
