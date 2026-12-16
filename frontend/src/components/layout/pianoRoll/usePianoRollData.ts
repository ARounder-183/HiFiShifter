// 参数面板数据窗口：刷新与笔画推迟共用作用域，插件提交不清掉同scope可见曲线。
import { useCallback, useEffect, useRef, useState } from "react";
import type { ParamAuthoritySnapshot } from "./paramBlockTransaction";
import { createDebugLogger } from "../../../utils/debugLog";
import {
    FORCED_PARAM_REFRESH_MIN_INTERVAL_MS,
    PARAM_REFETCH_SETTLE_MS,
    paramWindowEpoch,
    paramWindowKey,
    paramWindowScope,
    shouldAcceptParamPayload,
    shouldClearParamRefresh,
    shouldIssueParamRequest,
    shouldStartForcedParamRefresh,
} from "./paramRefreshPolicy";

import type { ParamFramesPayload } from "../../../types/api";
import { paramsApi } from "../../../services/api";

import type { ParamName, ParamViewSegment } from "./types";
import { isDynParam } from "./paramRanges";
import { resolveParamFetchWindow } from "./paramFetchWindow";
import { createParamWindowJitterReporter } from "./paramWindowJitter";
import { markUiAction } from "../../../services/uiStallWatchdog";
import { markStage } from "../../../services/mainThreadBeacon";
import { framesToTime } from "./utils";
import { frontendLog, getFrontendLogPolicy } from "../../../services/frontendLog";
import { pianoRollViewportBus } from "./pianoRollViewportBus";
import { createParamLoadingIndicator, type ParamLoadingIndicator } from "./paramLoadingIndicator";
/** 取数重复检测的窗口与阈值。 */
const FETCH_REPEAT_WINDOW_MS = 1_000;
const FETCH_REPEAT_LIMIT = 5;
const fetchRepeatCounters = new Map<string, { count: number; since: number }>();

/**
 * 记一次「同一窗口的取数」。
 *
 * 【为什么需要这条读数】现场日志里出现过"同一窗口 60 秒 1137 次"的读数：同一组
 * `paramKey` / `frameCount` / `stride` 被反复请求。那既可能是正常的逐帧补窗，
 * 也可能是一条自激的取数循环（响应改状态、状态又触发下一次取数）。两者在日志里
 * 的形状不同 —— 前者 `paramKey` 一直在变，后者**完全不变**。
 *
 * 【为什么只是读数，不是闸门】拦掉请求会把"曲线缺一段"变成更难查的问题。
 */
function noteRepeatedFetch(paramKey: string): void {
    const now = Date.now();
    const entry = fetchRepeatCounters.get(paramKey);
    if (entry === undefined || now - entry.since >= FETCH_REPEAT_WINDOW_MS) {
        // 表也必须封顶：paramKey 含窗口身份，长会话里会一直长。
        if (fetchRepeatCounters.size > 64) fetchRepeatCounters.clear();
        fetchRepeatCounters.set(paramKey, { count: 1, since: now });
        return;
    }
    entry.count += 1;
    if (entry.count === FETCH_REPEAT_LIMIT + 1) {
        frontendLog("warn", "ui.fetch.repeat", {
            paramKey,
            count: entry.count,
            windowMs: FETCH_REPEAT_WINDOW_MS,
        });
    }
}

const paramFramePeriodCache = new Map<string, number>();

const pianoRollDebug = createDebugLogger("pianoRoll");

/**
 * 参数窗口抖动读数：同一作用域内，前后两次请求窗口不同才记一条。
 * 来源标记回答"是谁把窗口换掉的"；不含源码行号。
 */
const paramWindowJitter = createParamWindowJitterReporter({
    emit: (event) => frontendLog("debug", "ui.paramWindow.jitter", event),
});

export function usePianoRollData(args: {
    editParam: ParamName;
    secondaryParamIds: ParamName[];
    referenceRootTrackIds: string[];
    pitchEnabled: boolean;
    paramsEpoch: number;
    rootTrackId: string | null;
    selectedTrackId: string | null;
    scrollLeft: number;
    pxPerSec: number;
    viewWidth: number;
    viewSizeRef: React.MutableRefObject<{ w: number; h: number }>;
    scrollLeftRef: React.MutableRefObject<number>;
    pxPerSecRef: React.MutableRefObject<number>;
    invalidate: () => void;
}) {
    const {
        editParam,
        secondaryParamIds,
        referenceRootTrackIds,
        pitchEnabled,
        paramsEpoch,
        rootTrackId,
        selectedTrackId,
        scrollLeft,
        pxPerSec,
        viewWidth,
        viewSizeRef,
        scrollLeftRef,
        pxPerSecRef,
        invalidate,
    } = args;

    const [paramView, setParamView] = useState<ParamViewSegment | null>(null);
    /**
     * 已落地的**权威**曲线代次（后端 `param_curve_revision`）+ 产生它的读请求序号。
     *
     * `paramView.key` 只标识窗口几何，所以同窗口的强制重取会保持同一个 key；
     * 块提交必须另外知道「一份**权威**回包（而不是自己的本地回显）到了」才允许
     * 撤下预览快照。
     *
     * 【为什么是后端代次而不是本地计数器】它是 `set_param_block_edits` 的 CAS 单位，
     * 也是「这次写入有没有生效」的唯一可比证据。旧实现暴露的是本地计数器（每落地
     * 一次回包 +1），而视觉事务上存的是后端代次 —— 两者不可比，于是带曲线补丁的
     * 过渡事务每次都要等满 2s 超时才释放预览。
     */
    const [authoritySnapshot, setAuthoritySnapshot] = useState<ParamAuthoritySnapshot>({
        curveRevision: 0,
        requestSeq: 0,
    });
    /**
     * A response is authoritative for a commit only when the request itself was
     * issued after that commit. A response from an older request can arrive
     * after the commit and must not release its preview.
     */
    const authorityAppliedRequestSeqRef = useRef(0);
    // 副参数曲线（与 edit 区分，用于叠加显示）
    const [secondaryParamViews, setSecondaryParamViews] = useState<
        Partial<Record<ParamName, ParamViewSegment>>
    >({});
    const [referencePitchViews, setReferencePitchViews] = useState<
        Record<string, ParamViewSegment>
    >({});
    /**
     * 最新一份副参数 / 参考曲线视图（渲染期镜像）。
     *
     * 用于跳过「窗口与已落地视图完全一致」的重复取数：`refreshVisible` 在每次
     * 笔画提交 / 缩放 / 刷新令牌变化时都会跑，主曲线有 `paramCoversVisible` 闸门，
     * 副参数与参考线此前**每次都重新取**（同一窗口也取），一笔提交能打出 2~3 倍
     * IPC，回包还会整体换引用、触发重绘。
     */
    const secondaryParamViewsRef = useRef<Partial<Record<ParamName, ParamViewSegment>>>({});
    secondaryParamViewsRef.current = secondaryParamViews;
    const referencePitchViewsRef = useRef<Record<string, ParamViewSegment>>({});
    referencePitchViewsRef.current = referencePitchViews;
    const secondaryFetchReqIdRef = useRef(0);
    const referenceFetchReqIdRef = useRef(0);

    const [pitchEditUserModified, setPitchEditUserModified] = useState<boolean | null>(null);
    const [pitchEditBackendAvailable, setPitchEditBackendAvailable] = useState<boolean | null>(
        null,
    );

    const [isRefreshing, setIsRefreshing] = useState(false);

    /**
     * 参数曲线取数中（供状态栏提示）。
     *
     * ★ 刻意**不**直接由计数器派生。取数的三条规则 —— 显示延迟、熄灭延迟、在途
     * 计数 —— 全部住在 [`createParamLoadingIndicator`] 里，那里有逐拍断言（一次
     * 手势里的一串取数只允许点亮一次；5 ms 的快速取数一次都不许点亮）。
     *
     * 这里只做一件事：把它的 `onChange` 接到一次 `setState` 上。等值短路在那边，
     * 因此"快速取数"连一次 setState 都不会发生，订阅者也不会被惊动。
     */
    const [isLoading, setIsLoading] = useState(false);
    const loadingIndicatorRef = useRef<ParamLoadingIndicator | null>(null);
    if (loadingIndicatorRef.current === null) {
        loadingIndicatorRef.current = createParamLoadingIndicator({
            setTimer: (callback, ms) => window.setTimeout(callback, ms),
            clearTimer: (handle) => window.clearTimeout(handle),
            onChange: setIsLoading,
        });
    }
    const beginLoading = () => loadingIndicatorRef.current?.begin();
    const endLoading = () => loadingIndicatorRef.current?.end();

    // 卸载时取消悬挂的定时器（否则会在已卸载组件上 setState）。
    useEffect(() => () => loadingIndicatorRef.current?.dispose(), []);

    const fpRetryRef = useRef<Set<string>>(new Set());

    const paramViewRef = useRef<ParamViewSegment | null>(null);
    useEffect(() => {
        paramViewRef.current = paramView;
    }, [paramView]);

    const fetchDebounceRef = useRef<number | null>(null);
    const fetchReqIdRef = useRef(0);
    // 权威水位：旧请求的响应即使比 fetchReqId 晚，也不能覆盖新编辑后的视图。
    const lastAppliedAuthorityRevisionRef = useRef(0);
    /**
     * 提交发生时已发出的最大取数序号。
     *
     * 【为什么需要它】提交之后、下一次取数请求发出之前，可能有一份**提交前就发出**
     * 的旧回包到达。它带着旧曲线，却可能因为代次相同（`authority_revision` 未变）
     * 而通过 `acceptAuthorityRevision`，落地后触发预览释放判据 —— 这就是"松手后
     * 先回弹一下再跳到新值"的旧包形状。提交后只接受序号**更大**的请求回包。
     */
    const lastCommitWatermarkRef = useRef(0);
    const acceptAuthorityRevision = (payload: ParamFramesPayload, requestSeq: number): boolean => {
        if (requestSeq <= lastCommitWatermarkRef.current) return false;
        const revision = Number(payload.authority_revision ?? 0);
        if (revision > 0 && revision < lastAppliedAuthorityRevisionRef.current) return false;
        if (revision > lastAppliedAuthorityRevisionRef.current) {
            lastAppliedAuthorityRevisionRef.current = revision;
        }
        return true;
    };
    /**
     * 同 scope 的空回包不能把可见曲线清成空白。
     *
     * 后端在“曲线确实为空”时也会返回空数组；但同 scope 的刷新（Clip 编辑 / 撤销 /
     * 分析回填）经常先回一份空窗口，随后才是真正的新窗口。此时保留上一份非空
     * 视图，等下一次回包原子替换，避免曲线消失一帧。真正清空由 scope 变化负责。
     */
    /**
     * 把「这一次落地的权威曲线代次」发布给下游。
     *
     * 【每次都换对象】状态身份变化是下游释放判据重跑的唯一触发器；代次可能相同
     * （同窗口重取），但请求序号一定前进。
     */
    const publishAuthoritySnapshot = (payload: ParamFramesPayload, requestSeq: number): void => {
        const curveRevision = Number(payload.authority_revision ?? 0);
        setAuthoritySnapshot((previous) =>
            previous.curveRevision === curveRevision && previous.requestSeq === requestSeq
                ? previous
                : { curveRevision, requestSeq },
        );
    };
    const acceptParamPayload = (payload: ParamFramesPayload, requestedKey: string): boolean => {
        const hasValues = (payload.edit?.length ?? 0) > 0 || (payload.orig?.length ?? 0) > 0;
        const previous = paramViewRef.current;
        return shouldAcceptParamPayload({
            hasValues,
            requestedKey,
            previousKey: previous?.key ?? null,
            previousHasValues: previous !== null && previous.edit.length > 0,
        });
    };

    /**
     * 这个作用域**是否已经有一份落地的曲线**。
     *
     * 【状态栏的「加载中」只回答这一件事】它表达的是"这块画布上现在没有东西可看"，
     * 不是"后台有 IPC 在飞"。缩放 / 滚动 / 编辑提交驱动的都是**同一作用域的下一段
     * 窗口** —— 画布上一直有曲线（旧窗口按当前缩放重新投影），它们不该占用状态栏。
     * 现场报障正是这个形状：缩放 / 滚动时状态栏一直闪「加载中」。
     *
     * 只有切轨 / 切参数 / 首次载入这种"画布上什么都没有"的时刻才算加载。
     */
    const scopeHasLandedCurve = (trackId: string, param: ParamName): boolean => {
        const view = paramViewRef.current;
        if (view === null) return false;
        return view.key.startsWith(paramWindowScope(trackId, param));
    };

    /**
     * 当前参数（渲染期同步刷新）。
     *
     * 【为什么需要它】取数响应是在**闭包里**回来的，而参数可能在请求在途时被切换：
     * 请求 id（`fetchReqIdRef`）只能拦住"被更新的请求取代"的响应，拦不住"参数已切
     * 换、新请求还没发出"的那一个（参数切换的去抖窗口内正是如此）。拿它比对请求
     * 发起时的参数，就能保证**只有当前参数的曲线才允许落进 state**。
     */
    const currentParamRef = useRef<ParamName>(editParam);
    currentParamRef.current = editParam;

    /**
     * 当前作用域（`轨道|参数`），渲染期同步。
     *
     * 【为什么响应也要比对轨道】请求 id 只能拦住"被更新的请求取代"的响应；切轨时
     * 参数往往不变，`currentParamRef` 拦不住。旧请求（或它在 `finally` 里的尾随
     * 补取，跑的是旧闭包）会把 A 轨的曲线写进 B 轨的 state，直到下一次滚动 / 编辑
     * 才被替换 —— 用户看到的是"切轨后曲线是另一条轨的"。
     */
    const currentScopeRef = useRef(`${rootTrackId ?? ""}|${editParam}`);
    currentScopeRef.current = `${rootTrackId ?? ""}|${editParam}`;

    /**
     * 最新一次渲染的取数函数。
     *
     * 尾随补取 / 帧周期重试必须在**当下**重新解析窗口，不能复用发起请求那一刻的
     * 闭包（那时的 trackId / 视口可能已经变了）。与 `viewportFetchRef` 同一手法。
     */
    const refreshVisibleRef = useRef<() => void>(() => {});
    const refreshNowRef = useRef<() => void>(() => {});

    /** 上一次取数的「轨道|参数」作用域（用于识别参数/轨道切换并立即取数）。 */
    const lastFetchScopeRef = useRef<string | null>(null);
    const [refreshToken, setRefreshToken] = useState(0);

    const [forceParamFetchToken, setForceParamFetchToken] = useState(0);
    const lastAppliedForceParamFetchTokenRef = useRef(0);
    /**
     * 已在飞的主参数请求：**作用域 → 窗口身份**。
     *
     * 【为什么按作用域记账】见 `paramRefreshPolicy.shouldIssueParamRequest`：同一个
     * 作用域只允许一个在途请求 —— 手势里换窗口只是同一个问题的更新版本，回包落地
     * 后再按最新窗口补一次即可；换作用域才是新事实。用 Map 而不是单个槽位，是因为
     * 切轨时旧作用域的请求仍可能在飞，它的 `finally` 不能把新作用域的记账抹掉。
     */
    const inFlightParamScopeRef = useRef<Map<string, string>>(new Map());
    /** 在飞期间又来了同一作用域的请求：落地后**补一次**（合并成一次尾随取数）。 */
    const pendingParamRefetchRef = useRef(false);
    /** 尾随补取的静默期定时器（见 `PARAM_REFETCH_SETTLE_MS`）。 */
    const trailingRefetchTimerRef = useRef<number | null>(null);
    /** 上一次强制刷新的墙钟时刻（0 = 从未）。见 `shouldStartForcedParamRefresh`。 */
    const lastForcedRefreshAtRef = useRef(0);
    /** 被节流合并掉的尾随刷新定时器。 */
    const forcedRefreshTimerRef = useRef<number | null>(null);

    // Force parameter refresh when the session state changes meaningfully (undo/redo/timeline edits).
    // 同时清除旧曲线数据，避免旧数据在新数据到达前短暂显示（也修复初次导入后曲线不显示的问题）。
    //
    // 【参数 / 轨道切换为什么必须清空】左轴（刻度 / 琴键 / 标签 / 值域）是从
    // `editParam` 与参数描述符**同步**推导的：切换后当帧就变成新参数的样子；而曲线
    // 数据要等取数回来（还带一段去抖）。不清空的话，这段窗口里画面上就是"**新参数的
    // 标尺 + 旧参数的曲线**"—— 旧参数的值被新参数的值域投影，画出一条完全不相干的
    // 线，然后才被新数据替换，用户看到的就是"切参数时曲线闪一下"。
    //
    // 清空让这段窗口里**没有曲线**（而不是错误的曲线）：曲线数据、副参数叠加、
    // 参考音高、以及音高编辑状态徽标的可用性标记全部属于"上一个参数"，一并丢弃。
    //
    // 【笔画期间为什么推迟】`paramsEpoch` 由**任何** timeline 更新递增（十余处），
    // 因此这个 effect 会在笔画进行中重跑。置空 `paramView` 的后果不是"闪一下"而是
    // **整条轨迹消失**：live 覆盖层随窗口键变化被撤下，后续 pointermove 读到的
    // `paramViewRef.current` 变成 null，什么都不再画。故与取数同一契约：
    // 笔画期间只记待办（`force` —— 数据确实变了，补触发必须强制取数），pointer-up
    // 由 `notifyLiveEditEnded()` 补触发。
    //
    // 【作用域变化是例外】切参数 / 切轨是**合法换窗口**，本就该丢弃正在画的笔画；
    // 推迟它反而会让新参数的画面上留着旧参数的曲线。故只有作用域没变时才推迟。
    const lastParamScopeRef = useRef<string | null>(null);
    useEffect(() => {
        if (!rootTrackId) return;
        // 任何时间线代次推进都视为"提交之后"：之前发出的在飞取数不得再落地。
        lastCommitWatermarkRef.current = fetchReqIdRef.current;
        const scope = `${rootTrackId}|${editParam}`;
        const scopeChanged = lastParamScopeRef.current !== scope;
        lastParamScopeRef.current = scope;
        // 同 scope 的时间线刷新保留当前可见数据，仍强制取权威数据；
        // 只有切参数 / 轨道才清除旧 scope。
        if (shouldClearParamRefresh(scopeChanged)) {
            setParamView(null);
            setSecondaryParamViews({});
            setReferencePitchViews({});
            setPitchEditUserModified(null);
            setPitchEditBackendAvailable(null);
            // 换作用域是**离散事件**：它必须立刻生效，不能被下面的节流推迟。
            lastForcedRefreshAtRef.current = 0;
        }
        /*
         * 【节流：连续手势不得逐帧强制取数】
         *
         * 这个 effect 的依赖是 `paramsEpoch`，而它由**任何**时间线更新递增。
         * Slip / 拉伸 / 交叉淡化在每一帧都提交一次，于是这里曾经逐帧
         * `setForceParamFetchToken(+1)`；而强制刷新会跳过 75 ms 去抖、无视
         * 「已覆盖可见区」，直接发一次最多 60 000 采样点的 `get_param_frames`。
         * 现场读数：同一 `paramKey` 每秒 6 次（`ui.fetch.repeat`）、后端每秒
         * 4~14 次 `get_param_frames`，面板被压到 3~5 fps。
         *
         * 合并策略：窗口内只记一次**尾随**刷新。离散编辑（提交 / 撤销 / 回填）
         * 距上一次刷新远超 120 ms，因此手感上仍然是立即刷新。
         */
        const now = Date.now();
        if (
            shouldStartForcedParamRefresh({
                nowMs: now,
                lastStartedAtMs: lastForcedRefreshAtRef.current,
            })
        ) {
            lastForcedRefreshAtRef.current = now;
            setForceParamFetchToken((x) => x + 1);
            return;
        }
        // 已有一个尾随在排队：合并进去，不要再排第二个。
        if (forcedRefreshTimerRef.current !== null) return;
        const wait = Math.max(
            0,
            FORCED_PARAM_REFRESH_MIN_INTERVAL_MS - (now - lastForcedRefreshAtRef.current),
        );
        forcedRefreshTimerRef.current = window.setTimeout(() => {
            forcedRefreshTimerRef.current = null;
            lastForcedRefreshAtRef.current = Date.now();
            setForceParamFetchToken((x) => x + 1);
        }, wait);
    }, [paramsEpoch, rootTrackId, editParam]);

    // 卸载时清掉尾随刷新：它会在已卸载的组件上 setState。
    useEffect(() => {
        return () => {
            if (forcedRefreshTimerRef.current !== null) {
                window.clearTimeout(forcedRefreshTimerRef.current);
                forcedRefreshTimerRef.current = null;
            }
            if (trailingRefetchTimerRef.current !== null) {
                window.clearTimeout(trailingRefetchTimerRef.current);
                trailingRefetchTimerRef.current = null;
            }
        };
    }, []);

    // 监听 pitch_orig_updated 事件，触发曲线刷新。
    // 注意：分析进度状态（started/progress）由全局 PitchAnalysisProvider 统一管理。
    // 此处只负责在分析完成后刷新 PianoRoll 曲线数据。
    useEffect(() => {
        let disposed = false;
        let unlistenUpdated: null | (() => void) = null;

        async function setup() {
            if (editParam !== "pitch") return;
            if (!pitchEnabled) return;
            if (!rootTrackId) return;
            try {
                const mod = await import("../../../services/hostEvents");

                type PitchOrigUpdatedPayload = { rootTrackId?: string };

                unlistenUpdated = await mod.listen<PitchOrigUpdatedPayload>(
                    "pitch_orig_updated",
                    (event) => {
                        if (disposed) return;
                        const payload = event.payload ?? {};
                        if (payload?.rootTrackId && payload.rootTrackId !== rootTrackId) return;

                        // 分析结果到位后立即取数：live 覆盖是绝对帧缓冲，新数据只是
                        // 投影的基准，不会打断正在画的笔画（见 strokeBuffer）。
                        setForceParamFetchToken((x) => x + 1);
                        setRefreshToken((x) => x + 1);
                    },
                );
                // await 期间 effect 可能已被清理（快速切换参数/轨道/卸载）：
                // 此时必须立刻注销，否则监听器泄漏并存活整个应用生命周期。
                if (disposed) {
                    unlistenUpdated();
                    unlistenUpdated = null;
                }
            } catch {
                // Safe no-op: browser/pywebview builds won't have the Tauri API.
            }
        }

        void setup();

        return () => {
            disposed = true;
            if (unlistenUpdated) unlistenUpdated();
        };
    }, [editParam, pitchEnabled, rootTrackId]);

    // 监听 dyn_orig_updated 事件（动态的原声电平基线分析完成），刷新曲线。
    //
    // 与 pitch_orig_updated 同构：后端把基线写进 `dyn_orig` 后推送。
    // 【对所有参数监听】波形的「可听结果」映射在**任何**参数面板都需要 dyn
    // 基线与 volume 曲线（useLoudnessCurves），因此不能只在 dyn 面板监听 ——
    // 否则切到音量/音高等面板时，分析完成事件无人消费、波形一直用旧基线。
    // 绘制中仍遵守"推迟到 pointer-up"的既有保护。
    useEffect(() => {
        let disposed = false;
        let unlisten: null | (() => void) = null;

        async function setup() {
            if (!rootTrackId) return;
            try {
                const mod = await import("../../../services/hostEvents");
                type DynOrigUpdatedPayload = { rootTrackId?: string };
                unlisten = await mod.listen<DynOrigUpdatedPayload>("dyn_orig_updated", (event) => {
                    if (disposed) return;
                    const payload = event.payload ?? {};
                    if (payload?.rootTrackId && payload.rootTrackId !== rootTrackId) return;
                    setForceParamFetchToken((x) => x + 1);
                    setRefreshToken((x) => x + 1);
                });
                if (disposed) {
                    unlisten();
                    unlisten = null;
                }
            } catch {
                // Safe no-op: browser/pywebview builds won't have the Tauri API.
            }
        }

        void setup();

        return () => {
            disposed = true;
            if (unlisten) unlisten();
        };
    }, [rootTrackId]);

    useEffect(() => {
        if (editParam !== "pitch") return;
        if (pitchEnabled) return;
        setParamView(null);
        setPitchEditUserModified(null);
        setPitchEditBackendAvailable(null);
        setReferencePitchViews({});
    }, [editParam, pitchEnabled]);

    // editParam 切换时，清除副参数缓存。
    useEffect(() => {
        setSecondaryParamViews({});
    }, [editParam, rootTrackId]);

    useEffect(() => {
        setSecondaryParamViews((prev) => {
            const ids = new Set(secondaryParamIds);
            // 本 effect 只负责**裁剪**（新增走取数路径）。一个都没被裁掉时
            // 返回原对象：上游按引用比较，无条件返回新对象会让每次
            // secondaryParamIds 身份变化都白跑一整轮提交。
            if (Object.keys(prev).every((key) => ids.has(key))) {
                return prev;
            }
            const next: Partial<Record<ParamName, ParamViewSegment>> = {};
            for (const paramId of secondaryParamIds) {
                if (prev[paramId]) {
                    next[paramId] = prev[paramId];
                }
            }
            return next;
        });
    }, [secondaryParamIds]);

    useEffect(() => {
        setReferencePitchViews((prev) => {
            const ids = new Set(referenceRootTrackIds);
            if (Object.keys(prev).every((key) => ids.has(key))) {
                return prev;
            }
            const next: Record<string, ParamViewSegment> = {};
            for (const trackId of referenceRootTrackIds) {
                if (prev[trackId]) {
                    next[trackId] = prev[trackId];
                }
            }
            return next;
        });
    }, [referenceRootTrackIds]);

    function computeVisibleRequest(source: string) {
        // 「高」档驱动：不再读 localStorage 独立开关。
        const debug = getFrontendLogPolicy().accept.debug;
        const trackId = rootTrackId;
        if (!trackId) {
            frontendLog("debug", "[PianoRollData] no rootTrackId; skip fetch");
            return null;
        }

        const { w } = viewSizeRef.current;
        const sl = scrollLeftRef.current;
        // 可见窗口的秒范围：`pxPerSec` 是"秒 ↔ 像素"的唯一系数（轴的原生单位就是秒）。
        // 此前绕道 `scrollLeft / pxPerBeat × secPerBeat`，两个量都与 BPM 有关、相乘
        // 才抵消 —— 结果就是"改 BPM 触发整条曲线重取"。
        const pps = Math.max(1e-9, pxPerSecRef.current);
        const startSec = sl / pps;
        const durSec = w / pps;

        const visibleStartSec = startSec;
        const visibleDurSec = Math.max(1e-6, durSec);
        const visibleEndSec = visibleStartSec + visibleDurSec;

        const fpKey = `${trackId}|${editParam}`;
        const cachedFp = paramFramePeriodCache.get(fpKey);
        const pvForFp = paramViewRef.current;
        const pvFp =
            pvForFp && pvForFp.key.startsWith(`${trackId}|${editParam}|`)
                ? pvForFp.framePeriodMs
                : null;
        const fpMs = Number(cachedFp ?? pvFp ?? 5) || 5;

        const paramCoversVisible = (() => {
            const pv = paramViewRef.current;
            if (!pv) return false;
            // Check version to invalidate old cache with wrong coordinate calculations
            if (!pv.key.startsWith(paramWindowScope(trackId, editParam))) return false;
            // 【版本是窗口身份的一部分】键的最后一格是取这份数组时的参数版本。
            // 版本变了 ⇒ 手上这份描述的已经是旧布局（拉伸 / 移动 / 分析回填），
            // 即使窗口逐字相同也必须重取 —— 这正是症状一。
            if (paramWindowEpoch(pv.key) !== paramsEpoch) return false;
            const fp = Math.max(1e-6, pv.framePeriodMs);
            const step = Math.max(1, Math.floor(pv.stride));
            const startSecPv = framesToTime(pv.startFrame, fp);
            const endFramePv = pv.startFrame + (pv.orig.length - 1) * step;
            const endSecPv = framesToTime(endFramePv, fp);
            return startSecPv <= visibleStartSec && endSecPv >= visibleEndSec;
        })();

        // 请求窗口始终覆盖可见区；普通视口保留两侧各一屏余量，宽视口 /
        // 最小缩放时按可见区扩大预算，不再被旧的 200k 帧硬上限截断。
        const mainWindow = resolveParamFetchWindow({
            visibleStartSec,
            visibleEndSec,
            framePeriodMs: fpMs,
        });
        const startFrame = mainWindow.startFrame;
        /*
         * 【frameCount 是**采样点数**，不是基础帧数】后端从 `start_frame` 起每隔
         * `stride` 帧取一个值、返回 `frame_count` 个点。因此要覆盖
         * `mainWindow.frameCount` 个基础帧，请求的点数是 `ceil(frameCount / stride)`。
         * 传基础帧数会让回包跨度变成 stride 倍 —— 曲线整体被拉长，而且没有任何报错。
         */
        const frameCount = mainWindow.requestCount;
        const stride = mainWindow.stride;
        const baseFrameCount = mainWindow.frameCount;
        // Version 3: the key now carries the **parameter revision** as well.
        //
        // 【为什么版本必须进窗口身份】原线（`orig`）是按当前 clip 布局组装出来的，
        // 所以"窗口逐字相同"不等于"数组还是对的"：拉伸一个 item 之后窗口一点没变，
        // 原线却整条变了。旧键只有窗口，于是 `paramCoversVisible` 为真、不取数，
        // 虚线停在旧数组上，直到用户再画一笔（那笔会推进参数版本）才"突然"恢复。
        //
        // 它同时收窄了 `shouldAcceptParamPayload` 的"同窗口空回包"分支：版本变了
        // ⇒ 键变了 ⇒ 空回包是**权威**（清空并标待组装），而不是"暂时还没算完"。
        const paramKey = paramWindowKey({
            trackId,
            param: editParam,
            startFrame,
            frameCount,
            stride,
            paramsEpoch,
        });
        paramWindowJitter.note(trackId + "|" + editParam, { startFrame, frameCount, source });

        // DEBUG: Log data request parameters（复用函数入口已读取的 debug 开关）
        const debugEnabled = debug;

        if (debugEnabled) {
            pianoRollDebug.log("[usePianoRollData] Request params:", {
                trackId,
                editParam,
                visibleStartSec,
                visibleDurSec,
                visibleEndSec,
                startFrame,
                frameCount,
                baseFrameCount,
                stride,
                framePeriodMs: fpMs,
            });
        }

        const secondaryRequests = secondaryParamIds.map((secondaryParam) => {
            const secondaryFpKey = `${trackId}|${secondaryParam}`;
            const secondaryCachedFp = paramFramePeriodCache.get(secondaryFpKey);
            const secondaryFpMs = Number(secondaryCachedFp ?? 5) || 5;
            const secondaryWindow = resolveParamFetchWindow({
                visibleStartSec,
                visibleEndSec,
                framePeriodMs: secondaryFpMs,
            });
            const secondaryStartFrame = secondaryWindow.startFrame;
            const secondaryFrameCount = secondaryWindow.requestCount;
            const secondaryStride = secondaryWindow.stride;
            const secondaryParamKey = paramWindowKey({
                trackId,
                param: secondaryParam,
                startFrame: secondaryStartFrame,
                frameCount: secondaryFrameCount,
                stride: secondaryStride,
                paramsEpoch,
            });
            return {
                secondaryParam,
                secondaryFpKey,
                secondaryFpMs,
                secondaryStartFrame,
                secondaryFrameCount,
                secondaryStride,
                secondaryParamKey,
            };
        });

        const referenceRequests =
            editParam === "pitch"
                ? referenceRootTrackIds
                      .filter(
                          (referenceTrackId) => referenceTrackId && referenceTrackId !== trackId,
                      )
                      .map((referenceTrackId) => {
                          const referenceFpKey = `${referenceTrackId}|pitch`;
                          const referenceCachedFp = paramFramePeriodCache.get(referenceFpKey);
                          const referenceFpMs = Number(referenceCachedFp ?? 5) || 5;
                          const referenceWindow = resolveParamFetchWindow({
                              visibleStartSec,
                              visibleEndSec,
                              framePeriodMs: referenceFpMs,
                          });
                          const referenceStartFrame = referenceWindow.startFrame;
                          const referenceFrameCount = referenceWindow.requestCount;
                          const referenceStride = referenceWindow.stride;
                          const referenceParamKey = paramWindowKey({
                              trackId: referenceTrackId,
                              param: "pitch",
                              startFrame: referenceStartFrame,
                              frameCount: referenceFrameCount,
                              stride: referenceStride,
                              paramsEpoch,
                          });
                          return {
                              referenceTrackId,
                              referenceFpKey,
                              referenceFpMs,
                              referenceStartFrame,
                              referenceFrameCount,
                              referenceStride,
                              referenceParamKey,
                          };
                      })
                : [];

        return {
            debug,
            trackId,
            /** 本次请求要取的参数（响应落地前用来比对"是否已被切换走"）。 */
            param: editParam,
            /** 本次请求的作用域（`轨道|参数`）；换轨后旧回包必须整体丢弃。 */
            scope: `${trackId}|${editParam}`,
            paramCoversVisible,
            paramKey,
            startFrame,
            frameCount,
            baseFrameCount,
            stride,
            fpMs,
            fpKey,
            forceParamFetchToken,
            secondaryRequests,
            referenceRequests,
        };
    }

    /**
     * 把在飞期间被合并掉的窗口变化补成**一次**取数。
     *
     * 【为什么要等一个静默期】合并发生时用户可能还在动：立刻补发只会让新请求
     * 又一次落在"已经过时的窗口"上，并且把刚刚落地的那一份顶掉。等一小段静默
     * （`PARAM_REFETCH_SETTLE_MS`）再按**当下**的窗口补一次，一次手势里的十几次
     * 移动就收敛成一次 IPC。
     *
     * 【为什么必须走最新闭包】发起请求时的 trackId / 视口可能已经变了（切轨 /
     * 缩放），复用旧闭包会把别的轨道的曲线取回来。
     */
    function scheduleTrailingRefetch(): void {
        if (!pendingParamRefetchRef.current) return;
        pendingParamRefetchRef.current = false;
        if (trailingRefetchTimerRef.current !== null) return;
        trailingRefetchTimerRef.current = window.setTimeout(() => {
            trailingRefetchTimerRef.current = null;
            refreshVisibleRef.current();
        }, PARAM_REFETCH_SETTLE_MS);
    }

    async function refreshVisible() {
        const req = computeVisibleRequest("refresh");
        if (!req) return;

        const {
            debug,
            trackId,
            paramCoversVisible,
            paramKey,
            scope,
            startFrame,
            frameCount,
            stride,
            fpMs,
            fpKey,
            forceParamFetchToken: localForceParamFetchToken,
        } = req;

        if (editParam === "pitch" && !pitchEnabled) {
            // Skip pitch fetch when disabled; waveform still updates.
            return;
        }

        const forceParam = localForceParamFetchToken !== lastAppliedForceParamFetchTokenRef.current;
        const shouldFetchParam = !paramCoversVisible || forceParam;

        if (editParam !== "pitch" || req.referenceRequests.length === 0) {
            // 等值短路：空对象每次新建引用会让下游白重绘一帧。
            setReferencePitchViews((prev) => (Object.keys(prev).length === 0 ? prev : {}));
        } else {
            // 同一窗口已经落地过就不重取（见 `referencePitchViewsRef` 说明）。
            const cachedReferences = referencePitchViewsRef.current;
            const pendingReferenceRequests = req.referenceRequests.filter(
                (referenceReq) =>
                    cachedReferences[referenceReq.referenceTrackId]?.key !==
                    referenceReq.referenceParamKey,
            );
            if (pendingReferenceRequests.length > 0) {
                void (async () => {
                    const referenceReqId = ++referenceFetchReqIdRef.current;
                    try {
                        const responses = await Promise.all(
                            pendingReferenceRequests.map(async (referenceReq) => {
                                const res = await paramsApi.getParamFrames(
                                    referenceReq.referenceTrackId,
                                    "pitch",
                                    referenceReq.referenceStartFrame,
                                    referenceReq.referenceFrameCount,
                                    referenceReq.referenceStride,
                                );
                                if (!res?.ok) return null;
                                const payload = res as ParamFramesPayload;
                                const fpRes =
                                    Number(payload.frame_period_ms ?? referenceReq.referenceFpMs) ||
                                    referenceReq.referenceFpMs;
                                paramFramePeriodCache.set(referenceReq.referenceFpKey, fpRes);
                                return [
                                    referenceReq.referenceTrackId,
                                    {
                                        key: referenceReq.referenceParamKey,
                                        framePeriodMs: fpRes,
                                        startFrame:
                                            Number(
                                                payload.start_frame ??
                                                    referenceReq.referenceStartFrame,
                                            ) || referenceReq.referenceStartFrame,
                                        stride: referenceReq.referenceStride,
                                        referenceKind: payload.reference_kind ?? "source_curve",
                                        orig: (payload.orig ?? []).map((v) => Number(v) || 0),
                                        edit: (payload.edit ?? []).map((v) => Number(v) || 0),
                                    } as ParamViewSegment,
                                ] as const;
                            }),
                        );
                        if (referenceFetchReqIdRef.current !== referenceReqId) return;
                        // 参数 / 轨道已被切换：这份参考音高属于上一个画面，丢弃。
                        if (req.param !== currentParamRef.current) return;
                        if (scope !== currentScopeRef.current) return;
                        setReferencePitchViews((prev) => {
                            const next = { ...prev };
                            for (const referenceReq of pendingReferenceRequests) {
                                delete next[referenceReq.referenceTrackId];
                            }
                            for (const entry of responses) {
                                if (!entry) continue;
                                next[entry[0]] = entry[1];
                            }
                            return next;
                        });
                        invalidate();
                    } catch {
                        // ignore
                    }
                })();
            }
        }

        // 副参数异步加载（独立请求，不影响主参数刷新逻辑）。
        void (async () => {
            if (req.secondaryRequests.length === 0) return;
            // 同一窗口已经落地过就不重取（见 `secondaryParamViewsRef` 说明）。
            const cachedSecondary = secondaryParamViewsRef.current;
            const pendingSecondaryRequests = req.secondaryRequests.filter(
                (secondaryReq) =>
                    cachedSecondary[secondaryReq.secondaryParam]?.key !==
                    secondaryReq.secondaryParamKey,
            );
            if (pendingSecondaryRequests.length === 0) return;
            const secReqId = ++secondaryFetchReqIdRef.current;
            try {
                const responses = await Promise.all(
                    pendingSecondaryRequests.map(async (secondaryReq) => {
                        const secondaryPitchEnabled =
                            secondaryReq.secondaryParam !== "pitch" ||
                            pitchEnabled ||
                            editParam === "pitch";
                        if (!secondaryPitchEnabled && secondaryReq.secondaryParam === "pitch") {
                            return null;
                        }
                        const res = await paramsApi.getParamFrames(
                            req.trackId,
                            secondaryReq.secondaryParam,
                            secondaryReq.secondaryStartFrame,
                            secondaryReq.secondaryFrameCount,
                            secondaryReq.secondaryStride,
                        );
                        if (!res?.ok) return null;
                        const payload = res as ParamFramesPayload;
                        const fpRes =
                            Number(payload.frame_period_ms ?? secondaryReq.secondaryFpMs) ||
                            secondaryReq.secondaryFpMs;
                        paramFramePeriodCache.set(secondaryReq.secondaryFpKey, fpRes);
                        return [
                            secondaryReq.secondaryParam,
                            {
                                key: secondaryReq.secondaryParamKey,
                                framePeriodMs: fpRes,
                                startFrame:
                                    Number(
                                        payload.start_frame ?? secondaryReq.secondaryStartFrame,
                                    ) || secondaryReq.secondaryStartFrame,
                                stride: secondaryReq.secondaryStride,
                                referenceKind: payload.reference_kind ?? "source_curve",
                                orig: (payload.orig ?? []).map((v) => Number(v) || 0),
                                edit: (payload.edit ?? []).map((v) => Number(v) || 0),
                            } as ParamViewSegment,
                        ] as const;
                    }),
                );
                if (secondaryFetchReqIdRef.current !== secReqId) return;
                // 参数 / 轨道已被切换：副参数叠加同样属于上一个画面，丢弃
                // （否则它会以旧参数的值、新参数的值域画出来）。
                if (req.param !== currentParamRef.current) return;
                if (scope !== currentScopeRef.current) return;
                setSecondaryParamViews((prev) => {
                    const next = { ...prev };
                    for (const secondaryReq of pendingSecondaryRequests) {
                        delete next[secondaryReq.secondaryParam];
                    }
                    for (const entry of responses) {
                        if (!entry) continue;
                        next[entry[0]] = entry[1];
                    }
                    return next;
                });
                invalidate();
            } catch {
                // ignore
            }
        })();

        if (shouldFetchParam) {
            void (async () => {
                /*
                 * 【同一作用域只允许一个在途请求】
                 *
                 * 强制刷新跳过 75 ms 去抖，因此连续手势里会一步一步地打出去；而回包
                 * 只认最后一个（`fetchReqIdRef` 仲裁），于是前面那些请求不但白烧，
                 * 还会**把在飞的那一份作废**：手势期间没有任何一份能落地，曲线停在
                 * 旧窗口上不动，状态栏跟着闪「加载中」。合并成一次尾随补取之后，
                 * 一次手势只多花一个静默期（`PARAM_REFETCH_SETTLE_MS`）。
                 */
                if (
                    !shouldIssueParamRequest({
                        requestedScope: scope,
                        inFlightScope: inFlightParamScopeRef.current.has(scope) ? scope : null,
                    })
                ) {
                    pendingParamRefetchRef.current = true;
                    return;
                }
                /*
                 * 【请求号只在**真的发出**时前进】它是回包的仲裁身份：在它之后发出的
                 * 请求才允许作废这一次。合并掉的刷新没有发出任何东西，若也在这里
                 * 前进，就会把在飞的那一份作废 —— 这正是"手势期间曲线永远不更新"
                 * 的成因（每一步都换窗口 ⇒ 每一步都作废）。
                 */
                const reqId = ++fetchReqIdRef.current;
                // 读数：同一窗口被反复**发出**时留下一条（见 `noteRepeatedFetch`）。
                noteRepeatedFetch(paramKey);
                inFlightParamScopeRef.current.set(scope, paramKey);
                // 复用外层已读取的 debug 开关，避免每次取数都同步访问 localStorage
                const debugEnabled = debug;
                // 状态栏只关心"画布上有没有东西"（见 `scopeHasLandedCurve`）。
                const coldLoad = !scopeHasLandedCurve(trackId, editParam);
                if (coldLoad) beginLoading();
                try {
                    if (debugEnabled) {
                        pianoRollDebug.log("[usePianoRollData] Fetching param frames:", {
                            trackId,
                            editParam,
                            startFrame,
                            frameCount,
                            stride,
                            startTimeSec: framesToTime(startFrame, fpMs),
                            endTimeSec: framesToTime(startFrame + frameCount - 1, fpMs),
                        });
                    }

                    /*
                     * 归因标记：缩放到最小时这次请求会拉回上万帧的曲线，
                     * 反序列化与解码都在主线程上 —— 卡顿探针要能指到它。
                     */
                    markUiAction("pianoroll.fetch");
                    /*
                     * 阶段归因：请求本身在 IPC 上，但**反序列化与解码**在回来的
                     * 那一刻落到主线程上 —— 缩放到最小时是上万帧。两个阶段分开标，
                     * 才能区分「后端慢」与「前端卡」。
                     */
                    markStage("pianoroll.fetch");
                    const res = await paramsApi.getParamFrames(
                        trackId,
                        editParam,
                        startFrame,
                        frameCount,
                        stride,
                        true,
                        // dyn 的「未画」位图随同一路取数返回（与 refreshNow 同口径，
                        // 见 ParamViewSegment 的字段说明）；非 dyn 显式不请求。
                        isDynParam(editParam),
                    );
                    if (fetchReqIdRef.current !== reqId) return;
                    // 【参数切换的兜底】请求 id 只拦得住"被新请求取代"的响应；参数
                    // 切换后新请求还没发出（去抖窗口）时，旧参数的响应仍是最新的那
                    // 一个 —— 若放它落地，清空过的 state 会被旧曲线重新填满，闪动
                    // 依旧。因此这里再比一次参数。
                    if (req.param !== currentParamRef.current) return;
                    if (scope !== currentScopeRef.current) return;
                    if (!res?.ok) {
                        if (debug) {
                            frontendLog("debug", "[PianoRollData] paramFrames not ok", {
                                trackId,
                                editParam,
                                paramKey,
                                startFrame,
                                frameCount,
                                stride,
                                res,
                            });
                        }
                        return;
                    }

                    markStage("pianoroll.assemble");
                    const payload = res as ParamFramesPayload;
                    if (!acceptAuthorityRevision(payload, reqId)) return;
                    if (!acceptParamPayload(payload, paramKey)) {
                        lastAppliedForceParamFetchTokenRef.current = localForceParamFetchToken;
                        return;
                    }

                    if (editParam === "pitch") {
                        const userModified = payload.pitch_edit_user_modified;
                        setPitchEditUserModified(
                            typeof userModified === "boolean" ? userModified : null,
                        );

                        const backendAvail = payload.pitch_edit_backend_available;
                        setPitchEditBackendAvailable(
                            typeof backendAvail === "boolean" ? backendAvail : null,
                        );
                    }
                    const fpRes = Number(payload.frame_period_ms ?? fpMs) || fpMs;
                    paramFramePeriodCache.set(fpKey, fpRes);

                    const receivedStartFrame =
                        Number(payload.start_frame ?? startFrame) || startFrame;
                    const receivedOrigLen = (payload.orig ?? []).length;
                    const receivedEditLen = (payload.edit ?? []).length;

                    if (debugEnabled) {
                        pianoRollDebug.log("[usePianoRollData] Received param data:", {
                            trackId,
                            editParam,
                            requestedStartFrame: startFrame,
                            requestedFrameCount: frameCount,
                            receivedStartFrame,
                            receivedOrigLen,
                            receivedEditLen,
                            framePeriodMs: fpRes,
                            receivedStartSec: framesToTime(receivedStartFrame, fpRes),
                            receivedEndSec: framesToTime(
                                receivedStartFrame + receivedEditLen - 1,
                                fpRes,
                            ),
                            receivedDurSec: framesToTime(receivedEditLen - 1, fpRes),
                        });
                    }

                    setParamView({
                        key: paramKey,
                        framePeriodMs: fpRes,
                        startFrame: receivedStartFrame,
                        stride,
                        referenceKind: payload.reference_kind ?? "source_curve",
                        // 【这份原线是不是当前布局的那一份】`true` 时它来自上一份
                        // 布局（组装还没跑完），绘制侧按"待组装"降透明度显示 ——
                        // 用户因此能一眼分出"线是旧的"与"线是新的"。
                        analysisPending: payload.analysis_pending === true,
                        // 三态是"属于哪份布局"的**结论**，绘制侧优先用它（见
                        // `resolveOrigState`）：Stale 降透明度照画、Absent 画空。
                        origState: payload.orig_state,
                        orig: (payload.orig ?? []).map((v) => Number(v) || 0),
                        edit: (payload.edit ?? []).map((v) => Number(v) || 0),
                        edited: payload.edited ?? [],
                        // dyn 的「未画」位图随同一路取数返回（见 ParamViewSegment
                        // 的字段说明）；非 dyn 显式不携带。与 refreshNow 同口径 ——
                        // 本函数是主取数路径（挂载 / 去抖滚动缩放 / 编辑后重取），
                        // 缺了它选区提交取数会把「沿用原声」物化成显式基线。
                        editSentinel: isDynParam(editParam)
                            ? (payload.edit_sentinel ?? undefined)
                            : undefined,
                    });
                    authorityAppliedRequestSeqRef.current = reqId;
                    publishAuthoritySnapshot(payload, reqId);
                    lastAppliedForceParamFetchTokenRef.current = localForceParamFetchToken;
                    invalidate();

                    if (Math.abs(fpRes - fpMs) > 1e-3) {
                        const retryKey = `${fpKey}|${fpMs}`;
                        if (!fpRetryRef.current.has(retryKey)) {
                            fpRetryRef.current.add(retryKey);
                            void Promise.resolve().then(() => refreshVisibleRef.current());
                        }
                    }
                } catch {
                    // ignore
                } finally {
                    if (inFlightParamScopeRef.current.get(scope) === paramKey) {
                        inFlightParamScopeRef.current.delete(scope);
                    }
                    if (coldLoad) endLoading();
                    scheduleTrailingRefetch();
                }
            })();
        }
    }

    // 尾随补取 / 重试一律读最新闭包（见 `refreshVisibleRef` 的说明）。
    refreshVisibleRef.current = refreshVisible;

    async function refreshNow() {
        const req = computeVisibleRequest("refresh-now");
        if (!req) return;

        const { debug, trackId, paramKey, scope, startFrame, frameCount, stride, fpMs, fpKey } =
            req;

        setIsRefreshing(true);
        const reqId = ++fetchReqIdRef.current;
        const referenceReqId = ++referenceFetchReqIdRef.current;
        const shouldFetchParam = !(editParam === "pitch" && !pitchEnabled);
        /*
         * 显式刷新（编辑提交 / 撤销 / 分析回填）**接管**这个作用域的在飞槽位。
         *
         * 它本来就该压过手势驱动的那一份（请求号在这里前进 ⇒ 旧回包作废是**正确**
         * 的：那份数据描述的是编辑之前的曲线）。占住槽位是为了反过来保护自己：
         * 否则紧接着的一次视口刷新会再前进请求号，把这份**权威**回包也作废 ——
         * 用户看到的就是"提交之后曲线没变，再动一下才变"。
         */
        if (shouldFetchParam) inFlightParamScopeRef.current.set(scope, paramKey);
        // 状态栏只关心"画布上有没有东西"（见 `scopeHasLandedCurve`）。
        const coldLoad = !scopeHasLandedCurve(trackId, editParam);
        if (coldLoad) beginLoading();
        try {
            const [paramRes, secondaryResults, referenceResults] = await Promise.all([
                shouldFetchParam
                    ? paramsApi.getParamFrames(
                          trackId,
                          editParam,
                          startFrame,
                          frameCount,
                          stride,
                          true,
                          isDynParam(editParam),
                      )
                    : Promise.resolve(null),
                Promise.all(
                    req.secondaryRequests.map(async (secondaryReq) => {
                        const secondaryPitchEnabled =
                            secondaryReq.secondaryParam !== "pitch" ||
                            pitchEnabled ||
                            editParam === "pitch";
                        if (!secondaryPitchEnabled && secondaryReq.secondaryParam === "pitch") {
                            return null;
                        }
                        const res = await paramsApi.getParamFrames(
                            trackId,
                            secondaryReq.secondaryParam,
                            secondaryReq.secondaryStartFrame,
                            secondaryReq.secondaryFrameCount,
                            // 必须用**本请求自己的步长**：主参数与副参数的帧周期可能
                            // 不同（各自缓存），用主 stride 采样却按副 stride 记账
                            // 会把回包跨度整体缩放成另一段时间。
                            secondaryReq.secondaryStride,
                        );
                        if (!res?.ok) return null;
                        const secPayload = res as ParamFramesPayload;
                        const secFpRes =
                            Number(secPayload.frame_period_ms ?? secondaryReq.secondaryFpMs) ||
                            secondaryReq.secondaryFpMs;
                        paramFramePeriodCache.set(secondaryReq.secondaryFpKey, secFpRes);
                        return [
                            secondaryReq.secondaryParam,
                            {
                                key: secondaryReq.secondaryParamKey,
                                framePeriodMs: secFpRes,
                                startFrame:
                                    Number(
                                        secPayload.start_frame ?? secondaryReq.secondaryStartFrame,
                                    ) || secondaryReq.secondaryStartFrame,
                                stride: secondaryReq.secondaryStride,
                                referenceKind: secPayload.reference_kind ?? "source_curve",
                                orig: (secPayload.orig ?? []).map((v) => Number(v) || 0),
                                edit: (secPayload.edit ?? []).map((v) => Number(v) || 0),
                            } as ParamViewSegment,
                        ] as const;
                    }),
                ),
                editParam === "pitch"
                    ? Promise.all(
                          req.referenceRequests.map(async (referenceReq) => {
                              const res = await paramsApi.getParamFrames(
                                  referenceReq.referenceTrackId,
                                  "pitch",
                                  referenceReq.referenceStartFrame,
                                  referenceReq.referenceFrameCount,
                                  // 参考轨的帧周期独立（见 `referenceFpMs`），
                                  // 用主 stride 请求会取错跨度。
                                  referenceReq.referenceStride,
                              );
                              if (!res?.ok) return null;
                              const payload = res as ParamFramesPayload;
                              const fpRes =
                                  Number(payload.frame_period_ms ?? referenceReq.referenceFpMs) ||
                                  referenceReq.referenceFpMs;
                              paramFramePeriodCache.set(referenceReq.referenceFpKey, fpRes);
                              return [
                                  referenceReq.referenceTrackId,
                                  {
                                      key: referenceReq.referenceParamKey,
                                      framePeriodMs: fpRes,
                                      startFrame:
                                          Number(
                                              payload.start_frame ??
                                                  referenceReq.referenceStartFrame,
                                          ) || referenceReq.referenceStartFrame,
                                      stride: referenceReq.referenceStride,
                                      referenceKind: payload.reference_kind ?? "source_curve",
                                      orig: (payload.orig ?? []).map((v) => Number(v) || 0),
                                      edit: (payload.edit ?? []).map((v) => Number(v) || 0),
                                  } as ParamViewSegment,
                              ] as const;
                          }),
                      )
                    : Promise.resolve([]),
            ]);

            if (fetchReqIdRef.current !== reqId) return;
            // 参数 / 轨道已被切换：这份曲线属于上一个画面，不得落进 state
            // （同 refreshVisible）。
            if (req.param !== currentParamRef.current) return;
            if (scope !== currentScopeRef.current) return;

            if (shouldFetchParam && paramRes?.ok) {
                const payload = paramRes as ParamFramesPayload;
                if (!acceptAuthorityRevision(payload, reqId)) return;
                if (!acceptParamPayload(payload, paramKey)) return;

                if (editParam === "pitch") {
                    const userModified = payload.pitch_edit_user_modified;
                    setPitchEditUserModified(
                        typeof userModified === "boolean" ? userModified : null,
                    );

                    const backendAvail = payload.pitch_edit_backend_available;
                    setPitchEditBackendAvailable(
                        typeof backendAvail === "boolean" ? backendAvail : null,
                    );
                }
                const fpRes = Number(payload.frame_period_ms ?? fpMs) || fpMs;
                paramFramePeriodCache.set(fpKey, fpRes);
                setParamView({
                    key: paramKey,
                    framePeriodMs: fpRes,
                    startFrame: Number(payload.start_frame ?? startFrame) || startFrame,
                    stride,
                    referenceKind: payload.reference_kind ?? "source_curve",
                    // 见上一条：`true` = 原线来自上一份布局，按"待组装"样式画。
                    analysisPending: payload.analysis_pending === true,
                    origState: payload.orig_state,
                    orig: (payload.orig ?? []).map((v) => Number(v) || 0),
                    edit: (payload.edit ?? []).map((v) => Number(v) || 0),
                    edited: payload.edited ?? [],
                    // dyn 的「未画」位图随同一路取数返回（见 ParamViewSegment
                    // 的字段说明）；非 dyn 显式不携带。
                    editSentinel: isDynParam(editParam)
                        ? (payload.edit_sentinel ?? undefined)
                        : undefined,
                });
                authorityAppliedRequestSeqRef.current = reqId;
                publishAuthoritySnapshot(payload, reqId);

                if (Math.abs(fpRes - fpMs) > 1e-3) {
                    const retryKey = `${fpKey}|${fpMs}`;
                    if (!fpRetryRef.current.has(retryKey)) {
                        fpRetryRef.current.add(retryKey);
                        void Promise.resolve().then(() => refreshNowRef.current());
                    }
                }
            } else if (shouldFetchParam && debug) {
                frontendLog("debug", "[PianoRollData] refreshNow paramFrames not ok", {
                    trackId,
                    editParam,
                    paramKey,
                    paramRes,
                });
            }

            setSecondaryParamViews((prev) => {
                const next = { ...prev };
                for (const secondaryReq of req.secondaryRequests) {
                    delete next[secondaryReq.secondaryParam];
                }
                for (const entry of secondaryResults) {
                    if (!entry) continue;
                    next[entry[0]] = entry[1];
                }
                return next;
            });
            if (referenceFetchReqIdRef.current === referenceReqId) {
                const nextReferenceViews: Record<string, ParamViewSegment> = {};
                for (const entry of referenceResults) {
                    if (!entry) continue;
                    nextReferenceViews[entry[0]] = entry[1];
                }
                setReferencePitchViews(nextReferenceViews);
            }
        } catch {
            // 传输层失败（invoke 拒绝）：保留旧数据静默降级，与 refreshVisible
            // 的取数分支同一处理。本函数多为 fire-and-forget 调用，不接住会把
            // 拒绝漏成 unhandledrejection。
        } finally {
            if (shouldFetchParam && inFlightParamScopeRef.current.get(scope) === paramKey) {
                inFlightParamScopeRef.current.delete(scope);
            }
            setIsRefreshing(false);
            if (coldLoad) endLoading();
            scheduleTrailingRefetch();
            invalidate();
        }
    }

    refreshNowRef.current = refreshNow;

    async function refreshSecondaryNow() {
        const req = computeVisibleRequest("refresh-secondary");
        if (!req) return;

        if (req.secondaryRequests.length === 0) {
            setSecondaryParamViews({});
        }

        const secReqId = ++secondaryFetchReqIdRef.current;
        const referenceReqId = ++referenceFetchReqIdRef.current;
        // 状态栏只关心"画布上有没有东西"（见 `scopeHasLandedCurve`）。
        const coldLoad = !scopeHasLandedCurve(req.trackId, editParam);
        if (coldLoad) beginLoading();
        try {
            const [responses, referenceResponses] = await Promise.all([
                Promise.all(
                    req.secondaryRequests.map(async (secondaryReq) => {
                        const secondaryPitchEnabled =
                            secondaryReq.secondaryParam !== "pitch" ||
                            pitchEnabled ||
                            editParam === "pitch";
                        if (!secondaryPitchEnabled && secondaryReq.secondaryParam === "pitch") {
                            return null;
                        }
                        const res = await paramsApi.getParamFrames(
                            req.trackId,
                            secondaryReq.secondaryParam,
                            secondaryReq.secondaryStartFrame,
                            secondaryReq.secondaryFrameCount,
                            // 每个副参数用自己的步长（见 `refreshNow` 同处说明）。
                            secondaryReq.secondaryStride,
                            true,
                            isDynParam(secondaryReq.secondaryParam),
                        );
                        if (!res?.ok) return null;

                        const payload = res as ParamFramesPayload;
                        const fpRes =
                            Number(payload.frame_period_ms ?? secondaryReq.secondaryFpMs) ||
                            secondaryReq.secondaryFpMs;
                        paramFramePeriodCache.set(secondaryReq.secondaryFpKey, fpRes);
                        return [
                            secondaryReq.secondaryParam,
                            {
                                key: secondaryReq.secondaryParamKey,
                                framePeriodMs: fpRes,
                                startFrame:
                                    Number(
                                        payload.start_frame ?? secondaryReq.secondaryStartFrame,
                                    ) || secondaryReq.secondaryStartFrame,
                                stride: secondaryReq.secondaryStride,
                                referenceKind: payload.reference_kind ?? "source_curve",
                                orig: (payload.orig ?? []).map((v) => Number(v) || 0),
                                edit: (payload.edit ?? []).map((v) => Number(v) || 0),
                                edited: payload.edited ?? [],
                                editSentinel: isDynParam(secondaryReq.secondaryParam)
                                    ? (payload.edit_sentinel ?? undefined)
                                    : undefined,
                            } as ParamViewSegment,
                        ] as const;
                    }),
                ),
                editParam === "pitch"
                    ? Promise.all(
                          req.referenceRequests.map(async (referenceReq) => {
                              const res = await paramsApi.getParamFrames(
                                  referenceReq.referenceTrackId,
                                  "pitch",
                                  referenceReq.referenceStartFrame,
                                  referenceReq.referenceFrameCount,
                                  referenceReq.referenceStride,
                              );
                              if (!res?.ok) return null;
                              const payload = res as ParamFramesPayload;
                              const fpRes =
                                  Number(payload.frame_period_ms ?? referenceReq.referenceFpMs) ||
                                  referenceReq.referenceFpMs;
                              paramFramePeriodCache.set(referenceReq.referenceFpKey, fpRes);
                              return [
                                  referenceReq.referenceTrackId,
                                  {
                                      key: referenceReq.referenceParamKey,
                                      framePeriodMs: fpRes,
                                      startFrame:
                                          Number(
                                              payload.start_frame ??
                                                  referenceReq.referenceStartFrame,
                                          ) || referenceReq.referenceStartFrame,
                                      stride: referenceReq.referenceStride,
                                      referenceKind: payload.reference_kind ?? "source_curve",
                                      orig: (payload.orig ?? []).map((v) => Number(v) || 0),
                                      edit: (payload.edit ?? []).map((v) => Number(v) || 0),
                                  } as ParamViewSegment,
                              ] as const;
                          }),
                      )
                    : Promise.resolve([]),
            ]);
            // 轨道 / 参数已切换：这份副参数与参考曲线属于上一个画面，整体丢弃。
            if (req.param !== currentParamRef.current) return;
            if (req.scope !== currentScopeRef.current) return;
            if (secondaryFetchReqIdRef.current === secReqId) {
                setSecondaryParamViews((prev) => {
                    const next = { ...prev };
                    for (const secondaryReq of req.secondaryRequests) {
                        delete next[secondaryReq.secondaryParam];
                    }
                    for (const entry of responses) {
                        if (!entry) continue;
                        next[entry[0]] = entry[1];
                    }
                    return next;
                });
            }
            if (referenceFetchReqIdRef.current === referenceReqId) {
                const nextReferenceViews: Record<string, ParamViewSegment> = {};
                for (const entry of referenceResponses) {
                    if (!entry) continue;
                    nextReferenceViews[entry[0]] = entry[1];
                }
                setReferencePitchViews(nextReferenceViews);
            }
            invalidate();
        } catch {
            // 传输层失败：保留旧数据静默降级（与 refreshNow / refreshVisible 同一
            // 处理；fire-and-forget 调用下不接住就是 unhandledrejection）。
        } finally {
            if (coldLoad) endLoading();
        }
    }

    // ── 视口真值驱动的取数（不是 256 px 的量化 state）───────────────────────
    //
    // 【为什么需要第二条触发源】上面那条 effect 依赖 React 的 `scrollLeft`，而它只是
    // 内核真值**每 256 px 一次**的量化提交（`SCROLL_COMMIT_STEP_PX`）。滚动热路径上逐帧
    // 可信的是 `pianoRollViewportBus`。只靠量化 state，"视口已滚出取数窗口"这件事要等到
    // 下一个台阶才被发现 —— 那一段时间里曲线上就是一段空白（绘制的兜底见
    // `extendCurveViewToViewport`，它只救得了被笔画覆盖的那一段，普通滚动救不了）。
    //
    // 【为什么用 ref 转发】`computeVisibleRequest` / `refreshVisible` 都是本次渲染的函数，
    // 直接写进依赖会让订阅在滚动期每帧重建 —— 那是把一个逐帧回调变成一次 React effect
    // 调度。ref 保持订阅稳定，内容每渲染刷新。
    const viewportFetchRef = useRef<(() => void) | null>(null);
    const lastViewportRequestRef = useRef<string | null>(null);
    useEffect(() => {
        viewportFetchRef.current = () => {
            const request = computeVisibleRequest("viewport");
            if (!request || request.paramCoversVisible) return;
            // 【必须去重】总线是同步逐帧派发的；按 `paramKey`（窗口的身份）记住"上一次
            // 请求的就是这一段"，否则同一窗口会在 60 Hz 下打出几十次 IPC。
            if (lastViewportRequestRef.current === request.paramKey) return;
            lastViewportRequestRef.current = request.paramKey;
            void refreshVisible();
        };
    });
    useEffect(() => {
        const unsubscribe = pianoRollViewportBus.subscribe(() => {
            viewportFetchRef.current?.();
        });
        return unsubscribe;
    }, []);
    useEffect(() => {
        if (!rootTrackId) return;

        if (fetchDebounceRef.current != null) {
            window.clearTimeout(fetchDebounceRef.current);
            fetchDebounceRef.current = null;
        }

        // 【参数 / 轨道切换不走去抖】去抖是为滚动、缩放这类**连续输入**准备的；
        // 切换参数是离散动作，吃 75ms 去抖只会白白拉长"标尺已换、曲线未到"的空窗
        // （旧实现里那段时间还显示着旧参数的曲线）。切换时立即取数，把空窗压到
        // 一个 IPC 往返（约一帧）。
        const fetchScope = `${rootTrackId}|${editParam}`;
        if (lastFetchScopeRef.current !== fetchScope) {
            lastFetchScopeRef.current = fetchScope;
            void refreshVisible();
            return;
        }
        /*
         * 【块提交刚落地必须立即取数】预览已经等到权威、下一步就要撤下，若还要等
         * 75ms 去抖，那 75ms 里屏幕上只能画旧曲线 —— 正是「先回弹」的最后一段。
         * `forceParamFetchToken` 只在编辑提交 / 分析回填时前进，是离散事件。
         */
        if (lastAppliedForceParamFetchTokenRef.current !== forceParamFetchToken) {
            void refreshVisible();
            return;
        }
        // 【覆盖不足必须立即取数，不能等 75ms 去抖】自动滚动在高缩放 / 宽视口下
        // 会持续提交 scrollLeft（每 256px 一次）；若每次都重置去抖计时器，取数可能
        // 永远不发出，后段曲线就一直缺失。computeVisibleRequest 读的是内核真值
        // scrollLeftRef.current，不是量化后的 scrollLeft state。
        const immediate = computeVisibleRequest("immediate");
        if (immediate && !immediate.paramCoversVisible) {
            void refreshVisible();
            return;
        }
        fetchDebounceRef.current = window.setTimeout(() => {
            fetchDebounceRef.current = null;
            void refreshVisible();
        }, 75);

        return () => {
            if (fetchDebounceRef.current != null) {
                window.clearTimeout(fetchDebounceRef.current);
                fetchDebounceRef.current = null;
            }
        };
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [
        rootTrackId,
        selectedTrackId,
        editParam,
        secondaryParamIds,
        referenceRootTrackIds,
        pitchEnabled,
        scrollLeft,
        pxPerSec,
        viewWidth,
        refreshToken,
        forceParamFetchToken,
    ]);

    /**
     * 由外部（PianoRollPanel）在 pointer-up 时调用，通知 live 编辑已经结束。
     *
     * 【为什么还要主动刷一次】笔画期间**不再推迟任何取数**（覆盖层按绝对帧投影，
     * 换窗口无害 —— 见 strokeBuffer），但落笔那一刻屏幕上的曲线仍必须回到后端的
     * 真实状态：提交是异步的，而取数有 75ms 去抖，松手时可能还挂着一个未落地的
     * 请求。这里强制取一次，把"松手 → 曲线稳定"压到一个 IPC 往返。
     */
    function notifyLiveEditEnded() {
        lastCommitWatermarkRef.current = fetchReqIdRef.current;
        setForceParamFetchToken((x) => x + 1);
        setRefreshToken((x) => x + 1);
    }

    // 引用必须跨渲染稳定：它被下游 commitStroke / onCanvasPointerDown 等
    // 长依赖数组的 useCallback 链消费，内联箭头函数会让整条 memo 体系
    // 每次渲染都失效重建。
    const bumpRefreshToken = useCallback(() => {
        lastCommitWatermarkRef.current = fetchReqIdRef.current;
        setRefreshToken((x) => x + 1);
        // Also bump forceParamFetchToken so refreshVisible() bypasses the
        // "paramCoversVisible" cache check and actually re-fetches data
        // from the backend after edit operations.
        setForceParamFetchToken((x) => x + 1);
    }, []);

    const getAuthorityWatermark = useCallback(
        () => ({
            issuedRequestSeq: fetchReqIdRef.current,
            appliedRequestSeq: authorityAppliedRequestSeqRef.current,
        }),
        [],
    );

    return {
        paramView,
        authoritySnapshot,
        getAuthorityWatermark,
        setParamView,
        secondaryParamViews,
        referencePitchViews,
        bumpRefreshToken,
        refreshNow,
        refreshSecondaryNow,
        notifyLiveEditEnded,
        isRefreshing,
        isLoading,
        pitchEditUserModified,
        pitchEditBackendAvailable,
        refreshToken,
    };
}
