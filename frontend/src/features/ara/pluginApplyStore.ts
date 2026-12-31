/**
 * 插件宿主「自动应用」状态的模块级 store。
 *
 * 【为什么不是组件里的 useState】这段状态显示在**状态栏**里，而状态栏属于
 * `AppInner` —— 把 250 ms 轮询的 setState 放进去，等于每 250 ms 重渲染整棵
 * 应用树（时间轴、参数编辑器、全部面板）。抽成外部 store 后，重渲染被限制在
 * 订阅它的那一个状态片上，与 `ParamDataLoadingChip` / `AppStatusProgressChips`
 * 是同一取舍。
 *
 * 【为什么状态是"快照对象"而不是散装 getter】`useSyncExternalStore` 靠引用相等
 * 判断"变了没有"，因此 `publish` 会在内容相同时**保留旧引用** —— 250 ms 一次的
 * 轮询里绝大多数回调其实什么都没变，不比较就等于每 250 ms 白重渲染一次。
 */
import { useSyncExternalStore } from "react";

import { listen } from "../../services/hostEvents";
import { invoke, invokeErrorCode, invokeErrorKind } from "../../services/invoke";

/** 后端 `plugin_get_apply_state` / `plugin_apply_state` 事件的负载。 */
export interface PluginApplyState {
    generation: number;
    applied_generation: number;
    pending: boolean;
    host_version?: number;
    connected: boolean;
    ready?: boolean;
    error: string | null;
    /**
     * 后端是否真的在跑一次渲染（派生状态，不是事件）。
     *
     * 【为什么需要它】"渲染中"此前完全由 `playback_rendering_state` 事件流驱动，
     * 而该事件用 `try_send`（队列满即丢）—— 丢一个 `active:false` 就会让状态栏片
     * **永久亮着**。轮询快照每 250 ms 重读一次，是这条 UI 状态的自愈来源。
     */
    rendering_active?: boolean;
    /**
     * 本次渲染的进度（0..1）；`null` / 缺省 = 没有可报告的进度。
     *
     * 【为什么放在快照里】进度此前只走 `playback_rendering_state` 事件，而该事件
     * 队列满即丢 —— 丢一次就再也看不到百分比。250 ms 轮询把进度一起带回来，
     * 状态栏因此能从"渲染中"自愈到"渲染中 42%"。
     */
    render_progress?: number | null;
    /**
     * 这一轮作业的票据（后端 `render_pass`）。
     *
     * 【为什么需要它】进度的高水位（`renderProgressRef`）只在"没有任何渲染在活跃"时清零。
     * 而一次被取消的作业留下的 60% 会挡住下一个作业的 0~59% —— 用户看到的就是
     * "卡在某个百分比不动"或"一直 100%"。票据一变就说明是**新的一轮**，高水位必须
     * 跟着清零。它与事件里的 `pass` 是同一个数，两条通道因此不会各说一套。
     */
    render_pass?: number;
    /**
     * 作业阶段：`preparing` / `synthesizing` / `publishing`（`null` = 没有阶段）。
     *
     * 【为什么百分比要跟着它】`publishing` 意味着"混音算完了、还在发布"：此时报
     * 100% 就是一句会停留上百毫秒的假话（用户报障："一直 100%"）。只有
     * `synthesizing` 才有真实百分比。
     */
    render_stage?: "preparing" | "synthesizing" | "publishing" | null;
    /**
     * 宿主是否旁通了本 FX（三态；`null` = 没有文档，例如 Capture）。
     *
     * 【为什么要显示出来】`bypassed` 时插件**故意**不渲染（宿主不会来取输出）。
     * 不说出来，用户看到的是"编辑之后什么都没发生"，与"卡住了"无法区分。
     */
    host_bypass?: "active" | "bypassed" | "unknown" | null;
    /**
     * 「你听到的是不是旧版本」（后端 `render_audible_stale`）。
     *
     * 【为什么与 `rendering_active` 分开】后者回答「后台在忙吗」，用户问的是「我听到的
     * 是不是旧的」。一次**刷新**（旧快照仍可服务）在听感上什么都没发生 —— 把它显示成
     * 「渲染中」就是把「后台在忙」说成「你听到的是错的」。状态栏那片读这一个。
     */
    render_audible_stale?: boolean;
    /**
     * 后端是否在等**音高分析**。
     *
     * 【为什么必须与 `pending` 分开】分析是这条链路上**唯一会持续很久**的一步
     * （几分钟素材的神经分析本来就慢），而它此前被 `pending` 一句话盖住 ——
     * 用户无法区分"卡住了"与"在正常跑"。状态栏据此分成"在分析 / 在合成 / 在应用"。
     */
    analysis_pending?: boolean;
    /**
     * 状态栏**唯一**该读的字段：你听到的是不是当前编辑。
     *
     * 【为什么它取代了 `pending` 与 `rendering_active`】两者回答的都是"后台在忙吗"，
     * 而用户问的是"我听到的对不对"。旧实现把「内务工作」（素材物化、后台快照刷新）
     * 也算进 `pending`，于是播放一开始就弹「正在自动应用…」—— 而用户此刻什么都没改。
     * 那句文案名不副实，而且它出现得太频繁，用户学会了忽略它；等到真的需要它的时候
     * （编辑后长时间不生效）也就看不见了。
     *
     * 四态：`preparing`（还没有可服务的输出）/ `stale`（听到的是旧版本）/
     * `awaiting-analysis`（在等分析）/ `current`（就是当前编辑）。
     */
    audible_state?: "preparing" | "stale" | "awaiting-analysis" | "current";
    /**
     * 本实例的运行形态（`"capture"` / `"ara"`）。
     *
     * 【为什么不能只读 bootstrap 的 `hostKind`】bootstrap 是窗口创建那一刻算的，而形态
     * 判定要等 `setActive` 之后 5 秒宽限期才落定 —— 那时读到的永远是 `ara_only`。
     * 状态快照每 250ms 轮询一次，是不依赖时序的那条通道。
     */
    mode?: "capture" | "ara";
    /**
     * 后端"状态还没算出来"（缓存尚未发布）。
     *
     * 【为什么它是独立一位而不是错误】`plugin_get_apply_state` 现在读的是 actor 在
     * 每次命令收尾写入的**叶子缓存**（见后端 `EditorSession::apply_state` 的说明）。
     * 会话刚插上、还没有任何命令跑过时缓存是空的 —— 那不是故障，只是"还没轮到算"。
     * 把它答成 Err，状态栏就会画一条红条（"尚未应用：BackendInvokeError: ..."），
     * 而用户什么都没做错。
     *
     * 【读者怎么用它】当 transient：保持轮询、不写 `failure`、不显示重载按钮。
     */
    busy?: boolean;
}

export interface PluginApplySnapshot {
    /** 宿主自报的状态；首次轮询回来之前是 `null`。 */
    state: PluginApplyState | null;
    /** **通信**失败的原因（与宿主自报的 `state.error` 分开：那是宿主侧的诊断）。 */
    failure: string;
    /** `plugin_refresh` 正在进行。 */
    reloading: boolean;
    /**
     * 编辑会话已**永久**结束（后端回执分类为 `terminal`）。
     *
     * 【为什么需要它】后端在文档/组件关闭后会把同一个终态错误答给每一次轮询 ——
     * 实测在 Cubase 上一个终态错误被答了 19,056 次、日志轮转文件合计约 32 MB。
     * 轮询必须据此**停止**，而不是无限重试。
     */
    sessionEnded: boolean;
    /**
     * 终态的**协议码**（`services/sessionGate.ts` 的 `ERROR_CODE`）；未终结时为 `null`。
     *
     * 【为什么需要它】`sessionEnded` 只说"永久结束了"，说不出是**哪一种**结束：
     * "编辑文档已关闭"关窗重开有用，"宿主从未把本插件接入 ARA"关窗重开无用。状态栏
     * 要按码给不同的指引，而按错误文本分支是被明令禁止的（见 `pluginHost.ts`）。
     */
    sessionCode: number | null;
}

const EMPTY: PluginApplySnapshot = {
    state: null,
    failure: "",
    reloading: false,
    sessionEnded: false,
    sessionCode: null,
};

/**
 * 正常轮询间隔。
 *
 * 【为什么从 250 ms 提到 500 ms】这条通道是**自愈兜底**，不是变更通知：真正的变化由
 * `plugin_apply_state` 事件推过来（同一份载荷、同一条提交路径）。而 250 ms 的轮询在
 * 空闲时仍要把整份状态搬一遍 —— 现场 60 秒 1.16 MB（约 19 KB/s），5 小时的会话是
 * 350 MB 的 JSON，而其中几乎每一个字节都与上一次相同。
 *
 * 【为什么 500 ms 仍然够】事件通道丢一条的代价是「读数晚半秒」，而它是一条可见的
 * 进度读数，不是控制回路。真要更实时的地方走的是事件，不走这条。
 */
const BASE_POLL_MS = 500;
/** 暂时性失败后的退避上限。 */
const MAX_POLL_MS = 30_000;

let snapshot: PluginApplySnapshot = EMPTY;
const listeners = new Set<() => void>();

function sameState(a: PluginApplyState | null, b: PluginApplyState | null): boolean {
    if (a === b) return true;
    if (!a || !b) return false;
    return (
        a.generation === b.generation &&
        a.applied_generation === b.applied_generation &&
        a.pending === b.pending &&
        a.host_version === b.host_version &&
        a.connected === b.connected &&
        a.ready === b.ready &&
        a.rendering_active === b.rendering_active &&
        a.render_progress === b.render_progress &&
        a.render_pass === b.render_pass &&
        a.render_stage === b.render_stage &&
        a.host_bypass === b.host_bypass &&
        a.render_audible_stale === b.render_audible_stale &&
        a.analysis_pending === b.analysis_pending &&
        // 【为什么必须在比较表里】`publish` 在"内容相同"时保留旧引用，订阅者因此
        // 不会重渲染。漏掉一个字段 ⇒ 它的每一次变化都被判成"没变" ⇒ 界面停在旧读数
        // （`mode` 此前正是这样漏掉的，见 2026-11-11 全仓审查 Q9）。
        a.audible_state === b.audible_state &&
        a.error === b.error &&
        a.busy === b.busy &&
        a.mode === b.mode
    );
}

function publish(next: PluginApplySnapshot): void {
    if (
        sameState(snapshot.state, next.state) &&
        snapshot.failure === next.failure &&
        snapshot.reloading === next.reloading &&
        snapshot.sessionEnded === next.sessionEnded &&
        snapshot.sessionCode === next.sessionCode
    ) {
        // 内容没变就保留旧引用：订阅者不该因为"又轮询了一次"而重渲染。
        return;
    }
    snapshot = next;
    for (const listener of listeners) listener();
}

export function subscribePluginApply(listener: () => void): () => void {
    listeners.add(listener);
    return () => listeners.delete(listener);
}

export function getPluginApplySnapshot(): PluginApplySnapshot {
    return snapshot;
}

/** React subscription for callers that need the live plug-in mode. */
export function usePluginApplySnapshot(): PluginApplySnapshot {
    return useSyncExternalStore(
        subscribePluginApply,
        getPluginApplySnapshot,
        getPluginApplySnapshot,
    );
}

/** 仅供测试重置模块级状态。 */
export function resetPluginApplyStoreForTests(): void {
    snapshot = EMPTY;
    listeners.clear();
}

/**
 * 开始轮询宿主状态；返回停止函数。
 *
 * `refreshTimeline` 由调用方注入（store 不持有 dispatch）：宿主版本前进或
 * 尚未就绪时，本地时间轴需要重取一次。
 *
 * 【保留的两处既有语义，别顺手简化】
 * - `timelineInFlight` 重入保护：宿主版本连续前进时不能并发重取时间轴；
 * - 重取失败**不推进** `lastHostVersion`，于是下一次轮询会重试。
 *
 * 【为什么失败要退避、终态要停止】原实现每 250 ms 无条件重试，且不区分失败种类。
 * 当后端已把会话终结（文档/组件关闭）时，这就是**永远**失败的 4 次/秒 —— 实测把
 * 一个终态错误放大成 19,056 条日志。现在：终态**停止轮询**，暂时性失败指数退避
 * （250ms → 2s → 8s，上限 30s），成功一次即复位。
 */
export function startPluginApplyPolling(refreshTimeline: () => Promise<unknown>): () => void {
    let disposed = false;
    let inFlight = false;
    let lastHostVersion: number | undefined;
    // 上一次观察到的就绪位：用来识别"从未就绪 → 就绪"这一次跳变。
    let lastReady: boolean | undefined;
    let timelineInFlight = false;
    let timer: number | undefined;
    let backoffMs = BASE_POLL_MS;

    async function updateTimeline(): Promise<boolean> {
        if (disposed || timelineInFlight) return false;
        timelineInFlight = true;
        try {
            await refreshTimeline();
            return true;
        } catch {
            return false;
        } finally {
            timelineInFlight = false;
        }
    }

    // 【同一版重复投递只取一次】`plugin_host_changed` 的负载带着这一条通知的
    // `version`（= `host_version`）。出站桥已经把**同一批**里的重复合并掉了，但跨批
    // 仍会收到同一个版本两次：多个等待者共用一次提交、事件通道与 250 ms 轮询各自到达、
    // 以及"通知 → 重取 → 重取推动上游 → 再通知"这个环。同一个版本对应同一份时间线，
    // 再取一次只是又造一棵同样大小的对象图，而 Chromium 的 GC 追不上它们 —— 页面堆
    // 在两次 GC 之间冲到 1.3 GB 就是这么来的。
    //
    // 【判据是版本，不是"第几条事件"】`lastHostVersion` 是**已取到**的那一版的高水位，
    // 所以 `announced <= lastHostVersion` 与"这一版我们已经有了"等价；`lastEventVersion`
    // 补的是另一条缝：取回成功但快照里还没有 `host_version`（首次轮询尚未回来）时，
    // 高水位推不动，而这一批数据其实已经取到了。
    let lastEventVersion: number | undefined;
    //
    // 【事件路径必须同步 `lastHostVersion`】否则紧接着的 250 ms 轮询会认为"版本变了"，
    // 再取一次整份时间线 —— 一次宿主写入于是产生**两次**全量往返。
    //
    // 【为什么取完成时刻的版本号而不是回调入口的】事件到达时 `snapshot.state` 可能还是
    // 上一份；等取回完成再读，读到的一定是"这次刷新对应的那一版"。
    const hostSubscription = listen<{ version?: number }>("plugin_host_changed", (event) => {
        const announced = event.payload?.version;
        if (
            announced !== undefined &&
            (announced === lastEventVersion ||
                (lastHostVersion !== undefined && announced <= lastHostVersion))
        ) {
            return;
        }
        void updateTimeline().then((ok) => {
            if (!ok) return;
            if (announced !== undefined) lastEventVersion = announced;
            const version = snapshot.state?.host_version;
            if (version !== undefined) lastHostVersion = version;
        });
    });
    const stateSubscription = listen<PluginApplyState>("plugin_apply_state", (event) => {
        if (!disposed) publish({ ...snapshot, state: event.payload });
    });

    /** 安排下一次轮询。`delayMs` 为 undefined 表示"停止"（终态或已 dispose）。 */
    function schedule(delayMs: number | undefined): void {
        if (disposed || delayMs === undefined) return;
        timer = window.setTimeout(() => void poll(), delayMs);
    }

    async function poll(): Promise<void> {
        if (inFlight || disposed) return;
        inFlight = true;
        try {
            const current = await invoke<PluginApplyState>("plugin_get_apply_state");
            if (disposed) return;
            backoffMs = BASE_POLL_MS;
            publish({
                ...snapshot,
                state: current,
                failure: "",
                sessionEnded: false,
                sessionCode: null,
            });
            // 【只在**版本前进**或**从未就绪 → 就绪**时重取整份时间线】
            //
            // 旧条件是 `!current.ready || 版本变了`，于是"尚未就绪"的整个期间每 250 ms
            // 都无条件重取一次整份时间线 —— 而它永不退避（退避只在 poll 自己抛错时生效，
            // 而 poll 是成功的）。重开工程、后台恢复这类"就绪前要等几秒"的场景，因此
            // 每秒推 4 份整图。
            //
            // 就绪状态的那一次跳变仍然要取：宿主可能什么都没改，只是终于把音频交付齐了。
            const justBecameReady = current.ready && lastReady === false;
            // 【busy 时必须跳过版本比较】降级载荷的 `host_version` 是 0，而真实值
            // 可能是 7 —— 直接比较会让"缓存还没算出来"的每一拍都被判成"宿主版本变了"，
            // 于是每 250 ms 重取一次整份时间线（一棵新的对象图），直到缓存就绪为止。
            if (!current.busy && (current.host_version !== lastHostVersion || justBecameReady)) {
                if (await updateTimeline()) lastHostVersion = current.host_version;
            }
            // 【busy 的 `ready=false` 不是"从就绪退回"】把它写进 lastReady 会让下一次
            // 真读数看起来像"从未就绪 → 就绪"，多触发一次整份时间线重取。
            if (!current.busy) lastReady = current.ready;
            schedule(BASE_POLL_MS);
        } catch (error) {
            if (disposed) return;
            const kind = invokeErrorKind(error);
            if (kind === "terminal") {
                // 会话已永久结束：停止轮询，如实显示，不再制造 IPC 与日志。
                publish({
                    ...snapshot,
                    failure: String(error),
                    sessionEnded: true,
                    sessionCode: invokeErrorCode(error),
                });
                schedule(undefined);
                return;
            }
            publish({ ...snapshot, failure: String(error) });
            schedule(backoffMs);
            backoffMs = Math.min(backoffMs * 4, MAX_POLL_MS);
        } finally {
            inFlight = false;
        }
    }

    void poll();
    return () => {
        disposed = true;
        if (timer !== undefined) window.clearTimeout(timer);
        void stateSubscription.then((off) => off()).catch(() => undefined);
        void hostSubscription.then((off) => off()).catch(() => undefined);
    };
}

/**
 * 重新载入宿主。
 *
 * `force = false` 时**不**在这里做确认：是否需要确认取决于宿主的 `pending`
 * 状态，那是 UI 的判断（见 `PluginApplyStatus`）。
 */
export async function reloadPluginHost(
    force: boolean,
    refreshTimeline: () => Promise<unknown>,
): Promise<void> {
    publish({ ...snapshot, reloading: true });
    try {
        await invoke("plugin_refresh", force);
        await refreshTimeline();
        const state = await invoke<PluginApplyState>("plugin_get_apply_state");
        publish({
            ...snapshot,
            state,
            failure: "",
            reloading: false,
            sessionEnded: false,
            sessionCode: null,
        });
    } catch (error) {
        // 终态失败同样要如实记下：用户主动点"重新载入"却撞上会话已结束，
        // 界面必须说明原因，而不是只把按钮转一圈又回到原样。
        publish({
            ...snapshot,
            failure: String(error),
            reloading: false,
            sessionEnded: invokeErrorKind(error) === "terminal",
            sessionCode: invokeErrorCode(error),
        });
    }
}

/** Test-only: publish a host-mode snapshot without invoking the backend. */
export function publishPluginApplyStateForTests(state: PluginApplyState | null): void {
    publish({ ...snapshot, state });
}
