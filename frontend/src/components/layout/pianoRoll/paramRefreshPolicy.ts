// 参数刷新显示策略：同一作用域内刷新时保留已提交曲线，只有切作用域才清窗。
/**
 * 强制重新取数不等于必须先清空画面。
 *
 * 时间线刷新（Clip 编辑 / 撤销 / 分析回填）会让 `paramsEpoch` 前进，但参数窗口的
 * 作用域（root + param）没有变化。此时清空 `paramView` 会让曲线消失到下一次
 * IPC 回包；参数块也会因此失去采样值。保留旧曲线，等新数据原子替换即可。
 */
export function shouldClearParamRefresh(scopeChanged: boolean): boolean {
    return scopeChanged;
}

/**
 * 强制刷新（`paramsEpoch` 前进）的最小间隔（毫秒）。
 *
 * 【为什么必须节流 —— 这是现场 3~5 fps 的直接原因】`paramsEpoch` 由**任何**时间线
 * 更新递增（十余处），而 Slip / 拉伸 / 交叉淡化这类手势会在**每一帧**提交一次。
 * 于是 `usePianoRollData` 的 `[paramsEpoch]` effect 曾经逐帧
 * `setForceParamFetchToken(x => x + 1)`，而强制刷新会**跳过 75 ms 去抖**并
 * **无视「已覆盖可见区」**，直接发一次最多 60 000 个采样点的
 * `get_param_frames`（返回值随后还要 `.map()` 两遍并整体重建 GL 几何）。
 *
 * 现场日志里这一条是可直接读出来的：同一 `paramKey` 每秒 6 次
 * （`ui.fetch.repeat`）、后端每秒 4~14 次 `get_param_frames`。面板因此被压到
 * 3~5 fps —— 而 3~5 fps 的手势本身就离「窗口无响应」只差一次更慢的帧。
 *
 * 取 120 ms（≈8 Hz）的理由：单次离散编辑（提交 / 撤销 / 分析回填）距上一次刷新
 * 通常远超过这个间隔，因此**手感上仍然是立即刷新**；只有连续手势会被合并。
 */
export const FORCED_PARAM_REFRESH_MIN_INTERVAL_MS = 120;

/**
 * 参数窗口键的格式代次。
 *
 * 【为什么必须是一个有名字的常量】键既是**缓存身份**（`paramCoversVisible`）又是
 * **回包仲裁身份**（`shouldAcceptParamPayload`）。两处必须认同一个格式，否则"窗口
 * 一样但版本不同"会被当成"同一个窗口"——那正是症状一。
 *
 * v2 → v3：键尾追加**参数版本**（`params_revision`）。
 */
export const PARAM_WINDOW_KEY_VERSION = "v3";

/**
 * 参数窗口的**身份**：`窗口 + 参数版本`。
 *
 * 【为什么版本必须进身份】原线（`orig`）是按**当前 clip 布局**组装出来的，所以
 * "窗口逐字相同"不等于"数组还是对的"：拉伸一个 item 之后窗口一点没变，原线却
 * 整条变了。旧键只有窗口 ⇒ `paramCoversVisible` 为真 ⇒ 不取数 ⇒ 虚线停在旧数组上，
 * 直到用户再画一笔（那笔会推进参数版本）才"突然"恢复。
 *
 * 它同时收窄了 `shouldAcceptParamPayload` 的"同窗口空回包"分支：版本变了 ⇒ 键变了
 * ⇒ 空回包是**权威**（清空并标"待组装"），而不是"暂时还没算完"。
 */
export function paramWindowKey(args: {
    readonly trackId: string;
    readonly param: string;
    readonly startFrame: number;
    readonly frameCount: number;
    readonly stride: number;
    readonly paramsEpoch: number;
}): string {
    return [
        PARAM_WINDOW_KEY_VERSION,
        args.trackId,
        args.param,
        args.startFrame,
        args.frameCount,
        args.stride,
        args.paramsEpoch,
    ].join("|");
}

/** 某个 `轨道|参数` 的键前缀（判"这份视图还是不是同一轨同一参数"）。 */
export function paramWindowScope(trackId: string, param: string): string {
    return `${PARAM_WINDOW_KEY_VERSION}|${trackId}|${param}|`;
}

/**
 * 视图键里的参数版本；`null` = 这个键不是本代格式（旧缓存 / 合成载荷）。
 *
 * 【为什么读最后一格】版本是键的**尾**字段，于是"取版本"与"比身份"用的是同一份
 * 字符串，不需要第二份结构去描述窗口。
 */
export function paramWindowEpoch(key: string): number | null {
    if (!key.startsWith(`${PARAM_WINDOW_KEY_VERSION}|`)) return null;
    const tail = key.slice(key.lastIndexOf("|") + 1);
    const epoch = Number(tail);
    return Number.isFinite(epoch) ? epoch : null;
}

/**
 * 这一次强制刷新是否可以**立刻**发出（否则应合并成一次尾随刷新）。
 *
 * @param args.nowMs 当前时刻（`Date.now()`）。
 * @param args.lastStartedAtMs 上一次强制刷新的时刻；0 / 非有限值 = 从未刷新过。
 * @param args.minIntervalMs 间隔下限；非法值回退 {@link FORCED_PARAM_REFRESH_MIN_INTERVAL_MS}。
 */
export function shouldStartForcedParamRefresh(args: {
    readonly nowMs: number;
    readonly lastStartedAtMs: number;
    readonly minIntervalMs?: number;
}): boolean {
    const min =
        Number.isFinite(args.minIntervalMs) && (args.minIntervalMs as number) >= 0
            ? (args.minIntervalMs as number)
            : FORCED_PARAM_REFRESH_MIN_INTERVAL_MS;
    if (!Number.isFinite(args.lastStartedAtMs) || args.lastStartedAtMs <= 0) return true;
    if (!Number.isFinite(args.nowMs)) return true;
    return args.nowMs - args.lastStartedAtMs >= min;
}

/**
 * 尾随补取的**静默期**（毫秒）。
 *
 * 【为什么合并掉的窗口变化要等一下】在飞期间用户可能又移动了十几次视口。每一次
 * 都值得记下来，但**不值得各发一次**：回包落地时窗口早已不是那一个了。等一小段
 * 静默再按**当下**的窗口补一次，一次手势里的十几次移动就收敛成一次 IPC。
 *
 * 取 80 ms 的理由：它比一帧（16 ms）长，足以吃掉连续手势；又比人能察觉的
 * "松手到画面更新"（约 100 ms）短，停下来时不会有可见的延迟。
 */
export const PARAM_REFETCH_SETTLE_MS = 80;

/**
 * 这一次取数是否可以**立刻发出**。
 *
 * 【为什么闸门按「作用域」而不是按「窗口」】窗口（缩放 / 滚动 / 帧周期修正）
 * 不是新事实，只是同一个问题的更新版本：在飞的那一份回包**仍然有效**（它描述
 * 的是同一轨同一参数），落地后再按最新窗口补一次即可。若按窗口判，手势里每一步
 * 都会再发一次，而新请求会让在飞的那一份作废（`fetchReqIdRef` 仲裁）——
 * 于是**没有任何一份能落地**：曲线停在旧窗口上不动，同时后端被一串互相作废的
 * 请求打满。现场读数正是"同一 `paramKey` 每秒 6 次"（`ui.fetch.repeat`）。
 *
 * 换作用域（切轨 / 切参数）是**新事实**，必须立刻发：那一段旧回包已经无意义，
 * 让它挡住新作用域只会把"切轨后空白"拉长一个往返。
 *
 * @param args.requestedScope 本次要取的作用域（`轨道|参数`）。
 * @param args.inFlightScope 该作用域是否已有在途请求（有则传作用域本身）。
 */
export function shouldIssueParamRequest(args: {
    readonly requestedScope: string;
    readonly inFlightScope: string | null;
}): boolean {
    if (args.inFlightScope === null) return true;
    return args.inFlightScope !== args.requestedScope;
}

/**
 * Same-window empty responses are usually a transient refresh; keep the last
 * visible curve. A different window's empty response is authoritative and must
 * replace the old window, otherwise scrolling to an empty region leaves the
 * previous curve painted on the new coordinates.
 */
export function shouldAcceptParamPayload(args: {
    readonly hasValues: boolean;
    readonly requestedKey: string;
    readonly previousKey: string | null;
    readonly previousHasValues: boolean;
}): boolean {
    if (args.hasValues) return true;
    if (!args.previousHasValues || args.previousKey === null) return true;
    return args.previousKey !== args.requestedKey;
}
