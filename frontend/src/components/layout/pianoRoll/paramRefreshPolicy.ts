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
 * 同一窗口的请求**已经在飞**时，不得再发一次。
 *
 * 【为什么去重是独立的第二道闸】节流只能把速率压到 8 Hz，而一次宽窗口的
 * `get_param_frames` 往返在真机上可能超过 125 ms —— 8 Hz 仍然会把请求叠起来。
 * 叠起来的代价是双份的：后端现算两遍曲线，前端把两份结果都反序列化、只采纳最后
 * 一份（`fetchReqIdRef` 仲裁）。因此「在飞就不再发」与节流缺一不可。
 *
 * @param args.requestedKey 本次要取的窗口身份（`paramKey`）。
 * @param args.inFlightKey 已在飞的窗口身份；`null` = 没有在飞。
 */
export function shouldIssueParamRequest(args: {
    readonly requestedKey: string;
    readonly inFlightKey: string | null;
}): boolean {
    if (args.inFlightKey === null) return true;
    return args.inFlightKey !== args.requestedKey;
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
