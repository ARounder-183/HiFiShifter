// 手势会话：把「用户正按着手指」这件事变成 Redux 里可被 reducer 看见的状态。
//
// 【为什么必须进 store】回包乱序仲裁发生在 reducer 里（`applyTimelineState`），
// 而「现在是不是正拖着一个 Clip」这件事此前只存在于 React 组件的 ref 里。
// 于是 reducer 只能靠 `_interactionLockCount` 猜，而那个计数器在参数编辑器、
// 在触摸平移、在「按下但还没位移」的窗口里都是 0 —— 迟到的旧快照照样能盖掉
// 正在进行的编辑，用户看到的就是「拖着拖着弹回去了」。
//
// 本模块是**纯逻辑**（不 import store / 不 import React），因此三条规则可以被
// 单测钉死：
//   1. 深度 0 → 1 时记录基线版本号；
//   2. 会话期间到达的快照**不落地**，只保留最新一份（按 revision 比较）；
//   3. 深度 1 → 0 时把那份交回去，由调用方决定是否落地。
//
// 【为什么是「推迟」而不是「过滤冲突实体」】时间线的波纹编辑没有局部性：
// 右缘一拖，后续所有 Clip 全部平移。按实体做 diff 既算不对也说不清，
// 而「整份推迟到手势结束」是唯一既简单又正确的做法 —— 而且手势结束时后端
// 必然还会再回一份提交后的快照，被推迟的那份通常已经被它取代。

/** 手势种类。只用于日志与诊断，不参与仲裁判定。 */
export type GestureKind =
    | "clip-move"
    | "clip-trim"
    | "fade"
    | "param-paint"
    | "param-block"
    | "param-selection"
    | "seek"
    | "pan"
    | "interaction";

/** 被推迟的快照：版本号 + 载荷本体。 */
export interface DeferredSnapshot {
    /** 载荷自带的版本号；旧后端不带时为 `null`。 */
    revision: number | null;
    /**
     * 载荷本体。
     *
     * 【为什么是 `unknown` 而不是 `TimelineState`】推迟的载荷来自**任意**回包，
     * 而其中至少有一种（批量 clip 补丁的回执）并不是全量时间线。用 `TimelineState`
     * 标注它，等于让类型系统替运行期撒谎 —— 事故正是从这里开始的。
     */
    payload: unknown;
}

/**
 * 手势会话的**硬超时**（毫秒）。
 *
 * 【为什么必须有】深度只能靠一次**成功执行完**的 reducer 递减。任何一次抛异常
 * 都会把它永久留在 1，而"永远为 1"= 所有后端快照被无限推迟 = 时间轴冻死。
 * 30s 覆盖任何正常手势（最长的参数绘制也在个位数秒）；超时后强制归零，
 * 丢掉被推迟的那一份（此刻正有新载荷在落地，它已被取代），并记一条 warn。
 */
export const GESTURE_MAX_MS = 30_000;

/** 手势会话需要的状态切片（结构化子集，便于用普通对象单测）。 */
export interface GestureSessionState {
    _gestureDepth: number;
    _gestureKind: GestureKind | null;
    /** 会话开始时的 `timelineRevision`（诊断用，不参与仲裁）。 */
    _gestureBaseRevision: number;
    _deferredSnapshot: DeferredSnapshot | null;
    /** 会话开启的墙钟时刻（ms）；0 = 当前没有会话。看门狗据此判超时。 */
    _gestureOpenedAtMs: number;
    /** 上一次会话是被谁中止的（`null` = 正常结束）。诊断用。 */
    _gestureAbortReason: string | null;
}

/** 读出载荷版本号；缺失 / 非法一律视为「旧后端」。 */
export function readPayloadRevision(payload: unknown): number | null {
    const raw = (payload as { revision?: unknown } | null | undefined)?.revision;
    if (typeof raw === "number" && Number.isFinite(raw)) return raw;
    // 后端用 u64：超过 2^53 会以字符串形式到达（serde_json 的默认行为）。
    // 这里不需要精确值，只需要单调比较，所以按 Number 解析即可。
    if (typeof raw === "string" && raw.length > 0) {
        const parsed = Number(raw);
        if (Number.isFinite(parsed)) return parsed;
    }
    return null;
}

/** 是否处于手势会话中。 */
export function isGestureActive(state: Pick<GestureSessionState, "_gestureDepth">): boolean {
    return (Number(state._gestureDepth) || 0) > 0;
}

/**
 * 开始一次手势（可嵌套）。
 *
 * @param currentRevision 调用瞬间的 `timelineRevision`，仅用于诊断。
 */
export function beginGestureSession(
    state: GestureSessionState,
    input: { kind?: GestureKind } | undefined,
    currentRevision: number,
): void {
    const depth = Math.max(0, Number(state._gestureDepth) || 0);
    state._gestureDepth = depth + 1;
    if (depth === 0) {
        state._gestureKind = input?.kind ?? "interaction";
        state._gestureBaseRevision = Number(currentRevision) || 0;
        state._gestureOpenedAtMs = Date.now();
        state._gestureAbortReason = null;
    } else if (input?.kind) {
        // 嵌套手势（例如拖拽中途又按下一根手指）：保留**最早**的种类，
        // 它才是这次连续交互的语义归属。
        state._gestureKind = state._gestureKind ?? input.kind;
    }
}

/**
 * 结束一次手势（可嵌套）。
 *
 * @returns 深度归零时应当落地的快照（可能为 `null`）。
 */
export function endGestureSession(state: GestureSessionState): DeferredSnapshot | null {
    const depth = Math.max(0, Number(state._gestureDepth) || 0);
    if (depth === 0) {
        // 没有开会就收会（丢包重放 / 异常路径）：无害，但要清掉可能的残留，
        // 否则一个永远落不了地的快照会一直挂在 store 里。
        state._deferredSnapshot = null;
        return null;
    }
    state._gestureDepth = depth - 1;
    if (state._gestureDepth > 0) return null;
    state._gestureKind = null;
    state._gestureOpenedAtMs = 0;
    const deferred = state._deferredSnapshot;
    state._deferredSnapshot = null;
    return deferred;
}

/** 看门狗的判定结果。 */
export interface GestureExpiry {
    /** 是否真的中止了一个超时会话。 */
    expired: boolean;
    /** 被中止的会话种类（诊断用）。 */
    kind: GestureKind | null;
    /** 是否连带丢下了一份被推迟的快照。 */
    droppedDeferred: boolean;
}

const NO_EXPIRY: GestureExpiry = { expired: false, kind: null, droppedDeferred: false };

/**
 * 会话自愈①：超时强制归零。
 *
 * 【为什么丢弃被推迟的快照而不是落地它】调用点（`applyTimelineState`）正要落地
 * 一份**更新**的载荷；被推迟的那份一定更旧。落地它只会让界面先退回中间态、
 * 再被新载荷纠正一次 —— 那正是用户描述的"回弹"。
 */
export function expireStaleGesture(
    state: GestureSessionState,
    nowMs: number = Date.now(),
): GestureExpiry {
    const depth = Math.max(0, Number(state._gestureDepth) || 0);
    if (depth === 0) return NO_EXPIRY;
    const openedAt = Number(state._gestureOpenedAtMs) || 0;
    // 没有时间戳（旧状态 / 单测直接构造的对象）不做超时判定：宁可不管，
    // 也不要凭一个默认值把正常手势掐断。
    if (openedAt <= 0) return NO_EXPIRY;
    if (nowMs - openedAt < GESTURE_MAX_MS) return NO_EXPIRY;
    return forceEndGesture(state, "watchdog-timeout");
}

/**
 * 会话自愈②：显式中止（窗口失焦 / 页面隐藏 / `pointercancel`）。
 *
 * 与超时共用同一条收尾路径：深度归零、丢掉推迟项、记下原因。
 */
export function abortGestureSession(state: GestureSessionState, reason: string): GestureExpiry {
    const depth = Math.max(0, Number(state._gestureDepth) || 0);
    if (depth === 0) return NO_EXPIRY;
    return forceEndGesture(state, reason);
}

function forceEndGesture(state: GestureSessionState, reason: string): GestureExpiry {
    const kind = state._gestureKind ?? null;
    const droppedDeferred = state._deferredSnapshot != null;
    state._gestureDepth = 0;
    state._gestureKind = null;
    state._gestureOpenedAtMs = 0;
    state._deferredSnapshot = null;
    state._gestureAbortReason = reason;
    return { expired: true, kind, droppedDeferred };
}

/**
 * 会话期间收到一份快照：只保留「最新」的一份。
 *
 * @returns 是否真的替换掉了原有的推迟项（供埋点统计）。
 */
export function deferSnapshot(state: GestureSessionState, next: DeferredSnapshot): boolean {
    const current = state._deferredSnapshot;
    if (current) {
        if (current.revision != null) {
            // 手上那份带版本号：只有**严格更新**的才替换。
            // 一份没有版本号的载荷（旧后端 / 合成载荷）绝不能把它挤掉 ——
            // 「缺版本」不等于「版本 0」，那会让旧快照赢过新快照。
            if (next.revision == null) return false;
            if (next.revision <= current.revision) return false;
        }
        // 手上那份没有版本号时无法比较：保留**后到**的那份。
        // 这与旧行为（后者覆盖前者）一致，不会更差。
    }
    state._deferredSnapshot = next;
    return true;
}

/**
 * 判断一份带版本号的快照是否比手上那份**更旧**（应当丢弃）。
 *
 * 无版本号时返回 `false` —— 交给调用方走兼容分支。
 */
export function isStaleSnapshot(revision: number | null, currentRevision: number): boolean {
    if (revision == null) return false;
    const current = Number(currentRevision);
    if (!Number.isFinite(current)) return false;
    return revision < current;
}
