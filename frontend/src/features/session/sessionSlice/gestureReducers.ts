// 手势会话的 slice reducer（`beginGesture` / `endGesture`）。
//
// 与 `beginInteraction` / `endInteraction` 的分工：
// - `beginInteraction` 是**时间线内核**的交互锁（原有语义不变），它同时入账手势会话；
// - `beginGesture` 是**任何画布**都能用的手势会话（参数编辑器用它，且不占交互锁）；
// - 两者共用同一个 `_gestureDepth`，因此嵌套/重叠时只有最后一个结束时才落地快照。
//
// 【为什么落地放在 reducer 里而不是 thunk 里】推迟的快照是 store 里的数据，
// 只有 reducer 能保证「取出 + 清空 + 应用」是一个不可分割的步骤。放到 thunk
// 里就要先读再写，中间夹一次 React 渲染就可能读到已被替换的旧值。

import type { PayloadAction } from "@reduxjs/toolkit";
import {
    abortGestureSession,
    beginGestureSession,
    endGestureSession,
    readPayloadRevision,
    type DeferredSnapshot,
    type GestureKind,
} from "../gestureSession";
import { emitEditTelemetry } from "../editTelemetry";
import { applyTimelineState } from "./helpersTimeline";
import type { SessionState } from "./types";

/** 手势会话开始。 */
export function beginGestureReducer(
    state: SessionState,
    action: PayloadAction<{ kind?: GestureKind } | undefined>,
) {
    beginGestureSession(state, action.payload ?? undefined, state.timelineRevision);
}

/**
 * 落地一份被推迟的快照（手势结束时的唯一出口）。
 *
 * 【为什么只落地「更新」的那一份】手势结束时后端必然还会回一份**提交后**的
 * 权威快照；被推迟的那份通常已经被它取代。无条件落地会让界面先退回手势中
 * 间态、再被提交回包纠正一次 —— 那正是用户描述的「回弹」。
 */
export function flushDeferredSnapshot(state: SessionState, deferred: DeferredSnapshot) {
    const revision = deferred.revision ?? readPayloadRevision(deferred.payload);
    if (revision != null && revision <= state.timelineRevision) return;
    // 【为什么必须在这里吞异常】这个函数在 `endGestureReducer` / `endInteraction`
    // 的 Immer `produce` 内部被调用。任何抛出的异常都会让**整份草稿作废** ——
    // 包括刚刚那一句 `_gestureDepth -= 1`。于是会话永久停在深度 1、所有快照被
    // 无限推迟、时间轴再也不更新：用户看到的是"程序死了"，而不是一次报错。
    // 丢掉一份推迟的快照是可接受的损失（新的权威快照马上会来）；丢掉会话不是。
    try {
        applyTimelineState(state, deferred.payload, { force: true });
    } catch (error) {
        emitEditTelemetry("warn", "snapshot.flush-failed", {
            message: error instanceof Error ? error.message : String(error),
        });
    }
}

/**
 * 手势会话结束：深度归零时把推迟的快照落地一次。
 *
 * 【顺序不能换】先 `endGestureSession`（深度归零、拿到快照），**再**尝试落地。
 * 反过来写的话，落地抛异常会让深度减一那一步一起作废 —— 那正是"永久卡死"的成因。
 */
export function endGestureReducer(state: SessionState) {
    const deferred = endGestureSession(state);
    if (!deferred) return;
    flushDeferredSnapshot(state, deferred);
}

/**
 * 显式中止一次手势会话（窗口失焦 / 页面隐藏 / `pointercancel`）。
 *
 * 与超时共用同一条收尾路径。丢弃被推迟的快照 —— 它描述的是用户没做完的那个状态，
 * 而中止的语义就是"这次手势不算数"。
 */
export function abortGestureReducer(
    state: SessionState,
    action: PayloadAction<{ reason: string } | undefined>,
) {
    const result = abortGestureSession(state, action.payload?.reason ?? "aborted");
    if (!result.expired) return;
    emitEditTelemetry("warn", "gesture.aborted", {
        kind: result.kind ?? "none",
        droppedDeferred: result.droppedDeferred,
        reason: action.payload?.reason ?? "aborted",
    });
}
