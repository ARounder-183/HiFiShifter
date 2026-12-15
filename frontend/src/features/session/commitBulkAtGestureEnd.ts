/**
 * 手势提交的「结算」：批量写回必须当场落地并验证时间线版本已推进。
 *
 * 【为什么不能只看 dispatch 成功】`setClipsStateBulkRemote` 的 fulfilled 走
 * `applyTimelineState`，而手势锁还在时（`endKernelGestureInteraction` 在 finally 里）
 * 不带 force 的回包会被 `deferSnapshot`。于是 await 返回时 `sessionRef.current` 还是
 * 预览态，`applyAutoCrossfade` 拿旧几何/旧 auto 值算出空更新；随后锁释放把推迟的
 * 旧快照落地，自动淡化回退。
 *
 * 这里统一做两件事：
 *   1. 强制 `settlesGesture: true`（reducer 用 `force: true` 当场应用提交后快照）；
 *   2. await unwrap 后核对 store 的 `timelineRevision` 已达到回包 revision，否则抛
 *      `gesture snapshot not settled` —— 不允许「看起来成功」。
 */
import { store } from "../../app/store";
import type { AppDispatch } from "../../app/store";
import type { TimelineResult } from "../../types/api";
import { readPayloadRevision } from "./gestureSession";
import type { SessionState } from "./sessionSlice/types";
import { setClipsStateBulkRemote, type SetClipsStateBulkPayload } from "./thunks/timelineThunks";

export type BulkGestureCommitPayload = Omit<SetClipsStateBulkPayload, "settlesGesture">;

export async function commitBulkAtGestureEnd(
    dispatch: AppDispatch,
    payload: BulkGestureCommitPayload,
    readSession: () => SessionState = () => store.getState().session,
): Promise<TimelineResult> {
    const result = await dispatch(
        setClipsStateBulkRemote({ ...payload, settlesGesture: true }),
    ).unwrap();
    const revision = readPayloadRevision(result);
    const settled = readSession().timelineRevision;
    if (revision === null || settled < revision) {
        throw new Error("gesture snapshot not settled");
    }
    return result as TimelineResult;
}
