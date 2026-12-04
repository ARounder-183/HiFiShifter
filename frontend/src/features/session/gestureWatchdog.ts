// 手势会话看门狗：把"指针事件丢了"这件事变成一次显式收尾。
//
// 【为什么需要它】会话深度只能靠一次**成功执行完**的 reducer 递减。用户按着鼠标
// 切走窗口、触摸被浏览器接管、`pointercancel` 因为设备变化被派发 —— 这些情况下
// 收尾的 `endInteraction` / `endGesture` 永远不会到达。深度停在 1 之后，
// `applyTimelineState` 会把**每一份**后端快照都推迟，时间轴再也不更新：
// 用户看到的是"程序死了"。
//
// 三条互相独立的收尾通道（任意一条生效都不会再永久卡死）：
//   ① `endGestureReducer` 先归零深度、再尝试落地，落地包 try/catch；
//   ② `expireStaleGesture` 在下一份载荷到达时按 30s 硬超时强制归零；
//   ③ 本模块把窗口失焦 / 页面隐藏 / `pointercancel` 直接映射成 `abortGesture`。
//
// 挂载一次即可：手势会话是**全局**状态（`session._gestureDepth`），不区分是哪个
// 画布开的会 —— 时间轴、参数编辑器、钢琴窗共用同一份深度。

import React from "react";
import { useDispatch } from "react-redux";
import { abortGesture } from "../session/sessionSlice";

export function useGestureSessionWatchdog(): void {
    const dispatch = useDispatch();
    React.useEffect(() => {
        const abort = (reason: string) => {
            dispatch(abortGesture({ reason }));
        };
        const onBlur = () => abort("window-blur");
        const onVisibility = () => {
            if (document.visibilityState === "hidden") abort("visibility-hidden");
        };
        const onPointerCancel = () => abort("pointer-cancel");
        window.addEventListener("blur", onBlur);
        document.addEventListener("visibilitychange", onVisibility);
        // 捕获阶段：画布上的 `pointercancel` 常常被组件自己 stopPropagation。
        window.addEventListener("pointercancel", onPointerCancel, true);
        return () => {
            window.removeEventListener("blur", onBlur);
            document.removeEventListener("visibilitychange", onVisibility);
            window.removeEventListener("pointercancel", onPointerCancel, true);
        };
    }, [dispatch]);
}
