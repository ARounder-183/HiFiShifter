/**
 * 参数值浮窗的**唯一写入入口**（合帧后 setState）。
 *
 * 【为什么单独成 hook】它同时喂给 `usePianoRollInteractions`（参数线 / 颤动 / 四点
 * 编辑）与块手势（拖块 / 新建）。内联在 interactions 的入参对象里，块手势就只能另写
 * 一份 setState —— 那会绕过合帧，并且出现两个写入者（上一版拖块时读数被悬停读数
 * 按旧值盖回去，正是这么来的）。
 *
 * 【为什么要合帧】pointermove 在高刷设备上可达数百 Hz，逐事件 setState 会让整个面板
 * 以事件频率重渲。这里只记最新载荷、每渲染帧至多提交一次；浮窗是纯读数 UI，滞后
 * 一帧不可感知。
 */
import { useCallback, useEffect, useRef } from "react";

/** 浮窗载荷（客户端坐标：读数已移入 portal 层，不再需要容器 rect）。 */
export type ParamValuePreviewPayload = {
    readonly clientX: number;
    readonly clientY: number;
    readonly value: number;
    readonly displayText?: string;
};

export type ParamValuePreviewEntry = ParamValuePreviewPayload;

export function useParamValuePreviewPublisher(args: {
    readonly setPreview: (next: ParamValuePreviewEntry | null) => void;
}): (next: ParamValuePreviewPayload | null) => void {
    const { setPreview } = args;
    const rafRef = useRef<number | null>(null);
    const pendingRef = useRef<{ payload: ParamValuePreviewPayload | null } | null>(null);
    useEffect(() => {
        return () => {
            if (rafRef.current != null) {
                cancelAnimationFrame(rafRef.current);
                rafRef.current = null;
            }
            pendingRef.current = null;
        };
    }, []);
    return useCallback(
        (next: ParamValuePreviewPayload | null) => {
            pendingRef.current = { payload: next };
            if (rafRef.current != null) return;
            rafRef.current = requestAnimationFrame(() => {
                rafRef.current = null;
                const pending = pendingRef.current;
                pendingRef.current = null;
                if (!pending) return;
                setPreview(pending.payload);
            });
        },
        [setPreview],
    );
}
