/*
 * 把"某个布尔为真"变成"**值得**点亮一个状态片"。
 *
 * 【为什么需要它】状态片是给人看的一句话，不是遥测。后台那些几十毫秒就结束的工作
 * （一次取数、一轮空转的渲染、一次宿主节拍）在**每一次**交互里都会让布尔翻一下；
 * 直接把它接到状态片上，用户看到的就是"状态栏一直在闪"。同一个取舍在仓库里已经有
 * 两处先例（参数面板的 `paramLoadingIndicator`、导入的 `IMPORT_BUSY_DELAY_MS`）——
 * 这里把它收成一个可复用的 hook，免得第三处再手写一遍定时器。
 *
 * 【两个延迟各自解决什么】
 *   * `showDelayMs`：**短于它的工作根本不显示**。它同时挡住"单次采样造成的假亮"
 *     （250 ms 轮询只采到一拍为真）。
 *   * `hideDelayMs`：亮起来之后至少留这么久，避免"亮一下立刻灭"造成的闪烁感。
 *
 * 【为什么用 ref 存状态而不是再渲染一次】定时器回调里必须读到**最新**的可见位与
 * 目标位，否则两次快速翻转会把旧值写回去。可见位本身走 `useState`（它要驱动渲染），
 * 其余全部走 ref。
 */
import { useEffect, useRef, useState } from "react";

export function useDelayedFlag(active: boolean, showDelayMs: number, hideDelayMs: number): boolean {
    const [visible, setVisible] = useState(false);
    const visibleRef = useRef(false);
    const timerRef = useRef<number | null>(null);
    // 【为什么还要一个 ref 镜像】effect 的闭包捕获的是**那一次渲染**的 `active`；
    // 定时器可能在它已经过期之后才触发。ref 永远读最新值。
    const activeRef = useRef(active);
    activeRef.current = active;

    useEffect(() => {
        const clear = () => {
            if (timerRef.current !== null) {
                window.clearTimeout(timerRef.current);
                timerRef.current = null;
            }
        };
        const setVisibleNow = (next: boolean) => {
            if (visibleRef.current === next) return;
            visibleRef.current = next;
            setVisible(next);
        };

        if (active) {
            if (visibleRef.current) {
                clear();
                return;
            }
            if (timerRef.current !== null) return;
            timerRef.current = window.setTimeout(() => {
                timerRef.current = null;
                if (activeRef.current) setVisibleNow(true);
            }, showDelayMs);
            return;
        }
        // 还没亮起来就被取消：连"曾经为真"都不该留下痕迹。
        clear();
        if (!visibleRef.current) return;
        timerRef.current = window.setTimeout(() => {
            timerRef.current = null;
            if (!activeRef.current) setVisibleNow(false);
        }, hideDelayMs);
    }, [active, showDelayMs, hideDelayMs]);

    useEffect(
        () => () => {
            if (timerRef.current !== null) window.clearTimeout(timerRef.current);
        },
        [],
    );

    return visible;
}
