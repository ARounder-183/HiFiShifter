// 原GUI统一事件口：插件使用实例内消息，独立app保留Tauri事件实现。
import { getPluginHost, type HostEvent } from "./pluginHost";

/**
 * 是否存在 Tauri 的内部桥。
 *
 * 【为什么需要这条守卫】纯浏览器里（Vite dev harness / 单元测试 / 设计预览）没有
 * `window.__TAURI_INTERNALS__`，而 `@tauri-apps/api/event` 的 `listen` 会直接读
 * 它的 `transformCallback` —— 于是启动时抛
 * `TypeError: Cannot read properties of undefined (reading 'transformCallback')`。
 * 那不是业务错误，是一条**只会在开发环境出现、却每次刷新都刷屏**的噪声。
 *
 * 【为什么是“返回空 unlisten”而不是“抛错”】订阅方拿到的契约是“返回一个取消订阅的
 * 函数”。在浏览器里没有事件源，正确语义就是“订阅了一个永远不会有事件的事件”。
 * 抛错会逼每个调用方写 try/catch，而它们没有任何补救手段。
 */
function hasTauriInternals(): boolean {
    return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

/** 订阅当前宿主事件；插件不会触碰Tauri内部回调与全局事件总线。 */
export async function listen<T>(
    event: string,
    handler: (event: HostEvent<T>) => void,
): Promise<() => void> {
    const host = getPluginHost();
    if (host) return host.listen(event, handler);
    if (!hasTauriInternals()) return () => {};
    const tauri = await import("@tauri-apps/api/event");
    return tauri.listen<T>(event, handler);
}

/** 插件没有独立卫星窗口，只在本实例发送显式UI事件；独立app广播方式不变。 */
export async function emit(event: string, payload?: unknown): Promise<void> {
    const host = getPluginHost();
    if (host) return host.invoke<void>("emit_ui_event", { event, payload });
    if (!hasTauriInternals()) return;
    const tauri = await import("@tauri-apps/api/event");
    return tauri.emit(event, payload);
}
