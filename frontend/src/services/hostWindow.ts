// 独立窗口能力的惰性出口；插件窗口由 IPlugView 拥有，不能初始化 Tauri 窗口 API。
import { isPluginMode, dawControlledReason } from "./hostCapabilities";

/**
 * 插件窗口里"这件事由宿主接管"的**机器可读码**。
 *
 * 【为什么需要它】此前这里只是一句本地化文案，调用方只能一律 `catch` 之后记一条
 * WARN。而插件里"窗口 API 不可用"是**预期行为**：宿主拥有这个窗口，文件拖放、
 * 片段几何、速度、拍号与播放都由它接管。于是每挂载一次就落一条 WARN 加一整个
 * 调用栈（现场原形：`[param-editor-midi-drop] Failed to attach Tauri drag-drop
 * listener`），真正的告警被它稀释。
 *
 * 【为什么是码而不是文案】文案随界面语言变化，码不变；调用方必须能在不解析
 * 本地化字符串的前提下认出"这一类错误我不用管"。
 */
export const HOST_CONTROLLED = "HOST_CONTROLLED";

/**
 * 带机器可读码的"宿主接管"错误。
 *
 * 【为什么不 `extends Error` 之后靠 `instanceof` 判】打包目标会把 `Error` 子类
 * 降级成普通对象，`instanceof` 在那种产物里不可靠。判据只有 `.code`（见
 * {@link isHostControlledError}），文案只给人看。
 */
export function hostControlledError(): Error & { code: string } {
    const error = new Error(dawControlledReason()) as Error & { code: string };
    error.name = "HostControlledError";
    error.code = HOST_CONTROLLED;
    return error;
}

/**
 * 这条错误是不是"宿主接管"，调用方应当**静默**返回。
 *
 * 【为什么静默】它不是失败：插件窗口里这些能力本来就不存在，UI 也已经在别处
 * 把入口禁用了（见 `hostCapabilities` 的能力矩阵）。记一条日志只会让"日志里全是
 * 正常路径"这件事重演一次。
 */
export function isHostControlledError(error: unknown): boolean {
    return (
        typeof error === "object" &&
        error !== null &&
        (error as { code?: unknown }).code === HOST_CONTROLLED
    );
}

/** 独立 app 保留原 API；插件在加载 Tauri 模块前明确拒绝。 */
export async function loadStandaloneWindowApi(): Promise<typeof import("@tauri-apps/api/window")> {
    if (isPluginMode()) throw hostControlledError();
    return import("@tauri-apps/api/window");
}
