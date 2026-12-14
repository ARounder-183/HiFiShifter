/**
 * 状态栏"渲染中"片的唯一读数来源。
 *
 * 【为什么需要这个 hook】同一片状态在两个形态下有两个权威：
 *
 * - 独立 App：Redux 的 `playbackRenderingActive` + `appStatusProgressBus`；
 * - 插件：`plugin_get_apply_state` 的 250 ms 快照（`rendering_active` /
 *   `render_progress` / `render_audible_stale`）。
 *
 * 把"读哪一份"收在一处，状态片组件就不必同时知道两条通道。
 *
 * 【为什么还要在这层做延迟】后端已经把"十几毫秒的空轮"挡在读数之外（见
 * `RENDER_VISIBLE_AFTER_MS`），但**采样**本身还有一条缝：4 Hz 的轮询可能只采到
 * 一次为真，于是 250 ms 的作业也会让状态片亮一下。状态片是给人看的一句话，不是
 * 遥测 —— 短于一次轮询往返的工作不该在它上面留下痕迹。这里与参数面板的
 * `paramLoadingIndicator` 用同一套"亮起延迟 / 熄灭延迟"。
 *
 * 【`stale` 不再决定"谁显示百分比"】旧约定是"stale 时左侧让位给右侧的「正在合成
 * N%」"，而右侧那条百分比只在 `audible_state === "stale"` 时才会出现 —— 那个分支
 * 在 ARA 下**恒不成立**（有快照就永远不是 stale）。两边都不显示，于是"渲染中"
 * 完全没有百分比。现在百分比固定由左侧承担，`stale` 只作为读数保留。
 */
import { useSyncExternalStore } from "react";

import { useAppSelector } from "../../app/hooks";
import { isPluginMode } from "../../services/hostCapabilities";
import { useDelayedFlag } from "../../ui/useDelayedFlag";
import { appStatusProgressBus } from "../../utils/appStatusProgressBus";
import { usePluginApplySnapshot } from "./pluginApplyStore";

/** 状态片亮起前必须持续为真的时长（> 一次 250 ms 轮询，于是单拍采样点不亮）。 */
export const RENDER_CHIP_SHOW_DELAY_MS = 300;
/** 熄灭前的保持时长：避免"亮一下立刻灭"被读成闪烁。 */
export const RENDER_CHIP_HIDE_DELAY_MS = 400;

export interface RenderStatus {
    /** 后台是否真的有一个**看得见**的渲染任务（见 `RENDER_CHIP_SHOW_DELAY_MS`）。 */
    active: boolean;
    /** 进度（0..1）；`null` = 没有可报告的进度。 */
    progress: number | null;
    /** 当前听到的是不是旧版本（只在插件模式有意义）。 */
    stale: boolean;
    /** 本实例是否运行在插件宿主里。 */
    pluginMode: boolean;
}

function clampProgress(raw: unknown): number | null {
    return typeof raw === "number" && Number.isFinite(raw) ? Math.max(0, Math.min(1, raw)) : null;
}

export function useRenderStatus(): RenderStatus {
    const pluginMode = isPluginMode();
    const plugin = usePluginApplySnapshot();
    const renderingActive = useAppSelector((state) => state.session.playbackRenderingActive);
    const status = useSyncExternalStore(
        appStatusProgressBus.subscribe,
        appStatusProgressBus.getSnapshot,
        appStatusProgressBus.getSnapshot,
    );
    const pluginState = plugin.state;
    const rawActive = pluginMode ? pluginState?.rendering_active === true : renderingActive;
    // 【必须在分支之外调用】hook 的调用顺序不能随形态变化（React 的硬约束）。
    const active = useDelayedFlag(rawActive, RENDER_CHIP_SHOW_DELAY_MS, RENDER_CHIP_HIDE_DELAY_MS);
    // 【进度只在片真的亮着时报】否则"熄灭之后还挂着 42%"会变成一个没人清的读数。
    const rawProgress = pluginMode ? pluginState?.render_progress : status.renderingProgress;
    const progress = active ? clampProgress(rawProgress) : null;
    return {
        active,
        progress,
        stale: pluginMode && pluginState?.render_audible_stale === true,
        pluginMode,
    };
}
