// 传输与时间线读取；插件旧刷新不得覆盖在途宿主片段编辑。
import { createAsyncThunk } from "@reduxjs/toolkit";
import { webApi } from "../../../services/webviewApi";
import { isPluginMode, playheadIsHostOwned } from "../../../services/hostCapabilities";

import { setMetronomeConfig, persistUiSettings } from "../sessionSlice";
import type { SessionState } from "../sessionSlice";
import { frontendLog } from "../../../services/frontendLog";

/**
 * 更新节拍器配置并即时应用到引擎：
 * 1. 更新 Redux（UI 立即反映）；2. `set_metronome`（引擎原子配置 + 按细分
 * 模式重建响点表，并写回后端设置缓存）；3. 磁盘持久化**去抖**走通用
 * `save_ui_settings` 通道 —— 音量滑杆 / 滚轮细调是高频手势，逐次全量
 * 配置写盘（读-合并-写-备份 ≈ 8 次文件操作）既拖慢命令线程，也会与
 * 并发的其他设置保存互相踩踏。
 */
// 引擎写入串行化链：Tauri 命令在线程池上并发执行，滚轮连发的多次
// set_metronome 若不排序，引擎可能停在较旧的增益/模式上。
let metronomeInvokeChain: Promise<void> = Promise.resolve();
// 磁盘持久化去抖计时器（trailing edge：停止操作后统一落盘一次）。
let metronomePersistTimer: ReturnType<typeof setTimeout> | undefined;

export const updateMetronome = createAsyncThunk(
    "session/updateMetronome",
    async (
        payload: Partial<{
            metronomeEnabled: boolean;
            metronomeGain: number;
            metronomeMode: "grid" | "beat" | "bar";
            metronomeSound: "click" | "woodblock" | "beep";
            metronomeAccent: boolean;
        }>,
        { dispatch, getState },
    ) => {
        dispatch(setMetronomeConfig(payload));
        const s = (getState() as { session: SessionState }).session;
        const snapshot = {
            enabled: s.metronomeEnabled,
            gain: s.metronomeGain,
            mode: s.metronomeMode,
            accent: s.metronomeAccent,
            sound: s.metronomeSound,
        };
        const run = metronomeInvokeChain.then(async () => {
            await webApi.setMetronome(snapshot);
        });
        // 引擎同步失败不阻塞 UI：保留乐观状态，由下一次操作或去抖持久化
        // 时自然收敛（节拍器是非关键路径）。
        metronomeInvokeChain = run.catch(() => undefined);
        try {
            await run;
        } catch (err) {
            frontendLog("error", "[metronome] engine sync failed", err);
        }
        if (metronomePersistTimer != null) clearTimeout(metronomePersistTimer);
        metronomePersistTimer = setTimeout(() => {
            metronomePersistTimer = undefined;
            void dispatch(persistUiSettings());
        }, 500);
    },
);

export const fetchTimeline = createAsyncThunk(
    "session/fetchTimeline",
    async (_, { getState, rejectWithValue }) => {
        const session = () => (getState() as { session: SessionState }).session;
        const epoch = session()._pluginTimelineEpoch;
        const stale = () =>
            isPluginMode() &&
            (session()._pluginTimelineEpoch !== epoch ||
                session()._interactionLockCount > 0 ||
                Object.keys(session()._pluginClipEditRequests).length > 0);
        if (stale()) return rejectWithValue("Host timeline refresh deferred during clip edit");
        const result = await webApi.getTimelineState();
        // 自动刷新面板只在真正接纳快照后推进版本，拒绝后下次轮询继续补同步。
        return stale() ? rejectWithValue("Stale host timeline refresh discarded") : result;
    },
);

// 传输命令串行化链：Tauri 命令在线程池上并发执行，快速连续的
// 播放/停止/seek（播放停止连打）若不排序，后端可能以与派发相反的顺序
// 处理 stop_audio 与 play_original（例如 stop 落在新 play 之后把刚启动的
// 引擎掐灭），前端传输状态与引擎随之分裂。与 metronomeInvokeChain 同构：
// 每个传输 thunk 的后端调用序列排队执行，派发顺序 = 执行顺序。
// 响应侧的乱序防护（_transportEpoch）依然保留 —— 它兜底 IPC 延迟导致的
// 迟到响应，两者互补。
let transportInvokeChain: Promise<void> = Promise.resolve();

function enqueueTransportCommand<T>(run: () => Promise<T>): Promise<T> {
    const result = transportInvokeChain.then(run, run);
    transportInvokeChain = result.then(
        () => undefined,
        () => undefined,
    );
    return result;
}

/** `stopAudioPlayback` 的参数。
 *
 * `quiet`：调用方只是"尽力停一下"，**不是**用户按了 Stop。宿主不提供 ARA 播放
 * 控制时（VEGAS 这类纯 VST3 形态）`stop_audio` 必然失败，那是宿主能力问题而不是
 * 操作失败 —— 让它在界面上报错只会盖住调用方真正要做的事（基准测试要先静音，
 * 而诊断期间内核自己就会静音）。rejected reducer 据此不写 `state.error`。
 */
export interface StopAudioOptions {
    restoreAnchor?: boolean;
    quiet?: boolean;
}

export const stopAudioPlayback = createAsyncThunk(
    "session/stopAudioPlayback",
    async (options: StopAudioOptions | void, { getState }) => {
        const restoreAnchor = Boolean((options as StopAudioOptions | undefined)?.restoreAnchor);
        const state = getState() as { session: SessionState };
        // pending reducer 在本 thunk 运行前已把 runtime.isPlaying 乐观置 false，
        // "停止时是否真的打断了播放"以它捕获的翻转前快照为准 —— 任何基于
        // playhead/anchor 差值的推断都会误判（暂停后按 Stop 把光标"恢复"到 0、
        // 只 seek 过就按 Stop 跳到 0 等光标跳变）。
        const wasPlaying = Boolean(state.session._stopInterruptedPlayback);
        const anchorSec = state.session.playbackAnchorSec;
        // stop_audio 与其后的锚点回写 set_transport 必须作为单个原子序列
        // 入链：中间插入的 play/seek 会把锚点回写排到新播放之后，覆盖新
        // 播放的起始位置（光标跳变）。
        const result = await enqueueTransportCommand(async () => {
            const stopResult = await webApi.stopAudio();
            // Only restore when this stop action actually interrupted active playback.
            if (restoreAnchor && wasPlaying && anchorSec !== undefined && anchorSec !== null) {
                await webApi.setTransport({ playheadSec: anchorSec });
            }
            return stopResult;
        });
        return { ...result, restoreAnchor, wasPlaying, anchorSec };
    },
);

export const seekPlayhead = createAsyncThunk("session/seekPlayhead", async (sec: number) => {
    // 【为什么先短路】宿主拥有播放光标时（非 ARA 的 VST 宿主），`set_transport` 必然
    // 失败；而拖拽标尺会以 rAF 频率走到这里 —— 每一次都是一次注定失败的 IPC 加一条
    // 错误日志。写入闸（`intentPlayheadSec`）已经保证光标不动，这里再省掉往返。
    //
    // 【为什么返回 ok 而不是 reject】调用方把它当"定位意图已处理"看待；reject 会写
    // `state.error` 并在状态栏报错，而用户什么都没做错 —— 他只是在一个不能跳转的
    // 宿主里点了标尺。
    if (playheadIsHostOwned()) {
        return { ok: true, playhead_sec: sec, skipped: true };
    }
    return enqueueTransportCommand(() => webApi.setTransport({ playheadSec: sec }));
});

export const updateTransportBpm = createAsyncThunk(
    "session/updateTransportBpm",
    async (bpm: number) => {
        return enqueueTransportCommand(() => webApi.setTransport({ bpm }));
    },
);

/** `syncPlaybackState` 的派发参数（通过 meta.arg 传给 fulfilled reducer）。 */
export interface SyncPlaybackStateArgs {
    /** 派发时刻的传输纪元（乱序防护，见 sessionSlice._transportEpoch）。 */
    epoch: number;
    /** 派发时刻的墙钟读数（`Date.now()`，毫秒）：轮询载荷按"派发→到达"时延
     * 外推到到达时刻（真实可听位置），消除 IPC 往返时延造成的视觉滞后。
     * 【为什么是墙钟而不是 performance.now()】该读数会随动作广播给卫星窗口
     * 重放（detachBridge），而卫星的 performance.now() 是另一个时钟原点 ——
     * 用墙钟才能让"同一动作在两个窗口算出同一时延"。 */
    dispatchedAtMs: number;
}

/**
 * 同步播放状态（30Hz 播放轮询 / 渲染完成后的延迟同步）。
 *
 * 调用方必须传入派发时刻的传输纪元与时钟读数（见 `SyncPlaybackStateArgs`）：
 * fulfilled reducer 据此丢弃跨 播放/停止/seek 传输操作的迟到响应（乱序
 * 防护），并把采样位置外推到到达时刻（光标跳变防护，见 reducer 内注释）。
 */
export const syncPlaybackState = createAsyncThunk(
    "session/syncPlaybackState",
    // 纪元/时戳仅通过 meta.arg 传递给 fulfilled reducer，payload creator
    // 本身不需要读取它们（`_` 前缀即表示有意不用的参数，eslint 已配置忽略）。
    async (_args: SyncPlaybackStateArgs) => {
        const sample = await webApi.getPlaybackState();
        // 【到达时刻随载荷携带】reducer 里的时延外推与"本地写入避让"判据
        // 都要比较"到达时刻"；把读取放在 thunk 里（IPC 返回的那一拍）而不是
        // reducer 里，卫星窗口重放同一条 fulfilled 动作才能得到与主窗口
        // 相同的外推结果 —— reducer 读时钟会让卫星按自己的时钟原点把时延
        // 钳到 0，分离窗口的光标因此系统性落后主窗口一个往返时延。
        return { ...sample, receivedAtMs: Date.now() };
    },
);

/** play_original 的返回形状：`noop` 标记"已在播放、完全未动作"的重复触发。 */
export type PlayOriginalResult = {
    ok: boolean;
    clipId: string | null;
    /**
     * 引擎**实际**起播位置（=`play_original` 回执里的 `start_sec`）。
     *
     * 【这是一份报告，不是输入】起播点完全由引擎决定（`position_frames`），前端
     * 不再把它传回后端。保留该字段是因为 Stop 的"回到本次起播点"语义要用它 ——
     * 而且用引擎回报的值比用本地镜像更准。
     */
    anchorSec: number;
    noop?: boolean;
    host_request?: boolean;
    /**
     * 宿主还没有在它的模型线程上回调，请求**已排队**（不是失败）。
     *
     * 【为什么它不改变文案】`host_request` 已经把这条路径写成「Playback requested」——
     * 用户看到的是"请求已交给宿主"，而排队与否只影响多久之后生效。把它变成另一句话，
     * 只会让人以为出了新问题。
     */
    queued?: boolean;
    playing?: string;
    start_sec?: number;
};

export const playOriginal = createAsyncThunk<PlayOriginalResult, void>(
    "session/playOriginal",
    async (_, { getState }) => {
        const state = getState() as { session: SessionState };

        // ★ 已在播放（含"渲染中原地等待"）→ 完全 no-op：不 seek、不调用后端。
        // 下方 set_transport 会把引擎传输层拉回播放头；任何重复触发（播放按钮 +
        // 快捷键、双击、按住自动重复、UI 重试）都会借此反复拽回传输层 —— 表现
        // 正是"音频在放但播放光标不动（被反复拽回起点）"与"重复播放/叠音"。
        // 后端 play_original 虽已幂等，但 seek 发生在其之前，必须在源头拦截。
        // noop 标记让 fulfilled reducer 跳过对新播放会话的状态重置（等待标志/
        // 位置报告/纪元），保持等待期的光标冻结不被破坏。
        if (state.session.runtime.isPlaying) {
            return {
                ok: true,
                clipId: null,
                anchorSec: state.session.playheadSec,
                noop: true,
            };
        }

        // ★ 起播点由引擎决定：这里**不传**任何锚点，也不前置 `set_transport`。
        // 前置 seek 会在"引擎其实已在播放、前端镜像还没修正"时把传输层拽回旧
        // 位置（音频从头重来），而后端的幂等 no-op 已经来不及生效 —— seek 在它之前。
        const result = await enqueueTransportCommand(() => webApi.playOriginal());
        // 回执里的 start_sec 是引擎实际起播点；拿不到（插件形态 / 旧后端）时退回
        // 本地光标，仅用于 Stop 的锚点恢复，不参与起播决策。
        const anchorSec =
            typeof result.start_sec === "number" && Number.isFinite(result.start_sec)
                ? result.start_sec
                : state.session.playheadSec;
        return {
            ...result,
            clipId: null,
            anchorSec,
            noop: Boolean(result.noop),
        };
    },
);
